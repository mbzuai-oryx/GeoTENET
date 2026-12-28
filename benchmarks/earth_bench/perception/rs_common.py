"""Shared RemoteSAM loading helpers (CPU)."""
import os
import pickle
import sys
import types

SRC = os.path.join(os.environ["EARTH_MODELS_DIR"], "src/RemoteSAM")                 # 1e12Leon/RemoteSAM @ ebb7bc2
CKPT = os.path.join(os.environ["EARTH_MODELS_DIR"], "weights/RemoteSAMv1.pth")    # Hugging Face 1e12Leon/RemoteSAM

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # bert-base-uncased from the default HF cache, no network
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import torch  # noqa: E402


class SavedArgs:
    """Inert stand-in for argparse.Namespace found in the checkpoint pickle."""

    def __init__(self, *a, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return "SavedArgs(%r)" % self.__dict__


class _RestrictedUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
    }

    def find_class(self, module, name):
        if (module, name) == ("argparse", "Namespace"):
            return SavedArgs
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError("blocked global %s.%s" % (module, name))


restricted_pickle = types.ModuleType("restricted_pickle")
restricted_pickle.Unpickler = _RestrictedUnpickler
restricted_pickle.load = lambda f, **kw: _RestrictedUnpickler(f, **kw).load()
restricted_pickle.__name__ = "restricted_pickle"


def load_checkpoint(path=CKPT):
    return torch.load(path, map_location="cpu", pickle_module=restricted_pickle)


def build_model(ckpt_path=CKPT, device="cpu", verbose=True):
    from args import get_parser
    from lib import segmentation

    args = get_parser().parse_args([])
    args.device = device
    args.window12 = True
    model = segmentation.__dict__["lavt_one"](pretrained="", args=args)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    ckpt = load_checkpoint(ckpt_path)
    sd = ckpt["model"]
    res = model.load_state_dict(sd, strict=False)
    after = model.state_dict()
    shape_mismatch = [k for k in sd if k in after and tuple(sd[k].shape) != tuple(after[k].shape)]
    not_equal_ckpt = [k for k in sd if k in after and not torch.equal(after[k].cpu(), sd[k].to(after[k].dtype))]
    float_keys = [k for k, v in after.items() if v.is_floating_point() and v.numel() > 1]
    unchanged = [k for k in float_keys if k in sd and torch.equal(before[k], after[k])]
    report = {
        "ckpt_top_keys": sorted(ckpt.keys()),
        "n_model_keys": len(after),
        "n_ckpt_keys": len(sd),
        "missing_keys": list(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
        "shape_mismatch": shape_mismatch,
        "loaded_not_equal": not_equal_ckpt,
        "float_params_unchanged_by_load": unchanged,
        "saved_args": {k: v for k, v in vars(ckpt["args"]).items()} if "args" in ckpt and hasattr(ckpt["args"], "__dict__") else None,
        "other_ckpt_entries": {k: (v if isinstance(v, (int, float, str)) else type(v).__name__) for k, v in ckpt.items() if k not in ("model", "args")},
    }
    del ckpt, sd, before
    model = model.to(device).eval()
    if verbose:
        print("ckpt keys:", report["ckpt_top_keys"], "| model keys", report["n_model_keys"], "| ckpt model keys", report["n_ckpt_keys"])
        print("missing:", len(report["missing_keys"]), report["missing_keys"][:20])
        print("unexpected:", len(report["unexpected_keys"]), report["unexpected_keys"][:20])
        print("shape mismatch:", report["shape_mismatch"][:20], "| loaded != ckpt:", report["loaded_not_equal"][:20])
        print("float params unchanged by load:", len(report["float_params_unchanged_by_load"]), report["float_params_unchanged_by_load"][:20])
    return model, report
