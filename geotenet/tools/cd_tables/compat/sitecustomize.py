# Loaded through PYTHONPATH by the xView2 stages of geotenet/tools/cd_tables/build.py (1st place predict scripts, 2nd place
# localisation): the 2020 xView2 code on torch >= 2.6 (weights_only loading by default).
import numpy as np
import numpy._core.multiarray as _multiarray
import torch
import torch.hub
import torch.utils.model_zoo

torch.serialization.add_safe_globals([
    (_multiarray.scalar, "numpy.core.multiarray.scalar"),
    np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
])

_load_state_dict_from_url = torch.hub.load_state_dict_from_url


def _weights_only_load_state_dict_from_url(url, *args, **kwargs):
    kwargs["weights_only"] = True
    return _load_state_dict_from_url(url, *args, **kwargs)


torch.hub.load_state_dict_from_url = _weights_only_load_state_dict_from_url
torch.utils.model_zoo.load_url = _weights_only_load_state_dict_from_url


# The ImageNet backbone host of the Cadene models (data.lip6.fr) no longer resolves. Every parameter and buffer of the
# 8 first-place architectures is overwritten by its published checkpoint (checked key by key and shape by shape), and
# the second-place loader is strict, so the backbone init never reaches the outputs. With CD_SKIP_IMAGENET=1 such a
# download returns an empty marker that load_state_dict ignores (the model keeps its random init until the checkpoint
# is loaded over it).
import os as _os
import sys as _sys


class _SkippedImagenet(dict):
    pass


_wo_load = torch.hub.load_state_dict_from_url


def _maybe_skip(url, *args, **kwargs):
    if _os.environ.get("CD_SKIP_IMAGENET") == "1" and "data.lip6.fr" in str(url):
        print(f"[compat] skipped ImageNet backbone download {url} (checkpoint overwrites it)", file=_sys.stderr)
        return _SkippedImagenet()
    return _wo_load(url, *args, **kwargs)


torch.hub.load_state_dict_from_url = _maybe_skip
torch.utils.model_zoo.load_url = _maybe_skip
_orig_load_state_dict = torch.nn.Module.load_state_dict


def _load_state_dict(self, state_dict, *args, **kwargs):
    if isinstance(state_dict, _SkippedImagenet):
        return None
    return _orig_load_state_dict(self, state_dict, *args, **kwargs)


torch.nn.Module.load_state_dict = _load_state_dict
