"""tools.change_detection: live -- what the building-table pre-pass (geotenet/tools/cd_tables/build.py) needs, and where."""
from pathlib import Path

MODES = ("cache", "live")
# xView2 1st place: 4 localisation x 3 seeds + 4 damage x 3 seeds (DIUx-xView/xView2_first_place, release "final")
FIRST_PLACE_WEIGHTS = [name.format(s) for name in (
    "res34_loc_{}_1_best", "res50_loc_{}_tuned_best", "dpn92_loc_{}_tuned_best", "se154_loc_{}_1_best",
    "res34_cls2_{}_tuned_best", "res50_cls_cce_{}_tuned_best", "dpn92_cls_cce_{}_tuned_best", "se154_cls_cce_{}_tuned_best")
    for s in range(3)]
# xView2 2nd place localisation (selimsef/xview2_solution, release 0.0.1)
SECOND_PLACE_WEIGHTS = ([f"localization_dpn_unet_dpn92_{i}_best_dice" for i in range(4)]
                        + [f"localization_densenet_unet_densenet161_3_{i}_best_dice" for i in range(2)])
# torchvision ImageNet encoders the xView2 model constructors load before their checkpoints overwrite them
TORCH_HOME_FILES = ("resnet34-b627a593.pth", "densenet161-8d451a50.pth")


def layout(env, conda_envs=None):
    """Paths of the pre-pass, from the configuration (geotenet.config.load) as environment variables."""
    root, models = Path(env["GEOTENET_ROOT"]), Path(env["MODELS_DIR"])
    cd = models / "change_detection"
    envs = Path(conda_envs or env.get("GEOTENET_CONDA_ENVS") or "<conda>/envs")
    python = lambda key: envs / env[key] / "bin" / "python"
    return dict(
        code=root / "geotenet" / "tools" / "cd_tables",
        first_place_code=root / "third_party" / "xview2_first_place",
        second_place_code=root / "third_party" / "xview2_second_place",
        sam3_code=root / "third_party",
        first_place_weights=cd / "xview2_first_place" / "weights",
        second_place_weights=cd / "xview2_second_place" / "weights",
        dinov3hot=cd / "dinov3hot" / "dinov3l_buildings.onnx",
        torch_home=cd / "torch_home",
        sam3_weights=models / "sam3" / "sam3.pt",
        py_build=python("GEOTENET_ENV_CDBUILD"),     # stages 1, 2 and 5
        py_border=python("GEOTENET_ENV_CDBORDER"),   # stage 3 (onnxruntime-gpu)
        py_sam3=python("GEOTENET_ENV_VLLM"),         # stage 4
        py_key=python("GEOTENET_ENV_CD"),            # the pixel keys, computed as the ChangeDetection worker does
    )


def missing(env, conda_envs=None):
    """What the pre-pass cannot find: a list of (item, path, the setup command that provides it)."""
    L = layout(env, conda_envs)
    envs, code, models = "geotenet setup --only envs", "geotenet setup --only third_party", "geotenet setup --only models"
    pythons = (("GEOTENET_ENV_CDBUILD", "py_build"), ("GEOTENET_ENV_CDBORDER", "py_border"),
               ("GEOTENET_ENV_VLLM", "py_sam3"), ("GEOTENET_ENV_CD", "py_key"))
    checks = [("environment " + env[k], L[p], envs) for k, p in pythons]
    checks += [("xView2 1st-place code", L["first_place_code"] / "predict34_loc.py", code),
               ("xView2 2nd-place code", L["second_place_code"] / "models" / "unet.py", code),
               ("SAM 3 code", L["sam3_code"] / "sam3" / "model_builder.py", code),
               ("SAM 3 weights", L["sam3_weights"], models),
               ("dinov3-hot weights", L["dinov3hot"], models)]
    checks += [("xView2 1st-place weights", L["first_place_weights"] / f, models) for f in FIRST_PLACE_WEIGHTS]
    checks += [("xView2 2nd-place weights", L["second_place_weights"] / f, models) for f in SECOND_PLACE_WEIGHTS]
    checks += [("torchvision encoder", L["torch_home"] / "hub" / "checkpoints" / f, models) for f in TORCH_HOME_FILES]
    return [(item, str(path), fix) for item, path, fix in checks if not path.exists()]


def missing_text(rows, limit=8):
    """The missing items as lines for an error message (one line per item kind, the first path of each)."""
    seen, lines = {}, []
    for item, path, fix in rows:
        seen.setdefault(item, []).append((path, fix))
    for item, paths in list(seen.items())[:limit]:
        more = f" (+{len(paths) - 1} more)" if len(paths) > 1 else ""
        lines.append(f"  {item}: {paths[0][0]}{more} -> {paths[0][1]}")
    lines.append("  (`geotenet setup` installs them when the configuration says tools.change_detection: live)")
    return "\n".join(lines)
