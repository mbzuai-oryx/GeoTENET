"""configs/geotenet.yaml -> the environment of the launch scripts."""
import os
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "geotenet.yaml"
EXAMPLE = ROOT / "configs" / "geotenet.example.yaml"
# Conda environments made by setup/setup_envs.sh and benchmarks/<benchmark>/setup.sh.
ENVS = dict(GEOTENET_ENV_VLLM="geotenet-vllm", GEOTENET_ENV_AGENT="geotenet-agent", GEOTENET_ENV_TOOLS="geotenet-tools",
            GEOTENET_ENV_CD="geotenet-cd", GEOTENET_ENV_OD="geotenet-od", GEOTENET_ENV_DET="geotenet-det",
            GEOTENET_ENV_LAE="geotenet-lae", GEOTENET_ENV_REX="geotenet-rex",
            GEOTENET_ENV_ITC="geotenet-itc", GEOTENET_ENV_OCR="geotenet-ocr", GEOTENET_ENV_DORA="geotenet-dora",
            GEOTENET_ENV_EARTH="geotenet-earth", GEOTENET_ENV_EARTH_SPECIALISTS="geotenet-earth-specialists",
            GEOTENET_ENV_EARTH_REMOTESAM="geotenet-earth-remotesam",
            GEOTENET_ENV_EARTH_INSTRUCTSAM="geotenet-earth-instructsam",
            GEOTENET_ENV_EARTH_SM3DET="geotenet-earth-sm3det", GEOTENET_ENV_TRAIN="geotenet-train",
            # tools.change_detection: live (the building-table pre-pass, geotenet/tools/cd_tables)
            GEOTENET_ENV_CDBUILD="geotenet-cdbuild", GEOTENET_ENV_CDBORDER="geotenet-cdborder")
KEYS = ("OPENAI_API_KEY", "SERPER_API_KEY", "GEE_SERVICE_ACCOUNT", "GEE_KEY_FILE")


def config_file(path=None):
    """The configuration file in use: the given one, configs/geotenet.yaml, else the example."""
    if path:
        return Path(path).expanduser().resolve()
    return DEFAULT if DEFAULT.exists() else EXAMPLE


def _path(value, default):
    value = str(value or "").strip()
    if not value:
        return str(default)
    path = Path(os.path.expanduser(value))
    return str(path if path.is_absolute() else ROOT / path)


# What a user sets; everything else has a fixed place under these folders (see load()).
SETTINGS = {"paths": ("models", "data", "output"), "models": ("adapters",), "gpu": None,
            "keys": ("openai_api_key", "serper_api_key", "gee_key_file"), "overpass": ("db_dir", "exec_dir"),
            "tools": ("change_detection",)}
OVERPASS_PUBLIC = "https://overpass-api.de/api,https://maps.mail.ru/osm/tools/overpass/api,https://overpass.private.coffee/api"


def _service_account(key_file):
    """The Earth Engine service account named in its JSON key file."""
    try:
        import json
        with open(key_file, encoding="utf-8") as handle:
            return str(json.load(handle).get("client_email") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def load(path=None):
    """The resolved configuration as environment variables (strings)."""
    import sys
    file = config_file(path)
    try:
        with open(file, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except OSError as error:
        raise SystemExit(f"configuration file {file}: {error.strerror}")
    except yaml.YAMLError as error:
        raise SystemExit(f"configuration file {file}: not valid YAML ({error})")
    sections = [name for name, keys in SETTINGS.items() if keys]
    if not isinstance(raw, dict) or any(not isinstance(raw.get(name) or {}, dict) for name in sections):
        raise SystemExit(f"configuration file {file}: expected sections {', '.join(sections)} as mappings "
                         "(see configs/geotenet.example.yaml)")
    unused = [f"{name}.{key}" if isinstance(raw.get(name), dict) else name
              for name in raw for key in (raw[name] if isinstance(raw.get(name), dict) else [None])
              if name not in SETTINGS or (key is not None and SETTINGS[name] and key not in SETTINGS[name])]
    if unused:
        print(f"configuration file {file}: ignoring {', '.join(unused)} (see configs/geotenet.example.yaml)", file=sys.stderr)
    paths, models, keys, overpass, tools = (raw.get(name) or {}
                                            for name in ("paths", "models", "keys", "overpass", "tools"))
    cd_mode = str(tools.get("change_detection") or "cache").strip().lower()
    if cd_mode not in ("cache", "live"):
        raise SystemExit(f"configuration file {file}: tools.change_detection is cache or live, not {cd_mode!r}")
    models_dir = _path(paths.get("models"), ROOT / "models")
    data_dir = _path(paths.get("data"), ROOT / "data")
    output_dir = _path(paths.get("output"), ROOT / "output")
    hf_home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    dora_home, earth = str(Path(data_dir) / "dora"), str(Path(data_dir) / "earth_bench")
    adapters = _path(models.get("adapters"), Path(models_dir) / "GeoTENET-27B")
    env = dict(
        GEOTENET_ROOT=str(ROOT),
        GEOTENET_CONFIG=str(config_file(path)),
        MODELS_DIR=models_dir, DATA_DIR=data_dir, OUTPUT_DIR=output_dir,
        GEOTENET_CONDA_ENVS=os.environ.get("GEOTENET_CONDA_ENVS", ""),     # empty: $(conda info --base)/envs
        HF_HOME=hf_home, HF_HUB_CACHE=str(Path(hf_home) / "hub"),
        NLTK_DATA=os.environ.get("NLTK_DATA") or str(Path(models_dir) / "nltk_data"),
        DORA_HOME=dora_home, DORA_CODE=str(Path(dora_home) / "code"), DORA_DATA=str(Path(dora_home) / "data"),
        EARTH_BENCH_DIR=earth, EARTH_AGENT_DIR=str(Path(earth) / "Earth-Agent"), EARTH_DATA_DIR=str(Path(earth) / "data"),
        EARTH_MODELS_DIR=str(Path(models_dir) / "earth_bench"),
        EARTH_SAM2_CHECKPOINT=str(Path(models_dir) / "sam2" / "sam2.1_hiera_large.pt"),
        EARTH_PERCEPTION_HOST="127.0.0.1",
        EARTH_PERCEPTION_PORT_BASE="26100",          # `geotenet ... --port-base` moves all ports of a run
        QWEN_BASE_MODEL=str(Path(models_dir) / "Qwen3.8-27B"),
        GEOTENET_ADAPTERS=adapters, GEOTENET_ROUTER_ADAPTER=str(Path(adapters) / "router"),
        GEOTENET_ADAPTERS_REPO="mx297/GeoTENET-e2-adapters",
        GEOTENET_DATA_REPO="mx297/GeoTENET-data",
        CUDA_VISIBLE_DEVICES=str(raw.get("gpu") if raw.get("gpu") is not None else "0"),
        GEOTENET_PORT_BASE="20001",
        OVERPASS_URL=os.environ.get("OVERPASS_URL", ""),
        OVERPASS_DB_DIR=_path(overpass.get("db_dir"), "") if overpass.get("db_dir") else "",
        OVERPASS_EXEC_DIR=_path(overpass.get("exec_dir"), "") if overpass.get("exec_dir") else "",
        OVERPASS_PUBLIC_ENDPOINTS=OVERPASS_PUBLIC,
        GEOTENET_CD_MODE=cd_mode,   # ChangeDetection building tables: cache (shipped) or live (built for each run)
        **ENVS,
    )
    for name in ("OPENAI_API_KEY", "SERPER_API_KEY", "GEE_KEY_FILE"):
        value = str(keys.get(name.lower()) or "").strip()
        env[name] = value or os.environ.get(name, "")
    if env["GEE_KEY_FILE"]:
        env["GEE_KEY_FILE"] = _path(env["GEE_KEY_FILE"], "")
    env["GEE_SERVICE_ACCOUNT"] = os.environ.get("GEE_SERVICE_ACCOUNT") or (
        _service_account(env["GEE_KEY_FILE"]) if env["GEE_KEY_FILE"] else "")
    env["GEOTENET_CONFIG_LOADED"] = "1"
    return env


def shell_exports(env):
    return "\n".join(f"export {key}={shlex.quote(value)}" for key, value in env.items())


def shown(env):
    """The configuration for printing: keys hidden."""
    return {k: ("<set>" if v else "<empty>") if k in KEYS and k != "GEE_KEY_FILE" else v for k, v in env.items()}
