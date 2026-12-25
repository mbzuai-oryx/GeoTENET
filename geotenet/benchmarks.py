"""The three benchmarks: their records, assets, tool services and tool bridges."""
from pathlib import Path

from .config import ROOT

BENCHMARKS = {
    "openearthagent": dict(
        title="OpenEarthAgent",
        records="{DATA_DIR}/openearthagent/test.json",
        images="{DATA_DIR}/openearthagent/test",
        map_cache="{DATA_DIR}/openearthagent/map_cache",         # map-tool cache, keyed by the test records' numbers
        cd_tables=ROOT / "benchmarks/openearthagent/data/building_tables.json",   # building tables, keyed by image pair
        services="configs/services/openearthagent.yaml",
        rscovlm=True,           # the detector router's sixth detector (TextToBbox)
        bridge=None,
        bridge_tools=0,
        scorer_env="GEOTENET_ENV_AGENT",
        setup="benchmarks/openearthagent/fetch_assets.sh",
    ),
    "dora": dict(
        title="DORA v1.1",
        records="{DORA_HOME}/records/records_full.json",
        images="{DORA_HOME}/data/images",
        map_cache="{DORA_HOME}/map_cache",
        cd_tables="none",
        services="configs/services/dora.yaml",
        rscovlm=False,
        bridge="benchmarks/dora/bridge.sh",       # DORA's six MCP tool servers behind one HTTP endpoint
        bridge_tools=108,
        scorer_env="GEOTENET_ENV_DORA",
        setup="benchmarks/dora/setup.sh",
    ),
    "earth_bench": dict(
        title="Earth-Bench",
        records=ROOT / "benchmarks/earth_bench/data/records.json",
        images="{EARTH_AGENT_DIR}/benchmark/data",
        map_cache="{EARTH_BENCH_DIR}/map_cache_empty",
        cd_tables="none",
        services="configs/services/earth_bench.yaml",
        rscovlm=False,
        bridge="benchmarks/earth_bench/bridge.sh",   # live perception services + Earth-Agent's five FastMCP tool servers
        bridge_tools=104,
        scorer_env="GEOTENET_ENV_AGENT",
        setup="benchmarks/earth_bench/setup.sh",
    ),
}


def resolve(name, env, data=None, images=None, map_cache=None):
    """The benchmark's settings with paths filled from the configuration. Own records (data) with the OpenEarthAgent
    tools get an empty map-tool cache (the cache is keyed by the test records' numbers) unless `map_cache` is given,
    and their relative image names are looked up next to the records file unless `images` is given."""
    spec = dict(BENCHMARKS[name])
    fill = lambda value: str(value).format(**env)
    out = dict(benchmark=name, title=spec["title"], services=str(ROOT / spec["services"]), rscovlm=spec["rscovlm"],
               bridge=str(ROOT / spec["bridge"]) if spec["bridge"] else "", bridge_tools=spec["bridge_tools"],
               scorer_env=spec["scorer_env"], setup=str(ROOT / spec["setup"]))
    images = str(Path(images).expanduser().resolve()) if images else None
    if data and name == "openearthagent":
        data = Path(data).expanduser().resolve()
        out.update(records=str(data), images=images or str(data.parent), own_data=True,
                   map_cache=str(Path(env["OUTPUT_DIR"]) / "map_cache_empty"),
                   cd_tables=fill(spec["cd_tables"]) if Path(fill(spec["cd_tables"])).exists() else "none")
    else:
        out.update(records=str(Path(data).expanduser().resolve()) if data else fill(spec["records"]),
                   images=images or fill(spec["images"]), map_cache=fill(spec["map_cache"]),
                   cd_tables=fill(spec["cd_tables"]), own_data=bool(data))
    if map_cache:
        out["map_cache"] = str(Path(map_cache).expanduser().resolve())
    return out
