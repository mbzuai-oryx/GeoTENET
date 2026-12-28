import os
import re
import json
from pathlib import Path
import geopandas as gpd
from datetime import datetime
from qgis.core import (
    QgsRasterLayer,
    QgsRasterPipe,
    QgsRasterFileWriter
)
from geotenet.tools.utils.server_utils import build_logger
from geotenet.agent.tool_inferencer.artifact_names import artifact_name
from geotenet.tools.cache_manager import place_matching

logger = build_logger("cache_manager")

class CacheManager(object):
    def __init__(self, cache_dir = "", save_dir = ""):
        if not cache_dir:
            raise ValueError("cache_dir must be provided and cannot be empty")
        if not save_dir:
            raise ValueError("save_dir must be provided and cannot be empty")
        self.cache_dir = os.path.abspath(os.path.expanduser(cache_dir))
        self.save_dir = os.path.abspath(os.path.expanduser(save_dir))
        os.makedirs(self.save_dir, exist_ok=True)
        logger.info(f"CacheManager is initialized.")
    
    def normalize_name(self,s: str) -> str:
        return re.sub(r"[\W_]+", "", str(s).lower())

    def boundary_matches(self, stored, requested):
        def signature(value):
            match = re.fullmatch(r"(.*)_buffer([0-9]+(?:\.[0-9]+)?)m", str(value))
            if match:
                return self.normalize_name(match[1]), float(match[2])
            return self.normalize_name(value), None
        return signature(stored) == signature(requested)

    def _select_context(self, item, gpkg):
        contexts = getattr(item, "cached_gpkg_contexts", None)
        if contexts is None:
            contexts = item.cached_gpkg_contexts = {}
        # Older checkpoints only retain the most recent GeoPackage context.
        if not contexts and getattr(item, "gpkg", "") and item.cached_gpkg:
            contexts[os.path.realpath(item.gpkg)] = {
                "cached_gpkg": item.cached_gpkg, "cached_layers": item.cached_layers,
            }
        context = contexts.setdefault(os.path.realpath(gpkg), {"cached_gpkg": "", "cached_layers": {}})
        item.cached_gpkg = context["cached_gpkg"]
        item.cached_layers = context["cached_layers"]

    @staticmethod
    def _query_column(columns, query):
        for column in columns:
            try:
                if json.loads(column) == query:
                    return column
            except (ValueError, TypeError):
                continue
        return None
    
    def get_response(self, item, tool_name, params):
        ret_message = {"text": f"Failed to get cached results for {tool_name}", "error_code": 1}
        try:
            if tool_name != "GetAreaBoundary" and params.get("gpkg"):
                self._select_context(item, params["gpkg"])
                # A live replacement of a layer must not retain an older cache binding.
                output_layer = params.get("layer_name")
                if tool_name == "ComputeIndexChange":
                    output_layer = params.get("diff_layer_name", f"{params['index_type']}_Change")
                if output_layer:
                    item.cached_layers.pop(output_layer, None)
            if tool_name  == "GetAreaBoundary":
                if getattr(item, "gpkg", ""):
                    self._select_context(item, item.gpkg)
                item.cached_layers = {}
                item.cached_gpkg = None
                area     = params["area"]
                buffer_m = params.get("buffer_m")
                cache_id = item.meta_data["sample_num"]
                expected_name = f"{area}_buffer{buffer_m}m" if buffer_m and buffer_m > 0 else f"{area}"
                cached_gpkg = None
                cached_gdf = None
                cache_id = str(cache_id)
                paths = []
                paths.extend(Path(self.cache_dir).glob(f"{cache_id}.gpkg"))
                paths.extend(Path(self.cache_dir).glob(f"{cache_id}_*.gpkg"))
                candidates = []
                for existing_gpkg in paths:
                    try:
                        gdf = gpd.read_file(existing_gpkg, layer="area_boundary")
                    except Exception:
                        continue
                    stored_name = gdf.iloc[0].get("name") if not gdf.empty else None
                    if stored_name is not None:
                        candidates.append((existing_gpkg, gdf, stored_name))
                # Same place written differently still hits (place_matching): exact, name, box, then map overlap.
                for use_map in (False, True):
                    best = None
                    for existing_gpkg, gdf, stored_name in candidates:
                        geometry = gdf.to_crs("EPSG:4326").geometry.iloc[0] if use_map else None
                        kind, detail = place_matching.match(stored_name, geometry, expected_name, use_map=use_map)
                        if kind and (best is None or (detail or 1) > (best[3] or 1)):
                            best = (existing_gpkg, gdf, kind, detail, stored_name)
                        elif use_map:
                            logger.info(f"[{cache_id}] boundary mismatch: {stored_name} : {expected_name} (map overlap {detail})")
                    if best:
                        existing_gpkg, cached_gdf, kind, detail, stored_name = best
                        cached_gpkg = str(existing_gpkg)
                        if kind != "exact":
                            logger.info(f"[{cache_id}] boundary {kind} match{f' (overlap {detail})' if detail else ''}: "
                                        f"{stored_name} : {expected_name}")
                        break
                if cached_gpkg:
                    out = artifact_name(item, "aoi", ".gpkg")  # aoi_r<record>_<n>.gpkg, the same in every run
                    save_path = os.path.join(self.save_dir, out)
                    if os.path.exists(save_path):  # never append to a file left by an earlier attempt
                        os.remove(save_path)
                    item.cached_gpkg = cached_gpkg
                    cached_gdf.to_file(save_path, layer="area_boundary", driver="GPKG")
                    if not hasattr(item, "cached_gpkg_contexts"):
                        item.cached_gpkg_contexts = {}
                    item.cached_gpkg_contexts[os.path.realpath(save_path)] = {
                        "cached_gpkg": cached_gpkg, "cached_layers": item.cached_layers,
                    }
                    txt = f"Saved boundary to {out}"
                    return {"text": txt, "gpkg": save_path, "error_code": 0}

            elif tool_name  == "AddPoisLayer": 
                if item.cached_gpkg:
                    in_gpkg = params["gpkg"]
                    in_query = params["query"]
                    in_layer_name = params["layer_name"]
                    gdf = gpd.read_file(item.cached_gpkg,layer="area_boundary")
                    key = self._query_column(gdf.columns, in_query)
                    # Existing cache metadata does not specify count selection/order.
                    if params.get("count") is not None:
                        return ret_message
                    if key is None:
                        logger.info(f"AddPoisLayer Query mis-match")
                        sample_num = item.meta_data["sample_num"]
                        logger.info(f"[{sample_num}] {json.dumps(in_query)} : {gdf.columns}")
                        return ret_message  
                    cached_layer_name = gdf[key].iloc[0]
                    if cached_layer_name == "__empty__":
                        item.cached_layers[in_layer_name] = cached_layer_name
                        return {
                            "text": f"No POIs found for {in_query} inside boundary.",
                            "empty": True,
                            "error_code": 0,
                        }
                    gdf = gpd.read_file(item.cached_gpkg, layer=cached_layer_name)
                    gdf.to_file(in_gpkg, layer=in_layer_name, driver="GPKG")
                    item.cached_layers[in_layer_name] = cached_layer_name
                    txt = f"Saved {len(gdf)} POIs to layer '{in_layer_name}' in {os.path.basename(in_gpkg)}"
                    return {"text": txt, "error_code": 0}
            
            elif tool_name == "ComputeDistance":
                in_gpkg = params["gpkg"]
                src_layer = params["src_layer"]
                tar_layer = params["tar_layer"]
                top = params.get("top", None)
                if item.cached_gpkg and src_layer in item.cached_layers and tar_layer in item.cached_layers:
                    src_layer_or = item.cached_layers[src_layer]
                    tar_layer_or = item.cached_layers[tar_layer]
                    cache_dist_layer =f"{src_layer_or}_to_{tar_layer_or}_distances"
                    gdf = gpd.read_file(item.cached_gpkg,layer="area_boundary")
                    if cache_dist_layer not in gdf.columns:
                        logger.info(f"ComputeDistance dist_layer mis-match")
                        sample_num = item.meta_data["sample_num"]
                        logger.info(f"[{sample_num}] {cache_dist_layer} : {gdf.columns}")
                        return ret_message
                    cached_top = json.loads(gdf[cache_dist_layer].iloc[0])["top"]
                    if cached_top == top:
                        layer_name = f"{src_layer}_to_{tar_layer}_distances"
                        gdf = gpd.read_file(item.cached_gpkg, layer=f"{src_layer_or}_to_{tar_layer_or}_distances")
                        gdf = gdf.rename(columns={src_layer_or: src_layer, tar_layer_or: tar_layer})
                        gdf.to_file(in_gpkg, layer=layer_name, driver="GPKG")
                        out_lines = []
                        distances = []
                        travel_times = []
                        out_lines.append(f"Distances (in meters) saved to line layer: '{layer_name}': ")
                        for _, r in gdf.iterrows():
                            txt = f"{r[src_layer]} , {r[tar_layer]}, distance={r['distance_m']:.2f} m"
                            distances.append(round(r["distance_m"], 2))
                            if "travel_time_s" in gdf.columns and not gdf["travel_time_s"].isna().all():
                                txt += f", travel_time={r['travel_time_s']:.1f} s"
                                travel_times.append(round(r["travel_time_s"], 1))
                            out_lines.append(txt)
                        out_lines.append(f"distances = {distances}")
                        if travel_times:
                            out_lines.append(f"travel_times = {travel_times}")
                        item.cached_layers[layer_name] = cache_dist_layer
                        text =  "\n".join(out_lines)
                        return {"text": text, "error_code": 0}
                        
            elif tool_name == "AddIndexLayer":
                in_gpkg = params["gpkg"]
                index_type = params["index_type"]
                layer_name = params["layer_name"]
                year = params["year"]
                month = params.get("month", None)
                if item.cached_gpkg:
                    name = f"{index_type}_{year}_{month}" if month is not None else f"{index_type}_{year}"
                    gdf = gpd.read_file(item.cached_gpkg,layer="area_boundary")
                    if name not in gdf.columns:
                        logger.info(f"AddIndexLayer Args mis-match")
                        sample_num = item.meta_data["sample_num"]
                        logger.info(f"[{sample_num}] {name} : {gdf.columns}")
                        return ret_message
                    meta = json.loads(gdf[name].iloc[0])
                    cached_layer_name = meta["layer_name"]
                    cached_layer_summary = meta["layer_summary"]
                    msg = f"{index_type} raster for {year} saved to {os.path.basename(in_gpkg)} as layer '{layer_name}'\n{index_type} "
                    cached_layer = QgsRasterLayer(f"{item.cached_gpkg}|layername={cached_layer_name}", cached_layer_name)
                    if not cached_layer.isValid():
                        raise RuntimeError(f"Invalid cached raster layer: {cached_layer_name}")
                    pipe = QgsRasterPipe()
                    provider = cached_layer.dataProvider().clone()
                    pipe.set(provider)
                    writer = QgsRasterFileWriter(f"{in_gpkg}|layername={layer_name}")
                    writer.writeRaster(
                        pipe,
                        cached_layer.width(),
                        cached_layer.height(),
                        cached_layer.extent(),
                        cached_layer.crs()
                    )
                    item.cached_layers[layer_name] = cached_layer_name
                    return {"text": msg + cached_layer_summary, "error_code": 0}

            elif tool_name == "ComputeIndexChange":
                in_gpkg = params["gpkg"]
                index_type = params["index_type"]
                layer1_name = params["layer1_name"]
                layer2_name = params["layer2_name"]
                diff_layer_name = params.get("diff_layer_name", f"{index_type}_Change")
                if item.cached_gpkg and layer1_name in item.cached_layers and layer2_name in item.cached_layers:
                    cached_layer1_name = item.cached_layers[layer1_name]
                    cached_layer2_name = item.cached_layers[layer2_name]
                    name = f"{index_type}-{cached_layer1_name}-{cached_layer2_name}"
                    gdf = gpd.read_file(item.cached_gpkg,layer="area_boundary")
                    if name not in gdf.columns:
                        logger.info(f"ComputeIndexChange Args mis-match")
                        sample_num = item.meta_data["sample_num"]
                        logger.info(f"[{sample_num}] {name} : {gdf.columns}")
                        return ret_message
                    meta = json.loads(gdf[name].iloc[0])
                    cached_layer_name = meta["layer_name"]
                    cached_layer_summary = meta["layer_summary"]
                    msg = f"delta-{index_type} layer saved to {os.path.basename(in_gpkg)} as '{diff_layer_name}'\n {index_type}"
                    cached_layer = QgsRasterLayer(f"{item.cached_gpkg}|layername={cached_layer_name}", cached_layer_name)
                    if not cached_layer.isValid():
                        raise RuntimeError(f"Invalid cached raster layer: {cached_layer_name}")
                    pipe = QgsRasterPipe()
                    provider = cached_layer.dataProvider().clone()
                    pipe.set(provider)
                    writer = QgsRasterFileWriter(f"{in_gpkg}|layername={diff_layer_name}")
                    writer.writeRaster(
                        pipe,
                        cached_layer.width(),
                        cached_layer.height(),
                        cached_layer.extent(),
                        cached_layer.crs()
                    )
                    item.cached_layers[diff_layer_name] = cached_layer_name
                    return {"text": msg + cached_layer_summary, "error_code": 0}
            return ret_message
        except Exception as e:
            logger.error(f"Failed to get cached results for {tool_name}: {e}")
            return ret_message
      
