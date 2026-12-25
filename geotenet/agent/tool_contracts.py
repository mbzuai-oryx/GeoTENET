"""The input and output types of each tool (its contract), for the reviewer's plan and repair checks."""
from dataclasses import dataclass
from typing import FrozenSet, Tuple


@dataclass(frozen=True)
class ToolContract:
    allowed_inputs: FrozenSet[str]
    produced_outputs: Tuple[str, ...]
    required_inputs: Tuple[Tuple[str, int], ...] = ()
    required_context: str = ""
    original_context_only: bool = False
    same_lineage_inputs: FrozenSet[str] = frozenset()


def _types(*values: str) -> FrozenSet[str]:
    return frozenset(values)


TOOL_CONTRACTS = {
    "Calculator": ToolContract(
        _types("data", "data_list", "pixel_regions", "geo_bbox"), ("data",)
    ),
    "OCR": ToolContract(_types("image"), ("pixel_regions", "data_list"), required_context="image"),
    "DrawBox": ToolContract(
        _types("image", "pixel_regions", "data"), ("image",), required_context="image"
    ),
    "AddText": ToolContract(
        _types("image", "pixel_regions", "data", "data_list"),
        ("image",),
        required_context="image",
    ),
    "GoogleSearch": ToolContract(_types("data", "data_list"), ("data_list",)),
    "Plot": ToolContract(_types("data", "data_list"), ("image",)),
    "Solver": ToolContract(
        _types("data", "data_list", "pixel_regions", "geo_bbox"), ("data",)
    ),
    "TextToBbox": ToolContract(_types("image"), ("pixel_regions",), required_context="image"),
    "ImageDescription": ToolContract(_types("image"), ("data",), required_context="image"),
    "RegionAttributeDescription": ToolContract(
        _types("image", "pixel_regions", "data", "data_list", "vector_layer"),
        ("data",),
        required_context="image",
    ),
    "CountGivenObject": ToolContract(
        _types("image", "pixel_regions"), ("data",), required_context="image"
    ),
    "ChangeDetection": ToolContract(
        _types(),
        ("data", "pixel_regions", "data_list"),
        required_context="image_pair",
        original_context_only=True,
    ),
    "SegmentObjectPixels": ToolContract(
        _types("image"), ("data", "data_list"), required_context="image"
    ),
    "ObjectDetection": ToolContract(_types("image"), ("pixel_regions",), required_context="image"),
    "GetAreaBoundary": ToolContract(_types("geo_bbox"), ("gpkg",)),
    "AddPoisLayer": ToolContract(
        _types("gpkg"), ("vector_layer", "data"), (("gpkg", 1),)
    ),
    "ComputeDistance": ToolContract(
        _types("vector_layer", "gpkg"),
        ("distance_layer", "data_list"),
        (("vector_layer", 2),),
        same_lineage_inputs=_types("vector_layer"),
    ),
    "DisplayOnMap": ToolContract(
        _types("vector_layer", "distance_layer", "index_layer", "index_change_layer", "gpkg"),
        ("image",),
        (("displayable_map_layer", 1),),
        same_lineage_inputs=_types(
            "vector_layer", "distance_layer", "index_layer", "index_change_layer"
        ),
    ),
    "AddIndexLayer": ToolContract(
        _types("gpkg"), ("index_layer", "data"), (("gpkg", 1),)
    ),
    "ComputeIndexChange": ToolContract(
        _types("index_layer", "gpkg"),
        ("index_change_layer", "data"),
        (("index_layer", 2),),
        same_lineage_inputs=_types("index_layer"),
    ),
    "ShowIndexLayer": ToolContract(
        _types("index_layer", "index_change_layer", "gpkg"),
        ("image",),
        (("index_resource", 1),),
    ),
    "GetBboxFromGeotiff": ToolContract(
        _types(),
        ("geo_bbox", "data"),
        required_context="geotiff",
        original_context_only=True,
    ),
    "DisplayOnGeotiff": ToolContract(
        _types("vector_layer", "distance_layer", "gpkg"),
        ("image",),
        (("displayable_vector_layer", 1),),
        required_context="geotiff",
        same_lineage_inputs=_types("vector_layer", "distance_layer"),
    ),
    "Terminate": ToolContract(
        _types(
            "image", "image_pair", "geotiff", "pixel_regions", "geo_bbox", "gpkg",
            "vector_layer", "index_layer", "index_change_layer", "distance_layer",
            "data", "data_list",
        ),
        ("final_answer",),
        (("any_result", 1),),
    ),
}


# One contract table for every tool catalogue. Contracts apply by tool name (the three catalogues' names are disjoint;
# Terminate is shared); code that offers alternatives keeps the tools of the current catalogue
# (recovery_agent.admissible). The two tables below add the DORA and the Earth-Bench tools: outputs from the tools'
# returns, inputs permissive.
_DATA_INPUTS = _types(*['data', 'data_list', 'image', 'raster', 'vector_layer'])
TOOL_CONTRACTS.update({k: ToolContract(_DATA_INPUTS, tuple(v)) for k, v in {'tool.loop': ('data_list',), 'tool.reduce': ('data',), 'ras.count_pixels': ('data',), 'ras.sample_point': ('data',), 'ras.sample_points': ('data', 'data_list'), 'ras.stats': ('data',), 'ras.threshold': ('raster', 'data'), 'ras.diff': ('vector_layer', 'data'), 'mask.compose_multiclass': ('raster', 'data_list', 'data'), 'ras.vectorize': ('vector_layer', 'data_list', 'data'), 'ras.clip': ('vector_layer', 'data', 'data_list'), 'ras.concat': ('vector_layer', 'data', 'data_list'), 'vec.connected_components': ('data',), 'vec.intersect': ('data', 'vector_layer'), 'vec.max_polygon': ('data', 'data_list', 'vector_layer'), 'vec.centroid': ('data',), 'vec.pixel_to_world': ('data',), 'vec.buffer': ('vector_layer',), 'vec.kbuffer': ('data_list',), 'vec.road_centerline_extraction': ('vector_layer',), 'vec.build_graph': ('vector_layer', 'data'), 'vec.graph_shortest_path': ('data', 'data_list'), 'vec.length': ('data', 'vector_layer'), 'vec.perimeter': ('data', 'vector_layer'), 'vec.raster_stats': ('data', 'data_list', 'vector_layer'), 'vec.filter_by_area': ('vector_layer',), 'vec.filter_by_attribute': ('vector_layer', 'data'), 'vec.filter_by_distance': ('data',), 'vec.nearest': ('data',), 'vec.clip': ('data',), 'ras.hillshade': ('vector_layer', 'data_list', 'data'), 'ras.slope': ('vector_layer', 'data'), 'ras.reproject': ('vector_layer', 'data', 'data_list'), 'ras.resample': ('vector_layer', 'data', 'data_list'), 'ras.focal_stats': ('data',), 'vec.convex_hull': ('vector_layer', 'data'), 'vec.voronoi': ('vector_layer', 'data'), 'vec.dissolve': ('vector_layer', 'data'), 'vec.simplify': ('vector_layer', 'data'), 'vec.point_in_polygon': ('data_list', 'data'), 'vec.repair_min_edges': ('data_list', 'data'), 'ras.area': ('data',), 'ras.grid_windows': ('data_list', 'data'), 'calc.volume': ('data',), 'calc.add': ('data',), 'calc.mul': ('data',), 'calc.point_distance': ('data',), 'calc.sub': ('data',), 'calc.diff': ('data',), 'calc.div': ('data',), 'calc.greater_than': ('data',), 'tool.chart_data': ('data', 'data_list'), 'logi.truck_trips': ('data',), 'calc.weighted_sum': ('data',), 'logi.priority_score': ('data_list', 'data'), 'logi.resource_allocation': ('data_list', 'data'), 'seg.building_damage': ('raster', 'data'), 'seg.building_damage_opt_sar': ('raster', 'data'), 'seg.lava': ('raster', 'data'), 'seg.reconstruction_building': ('raster', 'data'), 'seg.landslide_ms': ('raster', 'data'), 'seg.landslide_bitemporal': ('raster', 'data'), 'seg.reservoir': ('raster', 'data'), 'seg.road_damage': ('raster', 'data'), 'seg.vehicle': ('raster', 'data'), 'seg.playground': ('raster', 'data'), 'seg.swimming_pool': ('raster', 'data'), 'seg.storage_tank': ('raster', 'data'), 'seg.bridge': ('raster', 'data'), 'seg.harbor': ('raster', 'data'), 'seg.roundabout': ('raster', 'data'), 'seg.ship': ('raster', 'data'), 'seg.plane': ('raster',), 'seg.flood': ('raster',), 'seg.vegetation': ('raster',), 'seg.building_lowres': ('raster',), 'seg.building_intact_aerial': ('raster', 'data'), 'seg.building_damage_aerial': ('raster', 'data'), 'seg.building_destroyed_aerial': ('raster', 'data'), 'seg.pool_aerial': ('raster', 'data'), 'seg.road_intact_aerial': ('raster', 'data'), 'seg.road_debris_aerial': ('raster', 'data'), 'seg.tree_fallen_aerial': ('raster', 'data'), 'seg.tree_standing_aerial': ('raster', 'data'), 'seg.vehicle_free_aerial': ('raster', 'data'), 'seg.vehicle_trapped_aerial': ('raster', 'data'), 'seg.water_aerial': ('raster', 'data'), 'vis.overlay_mask': ('image',), 'vis.add_map_elements': ('image',), 'vis.damage_map': ('image',), 'vis.pie_chart': ('image',), 'vis.route_map': ('image',), 'vis.bar_chart': ('image',), 'vis.line_chart': ('image',), 'vis.before_after_panel': ('image',), 'vis.temporal_panel': ('image',), 'vis.report_page': ('image',), 'vis.heatmap': ('image',), 'report.extract_evidence': ('data',), 'model.summarize': ('data', 'data_list'), 'poi.search_by_name': ('data', 'data_list'), 'poi.to_vector': ('vector_layer', 'data'), 'poi.group_by': ('data',), 'poi.world_to_pixel': ('vector_layer', 'data', 'data_list'), 'poi.filter_by_damage': ('data', 'data_list'), 'poi.filter_by_intact': ('data', 'data_list'), 'poi.filter_by_attribute': ('data', 'data_list'), 'poi.damage_population_exposure': ('data', 'data_list')}.items()})
_RASTER_INPUTS = _types(*['data', 'data_list', 'image', 'raster'])
TOOL_CONTRACTS.update({k: ToolContract(_RASTER_INPUTS, tuple(v)) for k, v in {'compute_linear_trend': ('data',), 'mann_kendall_test': ('data',), 'sens_slope': ('data_list',), 'stl_decompose': ('data_list',), 'detect_change_points': ('data_list',), 'autocorrelation_function': ('data_list',), 'detect_seasonality_acf': ('data',), 'getis_ord_gi_star': ('raster',), 'analyze_hotspot_direction': ('data',), 'count_spikes_from_values': ('data',), 'calculate_batch_ndvi': ('data_list',), 'calculate_batch_ndwi': ('data_list',), 'calculate_batch_ndbi': ('data_list',), 'calculate_batch_evi': ('data_list',), 'calculate_batch_nbr': ('data_list',), 'calculate_batch_fvc': ('data_list',), 'calculate_batch_wri': ('data_list',), 'calculate_batch_ndti': ('data_list',), 'calculate_batch_frp': ('data_list',), 'calculate_batch_ndsi': ('raster',), 'calc_extreme_snow_loss_percentage_from_binary_map': ('data',), 'compute_tvdi': ('raster',), 'band_ratio': ('raster',), 'lst_single_channel': ('raster',), 'lst_multi_channel': ('raster',), 'split_window': ('raster',), 'temperature_emissivity_separation': ('raster',), 'modis_day_night_lst': ('raster',), 'ttm_lst': ('raster',), 'calculate_mean_lst_by_ndvi': ('data',), 'calculate_max_lst_by_ndvi': ('data',), 'ATI': ('raster',), 'dual_polarization_differential': ('raster',), 'dual_frequency_diff': ('raster',), 'multi_freq_bt': ('raster',), 'chang_single_param_inversion': ('raster',), 'nasa_team_sea_ice_concentration': ('raster',), 'dual_polarization_ratio': ('raster',), 'calculate_water_turbidity_ntu': ('raster',), 'threshold_segmentation': ('raster',), 'bbox_expansion': ('data_list',), 'count_above_threshold': ('data',), 'count_skeleton_contours': ('data',), 'bboxes2centroids': ('data_list',), 'centroid_distance_extremes': ('data',), 'calculate_bbox_area': ('data',), 'MSCN': ('data_list',), 'RemoteCLIP': ('data_list',), 'Strip_R_CNN': ('data_list',), 'SM3Det': ('data_list',), 'RemoteSAM': ('data_list',), 'InstructSAM': ('data',), 'SAM2': ('raster',), 'ChangeOS': ('raster',), 'coefficient_of_variation': ('data',), 'skewness': ('data',), 'kurtosis': ('data',), 'calc_batch_image_mean': ('data_list',), 'calc_batch_image_std': ('data_list',), 'calc_batch_image_median': ('data_list',), 'calc_batch_image_min': ('data_list',), 'calc_batch_image_max': ('data_list',), 'calc_batch_image_skewness': ('data_list',), 'calc_batch_image_kurtosis': ('data_list',), 'calc_batch_image_sum': ('data_list',), 'calc_batch_image_hotspot_percentage': ('data_list',), 'calc_batch_image_hotspot_tif': ('raster',), 'difference': ('data',), 'division': ('data',), 'percentage_change': ('data',), 'kelvin_to_celsius': ('data',), 'celsius_to_kelvin': ('data',), 'max_value_and_index': ('data_list',), 'min_value_and_index': ('data_list',), 'multiply': ('data',), 'ceil_number': ('data',), 'get_list_object_via_indexes': ('data_list',), 'mean': ('data',), 'calculate_threshold_ratio': ('data',), 'calc_batch_fire_pixels': ('data_list',), 'create_fire_increase_map': ('raster',), 'identify_fire_prone_areas': ('raster',), 'get_percentile_value_from_image': ('data',), 'image_division_mean': ('data',), 'calculate_intersection_percentage': ('data',), 'calc_batch_image_mean_mean': ('data',), 'calc_batch_image_mean_max': ('data',), 'calc_batch_image_mean_max_min': ('data',), 'calc_batch_image_mean_threshold': ('data',), 'calculate_multi_band_threshold_ratio': ('data',), 'count_pixels_satisfying_conditions': ('data',), 'count_images_exceeding_threshold_ratio': ('data',), 'average_ratio_exceeding_threshold': ('data',), 'count_images_exceeding_mean_multiplier': ('data',), 'calculate_band_mean_by_condition': ('data',), 'calc_threshold_value_mean': ('data',), 'calculate_tif_average': ('raster',), 'calculate_tif_difference': ('raster',), 'subtract': ('raster',), 'calculate_area': ('data',), 'grayscale_to_colormap': ('image',), 'get_filelist': ('raster',), 'radiometric_correction_sr': ('raster',), 'apply_cloud_mask': ('raster',)}.items()})
