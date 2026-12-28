"""Deterministic names for files that tools save during an evaluation record."""

import os
import shutil

# tool -> (response field holding the saved path, file-name prefix); only files a live call creates are renamed.
LIVE_ARTIFACTS = {
    "GetAreaBoundary": ("gpkg", "aoi"),
    "DisplayOnMap": ("image", "map"),
    "DisplayOnGeotiff": ("image", "geotiff_map"),
    "Plot": ("image", "plot"),
    "DrawBox": ("image", "drawbox"),
    "AddText": ("image", "addtext"),
    "ShowIndexLayer": ("image", "indexmap"),
}


def artifact_name(item, prefix, ext):
    """Next deterministic file name of this kind for the record held by `item`."""
    counts = getattr(item, "artifact_counts", None)
    if not isinstance(counts, dict):
        counts = {}
        item.artifact_counts = counts
    counts[prefix] = counts.get(prefix, 0) + 1
    record = (getattr(item, "meta_data", None) or {}).get("sample_num", "x")
    return f"{prefix}_r{record}_{counts[prefix]:02d}{ext}"


# DisplayOnGeotiff runs inside the evaluation process and saves into the tool code folder (tools/tools_output),
# which the detectors do not accept as an image source; its output moves to the run's artifact folder.
MOVE_TO_RUN_FOLDER = {"DisplayOnGeotiff"}


def stabilize_artifact_names(item, api_name, response, run_folder=None):
    """Rename a file a live tool call just created and rewrite its path/name in the response."""
    if api_name not in LIVE_ARTIFACTS or not isinstance(response, dict) or response.get("error_code") not in (0, None):
        return response
    field, prefix = LIVE_ARTIFACTS[api_name]
    path = response.get(field)
    if not isinstance(path, str) or not os.path.isfile(path):
        return response
    old = os.path.basename(path)
    new = artifact_name(item, prefix, os.path.splitext(old)[1])
    folder = run_folder if run_folder and api_name in MOVE_TO_RUN_FOLDER else os.path.dirname(path)
    new_path = os.path.join(folder, new)
    shutil.move(path, new_path)  # replaces a file an earlier attempt of the same record may have left
    response = dict(response)
    response[field] = new_path
    if isinstance(response.get("text"), str):
        response["text"] = response["text"].replace(path, new_path).replace(old, new)
    return response
