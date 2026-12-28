"""Resolve explicit resource references within the current evaluation record."""

import os
import re


def _path_key(path):
    return os.path.realpath(os.path.expanduser(path))


def _paths(item, kind):
    field = "runtime_images" if kind == "image" else "runtime_gpkgs"
    paths = list(getattr(item, field, []) or [])
    if kind == "image":
        paths = list((item.meta_data or {}).get("images") or []) + paths
    latest = getattr(item, "img" if kind == "image" else "gpkg", "")
    if latest:
        paths.append(latest)
    unique = {}
    for path in paths:
        if isinstance(path, str) and path:
            unique.setdefault(_path_key(path), path)
    return list(unique.values())


def resolve_resource(item, kind, reference=None, *, explicit=False, default=None):
    paths = _paths(item, kind)
    if not explicit:
        path = default or getattr(item, "img" if kind == "image" else "gpkg", "")
        if not path and kind == "image" and paths:
            path = paths[0]
        if path:
            return path
        raise ValueError(f"A {kind} resource is required for this tool")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"Invalid {kind} reference: {reference!r}")
    prefix = r"(?:img|image|tif|geotiff)" if kind == "image" else "gpkg"
    alias = re.fullmatch(prefix + r"_(\d+)", reference)
    if alias:
        if kind == "image":
            originals = list((item.meta_data or {}).get("images") or [])
            original_keys = {_path_key(path) for path in originals}
            paths = originals + [path for path in paths if _path_key(path) not in original_keys]
        index = int(alias[1]) - 1
        if 0 <= index < len(paths):
            return paths[index]
    else:
        exact = [path for path in paths if _path_key(path) == _path_key(reference)]
        if len(exact) == 1:
            return exact[0]
        # Only a bare filename is an alias; never reinterpret an unknown full path.
        if reference == os.path.basename(reference):
            matches = [path for path in paths if os.path.basename(path) == reference]
            if len(matches) == 1:
                return matches[0]
    raise ValueError(f"Unknown or ambiguous {kind} reference: {reference!r}")


ANNOTATION_TOOLS = ("DrawBox", "AddText")


def latest_annotation(item, path):
    """DrawBox and AddText draw on a copy of the picture. When the record draws again on a picture it has already
    annotated, the call goes to its latest annotated copy, so boxes and labels add up instead of replacing each other.
    An explicitly named annotated copy is used as given."""
    return (getattr(item, "annotated_images", None) or {}).get(_path_key(path), path)


def remember_annotation(item, drawn_on, response):
    """Record the copy a successful DrawBox/AddText call saved, as the latest annotation of the original picture."""
    result = response.get("result")
    result = result if isinstance(result, dict) else {}
    artifacts = result.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    saved = response.get("image") or result.get("image") or artifacts.get("image")
    if not isinstance(saved, str) or not saved or not isinstance(drawn_on, str) or not drawn_on:
        return
    if not isinstance(getattr(item, "annotated_images", None), dict):
        item.annotated_images = {}
    if not isinstance(getattr(item, "annotation_sources", None), dict):
        item.annotation_sources = {}
    original = item.annotation_sources.get(_path_key(drawn_on), drawn_on)
    item.annotated_images[_path_key(original)] = saved
    item.annotation_sources[_path_key(saved)] = original


def remember_resources(item, response):
    result = response.get("result")
    result = result if isinstance(result, dict) else {}
    artifacts = result.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    for kind, field in (("image", "runtime_images"), ("gpkg", "runtime_gpkgs")):
        paths = _paths(item, kind)
        path = response.get(kind) or result.get(kind) or artifacts.get(kind)
        if isinstance(path, str) and path and _path_key(path) not in {_path_key(p) for p in paths}:
            paths.append(path)
        if isinstance(path, str) and path:
            setattr(item, "img" if kind == "image" else "gpkg", path)
        setattr(item, field, paths)
