"""The active benchmark's tool catalogue (function schemas) and the validation of tool arguments."""
import copy
from typing import Any, Dict, List

from .profiles import read_json

TOOL_SCHEMAS = read_json("tools.json")
TOOL_SCHEMA_BY_NAME = {schema["function"]["name"]: schema for schema in TOOL_SCHEMAS}
# The complete tool descriptions, for a benchmark whose schemas carry shortened ones (None otherwise).
TOOL_DOCS = read_json("tool_docs.json")

# Arguments the evaluation fills in itself (the record's images and GeoPackage), and optional arguments a replacement
# call may carry for these tools.
SYSTEM_FILLED_ARGUMENTS = frozenset({"image", "pre_image", "post_image", "gpkg", "geotiff"})
EXTRA_OPTIONAL_ARGUMENTS = {
    "DisplayOnGeotiff": {"out_tif": {"type": "string"}},
    "GetBboxFromGeotiff": {"dst_crs": {"type": "string"}},
    "ShowIndexLayer": {"out_file": {"type": "string"}},
}


def _validate_schema_value(value: Any, schema: Dict[str, Any], path: str) -> List[str]:
    if "oneOf" in schema:
        if any(not _validate_schema_value(value, option, path) for option in schema["oneOf"]):
            return []
        return [f"{path} does not match any accepted type"]

    expected = schema.get("type")
    valid_type = {
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
    }.get(expected, True)
    if not valid_type:
        return [f"{path} must be {expected}"]

    errors: List[str] = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path} must be one of {schema['enum']}")
    if isinstance(value, str) and len(value) < int(schema.get("minLength", 0)):
        errors.append(f"{path} must not be empty")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path} must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path} must be at most {schema['maximum']}")
    if isinstance(value, list):
        if len(value) < int(schema.get("minItems", 0)):
            errors.append(f"{path} has too few items")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(f"{path} has too many items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                errors.extend(_validate_schema_value(item, item_schema, f"{path}[{index}]"))
    if isinstance(value, dict):
        if len(value) < int(schema.get("minProperties", 0)):
            errors.append(f"{path} has too few properties")
        property_schemas = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in value:
                errors.append(f"{path} is missing required argument {name!r}")
        additional = schema.get("additionalProperties", True)
        for name, item in value.items():
            if name in property_schemas:
                errors.extend(_validate_schema_value(item, property_schemas[name], f"{path}.{name}"))
            elif additional is False:
                errors.append(f"{path} contains unknown argument {name!r}")
            elif isinstance(additional, dict):
                errors.extend(_validate_schema_value(item, additional, f"{path}.{name}"))
    return errors


def validate_tool_arguments(tool_name: str, arguments: Any) -> List[str]:
    """The problems of one call against its tool schema; arguments the system fills in, and empty optional ones, are
    not checked."""
    tool_schema = TOOL_SCHEMA_BY_NAME.get(tool_name)
    if tool_schema is None:
        return [f"unknown tool {tool_name!r}"]
    parameter_schema = tool_schema["function"]["parameters"]
    validated_arguments = arguments
    if isinstance(arguments, dict):
        parameter_schema = copy.deepcopy(parameter_schema)
        parameter_schema["properties"].update(EXTRA_OPTIONAL_ARGUMENTS.get(tool_name, {}))
        required = set(parameter_schema.get("required") or [])
        known_arguments = set(parameter_schema["properties"])
        validated_arguments = {
            name: value
            for name, value in arguments.items()
            if name not in SYSTEM_FILLED_ARGUMENTS
            and not (value is None and name in known_arguments and name not in required)
        }
    return _validate_schema_value(validated_arguments, parameter_schema, "arguments")
