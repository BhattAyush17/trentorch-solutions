from copy import deepcopy


def coerce_arguments(args: dict, schema: dict) -> dict:
    """Return a new dict with unambiguous values coerced to the declared types and defaults filled in."""
    properties = (
        schema["properties"]
        if isinstance(schema.get("properties"), dict)
        else schema
    )

    result = deepcopy(args)

    for key, spec in properties.items():
        if not isinstance(spec, dict):
            continue

        if key not in result:
            if "default" in spec:
                result[key] = deepcopy(spec["default"])
            continue

        value = result[key]
        if value is None:
            continue

        declared_type = spec.get("type")
        if isinstance(declared_type, list):
            non_null = [t for t in declared_type if t != "null"]
            declared_type = non_null[0] if len(non_null) == 1 else None

        if declared_type == "boolean":
            if isinstance(value, str):
                low = value.strip().lower()
                if low in ("true", "yes", "1", "on"):
                    result[key] = True
                elif low in ("false", "no", "0", "off"):
                    result[key] = False

        elif declared_type == "integer":
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                continue
            if isinstance(value, float):
                if value.is_integer():
                    result[key] = int(value)
            elif isinstance(value, str):
                s = value.strip()
                try:
                    result[key] = int(s)
                except ValueError:
                    pass

        elif declared_type == "number":
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                result[key] = float(value)
            elif isinstance(value, str):
                s = value.strip()
                try:
                    result[key] = float(s)
                except ValueError:
                    pass

        elif declared_type == "string":
            if isinstance(value, bool):
                result[key] = "true" if value else "false"
            elif isinstance(value, (int, float)):
                result[key] = str(value)

        elif declared_type == "array":
            items_spec = spec.get("items")
            if isinstance(value, list) and isinstance(items_spec, dict):
                result[key] = [
                    coerce_arguments({"_v": item}, {"_v": items_spec})["_v"]
                    for item in value
                ]

        elif declared_type == "object":
            if isinstance(value, dict):
                result[key] = coerce_arguments(value, spec)

    return result
