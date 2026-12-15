from __future__ import annotations

from typing import Any, Mapping

from jsonschema import Draft7Validator


class ClientInputError(ValueError):
    """User-facing input/contract errors that should map to HTTP 400."""


REQUEST_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "additionalProperties": True,
    "required": ["zip_bytes_b64"],
    "properties": {
        "zip_bytes_b64": {"type": "string", "minLength": 1},
        "locked_teeth": {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"type": "integer"},
                            {"type": "string", "minLength": 1},
                        ]
                    },
                },
            ]
        },
    },
}


CASE_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "additionalProperties": False,
    "$defs": {
        "xyz": {
            "type": "object",
            "additionalProperties": False,
            "required": ["x", "y", "z"],
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
            },
        },
        "mat3_named": {
            "type": "object",
            "additionalProperties": False,
            "required": ["rowX", "rowY", "rowZ"],
            "properties": {
                "rowX": {"$ref": "#/$defs/xyz"},
                "rowY": {"$ref": "#/$defs/xyz"},
                "rowZ": {"$ref": "#/$defs/xyz"},
            },
        },
        "xf": {
            "type": "object",
            "additionalProperties": False,
            "required": ["A", "b"],
            "properties": {
                "A": {"$ref": "#/$defs/mat3_named"},
                "b": {"$ref": "#/$defs/xyz"},
            },
        },
        "tooth_payload": {
            "type": "object",
            "additionalProperties": False,
            "required": ["Name", "UniformScale", "XF"],
            "properties": {
                "Name": {"type": "string", "const": "MeshLib Transform"},
                "UniformScale": {"type": "boolean", "const": True},
                "XF": {"$ref": "#/$defs/xf"},
            },
        },
    },
    "required": [
        "model_id",
        "adapter",
        "output_rotation_mode",
        "teeth",
    ],
    "properties": {
        "model_id": {"type": "string", "minLength": 1},
        "adapter": {"type": "string", "minLength": 1},
        "output_rotation_mode": {"type": "string", "const": "matrix"},
        "teeth": {
            "type": "object",
            "propertyNames": {"pattern": "^[0-9]{2}$"},
            "patternProperties": {
                "^[0-9]{2}$": {"$ref": "#/$defs/tooth_payload"},
            },
            "additionalProperties": False,
        },
    },
}


_REQUEST_VALIDATOR = Draft7Validator(REQUEST_SCHEMA)
_CASE_JSON_VALIDATOR = Draft7Validator(CASE_JSON_SCHEMA)


def _format_validation_error(err: Any) -> str:
    loc = ".".join(str(p) for p in err.path) or "<root>"
    return f"{loc}: {err.message}"


def validate_request_payload(payload: Mapping[str, Any]) -> None:
    if not isinstance(payload, Mapping):
        raise ClientInputError(
            f"Request payload must be JSON object, got {type(payload)}"
        )
    errors = sorted(_REQUEST_VALIDATOR.iter_errors(payload), key=lambda e: list(e.path))
    if not errors:
        return
    details = " | ".join(_format_validation_error(e) for e in errors[:10])
    raise ClientInputError(
        f"Request schema validation failed ({len(errors)} error(s)): {details}"
    )


def validate_case_json_payload(payload: Mapping[str, Any]) -> None:
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"case_json must be object, got {type(payload)}")
    errors = sorted(
        _CASE_JSON_VALIDATOR.iter_errors(payload), key=lambda e: list(e.path)
    )
    if not errors:
        return
    details = " | ".join(_format_validation_error(e) for e in errors[:10])
    raise RuntimeError(
        f"case_json schema validation failed ({len(errors)} error(s)): {details}"
    )
