"""
Executable schema constraints shared by validation and extraction.
"""

from __future__ import annotations
import json
import math
import re
from typing import Any, Dict

INVALID = object()

def _constraint_dict(constraints: Any) -> Dict[str, Any]:
    if constraints is None:
        return {}
    if hasattr(constraints, "model_dump"):
        return constraints.model_dump(exclude_none=True)
    return constraints if isinstance(constraints, dict) else {}


def _enum_values_equal(left: Any, right: Any) -> bool:
    """
    Compare JSON values without Python's boolean/numeric equivalence.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_enum_values_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_enum_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def coerce_value(value: Any, constraints: Any) -> Any:
    """
    Coerce a value to the executable schema type and constraints.
    """
    c = _constraint_dict(constraints)
    if value is None:
        return None
    expected = str(c.get("type", "string") or "string").strip().lower()
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return INVALID if bool(c.get("required", True)) else None

    try:
        if expected in {"str", "string", "text"}:
            if isinstance(value, (dict, list, tuple)):
                return INVALID
            value = str(value).strip()
        elif expected in {"int", "integer"}:
            if isinstance(value, bool):
                return INVALID
            if isinstance(value, int):
                pass
            elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
                value = int(value)
            elif isinstance(value, str):
                m = re.fullmatch(r"([+-]?\d+)(?:[.,]0+)?", value)
                if not m:
                    return INVALID
                value = int(m.group(1))
            else:
                return INVALID
        elif expected in {"float", "double", "number", "numeric"}:
            if isinstance(value, bool):
                return INVALID
            if isinstance(value, (int, float)):
                value = float(value)
            elif isinstance(value, str) and re.fullmatch(r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?", value):
                value = float(value.replace(",", "."))
            else:
                return INVALID
            if not math.isfinite(value):
                return INVALID
        elif expected in {"bool", "boolean"}:
            if isinstance(value, bool):
                pass
            elif isinstance(value, str) and value.casefold() in {"true", "yes"}:
                value = True
            elif isinstance(value, str) and value.casefold() in {"false", "no"}:
                value = False
            else:
                return INVALID
        elif expected in {"array", "list"}:
            if isinstance(value, str):
                value = json.loads(value)
            if not isinstance(value, list):
                return INVALID
        elif expected in {"object", "dict", "mapping", "json"}:
            if isinstance(value, str):
                value = json.loads(value)
            if not isinstance(value, dict):
                return INVALID
        else:
            return INVALID
    except (ValueError, TypeError, json.JSONDecodeError, OverflowError):
        return INVALID

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = c.get("minimum")
        maximum = c.get("maximum")
        try:
            if minimum is not None and float(value) < float(minimum):
                return INVALID
            if maximum is not None and float(value) > float(maximum):
                return INVALID
        except (TypeError, ValueError, OverflowError):
            return INVALID

    # Length constraints are meaningful for strings and JSON collections.
    if isinstance(value, (str, list, dict, tuple)):
        if c.get("min_length") is not None and len(value) < int(c["min_length"]):
            return INVALID
        if c.get("max_length") is not None and len(value) > int(c["max_length"]):
            return INVALID
    if isinstance(value, str):
        pattern = c.get("pattern")
        if pattern:
            try:
                if re.fullmatch(str(pattern), value) is None:
                    return INVALID
            except re.error:
                return INVALID

    if isinstance(value, list) and c.get("items") is not None:
        coerced_items = [coerce_value(item, c["items"]) for item in value]
        if any(item is INVALID or (item is None and c["items"].get("required", True)) for item in coerced_items):
            return INVALID
        value = coerced_items
    if isinstance(value, dict) and c.get("properties") is not None:
        value = dict(value)
        for name, rules in c["properties"].items():
            if name not in value:
                if rules.get("required", True):
                    return INVALID
                continue
            coerced = coerce_value(value[name], rules)
            if coerced is INVALID or (coerced is None and rules.get("required", True)):
                return INVALID
            value[name] = coerced

    # Compare the normalized collection, so values such as integer strings receive the same recursive coercion as the permitted enum members.
    enum = c.get("enum")
    if isinstance(enum, list) and enum:
        comparable = []
        for item in enum:
            coerced = coerce_value(item, {**c, "enum": None, "required": False})
            if coerced is not INVALID:
                comparable.append(coerced)
        if not any(_enum_values_equal(value, item) for item in comparable):
            return INVALID
    return value
