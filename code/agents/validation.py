"""
Conservative factual checks independent of model or extraction domain.
"""

from __future__ import annotations

import re
import json
from typing import Any


def _numeric_text(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text.casefold().replace("–", "-").replace("—", "-"))


def _primary_numbers(text: str) -> tuple[str, ...]:
    match = re.match(r"\s*[\"']?([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)(?:\s*(?:-|to|through)\s*([+-]?\d+(?:\.\d+)?))?", text)
    return tuple(item for item in match.groups() if item is not None) if match else ()


def explicit_bindings(value: Any) -> list[tuple[str, tuple[str, ...]]]:
    """
    Extract explicit labels, preserving numeric roles rather than token bags.
    """
    if isinstance(value, dict):
        bindings = []
        for label, item in value.items():
            if isinstance(item, (str, int, float)) and not isinstance(item, bool):
                numbers = _primary_numbers(_numeric_text(str(item)))
                if numbers:
                    bindings.append((str(label).casefold(), tuple(numbers)))
        return bindings
    if not isinstance(value, str):
        return []
    return [(label.strip().casefold(), _primary_numbers(content))
            for label, content in re.findall(r"(?:^|[;\n])\s*([^:;\n=]+)\s*[:=]\s*([^;\n]+)", _numeric_text(value))
            if _primary_numbers(content)]


def numeric_bindings_supported(value: Any, evidence: str) -> bool:
    """
    Reject contradictions in explicit label/value relations.

    This does not certify arbitrary paraphrases;
    semantic assessment checks the relations that a deterministic matcher cannot establish.
    """
    try:
        structured = json.loads(evidence)
    except (TypeError, ValueError):
        structured = None
    if isinstance(structured, dict) and isinstance(value, dict):
        for key, item in value.items():
            if key in structured and isinstance(item, (str, int, float)) and explicit_bindings({key: item}):
                if explicit_bindings({key: item}) != explicit_bindings({key: structured[key]}):
                    return False
    evidence = _numeric_text(evidence)
    for label, numbers in explicit_bindings(value):
        pattern = r"(?<!\w)[\"']?" + re.escape(label).replace(r"\ ", r"\s+") + r"[\"']?(?!\w)\s*[:=]\s*([^;\n]+)"
        reported = re.findall(pattern, evidence)

        # Compare the leading reported value/range.
        # Trailing interval numbers and neighbouring labels do not change that explicit association.
        primary = []
        for text in reported:
            numbers_reported = _primary_numbers(text)
            if numbers_reported:
                primary.append(numbers_reported)
        if primary and numbers not in primary:
            return False
    if isinstance(value, list):
        return all(numeric_bindings_supported(item, evidence) for item in value)
    return True


def representation_signature(text: str) -> str:
    """
    Normalize unambiguous number words before punctuation tokenization.
    """
    text = _numeric_text(text)
    words = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
             "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
    return re.sub(r"\b(" + "|".join(words) + r")(?=\s*[- ]\s*[a-z])", lambda m: words[m.group()], text)
