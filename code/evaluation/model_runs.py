"""
Locate separate model runs, including an existing legacy reference run.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from .common import read_json


def locate(work: Path, model: str | None = None, label: str | None = None) -> tuple[str, Path]:
    explicit_label = label
    if not model and not label:
        raise ValueError("Specify --model or --label")
    label = label or re.sub(r"[^a-zA-Z0-9_-]+", "_", model).strip("_")
    if not label or not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("Use a label containing letters, numbers, _ or -")
    path = work / "models" / label
    if path.exists():
        contract = path / "bootstrap_contract.json"
        if model and contract.exists() and read_json(contract).get("model") != model:
            raise ValueError("This label belongs to another model; choose another --label")
        return label, path
    legacy = work / "reference"
    if (legacy / "bootstrap_contract.json").is_file():
        name = read_json(legacy / "bootstrap_contract.json").get("model", "")
        default_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")
        if (model and model == name and (explicit_label is None or label == default_label)) or (not model and label == default_label):
            return label, legacy
    return label, path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--label")
    parser.add_argument("--field", choices=["label", "path"], required=True)
    args = parser.parse_args()
    try:
        label, path = locate(args.work, args.model, args.label)
    except ValueError as exc:
        parser.error(str(exc))
    print(label if args.field == "label" else path)


if __name__ == "__main__":
    main()
