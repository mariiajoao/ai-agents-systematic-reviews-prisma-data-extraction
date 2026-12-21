"""
BaseExtractor

Base class shared by all extractors.
"""

import logging

from pathlib import Path
from typing import Any, Dict, List, Optional


class BaseExtractor:
    """
    Base class for all extractors.
    """
    def __init__(self, pdf_path: Path | str, output_base: Path | str):
        self.pdf_path = Path(pdf_path)
        self.output_base = Path(output_base)

        self.status: str = "pending"            # pending|success|partial|failed
        self.warnings: List[str] = []
        self.errors: List[str] = []
        self.used_strategies: List[str] = []    # all strategies that contributed

        # Per-strategy execution log
        self.strategy_log: Dict[str, Any] = {
            s: {
                "enabled": False,
                "executed": False,
                "success": False,
                "result": None,
                "error": None
            }
            for s in ("pymupdf4llm", "nemotron", "heuristic")
        }

    # Logging helpers
    def add_warning(self, msg: str, strategy: Optional[str] = None):
        prefix = f"[{strategy}] " if strategy else ""
        self.warnings.append(f"{prefix}{msg}")
        logging.warning("%s: %s%s", self.__class__.__name__, prefix, msg)

    def add_error(self, msg: str, strategy: Optional[str] = None):
        prefix = f"[{strategy}] " if strategy else ""
        self.errors.append(f"{prefix}{msg}")
        logging.error("%s: %s%s", self.__class__.__name__, prefix, msg)

    # Filesystem helpers
    def ensure_output_dir(self, subdir: Optional[str] = None) -> Path:
        d = self.output_base / subdir if subdir else self.output_base
        d.mkdir(parents=True, exist_ok=True)
        return d

    # Strategy-log helpers
    def log_strategy(self, strategy: str, executed: bool, success: bool, result: Any = None, error: Optional[str] = None):
        if strategy in self.strategy_log:
            entry = self.strategy_log[strategy]
            entry["executed"] = executed
            entry["success"] = success
            entry["result"] = result
            entry["error"] = error
        if success and strategy not in self.used_strategies:
            self.used_strategies.append(strategy)

    def get_strategy_report(self) -> Dict[str, Any]:
        return self.strategy_log

