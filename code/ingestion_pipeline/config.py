"""
Configuration for the PDF ingestion pipeline.

Strategy routing logic:
    - For metadata, text and sections -> fallback chain (1st -> 2nd -> 3rd)
    - For tables and figures -> multi-collect (all 3 run; 1st wins on conflicts;
                                extras from lower-priority strategies are merged in)

Strategy names: "pymupdf4llm" | "nemotron" | "heuristic"
"""

# Strategy routing
STRATEGY_ROUTING = {
    # Fallback chain: 1st -> 2nd -> 3rd (first non-empty result wins)
    "metadata": {
        "primary": "pymupdf4llm",
        "secondary": "heuristic",
        "tertiary": "nemotron",
    },
    "text": {
        "primary": "pymupdf4llm",
        "secondary": "nemotron",
        "tertiary": "heuristic",
    },
    "sections": {
        "primary": "pymupdf4llm",
        "secondary": "heuristic",
        "tertiary": "nemotron",
    },
    # Multi-collect: all strategies run; 1st wins on caption conflicts;
    #   unique extras from 2nd/3rd are appended.
    "tables": {
        "primary": "nemotron",
        "secondary": "heuristic",
        "tertiary": "pymupdf4llm",
    },
    "figures": {
        "primary": "heuristic",
        "secondary": "nemotron",
        "tertiary": "pymupdf4llm",
    },
}

# Which strategies are available in this environment
STRATEGY_ENABLED = {
    "pymupdf4llm": True,
    "nemotron": True,
    "heuristic": True,
}

# Pipeline-level settings
PIPELINE_CONFIG = {
    "version": "v1.0",
    "extraction_order": [
        "metadata",
        "sections",
        "text",
        "figures",
        "tables"
    ],
    "continue_on_error": True,
}

# Deduplication settings (tables and figures)
DEDUP_CONFIG = {
    # Minimum caption-token Jaccard similarity to consider two items the same
    "caption_similarity_threshold": 0.60,
    # Stopwords stripped before comparing captions
    "caption_stopwords": {
        "table",
        "tables",
        "figure",
        "fig",
        "figs",
        "figure.",
        "table."
    },
}

# Per-strategy extraction settings
METADATA_CONFIG = {
    "extract_page_count": True,
    "extract_file_size": True,
    "compute_sha256": True,
    "hash_chunk_size": 8192,
    "extract_fields": [
        "author",
        "title",
        "subject",
        "creator",
        "creationDate",
        "modDate"
    ],
}

SECTION_CONFIG = {
    "pymupdf4llm": {
        "layout_section_classes": {
            "title",
            "section-header"
        },
        "confidence": "high",
    },
    "heuristic": {
        "font_size_multiplier": 1.2,
        "min_title_length": 1,
        "max_title_length": 120,
        "section_patterns": [
            r"^(Abstract|Introduction|Methods|Materials and Methods|Methodology|"
            r"Results|Discussion|Conclusion|Conclusions|"
            r"References|Bibliography|Acknowledgements|Appendix|Appendices)"
        ],
        "enable_pattern_learning": True,
        "pattern_size_tolerance":  0.05,
    },
}

TEXT_CONFIG = {
    "pymupdf4llm": {
        "keep_labels": {
            "title",
            "text",
            "header"
        },
        "confidence_threshold": 0.5,
    },
    "heuristic": {
        "min_text_threshold": 50,
        "ocr_dpi": 300,
        "ocr_language": "eng",
        "remove_line_break_hyphens": True,
        "max_consecutive_newlines": 2,
        "max_consecutive_spaces": 1,
        "add_page_markers": True,
        "page_marker_format": "=== Page {page} ===",
    },
}

FIGURE_CONFIG = {
    "nemotron": {
        "labels": {
            "chart",
            "infographic"
        },
        "confidence_threshold": 0.5,
        "render_dpi": 150,
        "extract_dpi": 300,
    },
    "pymupdf4llm": {
        "caption_classes": {
            "caption"
        },
        "picture_classes": {
            "picture",
            "figure"
        },
    },
    "heuristic": {
        "figure_search_window": 400.0,
        "figure_pattern": r"^(Figure|Fig\.?)\s*(\d+(?:\.\d+)?)",
        "subfigure_pattern": r"\(([A-Za-z](?:\s*,\s*[A-Za-z])*(?:\s+and\s+[A-Za-z])?)\)",
        "composite_dpi": 300,
        "require_caption": True,
    },
}

TABLE_CONFIG = {
    "pymupdf4llm": {
        "table_classes": {
            "table"
        },
        "extract_structured": True,
    },
    "nemotron": {
        "labels": {
            "table"
        },
        "confidence_threshold": 0.5,
        "render_dpi": 150,
        "extract_dpi": 300,
    },
    "heuristic": {
        "table_pattern": r"(?i)\btable\s*(?:\d+(?:\.\d+)?|[ivxlcdm]+)\b",
        "table_search_window": 300.0,
        "row_y_threshold": 5.0,
        "column_merge_tolerance": 25.0,
    },
}

# Output paths
OUTPUT_CONFIG = {
    "metadata_filename": "metadata.json",
    "sections_filename": "sections.json",
    "text_filename": "text.txt",
    "figures_index_filename": "index.json",
    "tables_index_filename": "index.json",
    "log_filename_format": "{base_name}_ingestion.log",
    "manifest_filename": "manifest.json",
    "subdir_names": {
        "figures": "figures",
        "tables": "tables",
    },
}

# Logging
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
    "console_format": "%(levelname)s: %(message)s",
    "file_encoding": "utf-8",
}

