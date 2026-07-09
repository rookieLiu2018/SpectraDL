"""Backward-compatible wrapper for the original misspelled similarity module.

The shared implementation now lives in spectradl.retrieval so Phase 2 and
Phase 3 use the same TSL parsing, Jaccard alignment, and dual-retrieval logic.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spectradl.retrieval import (  # noqa: F401
    calculate_structural_similarity,
    classify_operators_for_migration,
    extract_param_info,
    jaccard_similarity,
    parse_tsl_structured,
)
