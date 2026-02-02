"""Query type labeling for robustness analysis."""

import re
from typing import Literal

# Technical terms that indicate version-aware queries
TECH_VERSION_WORDS = r"(python|java|node|nodejs|node\.js|ubuntu|debian|windows|macos|ios|android|cuda|tensorflow|pytorch|kubernetes|postgres|mysql|mongodb|react|next\.js|nginx)"

QueryType = Literal["how_to", "conceptual", "version_numeric", "acronym_symbol", "other"]


def label_query(query: str) -> QueryType:
    """
    Assign exactly one query type label based on deterministic rules.
    
    Priority order (first match wins):
    1. how_to: procedural/instructional queries
    2. conceptual: explanatory/definitional queries
    3. version_numeric: software version queries
    4. acronym_symbol: debugging/code/error-style queries
    5. other: everything else
    
    Args:
        query: Query text
        
    Returns:
        One of: "how_to", "conceptual", "version_numeric", "acronym_symbol", "other"
    """
    q = query.strip()
    ql = q.lower()

    # 1) How-to / procedural
    if re.search(r"^(how to|how do i|how can i)\b", ql) or "how to" in ql:
        return "how_to"

    # 2) Conceptual / comparison
    if re.search(r"^(what is|why\b|difference between)\b", ql) or re.search(r"\bvs\b", ql):
        return "conceptual"

    # 3) Version / numeric (STRICT)
    # Explicit version tokens like v1.2.3, version 2.1, python 3.10, ubuntu 22.04
    if re.search(r"\b(v|version)\s*\d+(\.\d+){1,3}\b", ql):
        return "version_numeric"
    if re.search(fr"\b{TECH_VERSION_WORDS}\b.*\b\d+(\.\d+){{1,3}}\b", ql):
        return "version_numeric"
    if re.search(fr"\b{TECH_VERSION_WORDS}\s*\d+(\.\d+)?\b", ql):
        return "version_numeric"

    # 4) Acronym / symbol-heavy (debugging/code/log style)
    if ("`" in q) or re.search(r"traceback|exception|error|stack trace|segmentation fault", ql):
        return "acronym_symbol"
    if re.search(r"[<>{}()\[\]::._\\/]", q):
        return "acronym_symbol"

    return "other"
