"""
Experiment C: Failure Modes Analysis

Systematic analysis of why BM25, Dense, and Hybrid retrieval methods fail.
Identifies failure patterns and assigns deterministic failure causes.

Usage:
    python experiments/experiment_c_failure_modes.py --config configs/experiment_c.yaml

Failure Definitions (strict, rule-based):
    Dense < BM25: BM25 retrieves ≥1 relevant doc in top-k, Dense retrieves 0
    BM25 < Dense: Dense retrieves ≥1 relevant doc in top-k, BM25 retrieves 0
    Hybrid < Both: Hybrid retrieves fewer relevant docs than both BM25 and Dense

Failure Cause Taxonomy:
    ACR: Acronym/symbol mismatch (JWT, CUDA, CLI flags)
    VER: Version/numeric literal (v11.8, Python 3.12)
    LEX: Lexical precision required (exact API names)
    SEM: Over-general semantic match (tutorial instead of spec)
    AMB: Query ambiguity (multiple intents)
    FUS: Fusion dilution (hybrid demotes strong rank)

Key Design Principles:
- Deterministic failure cause assignment (rule-based)
- Reproducible across runs
- Observable properties only (query text, query type, retrieved docs)
- Scientific artifact generation (JSON + Markdown)
"""

import argparse
import json
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, Set

import yaml

# Add parent directory to path to import project modules
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import existing utilities
from utils.io import load_qrels, load_trec_run
from query_types import label_query


# ============================================================================
# DATA STRUCTURES
# ============================================================================

class FailureCase:
    """Represents a single failure case."""
    
    def __init__(
        self,
        qid: str,
        query: str,
        query_type: str,
        failure_category: str,
        failure_cause: str,
        bm25_top_docs: List[Tuple[str, int]],
        dense_top_docs: List[Tuple[str, int]],
        hybrid_top_docs: List[Tuple[str, int]],
        bm25_relevant_count: int,
        dense_relevant_count: int,
        hybrid_relevant_count: int,
    ):
        self.qid = qid
        self.query = query
        self.query_type = query_type
        self.failure_category = failure_category
        self.failure_cause = failure_cause
        self.bm25_top_docs = bm25_top_docs  # [(doc_id, relevance), ...]
        self.dense_top_docs = dense_top_docs
        self.hybrid_top_docs = hybrid_top_docs
        self.bm25_relevant_count = bm25_relevant_count
        self.dense_relevant_count = dense_relevant_count
        self.hybrid_relevant_count = hybrid_relevant_count
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "qid": self.qid,
            "query": self.query,
            "query_type": self.query_type,
            "failure_category": self.failure_category,
            "failure_cause": self.failure_cause,
            "bm25_top_docs": [
                {"doc_id": doc_id, "relevance": rel}
                for doc_id, rel in self.bm25_top_docs
            ],
            "dense_top_docs": [
                {"doc_id": doc_id, "relevance": rel}
                for doc_id, rel in self.dense_top_docs
            ],
            "hybrid_top_docs": [
                {"doc_id": doc_id, "relevance": rel}
                for doc_id, rel in self.hybrid_top_docs
            ],
            "bm25_relevant_count": self.bm25_relevant_count,
            "dense_relevant_count": self.dense_relevant_count,
            "hybrid_relevant_count": self.hybrid_relevant_count,
        }


# ============================================================================
# FAILURE DETECTION
# ============================================================================

def count_relevant_in_topk(
    retrieved_docs: List[Tuple[str, float]],
    qrels: Dict[str, int],
    k: int
) -> int:
    """
    Count relevant documents in top-k retrieved results.
    
    Args:
        retrieved_docs: List of (doc_id, score) pairs in ranked order
        qrels: Dictionary mapping doc_id -> relevance_score
        k: Cutoff rank
        
    Returns:
        Count of documents with relevance > 0 in top-k
    """
    relevant_count = 0
    for doc_id, _ in retrieved_docs[:k]:
        if qrels.get(doc_id, 0) > 0:
            relevant_count += 1
    return relevant_count


def get_topk_docs_with_relevance(
    retrieved_docs: List[Tuple[str, float]],
    qrels: Dict[str, int],
    k: int
) -> List[Tuple[str, int]]:
    """
    Get top-k docs with their relevance scores.
    
    Args:
        retrieved_docs: List of (doc_id, score) pairs
        qrels: Dictionary mapping doc_id -> relevance_score
        k: Cutoff rank
        
    Returns:
        List of (doc_id, relevance) pairs
    """
    result = []
    for doc_id, _ in retrieved_docs[:k]:
        relevance = qrels.get(doc_id, 0)
        result.append((doc_id, relevance))
    return result


def detect_failure_cases(
    runs: Dict[str, Dict[str, List[Tuple[str, float]]]],
    qrels: Dict[str, Dict[str, int]],
    query_types: Dict[str, str],
    queries: Dict[str, str],
    top_k: int,
    logger: logging.Logger
) -> Dict[str, List[FailureCase]]:
    """
    Detect all failure cases across the three failure categories.
    
    Args:
        runs: Dict mapping method -> {qid -> [(doc_id, score), ...]}
        qrels: Dict mapping qid -> {doc_id -> relevance}
        query_types: Dict mapping qid -> query_type
        queries: Dict mapping qid -> query_text
        top_k: Cutoff rank for success criterion
        logger: Logger instance
        
    Returns:
        Dict mapping failure_category -> [FailureCase, ...]
    """
    failure_cases = defaultdict(list)
    
    bm25_run = runs["bm25"]
    dense_run = runs["dense"]
    hybrid_run = runs["hybrid_rrf"]
    
    logger.info(f"Analyzing failures at top-{top_k}...")
    
    # Iterate through all queries
    for qid in qrels.keys():
        if qid not in query_types or qid not in queries:
            continue
        
        query = queries[qid]
        query_type = query_types[qid]
        query_qrels = qrels[qid]
        
        # Get retrieved docs for each method
        bm25_docs = bm25_run.get(qid, [])
        dense_docs = dense_run.get(qid, [])
        hybrid_docs = hybrid_run.get(qid, [])
        
        # Count relevant docs in top-k
        bm25_relevant = count_relevant_in_topk(bm25_docs, query_qrels, top_k)
        dense_relevant = count_relevant_in_topk(dense_docs, query_qrels, top_k)
        hybrid_relevant = count_relevant_in_topk(hybrid_docs, query_qrels, top_k)
        
        # Detect Dense < BM25
        if bm25_relevant >= 1 and dense_relevant == 0:
            failure_cause = assign_failure_cause_dense_lt_bm25(
                query, query_type, dense_docs, bm25_docs, query_qrels
            )
            
            case = FailureCase(
                qid=qid,
                query=query,
                query_type=query_type,
                failure_category="dense_lt_bm25",
                failure_cause=failure_cause,
                bm25_top_docs=get_topk_docs_with_relevance(bm25_docs, query_qrels, top_k),
                dense_top_docs=get_topk_docs_with_relevance(dense_docs, query_qrels, top_k),
                hybrid_top_docs=get_topk_docs_with_relevance(hybrid_docs, query_qrels, top_k),
                bm25_relevant_count=bm25_relevant,
                dense_relevant_count=dense_relevant,
                hybrid_relevant_count=hybrid_relevant,
            )
            failure_cases["dense_lt_bm25"].append(case)
        
        # Detect BM25 < Dense
        if dense_relevant >= 1 and bm25_relevant == 0:
            failure_cause = assign_failure_cause_bm25_lt_dense(
                query, query_type, bm25_docs, dense_docs, query_qrels
            )
            
            case = FailureCase(
                qid=qid,
                query=query,
                query_type=query_type,
                failure_category="bm25_lt_dense",
                failure_cause=failure_cause,
                bm25_top_docs=get_topk_docs_with_relevance(bm25_docs, query_qrels, top_k),
                dense_top_docs=get_topk_docs_with_relevance(dense_docs, query_qrels, top_k),
                hybrid_top_docs=get_topk_docs_with_relevance(hybrid_docs, query_qrels, top_k),
                bm25_relevant_count=bm25_relevant,
                dense_relevant_count=dense_relevant,
                hybrid_relevant_count=hybrid_relevant,
            )
            failure_cases["bm25_lt_dense"].append(case)
        
        # Detect Hybrid < Both
        if (hybrid_relevant < bm25_relevant and
            hybrid_relevant < dense_relevant and
            max(bm25_relevant, dense_relevant) >= 1):
            
            failure_cause = assign_failure_cause_hybrid_lt_both(
                query, query_type, bm25_relevant, dense_relevant, hybrid_relevant
            )
            
            case = FailureCase(
                qid=qid,
                query=query,
                query_type=query_type,
                failure_category="hybrid_lt_both",
                failure_cause=failure_cause,
                bm25_top_docs=get_topk_docs_with_relevance(bm25_docs, query_qrels, top_k),
                dense_top_docs=get_topk_docs_with_relevance(dense_docs, query_qrels, top_k),
                hybrid_top_docs=get_topk_docs_with_relevance(hybrid_docs, query_qrels, top_k),
                bm25_relevant_count=bm25_relevant,
                dense_relevant_count=dense_relevant,
                hybrid_relevant_count=hybrid_relevant,
            )
            failure_cases["hybrid_lt_both"].append(case)
    
    # Log summary
    for category, cases in failure_cases.items():
        logger.info(f"  {category}: {len(cases)} failures")
    
    return dict(failure_cases)


# ============================================================================
# FAILURE CAUSE ASSIGNMENT
# ============================================================================

def query_contains_patterns(query: str, patterns: List[str]) -> bool:
    """
    Check if query matches any regex patterns (case-insensitive).
    
    Args:
        query: Query text
        patterns: List of regex patterns
        
    Returns:
        True if any pattern matches
    """
    query_lower = query.lower()
    for pattern in patterns:
        try:
            if re.search(pattern, query_lower):
                return True
        except re.error:
            continue
    return False


def assign_failure_cause_dense_lt_bm25(
    query: str,
    query_type: str,
    dense_docs: List[Tuple[str, float]],
    bm25_docs: List[Tuple[str, float]],
    query_qrels: Dict[str, int]
) -> str:
    """
    Deterministically assign failure cause for Dense < BM25.
    
    Rule-based assignment from observable properties:
    - Query type and text patterns
    - Document characteristics
    
    Args:
        query: Query text
        query_type: Query type label (from Experiment B)
        dense_docs: Top retrieved docs from Dense
        bm25_docs: Top retrieved docs from BM25
        query_qrels: Relevance judgments for this query
        
    Returns:
        Failure cause code (ACR, VER, LEX, SEM, AMB, FUS)
    """
    query_lower = query.lower()
    
    # Rule 1: Query type = acronym_symbol -> likely ACR
    if query_type == "acronym_symbol":
        return "ACR"
    
    # Rule 2: Query type = version_numeric -> likely VER
    if query_type == "version_numeric":
        return "VER"
    
    # Rule 3: Query contains version/numeric patterns -> VER
    if re.search(r"v\d+|version\s*\d+|\d+\.\d+", query_lower):
        return "VER"
    
    # Rule 4: Query contains method/function/API patterns -> LEX
    if any(w in query_lower for w in ["method", "function", "api", "class", "endpoint"]):
        return "LEX"
    
    # Rule 5: Query is very short and numeric-heavy -> ACR or VER
    if len(query.split()) <= 4 and re.search(r"\d+", query):
        if re.search(r"^[a-z0-9\-_.]+$", query_lower):
            return "ACR"
        return "VER"
    
    # Rule 6: Query type = conceptual and contains general terms -> SEM
    if query_type == "conceptual":
        if any(w in query_lower for w in ["overview", "guide", "tutorial", "introduction"]):
            return "SEM"
        return "LEX"
    
    # Rule 7: Query type = how_to -> AMB (multiple intents)
    if query_type == "how_to":
        return "AMB"
    
    # Default: semantic mismatch
    return "SEM"


def assign_failure_cause_bm25_lt_dense(
    query: str,
    query_type: str,
    bm25_docs: List[Tuple[str, float]],
    dense_docs: List[Tuple[str, float]],
    query_qrels: Dict[str, int]
) -> str:
    """
    Deterministically assign failure cause for BM25 < Dense.
    
    BM25 fails when semantic similarity is needed over lexical matching.
    
    Args:
        query: Query text
        query_type: Query type label
        bm25_docs: Top retrieved docs from BM25
        dense_docs: Top retrieved docs from Dense
        query_qrels: Relevance judgments for this query
        
    Returns:
        Failure cause code
    """
    query_lower = query.lower()
    
    # Rule 1: Very short query -> semantic ambiguity
    if len(query.split()) <= 3:
        return "AMB"
    
    # Rule 2: Query type = conceptual and general -> Dense better for semantics
    if query_type == "conceptual":
        return "SEM"
    
    # Rule 3: Query contains vague terms -> semantic disambiguation
    if any(w in query_lower for w in ["what", "where", "something", "any", "some"]):
        return "AMB"
    
    # Rule 4: Query is long and semantic -> Dense advantage
    if len(query.split()) > 15:
        return "SEM"
    
    # Default: semantic mismatch
    return "SEM"


def assign_failure_cause_hybrid_lt_both(
    query: str,
    query_type: str,
    bm25_relevant: int,
    dense_relevant: int,
    hybrid_relevant: int
) -> str:
    """
    Deterministically assign failure cause for Hybrid < Both.
    
    Hybrid fails when RRF fusion dilutes strong individual rankings.
    
    Args:
        query: Query text
        query_type: Query type label
        bm25_relevant: Count of relevant docs in top-k from BM25
        dense_relevant: Count of relevant docs in top-k from Dense
        hybrid_relevant: Count of relevant docs in top-k from Hybrid
        
    Returns:
        Failure cause code
    """
    # Hybrid underperformance is typically due to fusion dilution (FUS)
    # when one method is strong but hybrid averages it down
    
    if bm25_relevant > dense_relevant and dense_relevant > 0:
        # BM25 strong, dense weak -> RRF averages down BM25's strength
        return "FUS"
    
    if dense_relevant > bm25_relevant and bm25_relevant > 0:
        # Dense strong, BM25 weak -> RRF averages down Dense's strength
        return "FUS"
    
    # Both methods agree but hybrid still fails -> shouldn't happen often
    return "FUS"


# ============================================================================
# UTILITIES
# ============================================================================

def setup_logging(log_level: str) -> logging.Logger:
    """Configure logging."""
    logger = logging.getLogger("experiment_c")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return logger


def load_config(config_path: str, logger: logging.Logger) -> Dict[str, Any]:
    """Load YAML configuration."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    logger.info(f"Loading config from {config_file}")
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
    
    return config


def validate_config(config: Dict[str, Any], logger: logging.Logger) -> None:
    """Validate that all required inputs exist."""
    logger.info("Validating configuration...")
    
    # Check query types file
    query_types_path = Path(config["data"]["query_types_json"])
    if not query_types_path.exists():
        raise FileNotFoundError(f"Query types file not found: {query_types_path}")
    logger.debug(f"  ✓ Query types: {query_types_path}")
    
    # Check qrels
    qrels_path = Path(config["data"]["qrels_file"])
    if not qrels_path.exists():
        raise FileNotFoundError(f"Qrels file not found: {qrels_path}")
    logger.debug(f"  ✓ Qrels: {qrels_path}")
    
    # Check queries
    queries_path = Path(config["data"]["queries_jsonl"])
    if not queries_path.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_path}")
    logger.debug(f"  ✓ Queries: {queries_path}")
    
    # Check run files
    for method, run_file in config["runs"].items():
        run_path = Path(run_file)
        if not run_path.exists():
            raise FileNotFoundError(f"Run file not found for {method}: {run_path}")
        logger.debug(f"  ✓ {method} run: {run_path}")
    
    logger.info("Configuration validation passed")


def load_queries(queries_jsonl: str) -> Dict[str, str]:
    """Load queries from JSONL file."""
    queries = {}
    with open(queries_jsonl, "r") as f:
        for line in f:
            obj = json.loads(line)
            queries[obj["query_id"]] = obj["text"]
    return queries


def load_query_types(query_types_json: str) -> Dict[str, str]:
    """Load query type labels."""
    with open(query_types_json, "r") as f:
        return json.load(f)


# ============================================================================
# OUTPUT GENERATION
# ============================================================================

def save_failure_cases(
    failure_cases: Dict[str, List[FailureCase]],
    output_path: str,
    logger: logging.Logger
) -> None:
    """Save failure cases to JSON."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to dict for JSON serialization
    cases_dict = {}
    for category, cases in failure_cases.items():
        cases_dict[category] = [case.to_dict() for case in cases]
    
    with open(output_file, "w") as f:
        json.dump(cases_dict, f, indent=2)
    
    logger.info(f"Saved failure cases to {output_file}")


def generate_failure_summary(
    failure_cases: Dict[str, List[FailureCase]]
) -> Dict[str, Any]:
    """
    Generate summary statistics about failure cases.
    
    Args:
        failure_cases: Dict mapping category -> [FailureCase, ...]
        
    Returns:
        Summary dict with counts, breakdowns, etc.
    """
    summary = {
        "total_failures": 0,
        "by_category": {},
        "by_query_type": defaultdict(lambda: defaultdict(int)),
        "by_failure_cause": defaultdict(int),
    }
    
    for category, cases in failure_cases.items():
        summary["by_category"][category] = {
            "count": len(cases),
            "breakdown_by_query_type": defaultdict(int),
            "breakdown_by_failure_cause": defaultdict(int),
        }
        summary["total_failures"] += len(cases)
        
        for case in cases:
            # Count by query type within category
            summary["by_category"][category]["breakdown_by_query_type"][case.query_type] += 1
            summary["by_query_type"][category][case.query_type] += 1
            
            # Count by failure cause
            summary["by_category"][category]["breakdown_by_failure_cause"][case.failure_cause] += 1
            summary["by_failure_cause"][case.failure_cause] += 1
    
    # Convert defaultdicts to regular dicts for JSON serialization
    summary["by_query_type"] = {
        k: dict(v) for k, v in summary["by_query_type"].items()
    }
    for cat in summary["by_category"]:
        summary["by_category"][cat]["breakdown_by_query_type"] = dict(
            summary["by_category"][cat]["breakdown_by_query_type"]
        )
        summary["by_category"][cat]["breakdown_by_failure_cause"] = dict(
            summary["by_category"][cat]["breakdown_by_failure_cause"]
        )
    summary["by_failure_cause"] = dict(summary["by_failure_cause"])
    
    return summary


def save_failure_summary(
    summary: Dict[str, Any],
    output_path: str,
    logger: logging.Logger
) -> None:
    """Save failure summary to JSON."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Saved failure summary to {output_file}")


def generate_failure_examples_markdown(
    failure_cases: Dict[str, List[FailureCase]],
    examples_per_category: int,
    failure_cause_names: Dict[str, str]
) -> str:
    """
    Generate Markdown file with representative failure examples.
    
    Args:
        failure_cases: Dict mapping category -> [FailureCase, ...]
        examples_per_category: Number of examples to show per category
        failure_cause_names: Mapping of code -> full name
        
    Returns:
        Markdown string
    """
    md = "# Failure Mode Examples\n\n"
    md += "This document contains representative examples of each failure category.\n\n"
    
    for category in ["dense_lt_bm25", "bm25_lt_dense", "hybrid_lt_both"]:
        cases = failure_cases.get(category, [])
        if not cases:
            continue
        
        # Category header
        if category == "dense_lt_bm25":
            title = "Dense < BM25"
            desc = "Cases where BM25 retrieves relevant documents but Dense fails"
        elif category == "bm25_lt_dense":
            title = "BM25 < Dense"
            desc = "Cases where Dense retrieves relevant documents but BM25 fails"
        else:
            title = "Hybrid < Both"
            desc = "Cases where Hybrid RRF underperforms both BM25 and Dense"
        
        md += f"## {title}\n\n"
        md += f"{desc}\n\n"
        md += f"**Total cases:** {len(cases)}\n\n"
        
        # Show examples
        num_examples = min(examples_per_category, len(cases))
        for i, case in enumerate(cases[:num_examples], 1):
            md += f"### Example {i}\n\n"
            
            # Query info
            md += f"**Query ID:** {case.qid}\n\n"
            md += f"**Query Text:**\n```\n{case.query}\n```\n\n"
            md += f"**Query Type:** `{case.query_type}`\n\n"
            
            # Failure cause
            cause_name = failure_cause_names.get(
                case.failure_cause,
                case.failure_cause
            )
            md += f"**Failure Cause:** `{case.failure_cause}` – {cause_name}\n\n"
            
            # Relevant doc counts
            md += "**Relevant Documents Retrieved (top-10):**\n"
            md += f"- BM25: {case.bm25_relevant_count}\n"
            md += f"- Dense: {case.dense_relevant_count}\n"
            md += f"- Hybrid: {case.hybrid_relevant_count}\n\n"
            
            # Top docs from each method
            md += "**Top 5 Retrieved Documents:**\n\n"
            
            md += "**BM25:**\n"
            for j, (doc_id, rel) in enumerate(case.bm25_top_docs[:5], 1):
                rel_marker = "[R]" if rel > 0 else "[ ]"
                md += f"{j}. {rel_marker} `{doc_id}` (rel={rel})\n"
            md += "\n"
            
            md += "**Dense:**\n"
            for j, (doc_id, rel) in enumerate(case.dense_top_docs[:5], 1):
                rel_marker = "[R]" if rel > 0 else "[ ]"
                md += f"{j}. {rel_marker} `{doc_id}` (rel={rel})\n"
            md += "\n"
            
            md += "**Hybrid RRF:**\n"
            for j, (doc_id, rel) in enumerate(case.hybrid_top_docs[:5], 1):
                rel_marker = "[R]" if rel > 0 else "[ ]"
                md += f"{j}. {rel_marker} `{doc_id}` (rel={rel})\n"
            md += "\n"
            
            md += "---\n\n"
        
        # Category summary
        cause_breakdown = defaultdict(int)
        type_breakdown = defaultdict(int)
        for case in cases:
            cause_breakdown[case.failure_cause] += 1
            type_breakdown[case.query_type] += 1
        
        md += f"### Category Summary\n\n"
        md += f"**Failure Causes:**\n"
        for cause in sorted(cause_breakdown.keys()):
            cause_name = failure_cause_names.get(cause, cause)
            md += f"- `{cause}` {cause_name}: {cause_breakdown[cause]}\n"
        md += "\n"
        
        md += f"**Query Types:**\n"
        for qtype in sorted(type_breakdown.keys()):
            md += f"- `{qtype}`: {type_breakdown[qtype]}\n"
        md += "\n\n"
    
    return md


def save_failure_examples_markdown(
    markdown_content: str,
    output_path: str,
    logger: logging.Logger
) -> None:
    """Save failure examples markdown to file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(markdown_content)
    
    logger.info(f"Saved failure examples to {output_file}")


# ============================================================================
# MAIN ORCHESTRATION
# ============================================================================

def main(config_path: str) -> None:
    """
    Main orchestration function for Experiment C.
    
    Args:
        config_path: Path to YAML configuration file
    """
    # Initialize logging
    logger = setup_logging("INFO")
    logger.info("=" * 80)
    logger.info("EXPERIMENT C: Failure Modes Analysis")
    logger.info("=" * 80)
    
    # Load and validate config
    config = load_config(config_path, logger)
    validate_config(config, logger)
    
    # Load data
    logger.info("\n[Step 1] Loading Data")
    logger.info("-" * 80)
    
    logger.info("Loading query types...")
    query_types = load_query_types(config["data"]["query_types_json"])
    logger.info(f"Loaded {len(query_types)} query type labels")
    
    logger.info("Loading qrels...")
    qrels = load_qrels(config["data"]["qrels_file"])
    logger.info(f"Loaded qrels for {len(qrels)} queries")
    
    logger.info("Loading queries...")
    queries = load_queries(config["data"]["queries_jsonl"])
    logger.info(f"Loaded {len(queries)} queries")
    
    logger.info("Loading TREC runs...")
    runs = {}
    for method in ["bm25", "dense", "hybrid_rrf"]:
        run_path = config["runs"][method]
        runs[method] = load_trec_run(run_path)
        logger.info(f"  {method}: {len(runs[method])} queries")
    
    # Detect failures
    logger.info("\n[Step 2] Detecting Failure Cases")
    logger.info("-" * 80)
    
    failure_cases = detect_failure_cases(
        runs=runs,
        qrels=qrels,
        query_types=query_types,
        queries=queries,
        top_k=config["failure_detection"]["top_k"],
        logger=logger
    )
    
    # Generate summary
    logger.info("\n[Step 3] Generating Summary Statistics")
    logger.info("-" * 80)
    
    summary = generate_failure_summary(failure_cases)
    logger.info(f"Total failures: {summary['total_failures']}")
    for category, stats in summary["by_category"].items():
        logger.info(f"  {category}: {stats['count']}")
    
    # Generate markdown examples
    logger.info("\n[Step 4] Generating Examples Markdown")
    logger.info("-" * 80)
    
    failure_cause_names = {
        "ACR": "Acronym/symbol mismatch",
        "VER": "Version/numeric literal",
        "LEX": "Lexical precision required",
        "SEM": "Over-general semantic match",
        "AMB": "Query ambiguity",
        "FUS": "Fusion dilution",
    }
    
    markdown_content = generate_failure_examples_markdown(
        failure_cases=failure_cases,
        examples_per_category=config["output"]["examples_per_category"],
        failure_cause_names=failure_cause_names
    )
    
    # Save outputs
    logger.info("\n[Step 5] Saving Outputs")
    logger.info("-" * 80)
    
    save_failure_cases(
        failure_cases,
        config["output"]["failure_cases_json"],
        logger
    )
    
    save_failure_summary(
        summary,
        config["output"]["failure_summary_json"],
        logger
    )
    
    save_failure_examples_markdown(
        markdown_content,
        config["output"]["failure_examples_md"],
        logger
    )
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Failure cases: {config['output']['failure_cases_json']}")
    logger.info(f"Failure summary: {config['output']['failure_summary_json']}")
    logger.info(f"Failure examples: {config['output']['failure_examples_md']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Experiment C: Failure Modes Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python experiments/experiment_c_failure_modes.py --config configs/experiment_c.yaml
        """,
    )
    
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )
    
    args = parser.parse_args()
    
    try:
        main(args.config)
    except FileNotFoundError as e:
        logging.error(f"Missing input: {e}")
        exit(1)
    except Exception as e:
        logging.error(f"Experiment failed: {e}", exc_info=True)
        exit(1)
