"""Hybrid retrieval implementation using Reciprocal Rank Fusion (RRF)."""

from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict


def load_trec_run(run_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """
    Load TREC run file.
    
    Args:
        run_path: Path to TREC run file
        
    Returns:
        Dictionary mapping query_id -> [(doc_id, score), ...]
    """
    run = defaultdict(list)
    with open(run_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            try:
                if len(parts) >= 6:
                    qid = parts[0]
                    doc_id = parts[2]
                    rank = int(parts[3])
                    score = float(parts[4])
                    run[qid].append((doc_id, score))
            except (ValueError, IndexError):
                # Skip malformed lines
                continue
    
    return dict(run)


def rrf_combine(
    results_list: List[Dict[str, List[Tuple[str, float]]]],
    rrf_k: int = 60
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Combine rankings using Reciprocal Rank Fusion (RRF).
    
    RRF formula: score(d) = sum over all rankings of 1 / (k + rank(d))
    
    Args:
        results_list: List of result dicts, each mapping query_id -> [(doc_id, score), ...]
        rrf_k: RRF k parameter (standard default is 60)
        
    Returns:
        Dictionary mapping query_id -> [(doc_id, rrf_score), ...] sorted by RRF score descending
    """
    # Get all queries
    all_queries = set()
    for results in results_list:
        all_queries.update(results.keys())
    
    # Combine rankings
    combined = {}
    for qid in all_queries:
        rrf_scores = defaultdict(float)
        
        # Sum RRF scores from each ranking
        for results in results_list:
            if qid in results:
                for rank, (doc_id, score) in enumerate(results[qid], 1):
                    rrf_score = 1.0 / (rrf_k + rank)
                    rrf_scores[doc_id] += rrf_score
        
        # Sort by RRF score descending
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        combined[qid] = sorted_docs
    
    return combined


def retrieve_hybrid(config: Dict) -> Dict[str, List[Tuple[str, float]]]:
    """
    Retrieve documents using hybrid RRF approach.
    
    Combines BM25 and Dense rankings using Reciprocal Rank Fusion.
    
    Args:
        config: Configuration dictionary with keys:
                - dataset: dataset name (used to construct run file paths)
                - bm25_run: path to BM25 TREC run file (optional, defaults to dataset-based path)
                - dense_run: path to Dense TREC run file (optional, defaults to dataset-based path)
                - k: number of results to retrieve
                - rrf_k: RRF k parameter (default 60)
    
    Returns:
        Dictionary mapping query_id -> [(doc_id, score), ...]
    """
    dataset = config.get("dataset", "freshstack")
    k = config.get("k", 100)
    rrf_k = config.get("rrf_k", 60)
    
    # Use dataset-specific run file paths if not explicitly provided
    if "bm25_run" in config:
        bm25_run_path = config.get("bm25_run")
    else:
        bm25_run_path = f"results/runs/{dataset}_bm25.trec"
    
    if "dense_run" in config:
        dense_run_path = config.get("dense_run")
    else:
        dense_run_path = f"results/runs/{dataset}_dense.trec"
    
    # Load run files
    print(f"Loading BM25 run from {bm25_run_path}")
    bm25_results = load_trec_run(bm25_run_path)
    print(f"  [OK] Loaded {len(bm25_results)} queries")
    
    print(f"Loading Dense run from {dense_run_path}")
    dense_results = load_trec_run(dense_run_path)
    print(f"  [OK] Loaded {len(dense_results)} queries")
    
    # Apply RRF
    print(f"Applying RRF with k={rrf_k}...")
    hybrid_results = rrf_combine([bm25_results, dense_results], rrf_k=rrf_k)
    
    # Truncate to top k
    print(f"Truncating results to top {k} per query...")
    results = {}
    for qid, docs in hybrid_results.items():
        results[qid] = docs[:k]
    
    print(f"Combined results for {len(results)} queries")
    return results
