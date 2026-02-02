"""BM25 retrieval implementation.

Supports two approaches:
1. MS MARCO: Uses Pyserini's LuceneSearcher with on-disk Lucene index (no RAM loading)
2. FreshStack: Uses in-memory rank-bm25 implementation
"""

import json
import re
import os
from pathlib import Path
from typing import Dict, List, Tuple
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import numpy as np

# Import Pyserini BM25 for MS MARCO
from retrieval.pyserini_bm25 import retrieve_bm25_pyserini, _build_pyserini_index


def simple_tokenize(text: str) -> List[str]:
    """Simple lowercasing and word tokenization."""
    # Convert to lowercase and split on non-alphanumeric
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return tokens


def _retrieve_for_query(args):
    """Helper function for parallel query processing."""
    qid, query_tokens, bm25, doc_ids, k = args
    scores = bm25.get_scores(query_tokens)
    top_k_indices = np.argsort(scores)[::-1][:k]
    ranked = [(doc_ids[i], float(scores[i])) for i in top_k_indices]
    return qid, ranked




def _retrieve_bm25_in_memory(config: Dict) -> Dict[str, List[Tuple[str, float]]]:
    """
    Retrieve documents using in-memory BM25 (rank-bm25).
    
    This approach:
    - Loads entire corpus into RAM
    - Fast for smaller collections (e.g., FreshStack)
    - Not suitable for very large corpora (5.7M+ docs)
    
    Args:
        config: Configuration with:
                - dataset: dataset name
                - k: number of results to retrieve
                - limit_corpus: optional limit for testing
                - limit_queries: optional limit for testing
                - bm25.k1, bm25.b: BM25 parameters
    
    Returns:
        Dictionary mapping query_id -> [(doc_id, score), ...]
    """
    dataset = config.get("dataset")
    k = config.get("k", 100)
    limit = config.get("limit_corpus")  # Optional: limit corpus size for testing
    limit_queries = config.get("limit_queries")  # Optional: limit queries for testing
    bm25_params = config.get("bm25", {})
    k1 = bm25_params.get("k1", 0.9)
    b = bm25_params.get("b", 0.4)
    
    # Dynamically determine number of workers based on CPU count
    # For CPU-bound tasks like BM25 scoring, use: min(16, cpu_count())
    cpu_count = os.cpu_count() or 1
    default_workers = min(16, cpu_count)
    num_workers = config.get("num_workers", default_workers)
    
    print(f"CPU cores available: {cpu_count}, using {num_workers} workers for retrieval")
    
    data_dir = Path(f"data/{dataset}")
    
    # Load corpus with progress
    print("Loading corpus into memory...")
    doc_ids = []
    doc_texts = []
    corpus_path = data_dir / "corpus.jsonl"
    with open(corpus_path, "r") as f:
        for i, line in enumerate(tqdm(f, desc="Corpus", unit=" docs")):
            if limit and i >= limit:
                break
            doc = json.loads(line)
            doc_ids.append(doc["doc_id"])
            # Tokenize properly
            tokens = simple_tokenize(doc["text"])
            doc_texts.append(tokens)
    
    # Load queries
    print("Loading queries...")
    queries = {}
    queries_path = data_dir / "queries.jsonl"
    with open(queries_path, "r") as f:
        for i, line in enumerate(tqdm(f, desc="Queries", unit=" queries")):
            if limit_queries and i >= limit_queries:
                break
            q = json.loads(line)
            tokens = simple_tokenize(q["text"])
            queries[q["query_id"]] = tokens
    
    # Build BM25 index (this may take a while for large corpus)
    print(f"Building BM25 index with {len(doc_texts)} documents...")
    bm25 = BM25Okapi(doc_texts, k1=k1, b=b)
    
    # Retrieve for each query in parallel
    print(f"Retrieving results with {num_workers} workers...")
    results = {}
    
    # Prepare arguments for parallel processing
    query_args = [
        (qid, query_tokens, bm25, doc_ids, k)
        for qid, query_tokens in queries.items()
    ]
    
    # Use ProcessPoolExecutor for parallel retrieval
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for qid, ranked in tqdm(
            executor.map(_retrieve_for_query, query_args),
            total=len(queries),
            desc="Retrieving",
            unit=" queries"
        ):
            results[qid] = ranked
    
    print(f"Retrieved results for {len(results)} queries")
    return results


def retrieve_bm25(config: Dict) -> Dict[str, List[Tuple[str, float]]]:
    """
    Retrieve documents using BM25.
    
    Routes to appropriate implementation based on dataset:
    - MS MARCO: Uses Pyserini + Lucene (disk-backed, no RAM loading)
    - FreshStack: Uses in-memory rank-bm25 implementation
    
    Args:
        config: Configuration dictionary with keys:
                - dataset: name of dataset (e.g., 'msmarco', 'freshstack')
                - k: number of results to retrieve
                - For MS MARCO: index_dir (path to Lucene index)
                - For FreshStack: limit_corpus, limit_queries, num_workers (optional)
                - bm25: dict with k1 and b parameters
    
    Returns:
        Dictionary mapping query_id -> [(doc_id, score), ...]
        
    Raises:
        RuntimeError: If MS MARCO index not found and auto-build fails
    """
    dataset = config.get("dataset", "")
    
    # Route MS MARCO through Pyserini
    if dataset.lower() == "msmarco":
        print(f"\n=== {dataset} BM25 Retrieval (Pyserini + Lucene) ===")
        index_dir = config.get("index_dir", "indexes/msmarco_bm25")
        
        # Auto-build index if it doesn't exist
        corpus_path = Path("data/msmarco/corpus.jsonl")
        index_path = Path(index_dir)
        
        # Check if index exists: Lucene creates segments_N files (N is a number)
        has_segments = any(f.name.startswith('segments_') for f in index_path.glob('*')) if index_path.exists() else False
        
        if not has_segments:
            if corpus_path.exists():
                print(f"Lucene index not found at {index_dir}")
                print(f"Building index from corpus (this may take 30-60 minutes)...")
                success = _build_pyserini_index(str(corpus_path), index_dir)
                if not success:
                    raise RuntimeError(
                        f"Failed to build Lucene index. "
                        f"Ensure Pyserini is installed: pip install pyserini"
                    )
            else:
                raise FileNotFoundError(
                    f"MS MARCO corpus not found at {corpus_path} and index not found at {index_dir}. "
                    f"Please download corpus or build index first."
                )
        
        # Add paths to config for Pyserini retrieval
        config_for_pyserini = config.copy()
        config_for_pyserini["index_dir"] = index_dir
        config_for_pyserini["queries_path"] = "data/msmarco/queries.jsonl"
        
        return retrieve_bm25_pyserini(config_for_pyserini)
    
    # Default: use in-memory BM25 for other datasets
    print(f"\n=== {dataset} BM25 Retrieval (In-Memory) ===")
    return _retrieve_bm25_in_memory(config)


