"""Input/output utilities."""

import json
from pathlib import Path
from typing import Dict, List, Tuple


def save_trec_run(results: Dict[str, List[Tuple[str, int, float]]], output_path: str) -> None:
    """
    Save retrieval results in TREC format.
    
    Args:
        results: Dictionary mapping query_id -> [(doc_id, rank, score), ...]
                 OR [(doc_id, score), ...] (rank will be auto-assigned)
        output_path: Path to save TREC run file
    """
    with open(output_path, "w") as f:
        for qid, docs in sorted(results.items()):
            for rank, item in enumerate(docs, 1):
                # Handle both 2-tuple (doc_id, score) and 3-tuple (doc_id, rank, score)
                if len(item) == 3:
                    doc_id, auto_rank, score = item
                    rank = auto_rank  # Use provided rank if available
                else:
                    doc_id, score = item
                    # rank is already set from enumerate
                
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} run\n")


def load_qrels(qrels_path: str) -> Dict[str, Dict[str, int]]:
    """
    Load relevance judgments from qrels file.
    
    Args:
        qrels_path: Path to qrels.tsv file (format: qid Q0 doc_id _ relevance)
        
    Returns:
        Dictionary mapping query_id -> {doc_id -> relevance_score}
    """
    qrels = {}
    with open(qrels_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            qid = parts[0]
            doc_id = parts[2]
            relevance = int(parts[4])  # Relevance is in 5th column (index 4)
            if qid not in qrels:
                qrels[qid] = {}
            qrels[qid][doc_id] = relevance
    return qrels


def load_queries(queries_path: str) -> Dict[str, str]:
    """
    Load queries from JSONL file.
    
    Args:
        queries_path: Path to queries.jsonl file
        
    Returns:
        Dictionary mapping query_id -> query_text
    """
    queries = {}
    with open(queries_path, "r") as f:
        for line in f:
            obj = json.loads(line)
            queries[obj["query_id"]] = obj["text"]
    return queries


def load_corpus(corpus_path: str) -> Dict[str, Dict]:
    """
    Load corpus from JSONL file.
    
    Args:
        corpus_path: Path to corpus.jsonl file
        
    Returns:
        Dictionary mapping doc_id -> document object
    """
    corpus = {}
    with open(corpus_path, "r") as f:
        for line in f:
            obj = json.loads(line)
            corpus[obj["_id"]] = obj
    return corpus

def load_trec_run(run_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """
    Load TREC run file.
    
    Args:
        run_path: Path to TREC run file
                  Format: qid Q0 doc_id rank score run_name
                  Note: doc_id may contain spaces, so parse right-to-left
        
    Returns:
        Dictionary mapping query_id -> [(doc_id, score), ...] in ranked order
    """
    results = {}
    with open(run_path, "r") as f:
        for line in f:
            parts = line.strip().rsplit()  # Use rsplit to split from right
            if len(parts) < 6:
                continue
            
            # Parse from right side
            # parts[-1] is run_name
            # parts[-2] is score
            # parts[-3] is rank
            # parts[-4] is doc_id (or part of it if it has spaces)
            # parts[1] is Q0
            # parts[0] is qid
            
            qid = parts[0]
            score = float(parts[-2])
            
            # Reconstruct doc_id from remaining middle parts
            # parts[0] = qid, parts[1] = Q0, parts[2:-(3)] = doc_id parts
            doc_id_parts = parts[2:-3]
            doc_id = " ".join(doc_id_parts)
            
            if qid not in results:
                results[qid] = []
            results[qid].append((doc_id, score))
    
    return results