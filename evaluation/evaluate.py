"""Evaluation metrics and procedures."""

from typing import Dict, List
import math


def dcg_at_k(relevances: List[int], k: int) -> float:
    """Calculate Discounted Cumulative Gain at k."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            dcg += rel / math.log2(i + 2)  # i+2 because rank starts at 1
    return dcg


def idcg_at_k(relevances: List[int], k: int) -> float:
    """Calculate Ideal DCG at k (for NDCG calculation)."""
    sorted_rels = sorted(relevances, reverse=True)
    return dcg_at_k(sorted_rels, k)


def ndcg_at_k(retrieved_docs: List[str], qrels: Dict[str, int], k: int) -> float:
    """
    Calculate NDCG@k for a single query.
    
    Args:
        retrieved_docs: List of retrieved doc_ids in ranked order
        qrels: Dictionary mapping doc_id -> relevance_score (from qrels)
        k: Cutoff rank
        
    Returns:
        NDCG@k score (0-1)
    """
    # Get relevances for retrieved docs
    relevances = [qrels.get(doc_id, 0) for doc_id in retrieved_docs[:k]]
    
    # Get all possible relevances for ideal ranking
    all_relevances = list(qrels.values())
    
    dcg = dcg_at_k(relevances, k)
    idcg = idcg_at_k(all_relevances, k)
    
    if idcg == 0:
        return 0.0
    return dcg / idcg


def mrr_at_k(retrieved_docs: List[str], qrels: Dict[str, int], k: int) -> float:
    """
    Calculate MRR@k for a single query.
    
    Args:
        retrieved_docs: List of retrieved doc_ids in ranked order
        qrels: Dictionary mapping doc_id -> relevance_score (from qrels)
        k: Cutoff rank
        
    Returns:
        MRR@k score (reciprocal of rank of first relevant doc, 0 if none found)
    """
    for rank, doc_id in enumerate(retrieved_docs[:k], 1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_docs: List[str], qrels: Dict[str, int], k: int) -> float:
    """
    Calculate Recall@k for a single query.
    
    Args:
        retrieved_docs: List of retrieved doc_ids in ranked order
        qrels: Dictionary mapping doc_id -> relevance_score (from qrels)
        k: Cutoff rank
        
    Returns:
        Recall@k score (fraction of relevant docs retrieved in top-k)
    """
    # Count relevant docs in top-k
    relevant_retrieved = sum(1 for doc_id in retrieved_docs[:k] if qrels.get(doc_id, 0) > 0)
    
    # Total relevant docs in qrels
    total_relevant = sum(1 for rel in qrels.values() if rel > 0)
    
    if total_relevant == 0:
        return 0.0
    return relevant_retrieved / total_relevant


def evaluate(results: Dict, qrels: Dict, k_values: List[int] = None) -> Dict:
    """
    Evaluate retrieval results.
    
    Args:
        results: Dictionary mapping query_id -> [(doc_id, score), ...]
        qrels: Dictionary mapping query_id -> {doc_id -> relevance_score}
        k_values: List of k values for evaluation (e.g., [10] for @10)
        
    Returns:
        Dictionary with metrics like ndcg_10, mrr_10, recall_10, etc.
    """
    if k_values is None:
        k_values = [10]
    
    metrics = {}
    
    for k in k_values:
        ndcg_scores = []
        mrr_scores = []
        recall_scores = []
        
        # Compute metrics for each query
        for qid, ranked_docs in results.items():
            if qid not in qrels:
                continue
            
            # Extract just doc_ids (ignore scores)
            doc_ids = [doc_id for doc_id, score in ranked_docs]
            query_qrels = qrels[qid]
            
            # Compute NDCG@k, MRR@k, and Recall@k
            ndcg = ndcg_at_k(doc_ids, query_qrels, k)
            mrr = mrr_at_k(doc_ids, query_qrels, k)
            recall = recall_at_k(doc_ids, query_qrels, k)
            
            ndcg_scores.append(ndcg)
            mrr_scores.append(mrr)
            recall_scores.append(recall)
        
        # Average across all queries
        avg_ndcg = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0
        avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
        avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
        
        metrics[f"ndcg_{k}"] = avg_ndcg
        metrics[f"mrr_{k}"] = avg_mrr
        metrics[f"recall_{k}"] = avg_recall
    
    return metrics

def evaluate_by_query_type(
    results: Dict, 
    qrels: Dict, 
    query_types: Dict[str, str],
    k_values: List[int] = None
) -> Dict[str, Dict]:
    """
    Evaluate retrieval results grouped by query type.
    
    Args:
        results: Dictionary mapping query_id -> [(doc_id, score), ...]
        qrels: Dictionary mapping query_id -> {doc_id -> relevance_score}
        query_types: Dictionary mapping query_id -> query_type
        k_values: List of k values for evaluation (e.g., [10] for @10)
        
    Returns:
        Dictionary mapping query_type -> {metrics dict}
    """
    if k_values is None:
        k_values = [10]
    
    # Group queries by type
    queries_by_type = {}
    for qid, qtype in query_types.items():
        if qtype not in queries_by_type:
            queries_by_type[qtype] = []
        queries_by_type[qtype].append(qid)
    
    # Evaluate each query type separately
    metrics_by_type = {}
    
    for qtype, qids in queries_by_type.items():
        type_metrics = {}
        
        for k in k_values:
            ndcg_scores = []
            mrr_scores = []
            recall_scores = []
            
            # Compute metrics for each query in this type
            for qid in qids:
                if qid not in results or qid not in qrels:
                    continue
                
                ranked_docs = results[qid]
                doc_ids = [doc_id for doc_id, score in ranked_docs]
                query_qrels = qrels[qid]
                
                ndcg = ndcg_at_k(doc_ids, query_qrels, k)
                mrr = mrr_at_k(doc_ids, query_qrels, k)
                recall = recall_at_k(doc_ids, query_qrels, k)
                
                ndcg_scores.append(ndcg)
                mrr_scores.append(mrr)
                recall_scores.append(recall)
            
            # Average across queries of this type
            avg_ndcg = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0
            avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
            avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
            
            type_metrics[f"ndcg_{k}"] = avg_ndcg
            type_metrics[f"mrr_{k}"] = avg_mrr
            type_metrics[f"recall_{k}"] = avg_recall
            type_metrics["num_queries"] = len([q for q in qids if q in results and q in qrels])
        
        metrics_by_type[qtype] = type_metrics
    
    return metrics_by_type