"""Dense retrieval implementation using SentenceTransformers + FAISS."""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm

try:
    from sentence_transformers import SentenceTransformer
    import faiss
except ImportError as e:
    raise ImportError(
        "Please install required packages: "
        "pip install sentence-transformers faiss-cpu"
    ) from e


# Global model cache to avoid reloading
_model_cache = {}


def get_or_load_model(model_name: str, device: str) -> SentenceTransformer:
    """Load model once and cache it."""
    cache_key = f"{model_name}_{device}"
    if cache_key not in _model_cache:
        print(f"Loading model: {model_name}")
        print(f"Device: {device}")
        
        # Check GPU memory if available
        if device == "cuda":
            try:
                import torch
                total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"GPU Memory: {total_mem:.1f} GB available")
            except:
                pass
        
        _model_cache[cache_key] = SentenceTransformer(model_name, device=device)
    
    return _model_cache[cache_key]


def compute_embeddings(
    texts: List[str],
    model: SentenceTransformer,
    batch_size: int = 512,
    device: str = "cuda"
) -> np.ndarray:
    """
    Compute embeddings for a list of texts using the provided model.
    
    Args:
        texts: List of text strings
        model: SentenceTransformer model
        batch_size: Batch size for encoding
        device: Device ("cpu" or "cuda")
        
    Returns:
        numpy array of shape (len(texts), embedding_dim)
    """
    # Use standard encode
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    return embeddings


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS index using inner product (cosine similarity for normalized embeddings).
    
    Args:
        embeddings: numpy array of shape (n_docs, embedding_dim)
        
    Returns:
        FAISS IndexFlatIP
    """
    print(f"Building FAISS index for {embeddings.shape[0]} embeddings...")
    
    # Normalize embeddings for cosine similarity
    embeddings = embeddings.astype('float32')
    faiss.normalize_L2(embeddings)
    
    # Create index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    print(f"Index built: {index.ntotal} vectors, {dimension} dimensions")
    return index


def retrieve_dense(config: Dict) -> Dict[str, List[Tuple[str, float]]]:
    """
    Retrieve documents using dense embeddings with FAISS.
    
    Args:
        config: Configuration dictionary with keys:
                - dataset: name of dataset (e.g., 'msmarco')
                - model_name: SentenceTransformer model name
                - k: number of results to retrieve
                - batch_size: optional batch size for embedding
                - device: optional device ("cpu" or "cuda" or "auto")
                - limit_corpus: optional limit on corpus size for testing
                - limit_queries: optional limit on queries for testing
    
    Returns:
        Dictionary mapping query_id -> [(doc_id, score), ...]
    """
    dataset = config.get("dataset")
    model_name = config.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
    k = config.get("k", 100)
    batch_size = config.get("batch_size", 512)
    device = config.get("device", "cuda")
    limit_corpus = config.get("limit_corpus")
    limit_queries = config.get("limit_queries")
    
    # Auto-detect device
    if device == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        except:
            device = "cpu"
    
    print(f"Device: {device}\n")
    
    data_dir = Path(f"data/{dataset}")
    index_dir = Path(config.get("index_dir", f"indexes/{dataset}_dense"))
    index_dir.mkdir(parents=True, exist_ok=True)
    
    # Paths for caching
    doc_ids_path = index_dir / "doc_ids.json"
    embeddings_path = index_dir / "embeddings.npy"
    index_path = index_dir / "faiss.index"
    
    # ===== Load or compute doc embeddings =====
    if embeddings_path.exists() and doc_ids_path.exists() and index_path.exists():
        print(f"Loading cached embeddings from {index_dir}...")
        
        # Load cached data
        with open(doc_ids_path, "r") as f:
            doc_ids = json.load(f)
        embeddings = np.load(embeddings_path)
        index = faiss.read_index(str(index_path))
        
        print(f"  [OK] Loaded {len(doc_ids):,} doc embeddings")
        print(f"  [OK] Loaded FAISS index\n")
    else:
        print("Building embeddings and index from scratch...")
        
        # Load corpus
        print("Loading corpus...")
        doc_ids = []
        doc_texts = []
        corpus_path = data_dir / "corpus.jsonl"
        with open(corpus_path, "r", encoding='utf-8', errors='ignore') as f:
            for i, line in enumerate(f):
                if limit_corpus and i >= limit_corpus:
                    break
                try:
                    doc = json.loads(line)
                    doc_ids.append(doc["doc_id"])
                    doc_texts.append(doc["text"])
                except (json.JSONDecodeError, KeyError):
                    # Skip malformed lines
                    continue
                if (i + 1) % 100000 == 0:
                    print(f"  Loaded {i+1:,} docs...")
        
        print(f"Loaded {len(doc_ids):,} documents\n")
        
        # Load model once
        model = get_or_load_model(model_name, device)
        print()
        
        # Process in chunks to show progress
        if device == "cuda":
            chunk_size = 100000  # Larger chunks for GPU
        else:
            chunk_size = 25000  # Smaller chunks for CPU
        
        all_embeddings = []
        
        if len(doc_texts) > chunk_size:
            total_chunks = (len(doc_texts) + chunk_size - 1) // chunk_size
            print(f"Processing {len(doc_texts):,} documents in {total_chunks} chunks of {chunk_size:,}...\n")
            
            embedding_start_time = time.time()
            
            for chunk_idx, start_idx in enumerate(range(0, len(doc_texts), chunk_size), 1):
                end_idx = min(start_idx + chunk_size, len(doc_texts))
                chunk = doc_texts[start_idx:end_idx]
                
                chunk_start = time.time()
                chunk_embeddings = compute_embeddings(
                    chunk,
                    model,
                    batch_size=batch_size,
                    device=device
                )
                chunk_time = time.time() - chunk_start
                all_embeddings.append(chunk_embeddings)
                
                # Calculate progress
                processed_docs = end_idx
                elapsed_total = time.time() - embedding_start_time
                overall_throughput = processed_docs / elapsed_total if elapsed_total > 0 else 0
                overall_percentage = (processed_docs / len(doc_texts)) * 100
                chunk_throughput = len(chunk) / chunk_time if chunk_time > 0 else 0
                
                status_line = f"Chunk {chunk_idx:3d}/{total_chunks}: {overall_percentage:5.1f}% | {processed_docs:,}/{len(doc_texts):,} | Chunk: {chunk_throughput:6.0f} docs/s | Overall: {overall_throughput:6.0f} docs/s"
                
                if chunk_idx < total_chunks:
                    remaining_docs = len(doc_texts) - processed_docs
                    if overall_throughput > 0:
                        eta_seconds = remaining_docs / overall_throughput
                        eta_minutes = eta_seconds / 60
                        status_line += f" | ETA: {eta_minutes:6.1f}m"
                else:
                    total_time = elapsed_total / 60
                    status_line += f" | COMPLETE in {total_time:6.1f}m"
                
                print(status_line)
            
            embeddings = np.vstack(all_embeddings)
        else:
            # Compute embeddings in one go for small corpus
            embedding_start_time = time.time()
            print(f"Processing {len(doc_texts):,} documents...")
            embeddings = compute_embeddings(
                doc_texts,
                model,
                batch_size=batch_size,
                device=device
            )
            elapsed = time.time() - embedding_start_time
            print(f"Done in {elapsed:.1f}s\n")
        
        # Build FAISS index
        index = build_faiss_index(embeddings)
        print()
        
        # Cache to disk
        print(f"Caching embeddings and index to {index_dir}...")
        np.save(embeddings_path, embeddings)
        with open(doc_ids_path, "w") as f:
            json.dump(doc_ids, f)
        faiss.write_index(index, str(index_path))
        print(f"  [OK] Saved {len(doc_ids):,} embeddings to {embeddings_path}")
        print(f"  [OK] Saved doc_ids to {doc_ids_path}")
        print(f"  [OK] Saved FAISS index to {index_path}\n")
    
    # ===== Load queries and retrieve =====
    print("Loading queries...")
    queries = {}
    queries_path = data_dir / "queries.jsonl"
    with open(queries_path, "r", encoding='utf-8') as f:
        for i, line in enumerate(f):
            if limit_queries and i >= limit_queries:
                break
            q = json.loads(line)
            queries[q["query_id"]] = q["text"]
    
    # Load model for queries if not already loaded
    model = get_or_load_model(model_name, device)
    
    # Compute query embeddings
    print(f"\nComputing embeddings for {len(queries):,} queries...")
    query_texts = [queries[qid] for qid in queries.keys()]
    query_embeddings = compute_embeddings(
        query_texts,
        model,
        batch_size=batch_size,
        device=device
    )
    
    # Normalize query embeddings
    query_embeddings = query_embeddings.astype('float32')
    faiss.normalize_L2(query_embeddings)
    
    # Search with FAISS
    print(f"Searching FAISS index with k={k}...")
    distances, indices = index.search(query_embeddings, k)
    
    # Convert to results format
    results = {}
    for qid_idx, qid in enumerate(queries.keys()):
        ranked_docs = []
        for rank, (doc_idx, distance) in enumerate(zip(indices[qid_idx], distances[qid_idx]), 1):
            doc_id = doc_ids[doc_idx]
            # Distance is inner product (similarity score)
            ranked_docs.append((doc_id, float(distance)))
        results[qid] = ranked_docs
    
    print(f"Retrieved results for {len(results):,} queries")
    return results
