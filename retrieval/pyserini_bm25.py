"""
Pyserini-based BM25 retrieval for MS MARCO using disk-backed Lucene index.

This module provides:
1. Index building: _build_pyserini_index() - constructs Lucene index from JSONL corpus
2. Retrieval: retrieve_bm25_pyserini() - queries the index without loading corpus into RAM

Key principles:
- No corpus loading into Python memory
- Disk-backed inverted index for scalability (5.7M+ documents)
- Standard IR practice using Pyserini + Lucene
- CPU-only execution
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import tempfile
import os
from tqdm import tqdm


def _build_pyserini_index(corpus_path: str, index_dir: str) -> bool:
    """
    Build a Lucene index using Pyserini's Python indexing API.
    
    Converts JSONL corpus to directory of JSON files (Pyserini requirement),
    then indexes them.
    
    Args:
        corpus_path: Path to corpus.jsonl
        index_dir: Directory where Lucene index will be stored
        
    Returns:
        True if indexing succeeded, False otherwise
    """
    index_path = Path(index_dir)
    index_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[Pyserini Index Build]")
    print(f"Corpus: {corpus_path}")
    print(f"Index: {index_dir}")
    
    # Check if index already exists
    has_segments = any(f.name.startswith('segments_') for f in index_path.glob('*')) if index_path.exists() else False
    
    if has_segments:
        print(f"[OK] Index already exists at {index_dir}, skipping build")
        return True
    
    try:
        print(f"Converting JSONL corpus to JSON directory format...")
        
        # Pyserini requires --input to be a directory
        # Create temp directory and convert corpus JSONL -> JSON files
        with tempfile.TemporaryDirectory() as tmpdir:
            json_dir = Path(tmpdir) / "json"
            json_dir.mkdir()
            
            doc_count = 0
            batch_count = 0
            batch_size = 5000  # Batch JSON files
            
            with open(corpus_path, 'r', encoding='utf-8') as f:
                batch_lines = []
                for line in tqdm(f, desc="Converting corpus", unit=" docs"):
                    try:
                        doc = json.loads(line)
                        
                        # Pyserini's JsonCollection expects:
                        # - 'id' or 'doc_id' for document ID
                        # - 'contents' for document text
                        
                        # Extract ID (try multiple field names)
                        doc_id = doc.get('id') or doc.get('doc_id') or doc.get('_id')
                        if not doc_id:
                            continue
                        
                        # Extract text (try multiple field names)
                        text = doc.get('contents') or doc.get('text') or doc.get('passage') or doc.get('body')
                        if not text:
                            continue
                        
                        # Create document in Pyserini format
                        pyserini_doc = {
                            'id': str(doc_id),  # Pyserini uses 'id' field
                            'contents': str(text)
                        }
                        
                        batch_lines.append(json.dumps(pyserini_doc))
                        doc_count += 1
                        
                        # Write batch file
                        if len(batch_lines) >= batch_size:
                            batch_file = json_dir / f"docs_{batch_count:04d}.json"
                            with open(batch_file, 'w', encoding='utf-8') as bf:
                                bf.write('\n'.join(batch_lines) + '\n')
                            batch_count += 1
                            batch_lines = []
                    except (json.JSONDecodeError, AttributeError):
                        continue
                
                # Write final batch
                if batch_lines:
                    batch_file = json_dir / f"docs_{batch_count:04d}.json"
                    with open(batch_file, 'w', encoding='utf-8') as bf:
                        bf.write('\n'.join(batch_lines) + '\n')
            
            print(f"[OK] Converted {doc_count} documents into {batch_count+1} JSON files")
            
            # Index the JSON directory
            print(f"Building Lucene index with Pyserini...")
            cmd = [
                sys.executable, "-m", "pyserini.index.lucene",
                "--collection", "JsonCollection",
                "--input", str(json_dir),  # Directory, not file!
                "--index", index_dir,
                "--generator", "DefaultLuceneDocumentGenerator",
                "--threads", str(os.cpu_count() or 4)
            ]
            
            print(f"[Running] {' '.join(cmd[:6])} {cmd[6]} ...")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
            
            if result.returncode != 0:
                print(f"[ERROR] Indexing failed with code {result.returncode}")
                if result.stderr:
                    # Print last 1000 chars of stderr
                    err = result.stderr
                    print(f"Error output: ...{err[-1000:] if len(err) > 1000 else err}")
                return False
            
            if result.stdout:
                # Print last part of output
                out = result.stdout
                print(f"Output: ...{out[-500:] if len(out) > 500 else out}")
            
            # Verify index
            has_segments = any(f.name.startswith('segments_') for f in index_path.glob('*'))
            if not has_segments:
                print(f"[ERROR] Index directory exists but no segment files found")
                list_files = list(index_path.glob('*'))
                print(f"Files in index dir: {[f.name for f in list_files]}")
                return False
            
            print(f"[OK] Lucene index built successfully")
            return True
            
    except subprocess.TimeoutExpired:
        print(f"[ERROR] Indexing timeout (>2 hours)")
        return False
    except Exception as e:
        print(f"[ERROR] Exception: {type(e).__name__}: {e}")
        return False


def retrieve_bm25_pyserini(config: Dict) -> Dict[str, List[Tuple[str, float]]]:
    """
    Retrieve documents using Pyserini's BM25 with disk-backed Lucene index.
    
    This approach:
    - Uses a pre-built Lucene index on disk
    - Does NOT load corpus into memory
    - Queries the index efficiently using Pyserini Python API
    - Suitable for very large collections (5.7M+ documents)
    
    Args:
        config: Configuration dictionary with keys:
                - dataset: name of dataset (e.g., 'msmarco')
                - index_dir: path to Lucene index directory
                - k: number of results to retrieve
                - bm25: dict with k1 and b parameters
                - queries_path: path to queries JSONL file
                
    Returns:
        Dictionary mapping query_id -> [(doc_id, score), ...]
        
    Raises:
        ImportError: If pyserini is not installed
        FileNotFoundError: If index or queries file not found
    """
    try:
        from pyserini.search.lucene import LuceneSearcher
    except ImportError:
        raise ImportError(
            "Pyserini not installed. Install with: pip install pyserini"
        )
    
    dataset = config.get("dataset")
    index_dir = config.get("index_dir")
    k = config.get("k", 100)
    queries_path = config.get("queries_path", f"data/{dataset}/queries.jsonl")
    bm25_params = config.get("bm25", {})
    k1 = bm25_params.get("k1", 0.9)
    b = bm25_params.get("b", 0.4)
    
    print(f"\n=== {dataset} BM25 Retrieval (Pyserini Lucene) ===")
    print(f"Index: {index_dir}")
    print(f"K: {k}")
    print(f"BM25 k1={k1}, b={b}")
    
    # Initialize searcher (loads index metadata, not full corpus)
    try:
        searcher = LuceneSearcher(index_dir)
    except Exception as e:
        raise FileNotFoundError(
            f"Failed to load Lucene index at {index_dir}. "
            f"Ensure index has been built with _build_pyserini_index(). Error: {e}"
        )
    
    # Load queries
    print(f"Loading queries from {queries_path}...")
    queries = {}
    with open(queries_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Queries", unit=" queries"):
            try:
                q = json.loads(line)
                # Support both 'text' and 'query' fields
                query_text = q.get('text') or q.get('query', '')
                queries[q['query_id']] = query_text
            except (json.JSONDecodeError, KeyError):
                continue
    
    print(f"[OK] Loaded {len(queries)} queries")
    
    # Retrieve for each query
    print(f"Retrieving top {k} documents per query...")
    results = {}
    
    for qid, query_text in tqdm(queries.items(), desc="Retrieving", unit=" queries"):
        try:
            hits = searcher.search(query_text, k=k)
            # hits is a list of Hit objects with .docid and .score
            ranked = [(hit.docid, float(hit.score)) for hit in hits]
            results[qid] = ranked
        except Exception as e:
            print(f"Warning: Failed to retrieve for query {qid}: {e}")
            results[qid] = []
    
    print(f"[OK] Retrieved results for {len(results)} queries")
    # Debug: show sample results
    if results:
        first_qid = list(results.keys())[0]
        print(f"[DEBUG] First query: {first_qid}, results count: {len(results[first_qid])}, sample: {results[first_qid][:2] if results[first_qid] else 'EMPTY'}")
    
    # Clean up searcher
    try:
        searcher.close()
    except:
        pass
    
    return results


if __name__ == "__main__":
    # Example usage: python -m retrieval.pyserini_bm25
    print("Pyserini BM25 module - use via retrieval.bm25.retrieve_bm25()")
    print("\nTo use with MS MARCO:")
    print("  1. Ensure config has index_dir set")
    print("  2. Call retrieve_bm25() from retrieval.bm25 module")
    print("  3. Index will be auto-built on first run")
