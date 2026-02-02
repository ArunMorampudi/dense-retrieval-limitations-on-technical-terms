"""
Download MS MARCO Passage dataset (official dev set).

This script uses ir_datasets to download the official MS MARCO Passage dataset dev set.

Output formats:
- corpus.jsonl: {doc_id, text}
- queries.jsonl: {query_id, text}
- qrels.tsv: qid Q0 doc_id _ relevance

Reference: https://microsoft.github.io/msmarco/
"""

import json
from pathlib import Path
from typing import Optional
from tqdm import tqdm
import sys
import io
import os

# Force UTF-8 encoding for Windows
if sys.platform == 'win32':
    import locale
    if sys.version_info >= (3, 7):
        os.environ['PYTHONUTF8'] = '1'
    # Force stdout/stderr to UTF-8
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')


def download_msmarco_via_ir_datasets(output_dir: str = "data/msmarco") -> None:
    """
    Download MS MARCO using ir_datasets library with proper encoding handling.
    
    Args:
        output_dir: Directory to save the output files
    """
    try:
        import ir_datasets
    except ImportError:
        print("ir_datasets not found. Please install with: pip install ir_datasets")
        raise
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("MS MARCO Passage Dataset (Dev Set) - via ir_datasets")
    print("=" * 80)
    
    # Load MS MARCO dataset
    print("\nLoading MS MARCO passages dataset...")
    dataset = ir_datasets.load('msmarco-passage/dev')
    
    # Paths for output files
    corpus_jsonl = output_path / "corpus.jsonl"
    queries_jsonl = output_path / "queries.jsonl"
    qrels_tsv = output_path / "qrels.tsv"
    
    # Process corpus with UTF-8 encoding
    print("\nProcessing corpus...")
    doc_count = 0
    try:
        with open(corpus_jsonl, 'w', encoding='utf-8') as out_f:
            for doc in tqdm(dataset.docs_iter(), desc="Converting corpus to JSONL", unit=" docs"):
                try:
                    doc_data = {"doc_id": doc.doc_id, "text": doc.text}
                    out_f.write(json.dumps(doc_data, ensure_ascii=False) + '\n')
                    doc_count += 1
                except Exception as e:
                    # Skip problematic documents
                    print(f"Warning: Skipping document {doc.doc_id}: {e}")
                    continue
    except Exception as e:
        print(f"Error processing corpus: {e}")
        print("Tip: Try re-running the script, it may be a temporary network issue.")
        raise
    
    print(f"✓ Processed {doc_count} documents -> {corpus_jsonl}")
    
    # Process queries
    print("\nProcessing queries...")
    query_count = 0
    try:
        with open(queries_jsonl, 'w', encoding='utf-8') as out_f:
            for query in tqdm(dataset.queries_iter(), desc="Converting queries to JSONL", unit=" queries"):
                try:
                    query_data = {"query_id": query.query_id, "text": query.text}
                    out_f.write(json.dumps(query_data, ensure_ascii=False) + '\n')
                    query_count += 1
                except Exception as e:
                    print(f"Warning: Skipping query {query.query_id}: {e}")
                    continue
    except Exception as e:
        print(f"Error processing queries: {e}")
        raise
    
    print(f"✓ Processed {query_count} queries -> {queries_jsonl}")
    
    # Process qrels
    print("\nProcessing qrels...")
    qrel_count = 0
    try:
        with open(qrels_tsv, 'w', encoding='utf-8') as out_f:
            for qrel in tqdm(dataset.qrels_iter(), desc="Converting qrels to TSV", unit=" qrels"):
                try:
                    # Standard TREC qrels format: qid Q0 doc_id _ relevance
                    out_f.write(f"{qrel.query_id}\tQ0\t{qrel.doc_id}\t_\t{qrel.relevance}\n")
                    qrel_count += 1
                except Exception as e:
                    print(f"Warning: Skipping qrel for query {qrel.query_id}, doc {qrel.doc_id}: {e}")
                    continue
    except Exception as e:
        print(f"Error processing qrels: {e}")
        raise
    
    print(f"✓ Processed {qrel_count} qrels -> {qrels_tsv}")
    
    print("\n" + "=" * 80)
    print("MS MARCO Passage dataset successfully downloaded and processed!")
    print(f"  Documents:  {doc_count:>10}")
    print(f"  Queries:    {query_count:>10}")
    print(f"  Qrels:      {qrel_count:>10}")
    print("=" * 80)
    print(f"\nOutput directory: {output_path}")
    print(f"  - {corpus_jsonl}")
    print(f"  - {queries_jsonl}")
    print(f"  - {qrels_tsv}")


if __name__ == "__main__":
    # Force UTF-8 encoding for stdin/stdout on Windows
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "data/msmarco"
    download_msmarco_via_ir_datasets(output_dir)
