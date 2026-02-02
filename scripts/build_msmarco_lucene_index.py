#!/usr/bin/env python3
"""
Build Lucene index for MS MARCO Passage corpus.

This script creates a disk-backed Lucene index from the MS MARCO corpus
to enable efficient BM25 retrieval without loading the full corpus into RAM.

Usage:
    python scripts/build_msmarco_lucene_index.py

Output:
    indexes/msmarco_bm25/ - Lucene index directory (can be ~2-3GB)

Requirements:
    - MS MARCO corpus at data/msmarco/corpus.jsonl
    - Pyserini installed (pip install pyserini)
    - Java JRE (for Lucene indexing)
"""

import sys
import subprocess
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import the indexing function
from retrieval.pyserini_bm25 import _build_pyserini_index


def main():
    # Paths
    corpus_path = Path("data/msmarco/corpus.jsonl")
    index_dir = "indexes/msmarco_bm25"
    
    # Validate corpus exists
    if not corpus_path.exists():
        print(f"✗ Corpus not found: {corpus_path}")
        print("  Please ensure MS MARCO has been downloaded to data/msmarco/")
        sys.exit(1)
    
    corpus_size_gb = corpus_path.stat().st_size / (1024**3)
    print(f"[MS MARCO Lucene Index Builder]")
    print(f"Corpus: {corpus_path} ({corpus_size_gb:.1f} GB)")
    
    # Check if index already exists
    index_path = Path(index_dir)
    has_segments = any(f.name.startswith('segments_') for f in index_path.glob('*')) if index_path.exists() else False
    
    if has_segments:
        print(f"✓ Index already exists at {index_dir}")
        sys.exit(0)
    
    # Build index
    success = _build_pyserini_index(str(corpus_path), index_dir)
    
    if success:
        print(f"\n✓ Index building complete!")
        print(f"  Index location: {index_dir}")
        print(f"  You can now run BM25 retrieval with: python run_experiment.py --config configs/msmarco_bm25.yaml")
        sys.exit(0)
    else:
        print(f"\n✗ Index building failed")
        print(f"  Check that:")
        print(f"    - Pyserini is installed: pip install pyserini")
        print(f"    - Java is installed and in PATH")
        print(f"    - Disk space available for index (~3GB)")
        sys.exit(1)


if __name__ == "__main__":
    main()
