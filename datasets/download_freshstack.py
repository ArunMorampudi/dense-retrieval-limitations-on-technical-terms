"""
Download and process the FreshStack dataset from Hugging Face.

This script downloads the FreshStack dataset, extracts documents, queries,
and relevance judgments from selected domains, and outputs them in standard
information retrieval formats.

Available domains: langchain, yolo, laravel, angular, godot
"""

import json
from pathlib import Path
from typing import List, Optional

from datasets import load_dataset


# Available FreshStack topics
AVAILABLE_DOMAINS = ["langchain", "yolo", "laravel", "angular", "godot"]


def download_freshstack(
    domains: Optional[List[str]] = None,
    output_dir: str = "data/freshstack",
) -> None:
    """
    Download and process the FreshStack dataset.

    Args:
        domains: List of domain names to include (e.g., ['langchain', 'laravel']).
                 If None, all domains are included.
        output_dir: Directory to save the output files.
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Use all domains if not specified
    if domains is None:
        domains = AVAILABLE_DOMAINS
    
    # Validate domains
    for domain in domains:
        if domain not in AVAILABLE_DOMAINS:
            raise ValueError(
                f"Domain '{domain}' not available. "
                f"Available domains: {', '.join(AVAILABLE_DOMAINS)}"
            )

    print(f"Loading FreshStack dataset for domains: {', '.join(domains)}")
    print("This may take a few minutes on first download...")
    
    # Initialize corpus and queries tracking
    corpus_ids = {}  # Map doc_id to doc_id (for deduplication)
    queries_ids = {}  # Map query_id to query_id
    
    # Load corpus for each domain
    print("\nDownloading corpus...")
    for domain in domains:
        print(f"  Processing domain: {domain}")
        corpus_data = load_dataset("freshstack/corpus-oct-2024", domain, split="train")
        
        # Save raw corpus data as parquet
        corpus_parquet_path = output_path / f"corpus_{domain}.parquet"
        corpus_data.to_parquet(corpus_parquet_path)
        print(f"    Saved raw data to {corpus_parquet_path.name}")

        for item in corpus_data:
            doc_id = item["_id"]
            text = item["text"]
            corpus_ids[doc_id] = {"text": text}
    
    # Write corpus file
    print(f"\nWriting corpus ({len(corpus_ids)} documents)...")
    with open(output_path / "corpus.jsonl", "w") as f:
        for doc_id, doc_data in corpus_ids.items():
            corpus_item = {
                "doc_id": doc_id,
                "text": doc_data["text"],
            }
            f.write(json.dumps(corpus_item) + "\n")
    
    print(f"Wrote {len(corpus_ids)} documents to corpus.jsonl")

    # Load and process queries for each domain
    print("\nDownloading queries...")
    query_nugget_pairs = {}  # query_id -> list of (nugget_id, relevant_doc_ids, non_relevant_doc_ids)
    
    for domain in domains:
        print(f"  Processing domain: {domain}")
        queries_data = load_dataset("freshstack/queries-oct-2024", domain, split="test")
        
        # Save raw queries data as parquet
        queries_parquet_path = output_path / f"queries_{domain}.parquet"
        queries_data.to_parquet(queries_parquet_path)
        print(f"    Saved raw data to {queries_parquet_path.name}")
        
        for item in queries_data:
            query_id = item["query_id"]
            query_text = item["query_title"] + " " + item["query_text"]
            
            queries_ids[query_id] = query_text
            
            # Store nugget information for qrels
            for nugget in item.get("nuggets", []):
                nugget_id = nugget["_id"]
                relevant_docs = nugget.get("relevant_corpus_ids", [])
                non_relevant_docs = nugget.get("non_relevant_corpus_ids", [])
                
                if query_id not in query_nugget_pairs:
                    query_nugget_pairs[query_id] = []
                
                query_nugget_pairs[query_id].append({
                    "nugget_id": nugget_id,
                    "relevant_docs": relevant_docs,
                    "non_relevant_docs": non_relevant_docs,
                })
    
    # Write queries file
    print(f"\nWriting queries ({len(queries_ids)} queries)...")
    with open(output_path / "queries.jsonl", "w") as f:
        for query_id, query_text in queries_ids.items():
            query_item = {
                "query_id": query_id,
                "text": query_text,
            }
            f.write(json.dumps(query_item) + "\n")
    
    print(f"Wrote {len(queries_ids)} queries to queries.jsonl")

    # Generate qrels from nugget-level judgments
    print("\nGenerating qrels...")
    qrels_count = 0
    excluded_count = 0
    missing_doc_ids = set()
    valid_queries = set()  # Track which queries have at least one valid qrel
    
    with open(output_path / "qrels.tsv", "w") as f:
        for query_id, nugget_list in query_nugget_pairs.items():
            for nugget_info in nugget_list:
                # Write relevant documents (relevance = 1)
                for doc_id in nugget_info["relevant_docs"]:
                    if doc_id in corpus_ids:  # Only include docs in our corpus
                        f.write(f"{query_id}\tQ0\t{doc_id}\t0\t1\n")
                        qrels_count += 1
                        valid_queries.add(query_id)
                    else:
                        excluded_count += 1
                        missing_doc_ids.add(doc_id)
                
                # Write non-relevant documents (relevance = 0)
                for doc_id in nugget_info["non_relevant_docs"]:
                    if doc_id in corpus_ids:  # Only include docs in our corpus
                        f.write(f"{query_id}\tQ0\t{doc_id}\t0\t0\n")
                        qrels_count += 1
                        valid_queries.add(query_id)
                    else:
                        excluded_count += 1
                        missing_doc_ids.add(doc_id)
    
    # Rewrite queries file to only include queries with valid qrels
    print(f"\nRewriting queries to match qrels...")
    excluded_queries = len(queries_ids) - len(valid_queries)
    
    with open(output_path / "queries.jsonl", "w") as f:
        for query_id, query_text in queries_ids.items():
            if query_id in valid_queries:
                query_item = {
                    "query_id": query_id,
                    "text": query_text,
                }
                f.write(json.dumps(query_item) + "\n")
    
    print(f"Wrote {qrels_count} relevance judgments to qrels.tsv")
    if excluded_count > 0:
        print(f"⚠️  Excluded {excluded_count} qrels entries with doc_ids not in corpus")
        print(f"   ({len(missing_doc_ids)} unique missing doc_ids)")
    if excluded_queries > 0:
        print(f"⚠️  Excluded {excluded_queries} queries with no valid qrels")
    print(f"\n✓ Dataset processing complete!")
    print(f"\nOutput files saved to: {output_path}")
    print(f"  - corpus.jsonl ({len(corpus_ids)} documents)")
    print(f"  - queries.jsonl ({len(valid_queries)} queries)")
    print(f"  - qrels.tsv ({qrels_count} judgments)")
    
    # Final validation: remove any qrels entries with doc_ids not in corpus
    print("\nValidating qrels against corpus...")
    qrels_path = output_path / "qrels.tsv"
    valid_qrels = []
    removed_count = 0
    
    with open(qrels_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                doc_id = parts[2]
                if doc_id in corpus_ids:
                    valid_qrels.append(line)
                else:
                    removed_count += 1
    
    # Rewrite qrels file with only valid entries
    with open(qrels_path, "w") as f:
        f.writelines(valid_qrels)
    
    if removed_count > 0:
        print(f"✅ Removed {removed_count} invalid qrels entries")
        print(f"Final qrels count: {len(valid_qrels)}")
    else:
        print(f"✅ All qrels entries are valid")


if __name__ == "__main__":
    # Example usage: download all domains
    # download_freshstack()

    # Example usage: download specific domains
    download_freshstack(
        domains=["langchain", "laravel", "angular"],
        output_dir="data/freshstack",
    )
