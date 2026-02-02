"""Main script to run retrieval experiments."""

import argparse
import logging
from pathlib import Path
import yaml
import json
import subprocess
import sys

from retrieval.bm25 import retrieve_bm25
from retrieval.dense import retrieve_dense
from retrieval.hybrid import retrieve_hybrid
from evaluation.evaluate import evaluate
from utils.io import save_trec_run, load_qrels, load_queries
from utils.logging import setup_logger


# Retrieval method dispatcher
RETRIEVERS = {
    "bm25": retrieve_bm25,
    "dense": retrieve_dense,
    "hybrid_rrf": retrieve_hybrid,
}


def validate_dataset(dataset: str, logger) -> bool:
    """
    Validate that a dataset has been fully downloaded.
    
    Args:
        dataset: Dataset name (e.g., 'msmarco', 'freshstack')
        logger: Logger instance
        
    Returns:
        True if dataset is valid, False if it needs to be downloaded
    """
    data_dir = Path(f"data/{dataset}")
    
    # Check if data directory exists
    if not data_dir.exists():
        logger.warning(f"Data directory not found: {data_dir}")
        return False
    
    # Check if required files exist
    required_files = ["corpus.jsonl", "queries.jsonl", "qrels.tsv"]
    for file_name in required_files:
        file_path = data_dir / file_name
        if not file_path.exists():
            logger.warning(f"Missing file: {file_path}")
            return False
        
        # Check minimum file size (should be > 100KB for full dataset)
        file_size_kb = file_path.stat().st_size / 1024
        if file_size_kb < 100:
            logger.warning(
                f"File too small ({file_size_kb:.1f}KB): {file_path}. "
                f"Dataset appears incomplete (< 100KB)."
            )
            return False
    
    # Count number of queries (MS MARCO dev set should have ~6980 queries)
    queries_path = data_dir / "queries.jsonl"
    query_count = sum(1 for _ in open(queries_path, encoding='utf-8'))
    if query_count < 100:  # Minimum sanity check
        logger.warning(
            f"Too few queries ({query_count}). Dataset appears incomplete. "
            f"Expected at least ~6000+ for full MS MARCO."
        )
        return False
    
    logger.info(f"✓ Dataset '{dataset}' validated: {query_count} queries found")
    return True


def download_dataset(dataset: str, logger) -> None:
    """
    Download a dataset if it's missing or incomplete.
    
    Args:
        dataset: Dataset name (e.g., 'msmarco', 'freshstack')
        logger: Logger instance
        
    Raises:
        ValueError: If dataset is not supported
        Exception: If download fails
    """
    if dataset == "msmarco":
        logger.info("Downloading MS MARCO dataset...")
        try:
            # Run the download script
            download_script = Path("datasets/download_msmarco.py")
            if not download_script.exists():
                raise FileNotFoundError(f"Download script not found: {download_script}")
            
            result = subprocess.run(
                [sys.executable, str(download_script), "data/msmarco"],
                check=True,
                capture_output=False
            )
            logger.info("✓ MS MARCO dataset downloaded successfully")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to download MS MARCO dataset: {e}")
            raise
        except Exception as e:
            logger.error(f"Error downloading MS MARCO dataset: {e}")
            raise
    
    elif dataset == "freshstack":
        logger.info("Downloading FreshStack dataset...")
        try:
            download_script = Path("datasets/download_freshstack.py")
            if not download_script.exists():
                raise FileNotFoundError(f"Download script not found: {download_script}")
            
            result = subprocess.run(
                [sys.executable, str(download_script), "data/freshstack"],
                check=True,
                capture_output=False
            )
            logger.info("✓ FreshStack dataset downloaded successfully")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to download FreshStack dataset: {e}")
            raise
        except Exception as e:
            logger.error(f"Error downloading FreshStack dataset: {e}")
            raise
    
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Supported: 'msmarco', 'freshstack'")


def ensure_dataset_ready(dataset: str, logger) -> None:
    """
    Ensure dataset is ready. Downloads if necessary.
    
    Args:
        dataset: Dataset name
        logger: Logger instance
    """
    logger.info(f"Checking dataset: {dataset}")
    
    if not validate_dataset(dataset, logger):
        logger.info(f"Dataset '{dataset}' is incomplete or missing. Starting download...")
        download_dataset(dataset, logger)
        
        # Validate again after download
        if not validate_dataset(dataset, logger):
            raise RuntimeError(f"Dataset validation failed after download: {dataset}")
    
    logger.info(f"✓ Dataset '{dataset}' is ready")



def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def run_single_experiment(config: dict, config_path: str, logger) -> None:
    """
    Run a single retrieval experiment.
    
    Args:
        config: Configuration dictionary
        config_path: Path to config file (for logging)
        logger: Logger instance
    """
    method = config.get("method")
    dataset = config.get("dataset")
    k = config.get("k", 100)
    
    # Validate method
    if method not in RETRIEVERS:
        raise ValueError(
            f"Unknown retrieval method: {method}. "
            f"Supported: {list(RETRIEVERS.keys())}"
        )
    
    logger.info(f"Running {method} retrieval on {dataset} with k={k}")
    
    # Retrieve documents
    retriever = RETRIEVERS[method]
    results = retriever(config)
    
    # Convert results format: {qid: [(doc, score)]} -> {qid: [(doc, rank, score)]}
    trec_results = {}
    for qid, docs in results.items():
        ranked_docs = [(doc_id, rank, score) for rank, (doc_id, score) in enumerate(docs, 1)]
        trec_results[qid] = ranked_docs
    
    logger.info(f"Converted {len(trec_results)} queries to TREC format")
    if trec_results:
        first_qid = list(trec_results.keys())[0]
        logger.info(f"Sample: {first_qid} -> {len(trec_results[first_qid])} results")
    
    # Prepare output directory
    output_dir = Path("results/runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save TREC run file with dataset-specific name
    run_file = output_dir / f"{dataset}_{method}.trec"
    logger.info(f"Saving run to {run_file}")
    save_trec_run(trec_results, run_file)
    
    # Load qrels for evaluation
    qrels_path = Path(f"data/{dataset}/qrels.tsv")
    qrels = load_qrels(qrels_path)
    
    # Evaluate (use original results, not trec_results)
    logger.info("Computing evaluation metrics...")
    metrics = evaluate(results, qrels, k_values=[10, 100])
    
    # Log metrics
    logger.info(f"NDCG@10: {metrics.get('ndcg_10', 'N/A'):.4f}")
    logger.info(f"MRR@10: {metrics.get('mrr_10', 'N/A'):.4f}")
    logger.info(f"Recall@10: {metrics.get('recall_10', 'N/A'):.4f}")
    logger.info(f"Recall@100: {metrics.get('recall_100', 'N/A'):.4f}")
    
    # Save metrics with dataset-specific name
    metrics_file = Path("results/metrics") / f"{dataset}_{method}.json"
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_file}")


def run_all_methods(dataset: str, logger) -> None:
    """
    Run all three methods (BM25, Dense, Hybrid) for a given dataset.
    
    Args:
        dataset: Dataset name (e.g., 'msmarco', 'freshstack')
        logger: Logger instance
    """
    # Ensure dataset is ready before running experiments
    ensure_dataset_ready(dataset, logger)
    
    methods = ["bm25", "dense", "hybrid_rrf"]
    configs_dir = Path("configs")
    
    for method in methods:
        # Construct config path
        config_file = configs_dir / f"{dataset}_{method}.yaml"
        
        if not config_file.exists():
            logger.error(f"Config file not found: {config_file}")
            raise FileNotFoundError(f"Config file not found: {config_file}")
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Running {method.upper()} on {dataset.upper()}")
        logger.info(f"{'='*80}")
        
        config = load_config(str(config_file))
        run_single_experiment(config, str(config_file), logger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run retrieval experiments"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="Dataset name (e.g., 'msmarco', 'freshstack'). If provided, runs all three methods.",
    )
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logger(__name__)
    
    # Determine mode of operation
    if args.dataset:
        # Run all three methods for the dataset
        run_all_methods(args.dataset, logger)
    elif args.config:
        # Run single method from config
        config = load_config(args.config)
        dataset = config.get("dataset")
        
        # Ensure dataset is ready before running
        if dataset:
            ensure_dataset_ready(dataset, logger)
        
        run_single_experiment(config, args.config, logger)
    else:
        parser.error("Either --config or --dataset must be provided")

