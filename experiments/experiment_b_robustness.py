"""
Experiment B: Query-Type Robustness Analysis

Reproducible evaluation script for assessing IR system robustness across query types.
Stratifies evaluation metrics by query type (how_to, conceptual, version_numeric, 
acronym_symbol, other) to expose differential performance.

Usage:
    python experiments/experiment_b_robustness.py --config configs/robustness.yaml

Key Design Principles:
- No global state or hidden dependencies
- All inputs/outputs explicitly specified in config
- Modular: reuses existing labeling and evaluation logic
- Deterministic: reproducible across runs with same config
- Reviewer-grade: suitable for research paper supplementary materials
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Any
import sys

import yaml

# Add parent directory to path to import project modules
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import existing modules for reuse
from query_types import label_query
from evaluation.evaluate import evaluate_by_query_type
from utils.io import load_qrels, load_trec_run


def setup_logging(log_level: str) -> logging.Logger:
    """
    Configure logging with specified level.
    
    Args:
        log_level: Logging level (INFO, DEBUG, WARNING, ERROR)
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger("experiment_b")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Console handler with timestamp
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return logger


def validate_config(config: Dict[str, Any], logger: logging.Logger) -> None:
    """
    Validate that all required inputs exist.
    
    Args:
        config: Configuration dictionary from YAML
        logger: Logger instance
        
    Raises:
        FileNotFoundError: If any required input file is missing
    """
    logger.info("Validating configuration...")
    
    # Check data files
    queries_path = Path(config["data"]["queries_jsonl"])
    if not queries_path.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_path}")
    logger.debug(f"  ✓ Queries file: {queries_path}")
    
    qrels_path = Path(config["data"]["qrels_file"])
    if not qrels_path.exists():
        raise FileNotFoundError(f"Qrels file not found: {qrels_path}")
    logger.debug(f"  ✓ Qrels file: {qrels_path}")
    
    # Check retrieval run files
    for method, run_file in config["runs"].items():
        run_path = Path(run_file)
        if not run_path.exists():
            raise FileNotFoundError(f"Run file not found for {method}: {run_path}")
        logger.debug(f"  ✓ {method} run: {run_path}")
    
    logger.info("Configuration validation passed")


def label_queries_for_experiment(
    queries_jsonl: str,
    logger: logging.Logger
) -> Dict[str, str]:
    """
    Load queries and assign query type labels.
    
    Args:
        queries_jsonl: Path to queries.jsonl file
        logger: Logger instance
        
    Returns:
        Dictionary mapping query_id -> query_type
    """
    logger.info(f"Loading and labeling queries from {queries_jsonl}...")
    
    query_types = {}
    with open(queries_jsonl, "r") as f:
        for line in f:
            obj = json.loads(line)
            qid = obj["query_id"]
            text = obj["text"]
            qtype = label_query(text)
            query_types[qid] = qtype
    
    logger.info(f"Labeled {len(query_types)} queries")
    
    # Log label distribution
    label_counts = {}
    for qtype in query_types.values():
        label_counts[qtype] = label_counts.get(qtype, 0) + 1
    
    logger.info("Label distribution:")
    for label in ["how_to", "conceptual", "version_numeric", "acronym_symbol", "other"]:
        count = label_counts.get(label, 0)
        pct = 100.0 * count / len(query_types) if query_types else 0
        logger.info(f"  {label}: {count:4d} ({pct:5.1f}%)")
    
    return query_types


def save_query_types(
    query_types: Dict[str, str],
    output_path: str,
    logger: logging.Logger
) -> None:
    """
    Save query type labels to JSON.
    
    Args:
        query_types: Dictionary mapping query_id -> query_type
        output_path: Path to save JSON file
        logger: Logger instance
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump(query_types, f, indent=2)
    
    logger.info(f"Saved query types to {output_file}")


def evaluate_runs(
    config: Dict[str, Any],
    query_types: Dict[str, str],
    logger: logging.Logger
) -> Dict[str, Dict[str, Dict]]:
    """
    Load TREC runs and compute per-query-type metrics.
    
    Args:
        config: Configuration dictionary
        query_types: Query type labels
        logger: Logger instance
        
    Returns:
        Dictionary structured as:
        {query_type -> {method -> {metrics_dict}}}
    """
    # Load qrels once (used for all methods)
    qrels_path = config["data"]["qrels_file"]
    logger.info(f"Loading qrels from {qrels_path}...")
    qrels = load_qrels(qrels_path)
    logger.info(f"Loaded qrels for {len(qrels)} queries")
    
    # Get evaluation parameters
    k_values = config["evaluation"]["k_values"]
    logger.info(f"Computing metrics at k={k_values}")
    
    # Evaluate each retrieval method
    results_by_type = {}
    
    for method, run_file in config["runs"].items():
        logger.info(f"Loading {method} run from {run_file}...")
        
        results = load_trec_run(run_file)
        logger.info(f"Loaded {len(results)} queries with results")
        
        # Evaluate by query type
        metrics_by_type = evaluate_by_query_type(
            results,
            qrels,
            query_types,
            k_values=k_values
        )
        
        # Organize results: {query_type -> {method -> metrics}}
        for qtype, metrics in metrics_by_type.items():
            if qtype not in results_by_type:
                results_by_type[qtype] = {}
            results_by_type[qtype][method] = metrics
            
            # Log metrics for this method and query type
            ndcg_10 = metrics.get("ndcg_10", 0)
            mrr_10 = metrics.get("mrr_10", 0)
            recall_100 = metrics.get("recall_100", 0)
            num_queries = metrics.get("num_queries", 0)
            logger.info(
                f"  {method:12s} {qtype:18s} (n={num_queries:3d}): "
                f"NDCG@10={ndcg_10:.4f}, MRR@10={mrr_10:.4f}, Recall@100={recall_100:.4f}"
            )
    
    return results_by_type


def save_robustness_results(
    results_by_type: Dict[str, Dict[str, Dict]],
    output_path: str,
    logger: logging.Logger
) -> None:
    """
    Save per-query-type evaluation results to JSON.
    
    Args:
        results_by_type: Evaluation results organized by query type
        output_path: Path to save JSON file
        logger: Logger instance
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump(results_by_type, f, indent=2)
    
    logger.info(f"Saved robustness analysis results to {output_file}")


def load_config(config_path: str, logger: logging.Logger) -> Dict[str, Any]:
    """
    Load and parse YAML configuration file.
    
    Args:
        config_path: Path to YAML config file
        logger: Logger instance
        
    Returns:
        Configuration dictionary
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    logger.info(f"Loading config from {config_file}")
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
    
    return config


def main(config_path: str) -> None:
    """
    Orchestrate Experiment B: Query-Type Robustness Analysis.
    
    Main entry point that coordinates the following steps:
    1. Load and validate configuration
    2. Label all queries by type
    3. Load retrieval runs (no re-running)
    4. Compute metrics stratified by query type
    5. Save results
    
    Args:
        config_path: Path to YAML configuration file
        
    Raises:
        FileNotFoundError: If required input files don't exist
    """
    # Initialize logging
    logger = setup_logging("INFO")
    logger.info("=" * 80)
    logger.info("EXPERIMENT B: Query-Type Robustness Analysis")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config(config_path, logger)
    
    # Validate inputs exist
    validate_config(config, logger)
    
    # Step 1: Label queries
    logger.info("\n[Step 1] Labeling Queries")
    logger.info("-" * 80)
    query_types = label_queries_for_experiment(
        config["data"]["queries_jsonl"],
        logger
    )
    
    # Step 2: Save query type labels
    logger.info("\n[Step 2] Saving Query Type Labels")
    logger.info("-" * 80)
    save_query_types(
        query_types,
        config["output"]["query_types_json"],
        logger
    )
    
    # Step 3: Evaluate runs
    logger.info("\n[Step 3] Evaluating Retrieval Runs (Per Query Type)")
    logger.info("-" * 80)
    results_by_type = evaluate_runs(config, query_types, logger)
    
    # Step 4: Save results
    logger.info("\n[Step 4] Saving Results")
    logger.info("-" * 80)
    save_robustness_results(
        results_by_type,
        config["output"]["robustness_analysis_json"],
        logger
    )
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Query types saved to: {config['output']['query_types_json']}")
    logger.info(f"Results saved to: {config['output']['robustness_analysis_json']}")
    logger.info(f"Query types: {sorted(set(query_types.values()))}")
    logger.info(f"Retrieval methods: {list(config['runs'].keys())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Experiment B: Query-Type Robustness Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default config
  python experiments/experiment_b_robustness.py --config configs/robustness.yaml
  
  # Verify config is valid
  python experiments/experiment_b_robustness.py --config configs/robustness.yaml
        """,
    )
    
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )
    
    args = parser.parse_args()
    
    try:
        main(args.config)
    except FileNotFoundError as e:
        logging.error(f"Missing input: {e}")
        exit(1)
    except Exception as e:
        logging.error(f"Experiment failed: {e}", exc_info=True)
        exit(1)
