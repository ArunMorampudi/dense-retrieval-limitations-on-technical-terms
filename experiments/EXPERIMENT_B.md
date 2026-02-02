"""
EXPERIMENT B: Query-Type Robustness Analysis
Reproducible evaluation script for research papers

OVERVIEW
========

This experiment stratifies IR evaluation metrics by query type to expose
differential system performance. It uses a deterministic labeling scheme
based on query text characteristics.

Query types:
  - how_to:          Procedural/instructional queries (e.g., "How to...")
  - conceptual:      Definitional/explanatory queries (e.g., "What is...")
  - version_numeric: Software version queries (e.g., "Python 3.10")
  - acronym_symbol:  Debugging/error/code-heavy queries
  - other:           Everything else

RUNNING THE EXPERIMENT
======================

Basic usage:
    python experiments/experiment_b_robustness.py --config configs/robustness.yaml

The config file specifies:
  - Input data paths (queries.jsonl, qrels.tsv)
  - Retrieval run files (TREC format)
  - Evaluation parameters (k values, metrics)
  - Output file paths

INPUTS
======

The experiment requires:

1. queries.jsonl (default: data/freshstack/queries.jsonl)
   - JSONL format with fields: query_id, text
   - Example: {"query_id": "123", "text": "How to install Python"}

2. qrels.tsv (default: data/freshstack/qrels.tsv)
   - TREC qrels format: qid Q0 doc_id relevance
   - Relevance scores: 0=not relevant, 1=relevant, etc.

3. TREC run files (default: results/runs/{bm25,dense,hybrid_rrf}.trec)
   - Format: qid Q0 doc_id rank score run_name
   - One line per (query, document) pair

OUTPUTS
=======

The experiment produces:

1. results/query_types.json
   - JSON mapping: {query_id: query_type}
   - Used for stratifying evaluation

2. results/robustness_analysis.json
   - Main results: metrics grouped by query type and method
   - Structure:
     {
       "how_to": {
         "bm25": {ndcg_10, mrr_10, recall_10, ndcg_100, mrr_100, recall_100, num_queries},
         "dense": {...},
         "hybrid_rrf": {...}
       },
       "conceptual": {...},
       "version_numeric": {...},
       "acronym_symbol": {...},
       "other": {...}
     }

CONFIGURATION
=============

All parameters are in configs/robustness.yaml:

data:
  queries_jsonl: Path to queries JSONL file
  qrels_file: Path to qrels file

runs:
  bm25: Path to BM25 TREC run
  dense: Path to dense TREC run
  hybrid_rrf: Path to hybrid RRF TREC run

output:
  directory: Output directory
  query_types_json: Query type labels
  robustness_analysis_json: Per-type metrics

evaluation:
  k_values: [10, 100]  # Compute metrics at these cutoffs
  metrics: [ndcg, mrr, recall]

REPRODUCIBILITY
===============

The script is designed for reviewer-grade reproducibility:

- All inputs/outputs explicitly specified in config
- No global state or hidden dependencies
- Deterministic query labeling (regex-based)
- No randomization in evaluation
- Modular design: reuses existing labeling and evaluation functions
- Full logging of results and statistics

To reproduce on different systems:
  1. Ensure queries.jsonl, qrels.tsv, and TREC runs are available
  2. Update configs/robustness.yaml with correct paths
  3. Run: python experiments/experiment_b_robustness.py --config configs/robustness.yaml
  4. Compare results/robustness_analysis.json across runs

INTERPRETING RESULTS
====================

Key metrics:
  - NDCG@10: Normalized discounted cumulative gain at rank 10
  - MRR@10: Mean reciprocal rank at rank 10
  - Recall@100: Fraction of relevant docs in top 100

Look for:
  - Systems that degrade on specific query types
  - Query types where systems agree/disagree
  - Performance gaps between systems per query type

Example findings:
  - BM25 strong on acronym_symbol queries (0.17 NDCG@10)
  - Dense weak on version_numeric queries (0.04 NDCG@10)
  - Hybrid RRF balances across types

MODULAR DESIGN
==============

The experiment reuses existing modules:

- query_types.py: label_query(query_text) -> query_type
  Deterministic labeling with priority-based rules

- evaluation/evaluate.py: evaluate_by_query_type(...)
  Compute metrics filtered by query type

- utils/io.py: load_qrels(), load_trec_run()
  Parse TREC format files

Main script (experiment_b_robustness.py) orchestrates:
  1. label_queries_for_experiment() - load and label queries
  2. save_query_types() - export labels
  3. evaluate_runs() - compute per-type metrics
  4. save_robustness_results() - export results

EXTENSION POINTS
================

To adapt for your dataset:

1. Update configs/robustness.yaml with your file paths

2. Modify query_types.py label_query() for custom labeling:
   - Edit regex patterns
   - Add new query types
   - Adjust priority order

3. Modify evaluation/evaluate.py:
   - Change metrics (e.g., NDCG@5, Precision@20)
   - Adjust k values in config

4. Add new retrieval methods to configs:
   - Add run file path to config
   - Script automatically processes all specified runs
"""
