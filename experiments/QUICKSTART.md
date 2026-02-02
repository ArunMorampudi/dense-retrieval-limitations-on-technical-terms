# Experiment B: Quick Start Guide

## Single Command to Run

```bash
python experiments/experiment_b_robustness.py --config configs/robustness.yaml
```

## What It Does

1. **Loads queries** from `data/freshstack/queries.jsonl`
2. **Labels each query** as one of: `how_to`, `conceptual`, `version_numeric`, `acronym_symbol`, `other`
3. **Loads TREC runs** from `results/runs/{bm25,dense,hybrid_rrf}.trec`
4. **Computes metrics** stratified by query type
5. **Saves results** to `results/robustness_analysis.json`

## Output

**Main result file:** `results/robustness_analysis.json`

Structure:
```json
{
  "how_to": {
    "bm25": {"ndcg_10": 0.156, "mrr_10": 0.238, "recall_100": 0.376, ...},
    "dense": {...},
    "hybrid_rrf": {...}
  },
  "conceptual": {...},
  "version_numeric": {...},
  "acronym_symbol": {...},
  "other": {...}
}
```

**Supporting file:** `results/query_types.json`
- Mapping of `query_id -> query_type` for transparency

## File Structure

```
.
├── experiments/
│   ├── experiment_b_robustness.py    # Main entry point
│   └── EXPERIMENT_B.md               # Full documentation
├── configs/
│   └── robustness.yaml               # All configuration parameters
├── query_types.py                    # Query labeling logic
├── evaluation/
│   └── evaluate.py                   # Metric computation (with evaluate_by_query_type)
└── utils/
    └── io.py                         # File I/O helpers
```

## Key Design Principles

✓ **Single entry point:** `experiment_b_robustness.py`  
✓ **Explicit configuration:** All inputs/outputs in `robustness.yaml`  
✓ **Reusable modules:** No monolithic script, uses existing functions  
✓ **No hidden state:** All data flows explicitly through functions  
✓ **Reproducible:** Deterministic labeling, no randomization  
✓ **Documented:** Full logging at each step

## Interpreting Results

Look at `results/robustness_analysis.json`:

- **acronym_symbol** (60.1% of queries): Code/error-heavy queries
  - BM25 strongest (NDCG@10: 0.17)
  - Dense struggles (NDCG@10: 0.08)

- **how_to** (28.9% of queries): Procedural queries
  - BM25 & hybrid competitive (NDCG@10: ~0.15)
  - Dense weaker (NDCG@10: 0.10)

- **version_numeric** (7.8% of queries): Version/software queries
  - All systems weaker on this type
  - BM25 best (NDCG@10: 0.14)

- **conceptual** (3.1% of queries): Definitional queries
  - BM25 strongest (NDCG@10: 0.23)
  - Smallest but important group

## Customization

### Change k values
Edit `configs/robustness.yaml`:
```yaml
evaluation:
  k_values: [5, 10, 20, 100]  # Compute at these cutoffs
```

### Change file paths
Edit `configs/robustness.yaml`:
```yaml
data:
  queries_jsonl: path/to/your/queries.jsonl
  qrels_file: path/to/your/qrels.tsv

runs:
  bm25: path/to/bm25.trec
  # ... add more methods
```

### Add query types
Edit `query_types.py`:
- Add new label to QueryType literal
- Add regex rule in priority order
- Re-run experiment

## Troubleshooting

**File not found error:**
- Check paths in `configs/robustness.yaml`
- Ensure `data/freshstack/queries.jsonl` exists
- Ensure TREC runs in `results/runs/` exist

**Import errors:**
- Run from project root: `python experiments/experiment_b_robustness.py ...`
- Python path is auto-adjusted by script

**Output looks strange:**
- Check `configs/robustness.yaml` is valid YAML
- Verify qrels file format (should be tab-separated)
- Verify TREC files have correct format

## For Research Papers

Use this script as your experiment infrastructure:

1. **Reproducibility:** Commit `experiments/experiment_b_robustness.py` to repo
2. **Configuration:** Include `configs/robustness.yaml` as supplementary material
3. **Transparency:** Reference query type labels in `results/query_types.json`
4. **Results:** Report metrics from `results/robustness_analysis.json`

**Citation example:**
> We stratified evaluation by query type using 516 queries across 5 types
> (how_to, conceptual, version_numeric, acronym_symbol, other) and report
> per-type metrics in Table X and supplementary results/robustness_analysis.json.
