# How to Run the Experiments

This guide shows how to reproduce all experiments from the research paper.

## Prerequisites

```bash
# Install dependencies
pip install -r requirements.txt
```

## Step 1: Run FreshStack Experiments

This runs BM25, Dense, and Hybrid retrieval on the FreshStack dataset (your main research dataset). Data will be automatically downloaded if not present.

```bash
python run_experiment.py --dataset freshstack
```

**Outputs:**
- `results/runs/freshstack_bm25.trec`
- `results/runs/freshstack_dense.trec`
- `results/runs/freshstack_hybrid_rrf.trec`
- `results/metrics/freshstack_bm25.json`
- `results/metrics/freshstack_dense.json`
- `results/metrics/freshstack_hybrid_rrf.json`

---

## Step 2: Run Grouped Query Analysis (Experiment B - Main Research)

This analyzes performance by query type (how_to, acronym_symbol, version_numeric, conceptual, other).

```bash
python experiments/experiment_b_robustness.py --config configs/robustness.yaml
```

**Outputs:**
- `results/query_types.json` - Query classifications
- `results/robustness_analysis.json` - Metrics grouped by query type

---

## Step 3: Run Failure Modes Analysis (Experiment C)

This identifies why different methods fail on specific queries.

```bash
python experiments/experiment_c_failure_modes.py --config configs/experiment_c.yaml
```

**Outputs:**
- `results/failure_modes/failure_analysis.json`
- `results/failure_modes/failure_examples.md`
- `results/failure_modes/failure_summary.json`

---

## Step 4: Run MS MARCO Validation (Pipeline Validation)

This validates the pipeline accuracy using the MS MARCO dataset. Data will be automatically downloaded if not present (~3GB).

```bash
python run_experiment.py --dataset msmarco
```

**Outputs:**
- `results/runs/msmarco_bm25.trec`
- `results/runs/msmarco_dense.trec`
- `results/runs/msmarco_hybrid_rrf.trec`
- `results/metrics/msmarco_bm25.json`
- `results/metrics/msmarco_dense.json`
- `results/metrics/msmarco_hybrid_rrf.json`

---

## Expected Runtime

- **FreshStack experiments**: ~10-30 minutes (depending on hardware)
- **Experiment B (grouped analysis)**: ~1-2 seconds
- **Experiment C (failure modes)**: ~1-2 seconds
- **MS MARCO experiments**: ~2-4 hours (large dataset: 8.8M docs, 101k queries)

---

## Notes

- All datasets are automatically downloaded if missing
- Dense retrieval uses `sentence-transformers/all-MiniLM-L6-v2` model
- Embeddings are cached in `indexes/` directories for faster re-runs
- MS MARCO uses Lucene-based BM25 index (built automatically on first run)
