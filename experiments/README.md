# Experiments

This directory contains reproducible experiment scripts for the IR evaluation project.

## Experiment B: Query-Type Robustness Analysis

**Purpose:** Stratify IR evaluation metrics by query type to expose differential system performance.

**Key Files:**
- `experiment_b_robustness.py` - Main entry point script
- `EXPERIMENT_B.md` - Comprehensive documentation
- `QUICKSTART.md` - Quick reference guide

**Run:**
```bash
python experiment_b_robustness.py --config ../configs/robustness.yaml
```

**Outputs:**
- `../results/query_types.json` - Query type labels
- `../results/robustness_analysis.json` - Per-type metrics

**What It Measures:**

Per-query-type metrics for each retrieval method:
- NDCG@10, NDCG@100 (ranking quality)
- MRR@10, MRR@100 (first relevant position)
- Recall@10, Recall@100 (coverage)

**Query Types:**
- `how_to` - Procedural queries (28.9%)
- `acronym_symbol` - Code/error queries (60.1%)
- `version_numeric` - Version-specific queries (7.8%)
- `conceptual` - Definitional queries (3.1%)
- `other` - Unclassified (0.2%)

## Design Principles

Each experiment script follows these principles:

1. **Single Entry Point**
   - One Python script per experiment
   - All orchestration in `main()` function

2. **Explicit Configuration**
   - YAML config file specifies all inputs/outputs
   - No hardcoded paths or parameters

3. **Reusable Modules**
   - Uses existing library code (query_types.py, evaluation/, utils/)
   - No monolithic implementation

4. **Reproducibility**
   - All inputs/outputs logged and explicit
   - Deterministic computation (no randomization)
   - Full timestamp and parameter logging

5. **Reviewer-Grade Quality**
   - Suitable for research paper supplements
   - Clear error messages
   - Comprehensive documentation

## File Structure

```
experiments/
├── README.md                         (this file)
├── experiment_b_robustness.py        (main script)
├── EXPERIMENT_B.md                   (full documentation)
├── QUICKSTART.md                     (quick reference)
└── [future experiments will go here]

configs/
├── robustness.yaml                   (Experiment B config)
└── [future experiment configs]

results/
├── robustness_analysis.json          (Experiment B output)
├── query_types.json                  (Experiment B supporting data)
└── [future experiment results]
```

## Adding New Experiments

To add Experiment C, follow this template:

1. **Create config file:**
   ```yaml
   # configs/experiment_c.yaml
   experiment_name: "Experiment C: ..."
   data:
     # ... input paths
   output:
     # ... output paths
   parameters:
     # ... experiment parameters
   ```

2. **Create experiment script:**
   ```python
   # experiments/experiment_c.py
   """Experiment C: [Description]"""
   
   def main(config_path: str) -> None:
       """Main orchestration function."""
       config = load_config(config_path)
       validate_config(config)
       # ... step 1
       # ... step 2
       # ... step 3
       save_results(...)
   
   if __name__ == "__main__":
       # ... argparse setup
       main(args.config)
   ```

3. **Create documentation:**
   - `EXPERIMENT_C.md` - Full details
   - Update `README.md` with link

## Running All Experiments

To reproduce all experiments:

```bash
# Experiment B
python experiments/experiment_b_robustness.py --config configs/robustness.yaml

# [Future experiments]
# python experiments/experiment_c.py --config configs/experiment_c.yaml
```

## Verification

Each experiment should produce:
1. Explicit output file(s) specified in config
2. Comprehensive console logging
3. No warnings or errors (clean exit)

Example verification:
```bash
# Check outputs exist
ls -lah results/robustness_analysis.json results/query_types.json

# Validate JSON
python -c "import json; json.load(open('results/robustness_analysis.json')); print('✓ Valid JSON')"

# Check structure
python -c "import json; d=json.load(open('results/robustness_analysis.json')); print(f'Query types: {list(d.keys())}'); print(f'Methods: {list(d[list(d.keys())[0]].keys())}')"
```

## For Research Papers

### Including in Supplementary Materials

1. Include the config file:
   ```
   supplementary/
   ├── experiment_b_robustness.py
   ├── configs/robustness.yaml
   └── QUICKSTART.md
   ```

2. Reference in paper:
   > "Experiment B scripts and data are available in supplementary materials.
   > Run with: `python experiment_b_robustness.py --config configs/robustness.yaml`"

3. Include output:
   ```
   supplementary/results/
   ├── robustness_analysis.json
   └── query_types.json
   ```

### Citation Format

> Robustness Analysis: We evaluated system robustness across query types by
> stratifying the 516-query test set into 5 categories (procedural, conceptual,
> version-specific, code-heavy, other) and computing metrics per category.
> Detailed results available in supplementary materials
> (results/robustness_analysis.json).
