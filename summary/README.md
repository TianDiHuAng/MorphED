# Main-table reproduction

This directory reproduces the ASBE-206 summary and per-pocket aggregates from stored per-attempt measurements. The root-level [data guide](../DATA.md) covers the structures, checkpoints, and checks that use the larger release attachments.

## Run

From the repository root, use Python 3.10 and run the following commands.

```sh
python -m pip install -r summary/requirements.txt
python -I verify.py summary
```

Alternatively, run `python check.py` from this directory for the main summary alone. To write a new table, choose an unused output path.

```sh
python summary/reproduce_tables.py --candidates summary/metrics.csv.gz --output new_summary.csv
```

## Measurements and checks

The compressed table contains 16 columns for all 206,000 requested attempts. Each protocol contributes 100 attempts for each of 206 pockets. A stable integer replaces each nonempty molecular SMILES string, preserving equality for within-pocket deduplication.

The scripts derive scaffold-hop and topology-hop endpoints from the stored scores and flags, compare the classifications, and aggregate the attempt and pocket counts. The root-level check compares all 23 summary fields for ten protocols against [expected.csv](expected.csv), and all 2,060 model–pocket rows against [paper/per_pocket.csv](../paper/per_pocket.csv). Absolute tolerance is 1e-12.

The compact table retains the measurements needed for aggregation. Coordinate-based score recomputation uses the `features` check and the benchmark, results, and structures attachments.

## Model identifiers

| Manuscript name | Stored identifier |
| --- | --- |
| MorphED-Pocket | `protein_pocket_filtered` |
| MorphED-Ligand | `ligand_only_clean` |
| MorphED-Blur | `ligand_only_blur_sigma_2` |

The summary scripts derive from the research scripts `reproduce_tables.py` and `evaluation/comparison_metrics.py`.
