# MorphED model summary check

This review copy reproduces the main benchmark aggregates from stored per-attempt metrics. It contains no ligand structures, density maps, weights or training samples. It does not recompute the underlying shape, geometry or feature scores, test the donor sensitivity analysis, or validate the training procedure.

## Quick check

In a Python environment with NumPy and pandas, run the following commands from this directory. The requirements file pins the versions used in the local check.

```sh
python3 -m pip install -r requirements.txt
python3 check.py
```

To write a separate result table, use a new output file.

```sh
python3 reproduce_tables.py --candidates metrics.csv.gz --output summary.csv
```

## Scope

The compressed table retains 16 columns for all 206,000 attempts in the ASBE-206 evaluation. It derives from the archived per_candidate.portable.csv.gz. A stable integer replaces each nonempty molecular SMILES string to preserve equality for within-pocket deduplication. Model and pocket IDs are retained. The original file paths, SMILES, and individual structures are omitted.

The scripts recompute the scaffold and topology endpoints from stored measurements and flags, check the stored classifications, and aggregate 100 attempts for each of 206 pockets per protocol. The check compares all 23 summary fields for each of the 10 model identifiers against expected.csv from the refined manuscript. Absolute numerical tolerance is 1e-12. A successful check establishes consistency of the aggregates with the retained rows.

The archived identifier protein_pocket_filtered denotes MorphED-Pocket. The identifiers ligand_only_clean and ligand_only_blur_sigma_2 denote MorphED-Ligand and MorphED-Blur. The scripts derive from the project scripts reproduce_tables.py and evaluation/comparison_metrics.py, limited to the summary calculation. No project or third-party license is granted by this review package.
