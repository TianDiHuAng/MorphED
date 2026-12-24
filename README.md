# MorphED

MorphED studies scaffold hopping from ligand electron density, with and without binding-pocket information. This review copy pairs the model code with the ASBE-206 results used in the revised manuscript. The benchmark covers 112 ASB-E and 94 DUD-E pockets.

For a clean installation, see the [environment guide](environment/README.md) and the [data access and supporting information crosswalk](DATA.md). The [test case list](paper/benchmark.csv) preserves the order of all 206 cases.

Download the 206-pocket benchmark, archived results and checkpoints from the [review release](https://github.com/TianDiHuAng/MorphED/releases/tag/v0.1.0-review). The [filtered ChEMBL release](https://github.com/TianDiHuAng/MorphED/releases/tag/chembl-filtered-v1) contains the complete pretraining subset.

## Reproduce the main table

Use Python 3.10 and run the commands from the repository root. The first check needs only NumPy, pandas and the files in this repository.

```sh
python -m pip install -r summary/requirements.txt
python -I verify.py summary
```

The check reconstructs both endpoints from stored per-attempt measurements, then compares all 23 summary columns for ten protocols against [the reference table](summary/expected.csv). The same command checks all 2,060 model–pocket rows against [the per-pocket table](paper/per_pocket.csv). The absolute tolerance is 1e-12. Each protocol has 206 pockets and 100 requested attempts per pocket. Failed requests remain in the denominator.

| Manuscript name | Archived identifier | Scaffold hops | Topology hops |
| --- | --- | ---: | ---: |
| MorphED-Pocket | protein_pocket_filtered | 7,437 | 4,542 |
| MorphED-Ligand | ligand_only_clean | 6,763 | 4,181 |
| MorphED-Blur | ligand_only_blur_sigma_2 | 165 | 137 |

A scaffold hop must be valid, connected, pass all three geometry checks, meet both thresholds (shape ≥ 0.80 and feature F1 ≥ 0.70), and change the scaffold. A topology hop must also change its anonymized topology. The compact table uses stable integer molecule identifiers to count distinct products. See [summary](summary/README.md) for scope.

## Data and saved results

The repository lists the [primary ZIP files](attachments.json), the [filtered ChEMBL volumes](pretraining.json), and the [optional research ZIP files](optional.json) with their SHA-256 digests. Obtain the ZIP files for the checks you want to run. For example, if the results ZIP is in a sibling directory called optional, run the following commands. Add each archive only once to a clean copy. The extractor refuses to overwrite files.

```sh
python attachments.py ../optional results
python attachments.py ../optional results --extract
python analysis/check_results.py
python analysis/audit_counts.py
python analysis/check_docking.py
```

| Archive name after MorphED- | Contents | Check after extraction |
| --- | --- | --- |
| results | Full per-attempt measurements, mapping, source selection, ablations and docking scores | Three commands above |
| benchmark + structures | Test arrays and reference structures, generated SDF files | With results, run `python -I verify.py features` |
| weights | Eight model checkpoints with relocated paths | `python 00_code/check_models.py` |
| filtered-indices + chembl-filtered-001 through chembl-filtered-201 | Exactly 2,609,790 filtered ChEMBL samples and their train and validation indices | [Data guide](DATA.md) |
| finetuning-indices + finetuning-01 through finetuning-06 | Split indices and 9,423 processed fine-tuning samples, available separately | [Model and data guide](MODELS.md) |

For the feature check, install RDKit 2025.9.2 and SciPy 1.15.2 in the analysis environment. Use Python with assertions enabled. This check reads reference and candidate coordinates for the 13,397 eligible MorphED-Pocket attempts, rechecks shape alignment and feature F1, and repeats the donor-label sensitivity analysis. The original rule gives 7,437 hits. Excluding nitrogen donor labels without an attached hydrogen gives 7,641. RDKit reads the nonzero Z coordinates as 3D and warns about the archived 2D header. The supplied coordinates and header are preserved.

## Reading the data

- The primary key is model, pocket and zero-based evaluation slot. Mapping and docking tables use slash-separated pocket names. The main metric table replaces the slash with an underscore. Use `structure_relative` from the repository root and `structure_record_index` within that SDF. Missing products have no structure link.
- The mapping covers 206,000 main slots and 8,240 representation slots. The representation comparison uses ten slots per pocket for four arms. The updated-input sampler requests 100 and the analysis uses the first ten.
- All 174,807 valid main products have structure links. For some historical PhoreGen runs only the saved product ordinal is available. The prior audit recorded 131 ShEPhERD cases with matching connectivity and different isomeric SMILES strings. The stored measurements remain the reference for those cases.
- The docking check uses 45,100 stored slots for 451 changed model–pocket inputs, including 39,062 finite scores. The coverage file spans 15 historical protocols. The reported comparisons select the ten main protocols from that broader audit. It does not run Vina. Coverage differs by protocol.
- The released SDF copies omit local paths from metadata. Checksums describe these copies. The test archive omits backups, visualization scripts and density visualizations. The [model guide](MODELS.md) describes weight provenance and the limits of training reproducibility.

## Reproducibility scope

External baseline implementations and checkpoints are outside this repository. The archived comparison records lack exact source revisions for TargetDiff, DiffSBDD, DiffSMol, ShEPhERD and PhoreGen. The checks cover stored results and model loading. They do not establish independent end-to-end training, generation or docking reproducibility.
