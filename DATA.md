# Datasets and archived results

## Current MorphED-Pocket (V3) JCIM Release (`v0.2.0-v3-jcim`)

The latest [V3 JCIM submission release (`v0.2.0-v3-jcim`)](https://github.com/TianDiHuAng/MorphED/releases/tag/v0.2.0-v3-jcim) provides the coordinate-only MorphED-Pocket checkpoint, all 206 × 100 generated 3D SDF structures, and full evaluation/ablation/in-situ/homology archives reproducing the current manuscript (**7,753 qualifying scaffold hops / 37.64% across 191/206 pockets**, **4,789 topology hops / 23.25%**, **80.64% PoseBusters All-19**, **6,331 unaligned in-situ All-19 hops / 30.73%**, **−9.26 kcal/mol** full Vina redocking mean, and **−7.96 kcal/mol** in-situ local-minimized Vina mean):

| File | Contents |
| --- | --- |
| `MorphED-Pocket-V3-checkpoint.zip` | Coordinate-only MorphED-Pocket V3 checkpoint (12,505,096 total / 1,186,861 trainable parameters; 12.51M / 1.19M) and portable YAML configs |
| `MorphED-Pocket-V3-structures-206x100.zip` | All 206 × 100 generated 3D SDF structures on ASBE-206 |
| `MorphED-Pocket-V3-evaluation.zip` | Per-attempt 206 × 100 metrics, 10-arm controlled 206 × 10 ablation summary (`ablation_206x10_master_summary.csv`), 4-arm & 9-model in-situ Vina tables, unaligned in-situ All-19 table, and Needleman–Wunsch pocket sequence-identity stratification |
| `MorphED-V3-SHA256SUMS.txt` | SHA-256 verification manifest for all V3 release archives |

Summary tables in this repository (`summary/metrics.csv.gz`, `summary/expected.csv`, `paper/per_pocket.csv`, and `paper/v3_tables/`) already reflect this current V3 release and are continuously verified by `python -I verify.py summary`.

## Shared Benchmark, Pretraining, and Historical `v0.1.0-review` Comparator Downloads

The [shared benchmark and historical `v0.1.0-review` release](https://github.com/TianDiHuAng/MorphED/releases/tag/v0.1.0-review) contains the ASBE-206 test inputs, external-comparator structures/scores, and the superseded historical `v0.1.0` MorphED-Pocket archive (`7,437` scaffold hops / `36.10%` across `187` pockets):

| File | Contents | Verification group |
| --- | --- | --- |
| `MorphED-benchmark.zip` | The final 206 test inputs, including reference structures, density arrays, and Cartesian grids | `benchmark` |
| `MorphED-results.zip` | Historical `v0.1.0` per-attempt measurements, external comparator records, and stored docking scores | `results` |
| `MorphED-structures.zip` | External-comparator and historical `v0.1.0` generated SDF files | `features`, together with benchmark and results |
| `MorphED-weights.zip` | Pretrained MorphED-Ligand and historical `v0.1.0` checkpoints | `weights` |
| `MorphED-SI-data.zip` | Historical `v0.1.0` SI tables, audits, and docking protocol files | `supporting-data/` |
| `MorphED-filtered-indices.zip` | Filtered pretraining index and train/validation membership | `pretraining` |

The [filtered ChEMBL release](https://github.com/TianDiHuAng/MorphED/releases/tag/chembl-filtered-v1) contains 201 independent `tar.zst` volumes and their checksum list. [attachments.json](attachments.json), [optional.json](optional.json), and [pretraining.json](pretraining.json) record the archive sizes and SHA-256 digests. The [pocket fine-tuning release](https://github.com/TianDiHuAng/MorphED/releases/tag/finetuning-data-v1) contains six data ZIP files, an index ZIP file, and a checksum list. Their sizes and digests are recorded in `optional.json`.

Save downloaded archives in one directory, such as `../downloads`. Run commands from the repository root. The helper verifies archive sizes, SHA-256 digests, and destination paths before extraction. A repeated extraction compares existing files byte for byte and restores missing files. A conflicting file stops the command before it writes new files. Concurrent extractions share a repository lock.

```sh
python attachments.py ../downloads results --extract
python -I verify.py results
python attachments.py ../downloads benchmark structures --extract
python -I verify.py benchmark
python -I verify.py features
```

Use the [analysis environment](environment/README.md#analysis) for these historical `v0.1.0` checks. The `features` group verifies the superseded `v0.1.0` MorphED-Pocket archive (13,397 eligible candidates; 7,437 scaffold hops under the standard rule; 7,641 excluding nitrogen donor labels without an attached hydrogen). For the current coordinate-only V3 manuscript results (**7,753 scaffold hops / 37.64% across 191 pockets**), use `v0.2.0-v3-jcim` above and `paper/v3_tables/`. Some archived SDF headers specify 2D despite nonzero Z coordinates. RDKit reads these coordinates as 3D.

## ASBE-206

The benchmark contains 112 ASB-E and 94 DUD-E ligand–pocket pairs. [paper/benchmark.csv](paper/benchmark.csv) and [01_data/test_set.relative.triplets.txt](01_data/test_set.relative.triplets.txt) preserve membership and order. Extracting the benchmark creates `01_data/test_set/` and `01_data/test_manifest.portable.json`.

The benchmark design follows ED2Mol, and DUD-E supplies one parent collection. The attachment contains the selected cases with the coordinates, density arrays, and Cartesian grids used in this study. The test manifest identifies those processed inputs. [ED2Mol](https://doi.org/10.1038/s42256-025-01095-7), [DUD-E](https://dude.docking.org/).

## Filtered ChEMBL pretraining set

The pretraining set contains 2,609,790 processed samples, with 2,583,488 training and 26,302 validation rows. The indices preserve the original order and split membership, using seed 20261101. The [volume manifest](pretraining.json) records the sample range, compressed size, unpacked size, and digests for each volume.

Each sample includes `metadata.json`, a ligand SDF, ligand coordinates, atom types, the CCTBX density array, and a Cartesian grid. Each independent volume stores one physical copy of the shared grid and uses hard links for the remaining samples. Restoration requires `tar`, `zstd`, and a filesystem that supports hard links.

The volumes total 23.75 GB compressed. The unpacked tar stream is approximately 598 GB. Allow additional disk space for filesystem metadata and the downloaded archives.

```sh
python attachments.py ../downloads filtered-indices --extract
python -I verify.py pretraining
python restore_pretraining.py ../downloads --parts 1
python restore_pretraining.py ../downloads --extract
python analysis/check_data.py pretraining --chembl-root 01_data/chembl
python 00_code/prepare_runtime.py --stage pretraining --out runtime-pretraining
```

The `--parts` option verifies or extracts selected independent volumes. Repeating a volume restores missing sample directories and checks existing directories byte for byte. It stops on a differing sample directory. Each volume is staged on the destination filesystem before sample directories are moved into place. To reuse an existing processed dataset, pass its location with `--chembl-root` to the data checker and runtime preparation script. The complete file-presence check performs millions of lookups. `--sample 2048` selects an evenly spaced subset for a spot check.

## Generated structures and evaluation keys

Each evaluation row has a model, a pocket, and a zero-based slot. The main comparison contains 206,000 slots, covering ten protocols with 206 pockets and 100 slots per pocket. The representation study adds 8,240 slots, covering four arms with ten slots per pocket. Updated-input representation runs requested 100 samples per pocket, and the comparison uses slots 0–9.

The main comparison has 175,735 slots linked to saved SDF records, including all 174,807 valid products. The other 30,265 slots have no saved structure link and remain in the denominator. All 8,240 representation slots have saved structure links. An SDF file can hold multiple records.

Resolve `structure_relative` from the repository root, then select the zero-based `structure_record_index`. Mapping and docking tables use slash-separated pocket names. The main metric table replaces that slash with an underscore. For example, `2h7l/pocket_1` corresponds to `2h7l_pocket_1`.

For some historical PhoreGen runs, the retained ordinal identifies a saved product and the original request number is unknown. The mapping fields record this provenance. An earlier comparison also found 131 ShEPhERD records with matching molecular connectivity but different isomeric SMILES strings. The stored measurements provide the reported scores for those records.

## Docking scores

The changed-input docking table contains 45,100 slots for 451 model–pocket groups, including 39,062 finite scores. [paper/coverage.csv](paper/coverage.csv) spans 15 historical protocols. The main comparison selects ten of these protocols. The docking checker reconstructs the three summary tables from stored scores.

MorphED-Pocket has 6,100 requests across 61 changed-input pockets in this docking subset. Scores are available for 6,050 requests, including all 2,246 scaffold hops in the subset. The generation and scaffold-hop measurements use the full 206-pocket benchmark.

## Fine-tuning data and external baselines

The fine-tuning collection contains 8,390 training and 1,033 validation complexes with disjoint processed sample directories. Download all seven ZIP files from the [pocket fine-tuning release](https://github.com/TianDiHuAng/MorphED/releases/tag/finetuning-data-v1). [optional.json](optional.json) records their archive names, sizes, and digests. [MODELS.md](MODELS.md#training-inputs) gives the restoration and runtime-preparation commands. The exact upstream release identifier for this processed collection remains unresolved in the retained records.

The benchmark release includes the evaluated external-baseline structures and measurements. The retained records lack exact source revisions for TargetDiff, DiffSBDD, DiffSMol, ShEPhERD, and PhoreGen. Independent reruns require those implementations, checkpoint identities, and protocol settings to be established.

## Supporting Information crosswalk

The manuscript uses paths from the frozen research archive. The table gives the corresponding repository locations.

| Research archive reference | Repository location |
| --- | --- |
| `05_test_set` | `01_data/test_set/` and `01_data/test_manifest.portable.json` after extracting benchmark |
| `merge_manifest.csv` | `04_evaluation/source_selection/merge_manifest.csv.gz` in results |
| `model_summary.csv` and `per_pocket.csv` | `summary/expected.csv` and `paper/per_pocket.csv` |
| `a6b12_candidates.csv` | Rows with model `protein_pocket_filtered` in `04_evaluation/main_206x100/per_candidate.portable.csv.gz` |
| `shortlist_top10.csv` | `paper/shortlist_top10.csv`, containing 1,636 ranked keys for joining to the main table |
| `shortlist_pocket_counts.csv`, `count_audit.json`, and `feature_audit.json` | Reference outputs in `analysis/`, with example keys in `analysis/examples.json` |
| `analysis_summary.json` and `diffusion_schedules.csv` | Numeric summaries and schedules in `paper/` |
| `a6b12_checkpoint_config.json` | `00_code/configs/embedded/protein_pocket_filtered.json` |
| `verified_method_parameters.json`, `a6b12_sampling_manifest.json`, and `software_environment_observed.json` | Portable records in `paper/`. The sampling manifest describes the initial run. Source selection records identify subsequent input changes. |
| `attempt_budget_coverage_20261221/coverage.csv` | `paper/coverage.csv` |
| `vina_full_docking_changed_inputs_20261221` | Stored scores in `04_evaluation/vina_changed_inputs/per_candidate.csv.gz` |
| `revision_record.json` and `run_manifest.json` | Selected identifiers, digests, and counts in `paper/provenance.json`, the checkpoint registry, and dataset indices |

Portable copies replace local source paths with archive-relative references. The benchmark attachment contains 3,914 data files and its manifest. Research backups, visualization scripts, density visualizations, full docking execution logs, and manuscript revision records remain in the local archive.
