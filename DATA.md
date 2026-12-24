# Data access and manuscript crosswalk

The analysis starts from the processed ASBE-206 inputs and archived attempts. Use the [primary ZIP manifest](attachments.json), the [ChEMBL volume manifest](pretraining.json) and the [optional ZIP manifest](optional.json) to identify the exact files, verify their SHA-256 digests and extract only the groups you need. The main table check requires no downloads beyond Python dependencies.

## What to obtain

| Task | Required inputs | How to identify them |
| --- | --- | --- |
| Main benchmark table | Repository alone | [Ten protocols](summary/expected.csv) and the compact per-attempt measurements |
| Recheck stored scores and counts | results | Includes source selection, mapping, docking and representation records |
| Recheck the donor-label analysis | results, structures, benchmark | [Ordered list](paper/benchmark.csv) of 112 ASB-E and 94 DUD-E cases, with the archive-relative directories |
| Inspect model parameters | weights | [Original and relocated checkpoint digests](02_weights/checkpoints.json) |
| Inspect fine-tuning splits | finetuning-indices, finetuning-01 through finetuning-06 | Optional ZIP files for the same directory tree |
| Reconstruct pretraining lists | filtered-indices and the 201 ChEMBL volumes | The original order and split membership are preserved |

The benchmark design follows [ED2Mol](https://doi.org/10.1038/s42256-025-01095-7). The [DUD-E project](https://dude.docking.org/) provides the parent collection. Reproducing this study requires the selected cases, specific coordinates, original density arrays and Cartesian grids in the benchmark attachment. Downloading an upstream collection alone does not recover those arrays. Use the case manifest to verify membership and order. The fine-tuning volumes contain the authors' processed inputs. No upstream release identifier for the exact fine-tuning collection could be verified in the archived selection records.

## Restore the filtered ChEMBL subset

The 201 independent volumes contain the processed inputs selected by the exact filtered and deduplicated list shipped with the training records. The three bundled indices preserve all 2,609,790 selected rows and the original train and validation membership. The indices and data volumes follow the same order.

Each sample contains the training density, the ligand SDF, ligand coordinates, atom types, metadata and the shared grid. Each volume carries its own copy of the grid and hard links to that copy. Keep the directory hierarchy and use an extraction filesystem that supports hard links. Read the compressed and unpacked byte counts in the volume manifest before restoring the data.

\`\`\`sh
python attachments.py ../archives benchmark filtered-indices --extract
python verify.py benchmark
python verify.py pretraining
python restore_pretraining.py ../archives --parts 1
python restore_pretraining.py ../archives --extract
python analysis/check_data.py pretraining --chembl-root 01_data/chembl
python 00_code/prepare_runtime.py --stage pretraining --out runtime-pretraining
\`\`\`

Restoration requires tar and zstd. An optional \`--parts\` list selects specific independent volumes for verification or extraction. Reuse an existing processed tree by passing its location as \`--chembl-root\` to the path preparation and data check scripts. The full file-presence check performs millions of file lookups. Use \`--sample 2048\` for an evenly spaced spot check.

## Supporting Information crosswalk

The paper uses paths in the frozen research archive. This review package uses shorter relative paths. A row key is a model, a pocket and a zero-based attempt. Resolve the path, then the zero-based record inside the SDF. The table below distinguishes exact copies, selected fields and omissions.

| Research archive reference | Review location and scope |
| --- | --- |
| 05_test_set | 01_data/test_set and 01_data/test_manifest.portable.json after extracting benchmark. The order file is 01_data/test_set.relative.triplets.txt. |
| merge_manifest.csv | 04_evaluation/source_selection/merge_manifest.csv.gz in results. Local source paths are omitted. |
| model_summary.csv and per_pocket.csv | summary/expected.csv and paper/per_pocket.csv |
| a6b12_candidates.csv | Select protein_pocket_filtered from 04_evaluation/main_206x100/per_candidate.portable.csv.gz. Use structure_relative and structure_record_index for linkage. |
| shortlist_top10.csv | paper/shortlist_top10.csv retains 1,636 ranked keys. Join to the same main table for the stored measurements. |
| shortlist_pocket_counts.csv, count_audit.json and feature_audit.json | analysis/ contains the reference outputs and checks. The example keys are in analysis/examples.json. |
| analysis_summary.json and diffusion_schedules.csv | paper/ contains the archived numeric summaries and schedules. |
| a6b12_checkpoint_config.json | 00_code/configs/embedded/protein_pocket_filtered.json with relocated dataset paths |
| verified_method_parameters.json, a6b12_sampling_manifest.json and software_environment_observed.json | paper/ contains portable versions. The sampling file describes the initial run. Use the source selection table for subsequent input changes. |
| attempt_budget_coverage_20261221/coverage.csv | paper/coverage.csv retains counts for 451 changed groups across 15 historical protocols, including the four representation arms and an earlier pocket protocol. This is broader than the ten-model main comparison. |
| vina_full_docking_changed_inputs_20261221 | 04_evaluation/vina_changed_inputs/per_candidate.csv.gz contains stored scores. Full docking execution directories, search logs and separate full receptors are omitted. |
| revision_record.json and run_manifest.json | paper/provenance.json, the weight registry and portable indices preserve selected identifiers, digests and counts. The full research logs and manuscript history remain private. |

The representation table uses ten requests per pocket per arm. The four arms each have 18 changed inputs with new scores from slots 0–9. The changed-input docking audit uses 100 slots per group. Keep these denominators separate.
