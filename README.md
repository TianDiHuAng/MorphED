# MorphED

### Scaffold Hopping Guided by Calculated Electron Density and Coordinate-Only Pocket Conditioning

MorphED is a three-dimensional molecular diffusion framework for replacing a ligand scaffold while preserving its 3D molecular envelope, pharmacophore arrangement, and steric compatibility inside a target protein binding site. Retaining the reference heavy-atom count, MorphED samples the fixed calculated electron-density map of a reference conformer around moving atoms to jointly predict coordinates, atom types, and chemical bonds.

To incorporate receptor geometry without perturbing pretrained chemical representations, **MorphED-Pocket** freezes the entire pretrained ligand 3D CNN encoder and equivariant graph neural network (EGNN) denoiser (11,318,235 parameters, 90.51%) and trains lightweight **coordinate-only pocket modules** (1,186,861 parameters, 9.49%) comprising a trainable pocket 3D CNN encoder, layer-wise bond-smoothed directional radial-basis (RBF) coordinate control, and a global rigid translation head, paired with ring-aware and clash-safe guided sampling.

This repository accompanies the study *MorphED: Scaffold Hopping Guided by Calculated Electron Density and Coordinate-Only Pocket Conditioning* (submitted to *Journal of Chemical Information and Modeling*). It contains the model source code, configurations, checkpoints, processed datasets, generated structures, and complete evaluation records.

[Results](#benchmark-results) · [Ablations](#controlled-206-pocket-ablations) · [Installation](#installation) · [Data and checkpoints](#data-and-checkpoints) · [Usage](#training-and-sampling) · [Paper figures](paper/README.md)

## Method

![MorphED framework](paper/figures/figure_1.png)

**MorphED framework and decoupled coordinate-only pocket conditioning.** (a) Reference ligand calculated electron density guides whole-molecule diffusion toward distinct scaffolds that preserve molecular shape and pharmacophore layout. (b) Iterative sampling loop alternating denoising, chemical-prior/geometry correction, and perturbation over 300 steps. (c) MorphED-Pocket keeps the pretrained ligand 3D CNN ($F_{\mathrm{L}}$) and EGNN denoiser completely frozen to preserve an unmixed chemical pathway, while a trainable pocket 3D CNN ($F_{\mathrm{P}}$) and pocket heavy-atom coordinates drive layer-wise bond-smoothed directional RBF coordinate updates ($\Delta x$) and a global rigid translation ($\Delta r$). [Author PDF](paper/figures/figure_1.pdf).

## Benchmark results

ASBE-206 comprises 112 allosteric ligand–pocket complexes (ASB-E) and 94 orthosteric complexes from DUD-E, evaluated uniformly at 100 attempts per complex (20,600 attempts per protocol; failed attempts remain in all rate denominators).

A **qualifying scaffold hop** must be chemically valid and connected, pass PoseBusters bond-length, bond-angle, and intramolecular-clash checks (Internal-3), possess a nonempty typed Bemis–Murcko scaffold distinct from the reference, and achieve both shape Tanimoto ≥ 0.80 and pharmacophore F1 ≥ 0.70 under one fixed shape-derived rigid alignment (1.5 Å same-family matching). A **topology hop** additionally changes the anonymized ring–linker topology.

![Scaffold-hop yield and distinct alternatives per pocket](paper/figures/figure_2.png)

**Scaffold-hop yield and within-pocket alternatives.** MorphED-Pocket generated **7,753 qualifying scaffold hops (37.64%, 95% bootstrap interval 33.71–41.69%)** covering **191 of 206 pockets** (95.0% of the 201 ring-bearing pockets), including **4,789 topology hops (23.25%, 186 pockets)** and **4,217 low-similarity hops (Morgan Tanimoto ≤ 0.40; 20.47%, 184 pockets)**, with medians of **18.0 unique molecules**, **14.0 distinct typed scaffolds**, and **6.0 distinct topologies** per pocket (129 pockets yielded ≥ 10 distinct scaffolds).

| Protocol | Input | Conn (%) | Shape | F1 | Internal-3 (%) | All-19 (%) | Vina (kcal/mol) | Scaffold hops | Topology hops | Hops (T ≤ 0.40) | Pockets |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MorphED-Pocket** | **ED + Pocket** | **99.24** | **0.888** | **0.713** | **85.22** | **80.64** | **−9.26** | **7,753 (37.64%)** | **4,789 (23.25%)** | **4,217 (20.47%)** | **191** |
| MorphED-Ligand | Ligand ED | 99.10 | 0.893 | 0.712 | 68.56 | 44.41 | −9.09 | 6,763 (32.83%) | 4,181 (20.30%) | 3,453 (16.76%) | 185 |
| MorphED-Blur ($\sigma = 2.0$ Å) | Blurred ED | 99.75 | 0.757 | 0.352 | 74.94 | 21.84 | −8.93 | 165 (0.80%) | 137 (0.67%) | 155 (0.75%) | 43 |
| ShEPhERD | Shape/ESP/Phore | 66.83 | 0.854 | 0.444 | 48.56 | 32.93 | −8.69 | 405 (1.97%) | 344 (1.67%) | 335 (1.63%) | 87 |
| DiffSMol-SMG | Shape | 94.72 | 0.616 | 0.199 | 47.06 | 5.46 | −7.19 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 |
| DiffSMol-PMG | Shape + Pocket | 94.84 | 0.655 | 0.198 | 27.34 | 23.44 | −8.19 | 1 (0.005%) | 1 (0.005%) | 1 (0.005%) | 1 |
| PhoreGen-CrossDock | Phore + Pocket | 58.64 | 0.633 | 0.386 | 40.85 | 31.25 | −8.47 | 723 (3.51%) | 658 (3.19%) | 683 (3.32%) | 56 |
| PhoreGen-ZINC | Phore | 27.84 | 0.548 | 0.278 | 17.28 | 2.56 | −7.87 | 16 (0.08%) | 16 (0.08%) | 16 (0.08%) | 5 |
| TargetDiff | Pocket (*de novo*) | 79.50 | 0.578 | 0.190 | 15.42 | 12.32 | −7.11 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 |
| DiffSBDD | Pocket (*de novo*) | 74.71 | 0.574 | 0.220 | 49.50 | 34.29 | −7.44 | 5 (0.02%) | 5 (0.02%) | 5 (0.02%) | 1 |

Key additional findings verified in the manuscript and Supporting Information:

- **In-situ unaligned spatial & physical validity**: Evaluated directly at raw generated pocket coordinates without `rdShapeAlign.AlignMol`, MorphED-Pocket retained mean pharmacophore F1 = **0.705** (vs 0.713 aligned) and Gaussian shape Tanimoto = **0.833**, producing **6,544 qualifying hops (31.77%, 178 pockets)**—of which **6,331 (96.75%, or 30.73% of all 20,600 attempts)** simultaneously passed all 19 PoseBusters `dock_fast` checks across all 178 pockets (median alignment shift 0.37 Å; 96.3% ≤ 1.0 Å).
- **Physical plausibility directly in the binding pocket**: **80.64%** simultaneous 19-check PoseBusters `dock_fast` pass rate across all 20,600 attempts (**96.83%** minimum protein distance; **95.69%** all-19 pass rate among qualifying scaffold hops), outperforming unguided MorphED-Ligand by +36.23 percentage points and the strongest external 3D baseline (DiffSBDD) by +46.35 percentage points.
- **In-situ & full AutoDock Vina scoring + ligand efficiency**: Strongest in-situ local-minimized Vina score among all nine generators (**−7.96 kcal/mol** at **0.51 Å** median RMSD) and strongest full redocking mean (**−9.26 kcal/mol**; **−9.45 kcal/mol** on qualifying hops; highest ligand efficiency **0.342 kcal/mol per heavy atom**); best qualifying hop per pocket averaged **−10.37 kcal/mol**, matching or surpassing the redocked native reference ligand in **163/191 covered pockets (85.3%)**.
- **Novelty & medicinal-chemistry quality**: **99.81%** (4,276/4,284) isomeric and **99.70%** (4,271/4,284) non-isomeric novelty vs the 2.61M filtered ChEMBL pretraining set (**89.98%** novel typed Murcko scaffolds); **2,049 PAINS- and Brenk-free unique hops** across 161 pockets (mean QED 0.593, SA 3.401, pocket-mean Vina −9.54 kcal/mol).
- **Protein homology generalization**: Global Needleman–Wunsch binding-site sequence-identity stratification against all 8,390 PDB pocket-training complexes supports consistent performance on the 119 low-identity test pockets (<40% pocket identity: 82.22% All-19, 98.31% min. protein distance, 37.39% hops, −9.21 kcal/mol Vina).

![PoseBusters 19-check waterfall](paper/figures/figure_5.png)

![Full AutoDock Vina redocking across all 206 pockets](paper/figures/figure_7.png)

## Controlled 206-pocket ablations

![Controlled 206-pocket architectural and guidance ablation](paper/figures/figure_6.png)

Across all 206 pockets (matched-seed 206 × 10 = 2,060 attempts per arm; full table in [ablation_206x10_master_summary.csv](paper/v3_tables/ablation_206x10_master_summary.csv)):

- **Guided sampling vs coordinate-only architecture**: Guided sampling contributes +30.63 percentage points on PoseBusters All-19 (MorphED-Ligand Bare 45.29% → Guided 75.92%), while the coordinate-only pocket architecture adds statistically significant gains both bare (+6.85 pp All-19, +15.00 pp min. protein distance) and under identical guidance (+3.93 pp All-19, $p = 0.0001$; +3.68 pp min. protein distance, $p < 0.0001$; Vina −9.22 vs −9.17 kcal/mol, $p = 0.016$), and consistently improves in-situ pose energies under both bare (−8.08 vs −7.88 kcal/mol) and guided (−7.93 vs −7.61 kcal/mol) sampling.
- **Coordinate-only decoupling is essential**: Mixing pocket features into scalar node states (`+ Scalar node injection`) degrades pharmacophore F1 from ~0.71 to 0.642–0.648, drops guided All-19 to 70.73%, and weakens Vina by 0.36 kcal/mol (−8.86 kcal/mol, $p < 0.0001$).
- **Bond-smoothed directional RBF drives steric compatibility**: Removing bond-smoothed RBF drops bare min. protein distance by 20.44 pp (80.73% → 60.29%) and guided All-19 to 77.28% ($p = 0.038$); the RBF-only branch (`w/o Rigid translation`, ~720k trainable parameters) preserves E(3)-equivariant coordinate updates with no statistically significant difference across evaluated metrics ($p = 0.151$–$0.903$).

## Representative scaffold replacements

![Scaffold, topology, and spatial correspondence in selected MorphED-Pocket candidates](paper/figures/figure_4.png)

Three verified 19/19-PoseBusters-valid topology-changing MorphED-Pocket candidates: ring expansion to a 6-membered spiro-lactam in `2h7l_pocket_1` (attempt 45; Shape 0.925, F1 1.000, Vina −8.75 vs −8.71, PAINS/Brenk-free), 5,6-fused furo[2,3-d]pyrimidine → 6,6-fused pyrido[2,3-d]pyrimidine rearrangement in `3nxo_pocket_0` (attempt 90; Shape 0.958, F1 0.929, Vina −9.34 vs −9.17, PAINS/Brenk-free), and spirocyclic ether → acyclic ketone linker replacement in `2zec_pocket_0` (attempt 92; Shape 0.938, F1 1.000, SA 2.09). Verified metadata and SDFs are archived in [figure4_verified_examples.json](paper/v3_tables/figure4_verified_examples.json) and the V3 evaluation archive.

## Installation

Reproducing the summary and per-pocket tables requires Python 3.10, NumPy, and pandas:

```sh
python3.10 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r summary/requirements.txt
.venv-analysis/bin/python -I verify.py summary
```

`verify.py summary` reconstructs all 23 summary fields across all ten protocols and all 2,060 model–pocket rows from [summary/metrics.csv.gz](summary/metrics.csv.gz), verifying exact agreement with [summary/expected.csv](summary/expected.csv) and [paper/per_pocket.csv](paper/per_pocket.csv) to tolerance `1e-12`.

The [environment guide](environment/README.md) provides hash-locked Linux environments for analysis and GPU model execution.

## Data and checkpoints

| Release / Download | Contents |
| --- | --- |
| [**MorphED-Pocket V3 Release (`v0.2.0-v3-jcim`)**](https://github.com/TianDiHuAng/MorphED/releases/tag/v0.2.0-v3-jcim) | Final MorphED-Pocket V3 epoch-15 EMA checkpoint (`ckpt_epoch_15.pt`), V3 architecture & ablation YAML configs, all 206 × 100 generated V3 SDF structures (20,600 attempts), and complete V3 evaluation tables (PoseBusters, in-situ & full Vina, unaligned coordinates, 10-arm ablations, homology, Figure 4 SDFs) with SHA-256 digests |
| [ASBE-206 Benchmark, Baselines & Pretrained Weights (`v0.1.0-review`)](https://github.com/TianDiHuAng/MorphED/releases/tag/v0.1.0-review) | ASBE-206 test inputs, pretrained MorphED-Ligand & MorphED-Blur checkpoints, external 3D comparator structures, and filtered pretraining indices |
| [Filtered ChEMBL Pretraining Set (`chembl-filtered-v1`)](https://github.com/TianDiHuAng/MorphED/releases/tag/chembl-filtered-v1) | 2,609,790 processed samples (2,583,488 train / 26,302 val; screened to Morgan Tanimoto < 0.70 vs ASBE-206) |
| [Pocket Fine-Tuning Set (`finetuning-data-v1`)](https://github.com/TianDiHuAng/MorphED/releases/tag/finetuning-data-v1) | 8,390 training and 1,033 validation RCSB PDB complexes (screened to Morgan Tanimoto < 0.70 vs ASBE-206) |

See [DATA.md](DATA.md) and [MODELS.md](MODELS.md) for extraction commands, SHA-256 verification, and checkpoint details.

## Training and sampling

The complete MorphED-Pocket V3 source code and YAML configurations are included directly in `00_code/snapshots/morphed_pocket_v3/`. Run all commands below from the repository root.

**1. Prepare runtime dataset manifests:**

```sh
# For ASBE-206 sampling (extracts 01_data/test_set/ referenced by 01_data/test_set.relative.triplets.txt):
python attachments.py ../downloads benchmark --extract

# For single-stage pocket training (generates runtime-finetuning/finetuning_{train,validation}.triplets.txt):
python 00_code/prepare_runtime.py --stage finetuning --out runtime-finetuning
```

**2. Single-stage coordinate-only pocket training (15 epochs, ~65 min on 1 × RTX 4090):**

```sh
PYTHONPATH=00_code/snapshots/morphed_pocket_v3/src \
python 00_code/snapshots/morphed_pocket_v3/scripts/train.py \
  --config 00_code/snapshots/morphed_pocket_v3/configs/v3_arch6_pureL_bondSmoothLayerRBF_rigid_frozen.yaml \
  --resume 02_weights/ligand_only_clean/ckpt_epoch_20.pt \
  --out runs/morphed_pocket_v3
```

**3. Full reproducible guided sampling on ASBE-206 (extract `MorphED-Pocket-V3-checkpoint.zip` into the repo root first):**

```sh
PYTHONPATH=00_code/snapshots/morphed_pocket_v3/src \
python 00_code/snapshots/morphed_pocket_v3/scripts/test_generate_protein_sharded.py \
  --ckpt 02_weights/morphed_pocket_v3/ckpt_epoch_15.pt \
  --list 01_data/test_set.relative.triplets.txt \
  --item-start 0 --max-items 1 --num-mols-per-item 100 --steps 300 --seed 42 \
  --sample-step-mode renoise_clean --step-schedule uniform --edge-distance-prior-strength 0.05 \
  --predict-atom-count --use-gt-atom-count --use-ema --no-repair \
  --discrete-sample-impl fixed_gumbel --discrete-init-mode dense_random \
  --enable-protein-condition \
  --stepwise-repair --stepwise-repair-proj-strength 0.15 --stepwise-repair-ring-aware \
  --stepwise-repair-proj-steps 5 --stepwise-repair-adaptive-extra-proj \
  --stepwise-repair-extra-proj-steps 2 --stepwise-repair-extra-proj-start-t 60 \
  --stepwise-repair-short-bond-trigger 0.78 --stepwise-repair-short-bond-target 0.82 \
  --pocket-guidance --pocket-guidance-start-t 220 --pocket-clash-strength 0.25 --pocket-boundary-strength 0.06 \
  --clashsafe-guidance --clashsafe-ligand-strength 0.55 --clashsafe-clash-strength 0.80 \
  --clashsafe-boundary-strength 0.05 --clashsafe-anchor-strength 0.40 --clashsafe-max-step 0.12 \
  --clashsafe-tail-density-threshold 0.35 --out outputs/morphed_pocket_v3_row000
```

See [MODELS.md](MODELS.md) for bare (unguided) sampling flags and ablation configurations (`v3_arch5` RBF-only, `v3_arch7` Rigid-only, `v3_arch1` + Scalar node injection).

## Repository layout

| Path | Contents |
| --- | --- |
| `00_code/snapshots/morphed_pocket_v3/` | MorphED-Pocket V3 decoupled coordinate-only source code, training/sampling scripts, and V3 + ablation YAML configs |
| `00_code/` | Pretraining & historical snapshots, preprocessing scripts, and environment requirements |
| `01_data/` | Ordered ASBE-206 benchmark manifest and restoration paths |
| `02_weights/` | Checkpoint registry and restoration paths |
| `summary/` | Compact per-attempt measurements (`metrics.csv.gz`, 206,000 rows) and exact main-table verifier (`expected.csv`) |
| `paper/` | Publication figures (`paper/figures/`), per-pocket metrics (`per_pocket.csv`), and V3 summary/ablation tables (`paper/v3_tables/`) |
| `analysis/` | Pocket, docking, count, and dataset verification scripts |

## Citation

If you use MorphED in your research, please cite:

> Zhu, W.; Cui, C.; Miao, J.; Liao, J. MorphED: Scaffold Hopping Guided by Calculated Electron Density and Coordinate-Only Pocket Conditioning. *Journal of Chemical Information and Modeling* (submitted).
