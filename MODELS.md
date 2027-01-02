# Model and training guide

For an isolated analysis environment, see [environment/README.md](environment/README.md). For archive downloads and SHA-256 verification, see [DATA.md](DATA.md).

## Environment

Model training and GPU sampling used Linux, Python 3.10, PyTorch 2.6.0 (CUDA 12.4), PyTorch Geometric 2.6.1, RDKit 2025.9.2, PoseBusters 0.6.5, AutoDock Vina 1.2.7, Open Babel 3.2.1, and Meeko 0.8.0. See `00_code/requirements-model.txt` and `00_code/requirements-analysis.txt`.

## MorphED-Pocket V3 architecture (JCIM manuscript)

MorphED-Pocket V3 initializes from the pretrained MorphED-Ligand epoch-20 EMA checkpoint (11,318,235 parameters) and **freezes 100% of the pretrained ligand 3D CNN encoder and 8-layer EGNN denoiser (90.51% of total parameters)**, preserving an unmixed ligand pathway for atom-type and bond-type prediction. Only three lightweight coordinate-only pocket components totaling **1,186,861 parameters (9.49% of 12,505,096)** are trained in a single 15-epoch stage (~65 min on 1 × NVIDIA GeForce RTX 4090):

| Module | Status | Parameters | Share (%) |
| --- | --- | ---: | ---: |
| Pretrained ligand 3D CNN ($F_{\mathrm{L}}$) + 8-layer EGNN denoiser | Frozen | 11,318,235 | 90.51 |
| Pocket 3D CNN encoder ($F_{\mathrm{P}}$) | Trainable | 294,528 | 2.36 |
| Pocket density projection & residual gate ($g_{\mathrm{P}}$) | Trainable | 16,512 | 0.13 |
| Layer-wise bond-smoothed directional RBF coordinate control ($\Delta x$) | Trainable | 409,129 | 3.27 |
| Global rigid translation head ($\Delta r$) | Trainable | 466,692 | 3.73 |
| **Total trainable coordinate-only pocket modules** | **Trainable** | **1,186,861** | **9.49** |
| **Total model** | — | **12,505,096** | **100.00** |

### V3 checkpoint and configs

The final MorphED-Pocket V3 checkpoint and ablation YAML configs are distributed in release [`v0.2.0-v3-jcim`](https://github.com/TianDiHuAng/MorphED/releases/tag/v0.2.0-v3-jcim) (`MorphED-Pocket-V3-checkpoint.zip`):

- **Primary checkpoint**: `02_weights/morphed_pocket_v3/ckpt_epoch_15.pt`
  - SHA-256: `43b7bcd266a8ef0cf6145e213784eaa664e06828e0b6c40cfcfd9ad53b26220d`
- **Source snapshot**: `00_code/snapshots/morphed_pocket_v3/`
- **YAML configurations** (`00_code/snapshots/morphed_pocket_v3/configs/`):
  - `v3_arch6_pureL_bondSmoothLayerRBF_rigid_frozen.yaml` — **Full MorphED-Pocket (RBF + Rigid)** (primary manuscript model)
  - `v3_arch5_pureL_bondSmoothLayerRBF_frozen.yaml` — **w/o Rigid translation (Bond-smoothed RBF only, ~720k trainable parameters, E(3)-equivariant coordinate updates)**
  - `v3_arch7_pureL_rigidOnly_frozen.yaml` — **w/o Bond-smoothed RBF (Rigid translation only)**
  - `v3_arch1_pureL_nodeAttn_rigid.yaml` — **+ Scalar node injection (feature-mixing ablation)**

### Training MorphED-Pocket V3

After restoring the filtered PDB pocket fine-tuning set (`finetuning-data-v1`: 8,390 training / 1,033 validation complexes) and pretrained `ckpt_epoch_20.pt` (`v0.1.0-review`), generate the runtime training/validation lists referenced by the V3 YAML configs and run training from the repository root:

```sh
python 00_code/prepare_runtime.py --stage finetuning --out runtime-finetuning

PYTHONPATH=00_code/snapshots/morphed_pocket_v3/src \
python 00_code/snapshots/morphed_pocket_v3/scripts/train.py \
  --config 00_code/snapshots/morphed_pocket_v3/configs/v3_arch6_pureL_bondSmoothLayerRBF_rigid_frozen.yaml \
  --resume 02_weights/ligand_only_clean/ckpt_epoch_20.pt \
  --out runs/morphed_pocket_v3
```

### Guided and bare sampling

All primary MorphED-Pocket V3 results use the epoch-15 EMA checkpoint, 300 uniform descending steps (`renoise_clean`), seed 42, ring-aware geometry projection (5 iterations, strength 0.15, adaptive short-bond trigger 0.78× / target 0.82×), pocket guidance (`t <= 220`, clash 0.25, boundary 0.06), and clash-safe guidance (ligand 0.55, clash 0.80, boundary 0.05, anchor 0.40, max step 0.12 Å):

After extracting `MorphED-benchmark.zip` (`python attachments.py ../downloads benchmark --extract`, which populates `01_data/test_set/` referenced directly by `01_data/test_set.relative.triplets.txt`) and `MorphED-Pocket-V3-checkpoint.zip` into the repository root:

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

For **Bare (unguided)** ablation evaluation, omit the `--stepwise-repair-ring-aware`, `--pocket-guidance`, and `--clashsafe-guidance` flags (matching Table 2 and Table S6).

## Pretrained ligand models and archived v0.1.0 release

The pretrained ligand-only model (`MorphED-Ligand`, 20 epochs on 2,583,488 filtered ChEMBL molecules) and multi-scale blur variant (`MorphED-Blur`) remain archived in release `v0.1.0-review` (`00_code/snapshots/pretraining/` and `02_weights/checkpoints.json`). The earlier two-stage pocket fine-tuning prototype (`00_code/snapshots/pocket_finetuning/`) is retained in `v0.1.0-review` for historical provenance only; all results in the current JCIM manuscript use **MorphED-Pocket V3** (`00_code/snapshots/morphed_pocket_v3/` and release `v0.2.0-v3-jcim`).
