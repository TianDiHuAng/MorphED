# Model and data guide

For a CPU-only load test, see the [isolated environment guide](environment/README.md). The [data guide](DATA.md) lists the release attachments and dataset checks.

## Environment

The archived model environment used Linux, Python 3.10, PyTorch 2.6.0 with CUDA 12.4 and PyTorch Geometric 2.6.1. The two requirement files in `00_code` record the versions used locally. For the model environment, install the matching PyTorch and PyG builds before the analysis packages. CUDA-specific wheels may require a separate package index. The ChEMBL density preprocessing script additionally imports cctbx and iotbx. These tools are unnecessary for the score checks. The dependency files have not been tested as a fresh installation on another machine.

## Checkpoints

Extract the benchmark and weights into a clean copy. If one archive is already present, extract only the other.

```sh
python attachments.py ../downloads benchmark --extract
python attachments.py ../downloads weights --extract
python 00_code/check_models.py
```

The checkpoint registry records the original file digest as `original_sha256` and the relocated copy as `sha256`. The original primary checkpoint digest is `73bde39dd5fd361d36e9169b03178b58194845d06ea7300673ca94a1863779e6`. Dataset paths inside the checkpoint configurations were replaced with portable references before reserialization. A CPU comparison verified all 7,807 tensor entries across eight checkpoints, including optimizer tensors.

The two pocket checkpoints and MorphED-Blur load strictly. The original MorphED-Ligand checkpoint and the four representation checkpoints lack the four parameters of the optional `count_ed_feature_proj` module in the pretraining snapshot. The check requires the module to be disabled and the missing keys to match exactly. It checks the raw and exponential moving average (EMA) states separately.

## Sampling interface

The two snapshots have distinct model definitions. The launcher selects the appropriate snapshot in a separate invocation. Examples for the first benchmark row follow. Each invocation requires a new output directory.

```sh
python 00_code/run_model.py --model ligand_only_clean --row 0 --out new_clean_row000
python 00_code/run_model.py --model protein_pocket_filtered --row 0 --batch-index 0 --out new_pocket_row000_batch0
```

MorphED-Pocket uses 10 batches of 10 requests per pocket. Use batch indices 0 through 9 for the full set. The seed is 42 + 300000007 × batch index + 1000003 × zero-based row. The ligand-only variants request 100 samples. The benchmark combined previously saved products for unchanged inputs with new runs on changed inputs. Consult the source-selection table to distinguish them. Local checks covered the launcher and the three underlying command-line interfaces. GPU generation remains to be independently reproduced.

## Training inputs

The primary pretraining volumes contain exactly 2,609,790 processed ChEMBL samples, split into 2,583,488 training and 26,302 validation rows. The seven fine-tuning archives retained locally contain 8,390 training and 1,033 validation samples. Their names and digests are listed in `optional.json`. These files have yet to be deposited in the GitHub releases. The fine-tuning commands below require those archives. Restore the ChEMBL volumes following [DATA.md](DATA.md), then prepare the lists for the stages you need.

```sh
python attachments.py ../downloads filtered-indices --extract
python 00_code/prepare_runtime.py --stage pretraining --out runtime-pretraining
python attachments.py ../downloads finetuning-indices finetuning-01 finetuning-02 finetuning-03 finetuning-04 finetuning-05 finetuning-06 --extract
python 00_code/prepare_runtime.py --stage finetuning --out runtime-finetuning
```

The following commands document the archived stage order. Stage A used six epochs. Stage B ran for twelve epochs, and the validation criterion selected epoch eight for MorphED-Pocket. The Stage A command below starts from the supplied ligand-only epoch-20 checkpoint. The launcher uses the original sampling settings recorded in the checkpoint registry and code.

```sh
PYTHONPATH=00_code/snapshots/pretraining/src python 00_code/snapshots/pretraining/scripts/train.py --config runtime-pretraining/ligand_only_clean.json --out new_clean_training
PYTHONPATH=00_code/snapshots/pocket_finetuning/src python 00_code/snapshots/pocket_finetuning/scripts/train.py --config runtime-finetuning/pocket_stage_a.json --resume 02_weights/ligand_only_clean/ckpt_epoch_20.pt --out new_stage_a
PYTHONPATH=00_code/snapshots/pocket_finetuning/src python 00_code/snapshots/pocket_finetuning/scripts/train.py --config runtime-finetuning/protein_pocket_filtered.json --resume new_stage_a/clean_filtered_6a_stage_a/checkpoints/ckpt_best.pt --out new_stage_b
```

The dataset-list and configuration preparation was checked against local inputs. Independent training runs remain to be completed.
