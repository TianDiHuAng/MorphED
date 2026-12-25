# Model and data guide

For a CPU-only load test, see the [isolated environment guide](environment/README.md). The [data guide](DATA.md) lists the release attachments and dataset checks.

## Environment

The archived model environment used Linux, Python 3.10, PyTorch 2.6.0 with CUDA 12.4 and PyTorch Geometric 2.6.1. The two requirement files in `00_code` record the versions used locally. The [CUDA installation commands](environment/README.md#cuda-training-and-sampling) use the official PyTorch and PyG wheel sources. The ChEMBL density preprocessing script additionally imports `cctbx`, `iotbx`, and `mmtbx`. The released density arrays can be used directly for training and sampling. The CUDA dependency profile remains to be tested as a fresh installation on another machine.

## Checkpoints

Extract the benchmark and weights. Repeating the commands checks and reuses byte-identical files.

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

MorphED-Pocket uses 10 batches of 10 requests per pocket. Use batch indices 0 through 9 for the full set. The seed is 42 + 300000007 × batch index + 1000003 × zero-based row. The ligand-only variants request 100 samples. The benchmark combined previously saved products for unchanged inputs with new runs on changed inputs. Consult the source-selection table to distinguish them. CPU smoke tests exercised the launcher for one benchmark case in each implementation. The ligand-only test used one request and all 300 denoising steps. The pocket and representation tests each used one request and two steps to check input loading and output writing. Full-budget GPU generation remains to be independently reproduced.

## Training inputs

The primary pretraining volumes contain exactly 2,609,790 processed ChEMBL samples, split into 2,583,488 training and 26,302 validation rows. The seven [fine-tuning archives](https://github.com/TianDiHuAng/MorphED/releases/tag/finetuning-data-v1) contain 8,390 training and 1,033 validation samples. Their names and digests are listed in `optional.json`. Download these archives before running the fine-tuning commands below. Restore the ChEMBL volumes following [DATA.md](DATA.md), then prepare the lists for the stages you need.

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

Dataset lists and runtime configurations were checked against the released inputs. CPU smoke tests completed forward and backward passes, validation, and checkpoint saving through the training entry points. They used one training and one validation sample for pretraining, and two of each for the pocket stages, over one epoch. The fine-tuning tests loaded the supplied predecessor checkpoints with the recorded resume settings. Full training runs remain to be independently reproduced.
