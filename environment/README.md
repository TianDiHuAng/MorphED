# Reproduction environments

Use a new virtual environment for each profile. The locked wheels target CPython 3.10 on Linux x86-64 with glibc 2.28 or newer. Run from the repository root with a Python installation that supports venv and pip. The locks pin the exact wheels used in local tests. A hash mismatch or missing platform wheel should stop installation. For other platforms, start with the portable requirements in summary and verify the outputs separately.

## Analysis

```sh
python3.10 -m venv .venv-analysis
.venv-analysis/bin/python -I -m pip install --only-binary=:all: --require-hashes -r environment/analysis-py310.lock
.venv-analysis/bin/python -I -m pip check
.venv-analysis/bin/python -I verify.py summary
```

For a minimal summary-only installation use `summary/requirements.txt` instead. This smaller file pins the two direct dependencies. The analysis lock also includes RDKit, SciPy and all their Python dependencies.

Save the release ZIP files in a directory such as `../downloads`. The [data guide](../DATA.md) lists the required files for each check. The helper checks SHA-256, reuses byte-identical files, and restores missing files on a retry. A differing existing file stops extraction before new files are written. The summary check above works before any extraction.

```sh
PY=.venv-analysis/bin/python
"$PY" -I attachments.py ../downloads results --extract
"$PY" -I verify.py results
"$PY" -I attachments.py ../downloads benchmark --extract
"$PY" -I attachments.py ../downloads structures --extract
"$PY" -I verify.py benchmark
"$PY" -I verify.py features
"$PY" -I attachments.py ../downloads filtered-indices --extract
"$PY" -I verify.py pretraining
```

The features check aligns 13,397 stored eligible candidates and verifies the original scores, donor sensitivity counts and pocket summaries. The runner counts repeated RDKit 2D-header warnings and passes through other diagnostics. The separate `training` group checks pretraining and fine-tuning inputs when both processed datasets are available. The [fine-tuning release](https://github.com/TianDiHuAng/MorphED/releases/tag/finetuning-data-v1) provides the processed complexes and split indices.

## CPU checkpoint inspection

Use a separate environment and the CPU build of PyTorch. Download the exact PyTorch wheel from its CPU index first. The second command verifies that wheel against the lock alongside all other dependencies, using the local download as an additional source.

```sh
python3.10 -m venv .venv-cpu
PY=.venv-cpu/bin/python
"$PY" -I -m pip download --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu -d .venv-cpu/wheels
"$PY" -I -m pip install --only-binary=:all: --require-hashes --find-links .venv-cpu/wheels -r environment/cpu-py310.lock
"$PY" -I -m pip check
"$PY" -I attachments.py ../downloads weights --extract
"$PY" -I verify.py weights
```

The [model guide](../MODELS.md) explains which keys are expected in each checkpoint. The CPU check loads model and EMA states. CUDA training and sampling use separate dependencies in `00_code/requirements-model.txt` and `00_code/requirements-analysis.txt`. The CUDA environment remains to be checked on an independent installation.

## CUDA training and sampling

The archived CUDA profile targets Python 3.10, PyTorch 2.6.0 with CUDA 12.4, and PyG 2.6.1. Install PyTorch from its CUDA 12.4 index, then install the matching PyG extension wheels and analysis packages. The host needs a compatible NVIDIA driver.

```sh
python3.10 -m venv .venv-cuda
PY=.venv-cuda/bin/python
"$PY" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
"$PY" -m pip install --only-binary=:all: -r 00_code/requirements-model.txt -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
"$PY" -m pip install -r 00_code/requirements-analysis.txt
"$PY" -m pip check
"$PY" -c 'import torch, torch_geometric, torch_cluster, torch_scatter, torch_sparse; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

The wheel-source syntax follows the official installation guides. This CUDA profile remains to be tested on an independent installation. [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/), [PyG installation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

Rebuilding simulated densities from molecular files additionally requires a CCTBX environment with importable `cctbx`, `iotbx`, and `mmtbx`. The retained environment record lacks an exact CCTBX version. The released arrays preserve the inputs used for the reported experiments.

## Interpreting a pass

The checks run from a temporary working directory, ignore user Python packages and inherited Python module paths, and use the interpreter that launched the runner. Return code zero means every check in the selected group completed. The results check reconstructs summaries from archived scores. See [MODELS.md](../MODELS.md) for generation entry points.
