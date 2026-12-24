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

Use [the data guide](../DATA.md) to locate optional ZIP files. In the example below, archives and optional are siblings of the repository directory. Extract each archive only once. The helper checks SHA-256 and refuses to overwrite existing files. The summary check above works before any extraction.

```sh
PY=.venv-analysis/bin/python
"$PY" -I attachments.py ../optional results --extract
"$PY" -I verify.py results
"$PY" -I attachments.py ../archives benchmark --extract
"$PY" -I attachments.py ../optional structures --extract
"$PY" -I verify.py benchmark
"$PY" -I verify.py features
"$PY" -I attachments.py ../archives filtered-indices --extract
"$PY" -I verify.py pretraining
"$PY" -I attachments.py ../optional finetuning-indices finetuning-01 finetuning-02 finetuning-03 finetuning-04 finetuning-05 finetuning-06 --extract
"$PY" -I verify.py training
```

The features check aligns 13,397 stored eligible candidates and verifies the original scores, donor sensitivity counts and pocket summaries. The runner counts repeated RDKit 2D-header warnings and passes through other diagnostics. The training check inspects split membership and fine-tuning inputs. It does not train a model. See the data guide for restoring the training assets.

## CPU checkpoint inspection

Use a separate environment and the CPU build of PyTorch. Download the exact PyTorch wheel from its CPU index first. The second command verifies that wheel against the lock alongside all other dependencies, using the local download as an additional source.

```sh
python3.10 -m venv .venv-cpu
PY=.venv-cpu/bin/python
"$PY" -I -m pip download --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu -d .venv-cpu/wheels
"$PY" -I -m pip install --only-binary=:all: --require-hashes --find-links .venv-cpu/wheels -r environment/cpu-py310.lock
"$PY" -I -m pip check
"$PY" -I attachments.py ../optional weights --extract
"$PY" -I verify.py weights
```

The [model guide](../MODELS.md) explains which keys are expected in each checkpoint. The CPU check loads model and EMA states. It does not perform sampling. CUDA training and sampling use separate dependencies in `00_code/requirements-model.txt` and `00_code/requirements-analysis.txt`. No clean GPU installation is claimed.

## Interpreting a pass

The checks run from a temporary working directory, ignore user Python packages and inherited Python module paths, and use the interpreter that launched the runner. Return code zero means every check in the selected group completed. A successful results check uses archived scores. The original docking and generation runs are outside its scope.
