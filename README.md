# MorphED

### Scaffold Hopping Guided by Simulated Electron Density

MorphED is a molecular diffusion model for replacing a ligand scaffold while preserving its three-dimensional shape and pharmacophore arrangement. A simulated electron-density map of the reference conformer guides the generation of coordinates, atom types, and bonds. The reference heavy-atom count sets the number of atoms. MorphED-Pocket also uses binding-pocket information during denoising and a protein distance field during sampling.

This repository accompanies the study *MorphED: Scaffold Hopping Guided by Simulated Electron Density*. It contains the model implementations, checkpoints, processed datasets, generated structures, and measurements used in the manuscript.

[Results](#benchmark-results) · [Installation](#installation) · [Data and checkpoints](#data-and-checkpoints) · [Sampling](#sampling) · [Paper figures](paper/README.md)

## Method

![MorphED generation framework](paper/figures/figure_1.png)

**Generation framework.** The reference conformer supplies a fixed simulated electron-density map and the heavy-atom count. At each denoising step, MorphED samples the encoded map at the current atom positions and on three surrounding shells to predict coordinates, atom types, and bonds. Sampling proceeds through prediction, molecular graph and geometry correction, and perturbation over 300 steps. [Author PDF](paper/figures/figure_1.pdf).

![Protein-pocket conditioning in MorphED](paper/figures/figure_5.png)

**Protein-pocket conditioning.** Ligand and pocket density encoders provide features to the equivariant denoiser. A fixed scalar gate weights the pocket-density contribution. During sampling, the protein distance field guides clash correction. [Author PDF](paper/figures/figure_5.pdf).

## Benchmark results

ASBE-206 contains 112 ASB-E and 94 DUD-E ligand–pocket pairs. Each protocol has 100 requested attempts per pair, giving 20,600 attempts per protocol. Failed attempts remain in the denominator.

A **scaffold hop** must be valid, connected, pass the bond-length, bond-angle, and intramolecular-clash checks, and have a different nonempty typed Bemis–Murcko scaffold. It must also reach shape Tanimoto ≥ 0.80 and pharmacophore F1 ≥ 0.70 under the same shape-derived rigid alignment. A **topology hop** additionally changes the anonymized ring–linker topology.

![Scaffold-hop yield and distinct alternatives per pocket](paper/figures/figure_2.png)

**Scaffold-hop yield and pocket coverage.** MorphED-Pocket produced 7,437 scaffold hops, including 4,542 topology hops. At least one qualifying scaffold occurred in 187 pockets, and at least ten distinct qualifying scaffolds occurred in 132 pockets. In panel A, points show overall rates and lines show the middle 50% of pocket-specific rates. Panel B counts pockets with at least the indicated number of distinct qualifying products.

| Protocol | Scaffold hops | Yield | Topology hops | Pockets with a scaffold hop |
| --- | ---: | ---: | ---: | ---: |
| MorphED-Pocket | 7,437 | 36.10% | 4,542 | 187 |
| MorphED-Ligand | 6,763 | 32.83% | 4,181 | 185 |
| MorphED-Blur | 165 | 0.80% | 137 | 43 |
| ShEPhERD | 405 | 1.97% | 344 | 87 |
| DiffSMol-SMG | 0 | 0.00% | 0 | 0 |
| DiffSMol-PMG | 1 | 0.005% | 1 | 1 |
| PhoreGen-CrossDock | 723 | 3.51% | 658 | 56 |
| PhoreGen-ZINC | 16 | 0.08% | 16 | 5 |
| TargetDiff | 0 | 0.00% | 0 | 0 |
| DiffSBDD | 5 | 0.02% | 5 | 1 |

Each protocol uses its own conditioning inputs, atom-count rule, and sampling procedure. The table compares the resulting protocols at the same attempt budget. The [full summary](summary/expected.csv) also reports shape, pharmacophore agreement, geometry, and molecular properties. The [per-pocket table](paper/per_pocket.csv) gives all 2,060 model–pocket rows.

## Scaffold replacements

![Scaffold changes and spatial correspondence in three selected examples](paper/figures/figure_4.png)

**Selected examples.** MorphED-Pocket generated ring expansion and spiro formation in 2h7l, ring expansion and linker relocation in 6uxy, and replacement of a spirocyclic ether by an acyclic ketone in 2zec. Shape Tanimoto values are 0.943, 0.947, and 0.947. The examples were selected retrospectively for spatial agreement and changes in connectivity. The [figure guide](paper/README.md#figure-4-scaffold-replacements) records the evaluation keys and the donor-label sensitivity of the 2h7l example.

## Installation

The table checks use Python 3.10, NumPy, and pandas. Run these commands from the repository root.

```sh
python3.10 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r summary/requirements.txt
.venv-analysis/bin/python -I verify.py summary
```

The check reconstructs both endpoints from the stored per-attempt measurements. It compares all 23 summary fields for ten protocols and all 2,060 model–pocket rows against the manuscript tables, with absolute tolerance 1e-12.

The [environment guide](environment/README.md) provides hash-locked Linux environments for the full analysis and CPU checkpoint checks. GPU sampling uses the dependencies and model snapshots described in [MODELS.md](MODELS.md).

## Data and checkpoints

| Download | Contents |
| --- | --- |
| [Benchmark, results, structures, and weights](https://github.com/TianDiHuAng/MorphED/releases/tag/v0.1.0-review) | The final 206 test inputs, per-attempt measurements, generated SDF files, eight checkpoints, and filtered pretraining indices |
| [Supporting Information data](https://github.com/TianDiHuAng/MorphED/releases/download/v0.1.0-review/MorphED-SI-data.zip) | Detailed candidate and pocket tables, shortlists, analysis scripts, examples, and docking protocol files |
| [Filtered ChEMBL pretraining set](https://github.com/TianDiHuAng/MorphED/releases/tag/chembl-filtered-v1) | 2,609,790 processed samples in 201 independent volumes, split into 2,583,488 training and 26,302 validation samples |
| [Pocket fine-tuning set](https://github.com/TianDiHuAng/MorphED/releases/tag/finetuning-data-v1) | 8,390 training and 1,033 validation complexes, with split indices, in seven ZIP files |

Save the five core ZIP files from the benchmark release in a directory such as `../downloads`. The separate `MorphED-SI-data.zip` contains the detailed tables cited in the Supporting Information. For the complete result checks, install the analysis environment and extract the results archive.

```sh
python attachments.py ../downloads results --extract
python -I verify.py results
```

**Generated molecules are in `MorphED-structures.zip`.** `MorphED-results.zip` contains the measurement and mapping tables. The main comparison includes 206,000 evaluation slots across ten protocols. All 174,807 valid products have an SDF reference. A further 8,240 slots cover the four representation comparisons, each with ten attempts per pocket. Use `structure_relative` and the zero-based `structure_record_index` to locate a molecule.

[DATA.md](DATA.md) describes archive contents, extraction, structure linkage, data provenance, and the available checks. The pretraining volumes total 23.75 GB compressed and approximately 598 GB as a tar stream, before filesystem overhead. The manifests record the SHA-256 digests. The fine-tuning release provides the processed complexes and split indices used for the pocket stages.

## Sampling

After installing the GPU environment and extracting the benchmark and weights, sample the first benchmark case with a new output directory.

```sh
python 00_code/run_model.py --model protein_pocket_filtered --row 0 --batch-index 0 --out outputs/pocket_row000_batch0
```

MorphED-Pocket produces ten requests per batch. Run batch indices 0–9 with separate output directories for 100 requests. The ligand-only interface requests 100 samples per pocket.

```sh
python 00_code/run_model.py --model ligand_only_clean --row 0 --out outputs/ligand_row000
```

[MODELS.md](MODELS.md) specifies checkpoint identities, seed rules, snapshot selection, and the training stages.

## Repository layout

| Path | Contents |
| --- | --- |
| `00_code/` | Model snapshots, configurations, preprocessing, training, and sampling entry points |
| `01_data/` | Ordered benchmark case list and locations for restored data |
| `02_weights/` | Checkpoint registry and locations for restored weights |
| `summary/` | Compact per-attempt measurements and main-table reproduction |
| `analysis/` | Count, docking, dataset, and feature-score checks |
| `paper/` | Figures, benchmark cases, per-pocket results, and method parameters |

## Reproducibility

Local checks cover the main and per-pocket aggregates, stored docking scores, dataset indices, feature-score sensitivity, and checkpoint loading. CPU smoke tests also cover the three sampling interfaces and the pretraining, Stage A, and Stage B training entry points. Their scope is recorded in [MODELS.md](MODELS.md). Fresh training, GPU generation, and docking runs remain to be independently reproduced. External-baseline records and generated structures are included in the release. Their implementations, checkpoints, and exact source revisions are documented as an outstanding provenance gap in [DATA.md](DATA.md).
