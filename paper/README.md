# Figures and supporting data

These figures accompany *MorphED: Scaffold Hopping Guided by Simulated Electron Density*. Figures 1 and 5 use the author-supplied native Visio PDF exports received on 25 December 2026. The [figure manifest](figures/manifest.json) records image and source-PDF SHA-256 digests, rendering resolution, and crop coordinates. The result counts are given in [the summary table](../summary/expected.csv) and [per-pocket table](per_pocket.csv).

## Figure 1. Generation framework

![MorphED generation framework](figures/figure_1.png)

[Author PDF](figures/figure_1.pdf). The displayed image is a 600-dpi rendering with page margins cropped. The author corrected the spelling of “isolated” in the native Figure 1 PDF on 25 December 2026.

The reference conformer supplies a simulated electron-density map and the heavy-atom count. At each denoising step, MorphED samples the encoded map at the current atom positions and on three surrounding shells. The sampling loop predicts the molecular graph and coordinates, applies graph and geometry correction, and adds noise for the next step.

## Figure 2. Scaffold hops and pocket coverage

![Scaffold-hop yield and distinct alternatives per pocket](figures/figure_2.png)

Panel A compares scaffold-hop and topology-hop rates for MorphED-Pocket and MorphED-Ligand. Points use all 20,600 requests per protocol. Lines span the middle 50% of pocket-specific rates. Panel B counts pockets with at least the indicated number of distinct qualifying molecules or typed scaffolds. MorphED-Pocket yielded at least ten distinct qualifying scaffolds in 132 of 206 pockets.

## Figure 3. Shape and pharmacophore agreement

![Shape and pharmacophore score distributions](figures/figure_3.png)

Each panel contains valid, connected molecules with a change between nonempty typed scaffolds and finite shape and pharmacophore scores. A shared logarithmic color scale gives molecule counts per hexagon. Dashed lines mark shape Tanimoto 0.80 and pharmacophore F1 0.70. Candidates above both cutoffs contribute to the joint scaffold-hop count only if they also pass the three geometry checks. Every joint count uses 20,600 requests as its denominator.

## Figure 4. Scaffold replacements

![Selected ring and linker replacements](figures/figure_4.png)

The three examples show ring expansion with spiro formation, ring expansion with linker relocation, and replacement of a spirocyclic ether by an acyclic ketone. The shape-derived alignment is also used for feature matching. A match requires the same RDKit feature family and a center-to-center distance of at most 1.5 Å.

| Pocket | Zero-based evaluation slot | Shape Tanimoto | Feature matches |
| --- | ---: | ---: | ---: |
| 2h7l/pocket_1 | 0 | 0.943 | 7/7 |
| 6uxy/pocket_0 | 41 | 0.947 | 9/9 |
| 2zec/pocket_0 | 89 | 0.947 | 13/13 |

All three examples use `protein_pocket_filtered` and were selected retrospectively. [analysis/examples.json](../analysis/examples.json) gives the keys. In the standard RDKit definitions, the N-substituted lactam nitrogen in the 2h7l reference receives a donor label despite having no hydrogen. Removing such nitrogen donor labels changes this pair's F1 from 1.000 to 0.923. The `features` check reproduces this sensitivity analysis.

## Figure 5. Protein-pocket conditioning

![Protein-pocket inputs and sampling](figures/figure_5.png)

[Full author PDF](figures/figure_5.pdf). Figure 5 uses the upper pocket-conditioning and sampling panel, rendered at 600 dpi. The full PDF also contains the blur-augmentation panel.

A fixed scalar gate weights pocket-density features during fine-tuning. The protein distance field guides clash correction during sampling. Stepwise protein-clearance projection is disabled in the reported protocol. The embedded configuration and [verified method parameters](verified_method_parameters.json) specify the settings.

## Figure 6. Conditioning-field comparison

![Shape retention at low fingerprint similarity](figures/figure_6.png)

Each field uses one checkpoint and 2,060 attempts, with ten attempts per pocket. A success must be valid, connected, pass the geometry checks, retain shape Tanimoto ≥ 0.80, and have Morgan Tanimoto ≤ 0.40. This experiment uses its own endpoint. The counts are 870 for CCTBX density, 15 for coordinate Gaussians, zero for element-weighted Gaussians, and two for the pharmacophore field.

## Supporting records

| File | Contents |
| --- | --- |
| [benchmark.csv](benchmark.csv) | The ordered 206 benchmark cases |
| [per_pocket.csv](per_pocket.csv) | Main results for every model–pocket pair |
| [verified_method_parameters.json](verified_method_parameters.json) | Density construction, feature assignment, losses, and other implementation settings |
| [diffusion_schedules.csv](diffusion_schedules.csv) | Diffusion schedules |
| [a6b12_sampling_manifest.json](a6b12_sampling_manifest.json) | Initial MorphED-Pocket sampling record |
| [coverage.csv](coverage.csv) | Changed-input evaluation coverage across the retained historical protocols |
| [provenance.json](provenance.json) | Primary checkpoint digest, result counts, and reference-code identifier |

The [data guide](../DATA.md#supporting-information-crosswalk) maps the manuscript's research-archive paths to the distributed files.
