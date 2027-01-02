# Figures and supporting tables

These figures and tables accompany *MorphED: Scaffold Hopping Guided by Calculated Electron Density and Coordinate-Only Pocket Conditioning* (JCIM submission). The [figure manifest](figures/manifest.json) records file sizes and SHA-256 digests for every displayed asset. Main aggregate metrics are verified in [summary/expected.csv](../summary/expected.csv) and [per_pocket.csv](per_pocket.csv).

## Main figures

- **Figure 1** ([PNG](figures/figure_1.png), [PDF](figures/figure_1.pdf)): MorphED framework for electron-density-guided scaffold hopping and decoupled coordinate-only pocket conditioning.
- **Figure 2** ([PNG](figures/figure_2.png)): Scaffold-hop (37.64%, 191/206 pockets) and ring–linker topology-hop (23.25%, 186/206 pockets) yields and within-pocket distinct alternative curves (147 pockets ≥ 10 unique molecules; 129 pockets ≥ 10 distinct scaffolds).
- **Figure 3** ([PNG](figures/figure_3.png)): Shared-scale logarithmic hexbin distributions of shape Tanimoto vs pharmacophore F1 across all nine primary 3D protocols (20,600 attempts each).
- **Figure 4** ([PNG](figures/figure_4.png)): Three verified 19/19-PoseBusters-valid topology-changing MorphED-Pocket candidates (`2h7l_pocket_1` att 45, `3nxo_pocket_0` att 90, `2zec_pocket_0` att 92; metadata in [figure4_verified_examples.json](v3_tables/figure4_verified_examples.json)).
- **Figure 5** ([PNG](figures/figure_5.png)): Complete 19-check PoseBusters `dock_fast` cumulative waterfall and marginal summaries across all 206 pockets (MorphED-Pocket 80.64% All-19, 96.83% min. protein distance; 95.69% All-19 among qualifying hops).
- **Figure 6** ([PNG](figures/figure_6.png)): Controlled 206-pocket (5 × 2, 2,060 attempts per arm) architectural and guidance ablation separating coordinate-only pocket conditioning from sampling guidance ([ablation_206x10_master_summary.csv](v3_tables/ablation_206x10_master_summary.csv)).
- **Figure 7** ([PNG](figures/figure_7.png)): Full AutoDock Vina redocking across all 206 pockets (pocket mean −9.26 kcal/mol; paired ΔVina forest plot; best qualifying hop matching/surpassing redocked native references in 163/191 pockets, 85.3%).

## Supporting Information figures and TOC graphic

- **Figure S1** ([PNG](figures/figure_s1.png)): MorphED-Ligand pretraining forward diffusion and training objective.
- **Figure S2** ([PNG](figures/figure_s2.png)): Per-check 19-check PoseBusters `dock_fast` diagnostic heatmap across all ten protocols + qualifying MorphED-Pocket hops.
- **Figure S3** ([PNG](figures/figure_s3.png)): In-situ AutoDock Vina `score_only`/local BFGS minimization energetics, full redocking ligand efficiency (LE = 0.342), and binding-site sequence-identity (<40%, 40–60%, ≥60%) & ASB-E/DUD-E generalization.
- **Figure S4** ([PNG](figures/figure_s4.png)): Per-sample multi-scale Gaussian blur augmentation for MorphED-Blur.
- **TOC Graphic** ([PNG](figures/toc_graphic.png)): Table of Contents graphic.

## V3 supporting tables (`paper/v3_tables/`)

| File | Contents |
| --- | --- |
| [ablation_206x10_master_summary.csv](v3_tables/ablation_206x10_master_summary.csv) | All 10 arms of the controlled 206 × 10 architectural & guidance ablation (Table 2 & Table S6) |
| [insitu_vina_summary.csv](v3_tables/insitu_vina_summary.csv) | In-situ AutoDock Vina `score_only`, local minimize, and heavy-atom RMSD summary (Table S7e) |
| [nheavy_and_le_all9.csv](v3_tables/nheavy_and_le_all9.csv) | Heavy-atom counts and full Vina ligand efficiency across all nine primary protocols (Table S7d) |
| [protein_homology_nw_3bins.csv](v3_tables/protein_homology_nw_3bins.csv) | Global Needleman–Wunsch binding-site sequence-identity stratification (Table S2c) |
| [morphed_pocket_v3_per_pocket.csv](v3_tables/morphed_pocket_v3_per_pocket.csv) | Per-pocket MorphED-Pocket V3 summary across all 206 complexes |
| [figure4_verified_examples.json](v3_tables/figure4_verified_examples.json) | Exact verified metrics and SMILES for the three Figure 4 candidates (Table S5b) |
| [manuscript_master_stats.json](v3_tables/manuscript_master_stats.json) | Complete machine-readable V3 benchmark statistics and 95% pocket-bootstrap CIs |
