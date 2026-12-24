"""Summarize completed Vina redocking on the changed ASBE-206 inputs."""

from pathlib import Path

import numpy as np
import pandas as pd


from tempfile import TemporaryDirectory

EXPECTED = Path(__file__).resolve().parent
EVALUATION = EXPECTED.parent / '04_evaluation'
DOCKING = EVALUATION / 'vina_changed_inputs'
PRIMARY = "protein_pocket_filtered"
MODELS = [
    PRIMARY, "ligand_only_clean", "ligand_only_blur_sigma_2", "ShEPhERD",
    "DiffSMol-SMG", "DiffSMol-PMG", "PhoreGen-CrossDock", "PhoreGen-ZINC",
    "TargetDiff", "DiffSBDD",
]


def main(HERE):
    slots = pd.read_csv(DOCKING / "per_candidate.csv.gz")
    keys = ["model", "row", "pocket"]
    assert len(slots) == 45100 and not slots.duplicated(keys + ["attempt"]).any()
    group_sizes = slots.groupby(keys).size()
    assert len(group_sizes) == 451 and group_sizes.eq(100).all()
    assert slots.score.notna().equals(slots.status.eq("docked"))
    manifest = pd.read_csv(EVALUATION / "source_selection/merge_manifest.csv.gz")
    changed = manifest.loc[manifest.input_version.eq("processed_release_20261219"), keys]
    assert set(group_sizes.index) == set(changed.itertuples(index=False, name=None))

    scored = slots.dropna(subset=["score"])
    pocket_mean = scored.groupby(["pocket", "model"]).score.mean().unstack()
    result = []
    pairs = []
    for model in MODELS:
        tested = slots.loc[slots.model.eq(model)]
        mean = pocket_mean[model].dropna()
        result.append(dict(
            model=model, changed_pockets=tested.pocket.nunique(),
            slots=len(tested), scoreable_slots=tested.score.notna().sum(),
            scored_pockets=len(mean), pocket_mean=mean.mean(),
        ))
        if model == PRIMARY:
            continue
        paired = pocket_mean[[PRIMARY, model]].dropna()
        delta = (paired[PRIMARY] - paired[model]).to_numpy()
        rng = np.random.default_rng(20261222)
        resamples = rng.integers(len(delta), size=(10000, len(delta)))
        low, high = np.quantile(delta[resamples].mean(axis=1), [.025, .975])
        pairs.append(dict(
            comparator=model, pockets=len(delta), a6b12_mean=paired[PRIMARY].mean(),
            comparator_mean=paired[model].mean(), delta=delta.mean(), ci_low=low,
            ci_high=high, a6b12_lower_pockets=(delta < 0).sum(),
        ))
    pd.DataFrame(result).to_csv(HERE / "docking_changed_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(HERE / "docking_paired_summary.csv", index=False)

    primary = slots.loc[slots.model.eq(PRIMARY)].copy()
    primary["pocket"] = primary.pocket.str.replace("/", "_", regex=False)
    structural = pd.read_csv(EVALUATION / "main_206x100/per_candidate.portable.csv.gz", usecols=[
        "model", "pocket", "attempt", "hop", "topology_hop",
    ])
    structural = structural.loc[structural.model.eq(PRIMARY)].drop(columns="model")
    primary = primary.merge(structural, on=["pocket", "attempt"], how="left", validate="one_to_one")
    assert primary[["hop", "topology_hop"]].notna().all().all()
    endpoint_rows = []
    for endpoint in ("hop", "topology_hop"):
        selected = primary.loc[primary[endpoint]]
        mean = selected.groupby("pocket").score.mean().dropna()
        endpoint_rows.append(dict(
            endpoint=endpoint, qualifying_slots=len(selected),
            scoreable_slots=selected.score.notna().sum(), scored_pockets=len(mean),
            pocket_mean=mean.mean(),
        ))
    pd.DataFrame(endpoint_rows).to_csv(HERE / "docking_a6b12_qualified.csv", index=False)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        main(Path(tmp))
        for f in Path(tmp).glob("docking_*.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(f), pd.read_csv(EXPECTED / f), rtol=0, atol=1e-12)
            print("PASS", f.name)
