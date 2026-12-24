from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


POSEBUSTERS_CHECK_ORDER = [
    "mol_pred_loaded",
    "mol_true_loaded",
    "mol_cond_loaded",
    "sanitization",
    "inchi_convertible",
    "all_atoms_connected",
    "no_radicals",
    "molecular_formula",
    "molecular_bonds",
    "double_bond_stereochemistry",
    "tetrahedral_chirality",
    "bond_lengths",
    "bond_angles",
    "internal_steric_clash",
    "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness",
    "double_bond_flatness",
    "internal_energy",
    "protein-ligand_maximum_distance",
    "minimum_distance_to_protein",
    "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors",
    "minimum_distance_to_waters",
    "volume_overlap_with_protein",
    "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors",
    "volume_overlap_with_waters",
    "rmsd_≤_2å",
]

PROTEIN_GEOMETRY_CHECK_ORDER = [
    "mol_pred_loaded",
    "mol_cond_loaded",
    "sanitization",
    "inchi_convertible",
    "all_atoms_connected",
    "protein-ligand_maximum_distance",
    "minimum_distance_to_protein",
    "volume_overlap_with_protein",
]

CORE_CHECK_ORDER = [
    "all_atoms_connected",
    "bond_lengths",
    "bond_angles",
    "internal_steric_clash",
    "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness",
    "double_bond_flatness",
    "minimum_distance_to_protein",
    "volume_overlap_with_protein",
]


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0.0)
    normalized = series.fillna(False).astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "1.0", "yes", "y"})


def _short_label(name: str) -> str:
    return (
        name.replace("protein-ligand_", "pl_")
        .replace("minimum_distance_to_", "min_dist_")
        .replace("volume_overlap_with_", "vol_overlap_")
        .replace("non-aromatic_ring_non-flatness", "non_arom_nonflat")
        .replace("double_bond_stereochemistry", "dbl_bond_stereo")
        .replace("tetrahedral_chirality", "tet_chiral")
        .replace("internal_steric_clash", "internal_clash")
        .replace("aromatic_ring_flatness", "arom_flat")
        .replace("double_bond_flatness", "dbl_bond_flat")
        .replace("molecular_", "mol_")
        .replace("_", "\n")
    )


def _pretty_label(name: str) -> str:
    labels = {
        "all_atoms_connected": "Molecular\nconnectivity",
        "bond_lengths": "Bond\nlengths",
        "bond_angles": "Bond\nangles",
        "internal_steric_clash": "Internal\nclashes",
        "aromatic_ring_flatness": "Aromatic ring\nflatness",
        "non-aromatic_ring_non-flatness": "Non-aromatic\nring shape",
        "double_bond_flatness": "Double-bond\nflatness",
        "minimum_distance_to_protein": "Protein-ligand\ndistance",
        "volume_overlap_with_protein": "Protein volume\noverlap",
    }
    return labels.get(name, name.replace("_", " ").replace("-", " ").title())


def _check_order_for_mode(mode: str) -> list[str]:
    if mode == "protein_geometry":
        return PROTEIN_GEOMETRY_CHECK_ORDER
    if mode == "core":
        return CORE_CHECK_ORDER
    return POSEBUSTERS_CHECK_ORDER


def write_posebusters_waterfall(
    *,
    csv_path: Path,
    out_png: Path | None = None,
    out_csv: Path | None = None,
    title: str = "PoseBusters Waterfall",
    mode: str = "redock",
) -> tuple[Path, Path]:
    csv_path = Path(csv_path).resolve()
    out_png = Path(out_png).resolve() if out_png else csv_path.with_name("posebusters_waterfall.png")
    out_csv = Path(out_csv).resolve() if out_csv else csv_path.with_name("posebusters_waterfall.csv")

    df = pd.read_csv(csv_path)
    check_order = _check_order_for_mode(mode)
    checks = [c for c in check_order if c in df.columns]
    if not checks:
        raise ValueError(f"No PoseBusters check columns found in {csv_path}")

    remaining = pd.Series([True] * len(df), index=df.index)
    rows = []
    rows.append(
        {
            "step": "start",
            "check": "start",
            "remaining": int(remaining.sum()),
            "new_fail": 0,
            "step_pass_rate": 1.0,
            "cumulative_pass_rate": 1.0,
        }
    )
    for check in checks:
        check_pass = _as_bool(df[check])
        new_fail_mask = remaining & (~check_pass)
        new_fail = int(new_fail_mask.sum())
        remaining = remaining & check_pass
        rem_count = int(remaining.sum())
        rows.append(
            {
                "step": check,
                "check": check,
                "remaining": rem_count,
                "new_fail": new_fail,
                "step_pass_rate": float(check_pass.mean()),
                "cumulative_pass_rate": float(rem_count / max(len(df), 1)),
            }
        )

    water = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    water.to_csv(out_csv, index=False)

    plot_df = water.iloc[1:].copy()
    if mode == "core":
        _write_core_waterfall(plot_df=plot_df, total=len(df), out_png=out_png, title=title)
        return out_png, out_csv

    x = list(range(len(plot_df)))
    labels = [_short_label(v) for v in plot_df["check"]]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(max(14, len(plot_df) * 0.55), 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]},
    )
    fig.suptitle(title, fontsize=15, fontweight="bold")

    ax1.plot(x, plot_df["remaining"], color="#1f4e79", linewidth=2.5, marker="o", markersize=4)
    ax1.fill_between(x, plot_df["remaining"], color="#7fb3d5", alpha=0.28)
    ax1.set_ylabel("Cumulative pass count")
    ax1.set_ylim(0, len(df) * 1.08)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.text(
        0.99,
        0.92,
        f"final pass: {int(plot_df['remaining'].iloc[-1])}/{len(df)} ({plot_df['cumulative_pass_rate'].iloc[-1] * 100:.2f}%)",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.9},
    )

    colors = ["#b94e48" if v > 0 else "#c9d6df" for v in plot_df["new_fail"]]
    ax2.bar(x, plot_df["new_fail"], color=colors, width=0.82)
    ax2.set_ylabel("New failures")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=65, ha="right", fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)

    return out_png, out_csv


def _write_core_waterfall(*, plot_df: pd.DataFrame, total: int, out_png: Path, title: str) -> None:
    plot_df = plot_df.copy().set_index("check")
    gate_groups = [
        ("Connectivity", ["all_atoms_connected"]),
        ("Bond\ngeometry", ["bond_lengths", "bond_angles"]),
        ("Internal\nclashes", ["internal_steric_clash"]),
        (
            "Ring &\nplanarity",
            ["aromatic_ring_flatness", "non-aromatic_ring_non-flatness", "double_bond_flatness"],
        ),
        ("Protein\ndistance", ["minimum_distance_to_protein", "volume_overlap_with_protein"]),
    ]

    labels = ["Start"]
    remaining = [total]
    losses = [0]
    current_remaining = total
    for label, checks in gate_groups:
        present = [check for check in checks if check in plot_df.index]
        if not present:
            continue
        group_loss = int(plot_df.loc[present, "new_fail"].sum())
        current_remaining -= group_loss
        labels.append(label)
        remaining.append(current_remaining)
        losses.append(group_loss)
    labels.append("Final")
    remaining.append(current_remaining)
    losses.append(0)

    rates = [value / max(total, 1) * 100 for value in remaining]
    final_pass = remaining[-1]
    final_rate = rates[-1]
    x = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(12.8, 6.8), facecolor="#FAFBFC")
    ax.set_facecolor("#FAFBFC")
    axis_floor = 0.0
    ax.axhspan(75, 100, color="#DCEFEA", alpha=0.38, zorder=0)
    ax.fill_between(x, rates, axis_floor, color="#79B9AE", alpha=0.16)
    ax.plot(x, rates, color="#176B63", linewidth=3.0, marker="o", markersize=8, zorder=3)
    ax.scatter([x[0]], [rates[0]], s=115, color="#17324D", edgecolor="white", linewidth=1.5, zorder=4)
    ax.scatter([x[-1]], [rates[-1]], s=155, color="#16857A", edgecolor="white", linewidth=1.8, zorder=4)

    for i in range(1, len(labels) - 1):
        ax.annotate(
            f"-{losses[i]:,}",
            xy=(i, rates[i]),
            xytext=(0, 15),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#B04B40",
        )

    ax.annotate(
        f"{final_rate:.2f}%\n{final_pass:,} / {total:,} passed",
        xy=(x[-1], rates[-1]),
        xytext=(-8, -42),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=13,
        linespacing=1.35,
        fontweight="bold",
        color="#126E66",
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "white", "edgecolor": "#9CCDC5", "linewidth": 1.2},
    )

    ax.axhline(75, color="#8FBDB5", linestyle=(0, (4, 4)), linewidth=1.0, zorder=0)
    ax.text(x[-1] + 0.12, 75, "75%", va="center", fontsize=9, color="#658B84")
    ax.set_ylim(axis_floor, 105.0)
    ax.set_xlim(-0.25, len(labels) - 0.65)
    ax.set_title(title, loc="left", fontsize=18, fontweight="bold", color="#17212B", pad=30)
    ax.text(
        0,
        1.025,
        "Cumulative PoseBusters pass rate across key validation gates",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        color="#66717E",
    )
    ax.set_ylabel("Cumulative pass rate", fontsize=11, color="#46515D", labelpad=10)
    ax.set_yticks([0, 20, 40, 60, 75, 80, 100])
    ax.set_yticklabels([f"{tick}%" for tick in [0, 20, 40, 60, 75, 80, 100]])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, color="#394550", linespacing=1.2)
    ax.grid(axis="y", color="#DDE2E7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B7C0C9")
    ax.spines["bottom"].set_color("#B7C0C9")
    ax.tick_params(axis="x", length=0, pad=12)
    ax.tick_params(axis="y", colors="#66717E")
    fig.tight_layout(rect=(0.035, 0.055, 0.98, 0.94))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="PoseBusters all_results.csv")
    parser.add_argument("--out-png", default=None)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--title", default="PoseBusters Waterfall")
    parser.add_argument("--mode", choices=["redock", "protein_geometry", "core"], default="redock")
    args = parser.parse_args()

    out_png, out_csv = write_posebusters_waterfall(
        csv_path=Path(args.csv),
        out_png=Path(args.out_png) if args.out_png else None,
        out_csv=Path(args.out_csv) if args.out_csv else None,
        title=str(args.title),
        mode=str(args.mode),
    )

    print(f"wrote {out_png}")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
