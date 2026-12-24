from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shlex
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from edmodel2e.data import DEFAULT_GRID_EXTENT, _fit_centered_to_abs_affine


def _density_shape(path: Path) -> tuple[int, int, int]:
    arr = np.load(path, mmap_mode="r")
    if arr.ndim < 3:
        raise ValueError(f"Density array must have at least 3 dims: {path} shape={arr.shape}")
    return tuple(int(x) for x in arr.shape[-3:])


def _centered_to_abs_sdf(src: Path, dst: Path, grid_coords_path: Path, density_path: Path, grid_extent: float) -> int:
    affine, offset = _fit_centered_to_abs_affine(
        grid_coords=np.load(grid_coords_path).astype(np.float32),
        density_shape=_density_shape(density_path),
        grid_extent=float(grid_extent),
    )
    supplier = Chem.SDMolSupplier(str(src), removeHs=False, sanitize=False)
    writer = Chem.SDWriter(str(dst))
    count = 0
    try:
        for mol in supplier:
            if mol is None:
                continue
            conf = mol.GetConformer()
            for atom_idx in range(mol.GetNumAtoms()):
                p = conf.GetAtomPosition(atom_idx)
                xyz = np.asarray([[p.x, p.y, p.z]], dtype=np.float64)
                abs_xyz = (xyz @ affine.astype(np.float64) + offset.astype(np.float64))[0]
                conf.SetAtomPosition(atom_idx, tuple(float(v) for v in abs_xyz))
            writer.write(mol)
            count += 1
    finally:
        writer.close()
    return count


def _ligand_heavy_atom_com(ligand_path: Path) -> np.ndarray:
    supplier = Chem.SDMolSupplier(str(ligand_path), removeHs=False, sanitize=False)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        raise ValueError(f"Could not load true ligand for COM conversion: {ligand_path}")
    conf = mol.GetConformer()
    coords = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        coords.append((p.x, p.y, p.z))
    if not coords:
        raise ValueError(f"True ligand has no heavy atoms for COM conversion: {ligand_path}")
    return np.asarray(coords, dtype=np.float64).mean(axis=0)


def _ligand_centered_to_abs_sdf(src: Path, dst: Path, true_ligand: Path) -> int:
    ligand_com = _ligand_heavy_atom_com(true_ligand)
    supplier = Chem.SDMolSupplier(str(src), removeHs=False, sanitize=False)
    writer = Chem.SDWriter(str(dst))
    count = 0
    try:
        for mol in supplier:
            if mol is None:
                continue
            conf = mol.GetConformer()
            for atom_idx in range(mol.GetNumAtoms()):
                p = conf.GetAtomPosition(atom_idx)
                abs_xyz = np.asarray([p.x, p.y, p.z], dtype=np.float64) + ligand_com
                conf.SetAtomPosition(atom_idx, tuple(float(v) for v in abs_xyz))
            writer.write(mol)
            count += 1
    finally:
        writer.close()
    return count


def _read_atom_site_rows(cif_path: Path) -> tuple[list[str], list[list[str]]]:
    fields: list[str] = []
    rows: list[list[str]] = []
    in_loop = False
    atom_loop = False
    for raw in cif_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if atom_loop and rows and (line == "loop_" or line.startswith("_")):
            break
        if line == "loop_":
            in_loop = True
            atom_loop = False
            fields = []
            rows = []
            continue
        if in_loop and line.startswith("_atom_site."):
            atom_loop = True
            fields.append(line)
            continue
        if atom_loop:
            if line.startswith("_"):
                break
            rows.append(shlex.split(line))
    return fields, rows


def _cif_to_pdb(cif_path: Path, pdb_path: Path) -> int:
    fields, rows = _read_atom_site_rows(cif_path)
    idx = {field: i for i, field in enumerate(fields)}

    def get(row: list[str], key: str, default: str = "") -> str:
        col = idx.get("_atom_site." + key)
        if col is None or col >= len(row):
            return default
        value = row[col].strip("\"'")
        return default if value in {".", "?"} else value

    lines: list[str] = []
    serial = 1
    for row in rows:
        symbol = get(row, "type_symbol", "")
        atom_name = get(row, "auth_atom_id", "") or get(row, "label_atom_id", "") or symbol or "C"
        symbol = (symbol or atom_name[:1] or "C").strip().capitalize()
        if symbol.upper() in {"H", "D"}:
            continue
        try:
            x = float(get(row, "Cartn_x"))
            y = float(get(row, "Cartn_y"))
            z = float(get(row, "Cartn_z"))
        except Exception:
            continue
        group = get(row, "group_PDB", "ATOM").upper()
        record = "HETATM" if group == "HETATM" else "ATOM"
        resn = (get(row, "auth_comp_id", "") or get(row, "label_comp_id", "") or "UNK")[:3]
        chain = (get(row, "auth_asym_id", "") or get(row, "label_asym_id", "") or "A")[:1]
        seq_raw = get(row, "auth_seq_id", "") or get(row, "label_seq_id", "") or "1"
        try:
            resi = int(float(seq_raw))
        except Exception:
            resi = 1
        atom_name = atom_name[:4]
        atom_field = atom_name.rjust(4) if len(atom_name) < 4 else atom_name
        lines.append(
            f"{record:<6}{serial:5d} {atom_field:<4} {resn:>3} {chain:1}{resi:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {symbol:>2}\n"
        )
        serial += 1
    lines.append("END\n")
    pdb_path.write_text("".join(lines))
    return serial - 1


def _as_path(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _grid_coords_for_row(ligand_density: Path, true_ligand: Path) -> Path:
    density_grid = ligand_density.parent / "grid_coords.npy"
    if density_grid.exists():
        return density_grid
    source_grid = true_ligand.parent.parent / "ed_arrays" / "grid_coords.npy"
    if source_grid.exists():
        return source_grid
    raise FileNotFoundError(
        f"Missing grid_coords.npy next to density or source pocket: {density_grid} ; {source_grid}"
    )


def _sample_id_from_ligand_path(path: Path) -> str:
    if path.name == "ligand.sdf" and len(path.parents) >= 3:
        leaf_dir = path.parent.name
        pocket_dir = path.parent.parent.name
        protein_dir = path.parent.parent.parent.name
        if leaf_dir == "structures":
            return f"{protein_dir}_{pocket_dir}"
        return f"{protein_dir}_{pocket_dir}_{leaf_dir}"
    return path.stem


POSEBUSTERS_SHORT_COLUMNS = [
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

POSEBUSTERS_FAILURE_COLUMNS = [
    "mol_pred_loaded",
    "mol_true_loaded",
    "mol_cond_loaded",
    "sanitization",
    "inchi_convertible",
    "all_atoms_connected",
    "no_radicals",
    "bond_lengths",
    "bond_angles",
    "internal_steric_clash",
    "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness",
    "double_bond_flatness",
    "protein-ligand_maximum_distance",
    "minimum_distance_to_protein",
    "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors",
    "minimum_distance_to_waters",
    "volume_overlap_with_protein",
    "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors",
    "volume_overlap_with_waters",
]


def _as_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0.0)
    normalized = series.fillna(False).astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "1.0", "yes", "y"})


def _posebusters_bool_columns(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        c: _as_bool_series(df[c])
        for c in POSEBUSTERS_SHORT_COLUMNS
        if c in df.columns
    }


def _all_pass_column(df: pd.DataFrame) -> pd.Series:
    bool_cols = _posebusters_bool_columns(df)
    if not bool_cols:
        return pd.Series([False] * len(df), index=df.index)
    return pd.DataFrame(bool_cols, index=df.index).all(axis=1)


def _posebusters_worker(queue, config: str, max_workers: int, abs_sdf: str, true_ligand: str, pdb_path: str) -> None:
    try:
        from posebusters import PoseBusters

        buster = PoseBusters(config=config, max_workers=max_workers)
        df = buster.bust(
            mol_pred=abs_sdf,
            mol_true=true_ligand,
            mol_cond=pdb_path,
            full_report=True,
        )
        queue.put(("ok", df.to_json(orient="split")))
    except Exception:
        queue.put(("error", traceback.format_exc()))


def _run_posebusters_with_timeout(
    *,
    config: str,
    max_workers: int,
    abs_sdf: Path,
    true_ligand: Path,
    pdb_path: Path,
    timeout_sec: int,
) -> pd.DataFrame:
    if timeout_sec <= 0:
        from posebusters import PoseBusters

        buster = PoseBusters(config=config, max_workers=max_workers)
        return buster.bust(
            mol_pred=str(abs_sdf),
            mol_true=str(true_ligand),
            mol_cond=str(pdb_path),
            full_report=True,
        )

    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    proc = ctx.Process(
        target=_posebusters_worker,
        args=(queue, config, max_workers, str(abs_sdf), str(true_ligand), str(pdb_path)),
    )
    proc.start()
    proc.join(timeout_sec)
    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise TimeoutError(f"PoseBusters timed out after {timeout_sec}s for {abs_sdf}")
    if queue.empty():
        raise RuntimeError(f"PoseBusters worker exited without a result for {abs_sdf}")
    status, payload = queue.get()
    if status != "ok":
        raise RuntimeError(payload)
    return pd.read_json(payload, orient="split")


def _failed_posebusters_frame(mol_count: int, error: str) -> pd.DataFrame:
    n = max(int(mol_count), 1)
    row = {c: False for c in POSEBUSTERS_FAILURE_COLUMNS}
    row["posebusters_error"] = error
    return pd.DataFrame([row.copy() for _ in range(n)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--config", default="redock")
    parser.add_argument("--grid-extent", type=float, default=DEFAULT_GRID_EXTENT)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--max-workers", type=int, default=0)
    parser.add_argument("--per-item-timeout-sec", type=int, default=0)
    parser.add_argument(
        "--plot-waterfall",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write PoseBusters waterfall PNG/CSV next to all_results.csv after evaluation.",
    )
    parser.add_argument(
        "--waterfall-mode",
        choices=("redock", "protein_geometry", "core"),
        default="redock",
        help="Check ordering used by the waterfall plot. core shows only the main geometry/protein gates.",
    )
    parser.add_argument("--waterfall-title", default=None, help="Optional title for the waterfall plot.")
    parser.add_argument("--waterfall-png", default=None, help="Optional output path for the waterfall PNG.")
    parser.add_argument("--waterfall-csv", default=None, help="Optional output path for the waterfall CSV.")
    parser.add_argument(
        "--coord-mode",
        choices=("grid_centered", "ligand_centered"),
        default="grid_centered",
        help=(
            "How generated SDF coordinates are converted back to absolute coordinates. "
            "Use ligand_centered for historical test_generate_protein.py outputs centered on the true ligand COM."
        ),
    )
    args = parser.parse_args()

    test_dir = Path(args.test_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else test_dir / "posebusters"
    abs_dir = out_dir / "generated_abs_cache"
    pdb_dir = out_dir / "pdb_cache"
    raw_dir = out_dir / "raw"
    for path in (out_dir, abs_dir, pdb_dir, raw_dir):
        path.mkdir(parents=True, exist_ok=True)

    rows = []
    with (test_dir / "summary.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if args.max_items is not None and len(rows) >= int(args.max_items):
                break
    if args.sample_id:
        wanted_ids = {str(value) for value in args.sample_id}
        rows = [
            row
            for row in rows
            if str(row.get("sample_id")) in wanted_ids
        ]

    frames: list[pd.DataFrame] = []
    conversion_rows: list[dict[str, object]] = []

    seen_ids: set[str] = set()
    duplicate_summary_ids = len({str(row.get("sample_id", "")) for row in rows}) != len(rows)

    for row_idx, row in enumerate(rows):
        original_sample_id = str(row["sample_id"])
        ligand_density = Path(row.get("ligand_cctbx_path") or row["cctbx_path"])
        true_ligand = Path(row["sdf_path"])
        expected_mol_count = int(row.get("expected_num_mols_per_item") or row.get("num_selected") or 1)
        sample_id = _sample_id_from_ligand_path(true_ligand) if duplicate_summary_ids else original_sample_id
        if sample_id in seen_ids:
            sample_id = f"{sample_id}_{row_idx:04d}"
        seen_ids.add(sample_id)
        grid_coords = _grid_coords_for_row(ligand_density, true_ligand) if args.coord_mode == "grid_centered" else None
        pocket_cif = true_ligand.parent / "pocket.cif"
        pred_sdf = _as_path(Path.cwd(), row["generated_sdf"])
        if not pred_sdf.exists():
            pred_sdf = test_dir / "sdf" / f"{original_sample_id}.sdf"

        abs_sdf = abs_dir / f"{sample_id}.sdf"
        pdb_path = pdb_dir / f"{sample_id}.pdb"
        conversion_error = None
        try:
            if args.coord_mode == "grid_centered":
                mol_count = _centered_to_abs_sdf(
                    src=pred_sdf,
                    dst=abs_sdf,
                    grid_coords_path=grid_coords,
                    density_path=ligand_density,
                    grid_extent=float(args.grid_extent),
                )
            else:
                mol_count = _ligand_centered_to_abs_sdf(
                    src=pred_sdf,
                    dst=abs_sdf,
                    true_ligand=true_ligand,
                )
            atom_count = _cif_to_pdb(pocket_cif, pdb_path)
        except Exception as exc:
            mol_count = max(int(expected_mol_count), 1)
            atom_count = 0
            conversion_error = str(exc)
        conversion_rows.append(
            {
                "sample_id": sample_id,
                "original_sample_id": original_sample_id,
                "coord_mode": args.coord_mode,
                "generated_sdf": str(pred_sdf),
                "generated_sdf_abs": str(abs_sdf),
                "true_ligand": str(true_ligand),
                "pocket_cif": str(pocket_cif),
                "pocket_pdb": str(pdb_path),
                "num_generated_mols": mol_count,
                "num_protein_atoms": atom_count,
                "conversion_error": conversion_error,
            }
        )

        if conversion_error is not None:
            df = _failed_posebusters_frame(mol_count, conversion_error)
        else:
            try:
                df = _run_posebusters_with_timeout(
                    config=args.config,
                    max_workers=args.max_workers,
                    abs_sdf=abs_sdf,
                    true_ligand=true_ligand,
                    pdb_path=pdb_path,
                    timeout_sec=int(args.per_item_timeout_sec),
                )
            except Exception as exc:
                df = _failed_posebusters_frame(mol_count, str(exc))
            missing_count = max(int(expected_mol_count) - int(len(df)), 0)
            if missing_count:
                missing_df = _failed_posebusters_frame(
                    missing_count,
                    f"Missing {missing_count} expected generated molecule(s); expected {expected_mol_count}, got {len(df)}",
                )
                df = pd.concat([df, missing_df], ignore_index=True)
        df.insert(0, "sample_id", sample_id)
        df.insert(1, "original_sample_id", original_sample_id)
        df.insert(2, "generated_sdf_abs", str(abs_sdf))
        df.insert(3, "true_ligand", str(true_ligand))
        df.insert(4, "pocket_pdb", str(pdb_path))
        df.to_csv(raw_dir / f"{sample_id}.csv", index=False)
        frames.append(df)

    all_results = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not all_results.empty:
        all_results["all_pass"] = _all_pass_column(all_results)
    all_results_csv = out_dir / "all_results.csv"
    all_results.to_csv(all_results_csv, index=False)
    pd.DataFrame(conversion_rows).to_csv(out_dir / "inputs.csv", index=False)

    summary = {
        "test_dir": str(test_dir),
        "config": args.config,
        "coord_mode": args.coord_mode,
        "num_items": len(rows),
        "num_molecules": int(len(all_results)),
        "all_pass": int(all_results["all_pass"].sum()) if "all_pass" in all_results else 0,
        "all_pass_rate": float(all_results["all_pass"].mean()) if "all_pass" in all_results and len(all_results) else 0.0,
    }
    if not all_results.empty:
        bool_cols = _posebusters_bool_columns(all_results)
        summary["boolean_pass_rates"] = {c: float(values.mean()) for c, values in bool_cols.items()}
        summary["boolean_fail_counts"] = {c: int((~values).sum()) for c, values in bool_cols.items()}
    if bool(args.plot_waterfall) and not all_results.empty:
        try:
            from plot_posebusters_waterfall import write_posebusters_waterfall

            waterfall_title = args.waterfall_title or f"PoseBusters Waterfall ({args.config}, {args.coord_mode})"
            waterfall_png, waterfall_csv = write_posebusters_waterfall(
                csv_path=all_results_csv,
                out_png=Path(args.waterfall_png) if args.waterfall_png else None,
                out_csv=Path(args.waterfall_csv) if args.waterfall_csv else None,
                title=str(waterfall_title),
                mode=str(args.waterfall_mode),
            )
            summary["waterfall_png"] = str(waterfall_png)
            summary["waterfall_csv"] = str(waterfall_csv)
            summary["waterfall_mode"] = str(args.waterfall_mode)
        except Exception:
            summary["waterfall_error"] = traceback.format_exc()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
