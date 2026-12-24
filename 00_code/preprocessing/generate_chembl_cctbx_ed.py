#!/usr/bin/env python3
"""
为ChEMBL分子生成CCTBX电子密度

功能：
1. 读取ChEMBL构象（ligand.sdf）
2. 计算配体中心
3. 生成CCTBX电子密度（48x48x48）
4. 保存metadata.json和cctbx_ED.npy
5. 支持多进程并行和断点续传

使用方法：
    python generate_chembl_cctbx_ed.py \
        --input 01_data/chembl \
        --resolution 2.0 \
        --b-factor 15.0 \
        --mask-radius 2.5 \
        --n-jobs 32 \
        --skip-existing
"""

import os
import sys
import numpy as np
import logging
import argparse
import json
import tempfile
from pathlib import Path
from typing import Optional, Tuple
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from rdkit import Chem
from rdkit import RDLogger

# 抑制RDKit警告
RDLogger.DisableLog('rdApp.*')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """原子替换保存，避免覆盖共享的软/硬链接目标。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".npy",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
    try:
        np.save(tmp_path, array)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def calculate_ligand_center(sdf_path: str) -> Tuple[Optional[np.ndarray], Optional[int], Optional[str]]:
    """
    从SDF文件计算配体中心

    Args:
        sdf_path: SDF文件路径

    Returns:
        (ligand_center, n_heavy_atoms, smiles) 或 (None, None, None)
    """
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mol = suppl[0]

        if mol is None:
            return None, None, None

        # 计算中心时去除氢原子
        mol_no_h = Chem.RemoveHs(mol, sanitize=False)

        # 获取坐标（不含氢）
        conf = mol_no_h.GetConformer()
        coords = []
        for i in range(mol_no_h.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            coords.append([pos.x, pos.y, pos.z])

        coords = np.array(coords)
        ligand_center = coords.mean(axis=0)
        n_heavy_atoms = mol_no_h.GetNumHeavyAtoms()

        # 获取SMILES
        try:
            smiles = Chem.MolToSmiles(mol_no_h)
        except:
            smiles = None

        return ligand_center, n_heavy_atoms, smiles

    except Exception as e:
        logger.error(f"Failed to read SDF {sdf_path}: {e}")
        return None, None, None


def create_artificial_cell(cif_model, padding=15.0):
    """为没有晶胞的结构创建人工晶胞"""
    from cctbx import crystal

    hierarchy = cif_model.get_hierarchy()
    atoms = hierarchy.atoms()

    if atoms.size() == 0:
        raise ValueError("No atoms in model")

    valid_coords = []
    valid_atoms = []
    for atom in atoms:
        element = atom.element.strip().upper()
        if element != 'X' and element != '':
            valid_coords.append(atom.xyz)
            valid_atoms.append(atom)

    if len(valid_coords) == 0:
        raise ValueError("No valid atoms")

    coords_array = np.array(valid_coords)
    min_coords = coords_array.min(axis=0)
    max_coords = coords_array.max(axis=0)

    size = max_coords - min_coords
    max_size = max(size) + 2 * padding
    cell_size = max_size

    unit_cell_params = (cell_size, cell_size, cell_size, 90, 90, 90)

    crystal_sym = crystal.symmetry(
        unit_cell=unit_cell_params,
        space_group_symbol="P1"
    )

    cell_center = np.array([cell_size / 2.0] * 3)
    mol_center = (min_coords + max_coords) / 2.0
    shift = cell_center - mol_center

    new_coords = coords_array + shift
    for i, atom in enumerate(valid_atoms):
        atom.set_xyz(tuple(new_coords[i]))

    cif_model.set_crystal_symmetry(crystal_sym)

    return cif_model


def calculate_fcalc(cif_model, voxpoints: np.ndarray, resolution: float = 2.0) -> np.ndarray:
    """
    使用cctbx计算电子密度
    """
    # 获取X射线结构
    xrs = cif_model.get_xray_structure()

    if xrs is None:
        raise ValueError("Failed to get xray_structure")

    # 计算结构因子
    fcalc = xrs.structure_factors(d_min=resolution).f_calc()

    # FFT生成电子密度图
    fft_map = fcalc.fft_map(resolution_factor=0.25)
    fft_map.apply_volume_scaling()
    real_map = fft_map.real_map_unpadded()

    # 获取晶胞参数
    uc = fft_map.crystal_symmetry().unit_cell()

    # 在网格点上采样
    densities = []
    for point in voxpoints:
        frac = uc.fractionalize(tuple(point))
        frac = tuple(f % 1.0 for f in frac)
        density = real_map.value_at_closest_grid_point(frac)
        densities.append(density)

    densities = np.array(densities)
    densities = np.where(densities < 0, 0, densities)

    return densities


def calculate_cctbx_ed(sdf_path: str, ligand_center: np.ndarray,
                       resolution: float = 2.0, b_factor: float = 15.0,
                       mask_radius: float = 2.5) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    从SDF文件计算cctbx电子密度

    Args:
        sdf_path: SDF文件路径
        ligand_center: 配体中心坐标
        resolution: 分辨率（Å）
        b_factor: 温度因子（Å²）
        mask_radius: 原子mask半径（Å）

    Returns:
        (ed_array, grid_coords) 或 None
        - ed_array: [48, 48, 48] 电子密度
        - grid_coords: [110592, 3] 网格坐标
    """
    try:
        from iotbx.pdb import input as pdb_input
        from mmtbx.model import manager

        # 读取SDF
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mol = suppl[0]

        if mol is None:
            raise ValueError("Failed to read SDF")

        # 去除氢原子
        mol = Chem.RemoveHs(mol, sanitize=False)

        # 平移分子到指定中心
        conf = mol.GetConformer()
        sdf_coords = []
        for i in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            sdf_coords.append([pos.x, pos.y, pos.z])

        sdf_coords = np.array(sdf_coords)
        sdf_center = sdf_coords.mean(axis=0)
        shift = ligand_center - sdf_center

        for i in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            new_pos = [pos.x + shift[0], pos.y + shift[1], pos.z + shift[2]]
            conf.SetAtomPosition(i, new_pos)

        # 转换为临时PDB文件（使用指定的B-factor）
        with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tmp:
            tmp_pdb = tmp.name
            conf = mol.GetConformer()
            tmp.write("HEADER    LIGAND\n")
            for i, atom in enumerate(mol.GetAtoms()):
                element = atom.GetSymbol()
                pos = conf.GetAtomPosition(i)
                line = f"HETATM{i+1:5d}  {element:2s}  LIG A   1    {pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00{b_factor:6.2f}          {element:>2s}\n"
                tmp.write(line)
            tmp.write("END\n")

        # 使用cctbx读取PDB
        pdb_inp = pdb_input(file_name=tmp_pdb)
        cif_model = manager(model_input=pdb_inp)

        # 获取原始坐标
        hierarchy = cif_model.get_hierarchy()
        atoms = hierarchy.atoms()
        original_coords = np.array([atom.xyz for atom in atoms])

        # 创建人工晶胞
        cif_model = create_artificial_cell(cif_model, padding=15.0)

        # 获取平移后的坐标
        new_atoms = cif_model.get_hierarchy().atoms()
        new_coords = np.array([atom.xyz for atom in new_atoms])

        # 计算坐标偏移
        coord_shift = new_coords[0] - original_coords[0]

        # 生成网格坐标（与ed_calculator.py的generate_grid()方法一致）
        grid_size = 12.0
        spacing = 0.5
        n = int(grid_size * 2 / spacing)

        # 生成相对坐标范围（体素角点）
        x_range = np.linspace(-grid_size, grid_size - spacing, n)
        y_range = np.linspace(-grid_size, grid_size - spacing, n)
        z_range = np.linspace(-grid_size, grid_size - spacing, n)

        X, Y, Z = np.meshgrid(x_range, y_range, z_range, indexing='ij')

        # 偏移到体素中心（与ed_calculator.py一致）
        X = X + spacing / 2
        Y = Y + spacing / 2
        Z = Z + spacing / 2

        # 保存相对坐标（体素中心，用于返回）
        grid_coords_relative = np.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=1)

        # 转换为绝对坐标（用于计算电子密度）
        X_abs = X + ligand_center[0]
        Y_abs = Y + ligand_center[1]
        Z_abs = Z + ligand_center[2]

        grid_coords_abs = np.stack([X_abs.flatten(), Y_abs.flatten(), Z_abs.flatten()], axis=1)

        # 应用坐标偏移（晶胞坐标）
        grid_coords_cell = grid_coords_abs + coord_shift

        # 计算电子密度
        densities = calculate_fcalc(cif_model, grid_coords_cell, resolution)

        ed_array = densities.reshape((48, 48, 48))

        # 后处理: 原子mask
        ligand_coords_box = (sdf_coords - ligand_center + grid_size) / spacing

        D, H, W = ed_array.shape
        Z, Y, X = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing='ij')
        grid_indices = np.stack([Z, Y, X], axis=-1)

        mask_radius_grids = mask_radius / spacing
        mask = np.zeros((D, H, W), dtype=bool)
        for atom_coord in ligand_coords_box:
            dist = np.linalg.norm(grid_indices - atom_coord, axis=-1)
            mask |= (dist <= mask_radius_grids)

        ed_array[~mask] = 0.0

        os.remove(tmp_pdb)

        # 返回电子密度和相对坐标网格
        return ed_array, grid_coords_relative

    except Exception as e:
        logger.error(f"cctbx计算失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None


def process_single_sample(args):
    """
    处理单个ChEMBL样本

    Args:
        args: (sample_dir, resolution, b_factor, mask_radius, skip_existing)

    Returns:
        dict: 处理结果
    """
    sample_dir, resolution, b_factor, mask_radius, skip_existing = args
    sample_dir = Path(sample_dir)
    chembl_id = sample_dir.name

    result = {
        'chembl_id': chembl_id,
        'status': 'pending',
        'error': None
    }

    try:
        # 检查是否跳过已存在的文件
        if skip_existing:
            ed_dir = sample_dir / "ed_arrays"
            cctbx_ed_file = ed_dir / "cctbx_ED.npy"
            metadata_file = sample_dir / "metadata.json"
            if cctbx_ed_file.exists() and metadata_file.exists():
                result['status'] = 'skipped'
                return result

        # 读取SDF
        sdf_path = sample_dir / "ligand.sdf"
        if not sdf_path.exists():
            result['status'] = 'skipped'
            result['error'] = 'No ligand.sdf'
            return result

        # 计算配体中心
        ligand_center, n_heavy_atoms, smiles = calculate_ligand_center(str(sdf_path))
        if ligand_center is None:
            result['status'] = 'failed'
            result['error'] = 'Failed to calculate ligand center'
            return result

        # 计算cctbx电子密度
        result_tuple = calculate_cctbx_ed(
            str(sdf_path),
            ligand_center,
            resolution=resolution,
            b_factor=b_factor,
            mask_radius=mask_radius
        )

        if result_tuple is None:
            result['status'] = 'failed'
            result['error'] = 'cctbx calculation failed'
            return result

        cctbx_ed, grid_coords = result_tuple

        # 提取配体坐标和原子类型（保留氢原子）
        # 原子类型映射（与hqfgen/utils/label_generator.py一致）
        ATOM_TYPE_MAP = {
            'H': 0,      # 氢
            'C': 1,      # 碳
            'N': 2,      # 氮
            'O': 3,      # 氧
            'S': 4,      # 硫
            'P': 5,      # 磷
            'F': 6,      # 氟
        }

        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mol = suppl[0]
        # 保留所有原子（包括氢）

        conf = mol.GetConformer()
        ligand_coords_abs = []
        ligand_atom_types = []

        for i in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            ligand_coords_abs.append([pos.x, pos.y, pos.z])

            # 获取元素符号并编码
            element = mol.GetAtomWithIdx(i).GetSymbol()
            if element in ATOM_TYPE_MAP:
                atom_type = ATOM_TYPE_MAP[element]
            else:
                atom_type = 7  # Other
            ligand_atom_types.append(atom_type)

        ligand_coords_abs = np.array(ligand_coords_abs, dtype=np.float32)
        ligand_atom_types = np.array(ligand_atom_types, dtype=np.int64)

        # 转换为相对坐标+24偏移（符合训练数据格式）
        # 公式: coords = real_coord - ligand_center + 24
        ligand_coords = ligand_coords_abs - ligand_center + 24.0

        # 转换为float16以节省空间（与edbench格式一致）
        ligand_coords = ligand_coords.astype(np.float16)

        # 创建输出目录
        ed_dir = sample_dir / "ed_arrays"
        ed_dir.mkdir(parents=True, exist_ok=True)

        struct_dir = sample_dir / "structures"
        struct_dir.mkdir(parents=True, exist_ok=True)

        # 保存所有电子密度相关文件
        atomic_save_npy(ed_dir / "cctbx_ED.npy", cctbx_ed.astype(np.float16))
        atomic_save_npy(ed_dir / "grid_coords.npy", grid_coords.astype(np.float16))
        atomic_save_npy(ed_dir / "ligand_coords.npy", ligand_coords)
        atomic_save_npy(ed_dir / "ligand_atom_types.npy", ligand_atom_types)

        # 复制ligand.sdf到structures目录（如果不在那里）
        target_sdf = struct_dir / "ligand.sdf"
        if not target_sdf.exists():
            import shutil
            shutil.copy(sdf_path, target_sdf)

        # 保存metadata
        metadata = {
            'chembl_id': chembl_id,
            'n_atoms': int(n_heavy_atoms),
            'ligand_center': ligand_center.tolist(),
            'grid_size': 12.0,
            'spacing': 0.5,
            'resolution': resolution,
            'resampled_shape': [48, 48, 48],
            'dtype': 'float16',
            'b_factor': b_factor,
            'mask_radius': mask_radius,
            'smiles': smiles
        }

        with open(sample_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        result['status'] = 'success'

    except Exception as e:
        result['status'] = 'failed'
        result['error'] = str(e)

    return result


def scan_samples(data_dir: str) -> list:
    """扫描所有ChEMBL样本目录"""
    import os

    data_path = Path(data_dir)
    samples = []

    print(f"正在扫描目录: {data_dir}")

    with os.scandir(data_dir) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                sdf_path = os.path.join(entry.path, "ligand.sdf")
                if os.path.exists(sdf_path):
                    samples.append(entry.path)

    print(f"扫描完成，找到 {len(samples)} 个样本")
    return samples


def main():
    parser = argparse.ArgumentParser(
        description='为ChEMBL分子生成CCTBX电子密度',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--input', type=str, required=True,
                       help='输入目录（chembl目录）')
    parser.add_argument('--resolution', type=float, default=2.0,
                       help='分辨率（Å）')
    parser.add_argument('--b-factor', type=float, default=15.0,
                       help='B-factor值（对应2.0Å标准分辨率）')
    parser.add_argument('--mask-radius', type=float, default=2.5,
                       help='原子mask半径（Å）')
    parser.add_argument('--n-jobs', type=int, default=None,
                       help='并行进程数（默认: CPU核数）')
    parser.add_argument('--limit', type=int, default=None,
                       help='限制处理数量（用于测试）')
    parser.add_argument('--skip-existing', action='store_true',
                       help='跳过已存在的文件（断点续传）')

    args = parser.parse_args()

    logger.info(f"输入目录: {args.input}")
    logger.info(f"Resolution: {args.resolution} Å")
    logger.info(f"B-factor: {args.b_factor}")
    logger.info(f"Mask radius: {args.mask_radius} Å")

    # 扫描样本
    samples = scan_samples(args.input)
    logger.info(f"找到 {len(samples)} 个样本")

    if args.limit:
        samples = samples[:args.limit]
        logger.info(f"限制处理数量: {args.limit}")

    if len(samples) == 0:
        logger.error("没有找到样本")
        return

    # 准备任务
    tasks = [(sample_dir, args.resolution, args.b_factor, args.mask_radius, args.skip_existing)
             for sample_dir in samples]

    # 并行处理
    n_jobs = args.n_jobs or cpu_count()
    logger.info(f"使用 {n_jobs} 个进程")

    if n_jobs == 1:
        results = []
        for task in tqdm(tasks, desc="处理样本"):
            results.append(process_single_sample(task))
    else:
        with Pool(processes=n_jobs) as pool:
            results = list(tqdm(
                pool.imap(process_single_sample, tasks),
                total=len(tasks),
                desc="处理样本"
            ))

    # 统计
    total = len(results)
    success = sum(1 for r in results if r['status'] == 'success')
    failed = sum(1 for r in results if r['status'] == 'failed')
    skipped = sum(1 for r in results if r['status'] == 'skipped')

    print("\n" + "="*60)
    print(f"ChEMBL CCTBX ED生成完成")
    print("="*60)
    print(f"总样本数: {total}")
    print(f"成功:     {success} ({success/total*100:.1f}%)")
    print(f"失败:     {failed}")
    print(f"跳过:     {skipped}")
    print("="*60)

    # 保存失败列表
    if failed > 0:
        failed_samples = [r for r in results if r['status'] == 'failed']
        output_path = Path(args.input) / 'cctbx_ed_failed.json'
        with open(output_path, 'w') as f:
            json.dump(failed_samples, f, indent=2)
        print(f"失败样本列表: {output_path}")


if __name__ == '__main__':
    main()

