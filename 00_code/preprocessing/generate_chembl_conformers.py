#!/usr/bin/env python3
"""Generate ChEMBL conformers with ETKDGv3 and up to 50 MMFF94 iterations.

See --help for input, heavy-atom filtering, and multiprocessing options."""

import os
import sys
import argparse
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

def generate_conformer(smiles, chembl_id):
    """Return the ChEMBL ID, hydrogen-free mol block, and heavy-atom count, or None."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        mol_with_h = Chem.AddHs(mol)

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        result = AllChem.EmbedMolecule(mol_with_h, params)

        if result == -1:
            return None

        try:
            AllChem.MMFFOptimizeMolecule(mol_with_h, maxIters=50)
        except:
            pass  # Retain the embedded conformer when MMFF94 parameters are unavailable.

        mol_no_h = Chem.RemoveHs(mol_with_h)

        n_heavy = mol_no_h.GetNumHeavyAtoms()

        mol_block = Chem.MolToMolBlock(mol_no_h)

        return (chembl_id, mol_block, n_heavy)

    except Exception as e:
        return None

def process_batch(args):
    """Generate and save conformers for a worker batch."""
    # Worker processes need their own RDKit logging configuration.
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')

    batch_data, min_heavy, max_heavy, output_dir, skip_existing = args
    total_processed = len(batch_data)
    success_count = 0
    filtered_count = 0
    skipped_count = 0

    for chembl_id, smiles in batch_data:
        if skip_existing:
            mol_dir = output_dir / chembl_id
            sdf_file = mol_dir / 'ligand.sdf'
            if sdf_file.exists():
                skipped_count += 1
                continue

        result = generate_conformer(smiles, chembl_id)
        if result is not None:
            chembl_id, mol_block, n_heavy = result
            if min_heavy <= n_heavy <= max_heavy:
                mol_dir = output_dir / chembl_id
                mol_dir.mkdir(parents=True, exist_ok=True)
                sdf_file = mol_dir / 'ligand.sdf'
                with open(sdf_file, 'w') as f:
                    f.write(mol_block)
                    f.write("$$$$\n")
                success_count += 1
            else:
                filtered_count += 1

    return total_processed, success_count, filtered_count, skipped_count

def main():
    parser = argparse.ArgumentParser(description='生成ChEMBL分子的3D构象')
    parser.add_argument('--input', type=str, required=True, help='输入ChEMBL文件路径')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--min_heavy', type=int, default=15, help='最小重原子数')
    parser.add_argument('--max_heavy', type=int, default=50, help='最大重原子数')
    parser.add_argument('--num_workers', type=int, default=32, help='并行进程数')
    parser.add_argument('--batch_size', type=int, default=1000, help='每批处理的分子数')
    parser.add_argument('--max_molecules', type=int, default=None, help='最多处理的分子数（用于测试）')
    parser.add_argument('--skip_existing', action='store_true', help='跳过已存在的文件（断点续传）')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"读取ChEMBL文件: {args.input}")

    molecules = []
    with open(args.input) as f:
        next(f)
        for i, line in enumerate(f):
            if args.max_molecules and i >= args.max_molecules:
                break
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                chembl_id = parts[0]
                smiles = parts[1]
                molecules.append((chembl_id, smiles))

    print(f"总共读取: {len(molecules)}个分子")
    print(f"过滤条件: {args.min_heavy}-{args.max_heavy}个重原子")
    print(f"并行进程数: {args.num_workers}")

    batches = []
    for i in range(0, len(molecules), args.batch_size):
        batch = molecules[i:i+args.batch_size]
        batches.append((batch, args.min_heavy, args.max_heavy, output_dir, args.skip_existing))

    print(f"分成{len(batches)}批处理")
    if args.skip_existing:
        print("启用断点续传：跳过已存在的文件")

    # Consume completed worker batches incrementally.
    print(f"\n开始处理...")

    total_processed = 0
    total_success = 0
    total_filtered = 0
    total_skipped = 0

    # Completion order is independent of the input batch order.
    results_gen = Parallel(n_jobs=args.num_workers, backend='loky', return_as='generator_unordered')(
        delayed(process_batch)(batch) for batch in batches
    )

    pbar = tqdm(total=len(batches), desc="处理进度", unit="批次", ncols=120)

    for batch_processed, batch_success, batch_filtered, batch_skipped in results_gen:
        total_processed += batch_processed
        total_success += batch_success
        total_filtered += batch_filtered
        total_skipped += batch_skipped
        total_failed = total_processed - total_success - total_filtered - total_skipped

        pbar.update(1)
        postfix = {
            '已处理': f'{total_processed:,}',
            '已保存': f'{total_success:,}',
            '失败': f'{total_failed:,}',
            '过滤': f'{total_filtered:,}',
        }
        if args.skip_existing and total_skipped > 0:
            postfix['跳过'] = f'{total_skipped:,}'
        postfix['成功率'] = f'{total_success/(total_processed-total_skipped)*100:.1f}%' if (total_processed-total_skipped) > 0 else '0%'
        pbar.set_postfix(postfix)

    pbar.close()
    total_failed = total_processed - total_success - total_filtered - total_skipped

    print(f"\n处理完成!")
    print(f"  总处理: {total_processed:,} 个分子")
    print(f"  成功保存: {total_success:,} 个构象")
    print(f"  生成失败: {total_failed:,} 个")
    print(f"  重原子过滤: {total_filtered:,} 个")
    if args.skip_existing and total_skipped > 0:
        print(f"  跳过已存在: {total_skipped:,} 个")
    print(f"  成功率: {total_success/(total_processed-total_skipped)*100:.1f}%" if (total_processed-total_skipped) > 0 else "  成功率: 0%")
    print(f"\n文件已保存到: {output_dir}")

    print("完成！")

if __name__ == '__main__':
    main()
