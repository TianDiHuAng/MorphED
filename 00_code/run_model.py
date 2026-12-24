#!/usr/bin/env python3
"""Launch a paper-model sampler using the bundled implementation snapshot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile


CODE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=CODE.parent)
    parser.add_argument('--model', required=True,
                        choices=['ligand_only_clean', 'ligand_only_blur_sigma_2',
                                 'protein_pocket_filtered', 'representation_cctbx',
                                 'representation_coordinate_gaussian',
                                 'representation_element_weighted_gaussian',
                                 'representation_pharmacophore'])
    parser.add_argument('--list', type=Path, help='Absolute-path test triplets, otherwise build from bundled final test set')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--row', type=int, default=0, help='Global test row, zero based')
    parser.add_argument('--max-items', type=int, default=1)
    parser.add_argument('--batch-index', type=int, choices=range(10), default=0,
                        help='Pocket A6/B12 produces ten structures per batch. Run indices 0 through 9 for 100 requests.')
    args, extra = parser.parse_known_args()
    bundle = args.bundle.resolve(strict=True)
    checkpoint_records = json.loads((bundle / '02_weights/checkpoints.json').read_text())
    record = checkpoint_records[args.model]
    checkpoint = bundle / record['checkpoint_relative']
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError(f'Checkpoint SHA-256 mismatch for {args.model}')
    if args.out.exists():
        raise FileExistsError(f'Choose a new output directory: {args.out}')
    if args.row < 0 or args.max_items < 1 or args.row + args.max_items > 206:
        parser.error('Selected test row range must lie within the 206 bundled rows')
    with tempfile.TemporaryDirectory(prefix='edmodel3_sampler_') as temporary:
        work = Path(temporary)
        test_list = args.list
        if test_list is None:
            test_list = work / 'test.triplets.txt'
            lines = (bundle / '01_data/test_set.relative.triplets.txt').read_text().splitlines()
            test_list.write_text(''.join('\t'.join(str(bundle / item) for item in line.split('\t')) + '\n'
                                         for line in lines))
        else:
            test_list = test_list.resolve(strict=True)
        common = ['--ckpt', str(checkpoint), '--list', str(test_list),
                  '--out', str(args.out.resolve()),
                  '--max-items', str(args.max_items)]
        if args.model.startswith('ligand_only'):
            snapshot = CODE / 'snapshots/pretraining'
            sys.path[:0] = [str(snapshot / 'src'), str(snapshot / 'scripts')]
            registry = work / 'registry.json'
            registry.write_text(json.dumps({
                'baseline': {'id': args.model, 'checkpoint': str(checkpoint),
                             'checkpoint_sha256': record['sha256']},
                'evaluation': {'list': str(test_list), 'selection_count': 206,
                               'samples_per_pocket': 100, 'seed': 42, 'steps': 300,
                               'sample_step_mode': 'renoise_clean', 'step_schedule': 'uniform',
                               'enable_protein_condition': False}}))
            source = CODE / 'sampling/sample_renoise_guided_shard.py'
            selected_list = work / 'selected.triplets.txt'
            lines = test_list.read_text().splitlines()
            selected_list.write_text('\n'.join(lines[args.row:args.row + args.max_items]) + '\n')
            common[common.index('--list') + 1] = str(selected_list)
            sys.argv = [str(source), *common, '--device', args.device, '--registry', str(registry),
                        '--blur-sigma', str(record['blur']), '--num-mols', '100',
                        '--sample-chunk-size', '10', '--global-start-index', str(args.row), *extra]
            runpy.run_path(str(source), run_name='__main__')
        elif args.model == 'protein_pocket_filtered':
            source = CODE / 'snapshots/pocket_finetuning/scripts/test_generate_protein_sharded.py'
            sys.path.insert(0, str(source.parent))
            flags = list(record['flags'])
            flags[flags.index('--batch-items') + 1] = '1'
            flags[flags.index('--seed') + 1] = str(42 + args.batch_index * 300000007)
            sys.argv = [str(source), *common,
                        '--item-start', str(args.row), *flags, *extra]
            os.environ['EDMODEL_DEVICE'] = args.device
            runpy.run_path(str(source), run_name='__main__')
        else:
            os.environ['EDMODEL_DEVICE'] = args.device
            snapshot = CODE / 'snapshots/pretraining'
            sys.path.insert(0, str(snapshot / 'src'))
            source = CODE / 'sampling/sample_representation_chunks.py'
            sys.argv = [str(source), *common, '--list-format', 'protein',
                        '--item-start', str(args.row), '--path-prefix', '', '--batch-items', '1',
                        '--num-mols-per-item', '100', '--steps', '300', '--seed', '42',
                        '--sample-step-mode', 'renoise_clean', '--use-ema',
                        '--stepwise-repair', '--stepwise-repair-start-t', '300',
                        '--discrete-sample-impl', 'fixed_gumbel',
                        '--discrete-init-mode', 'dense_random',
                        '--use-gt-atom-count', '--no-repair', *extra]
            runpy.run_path(str(source), run_name='__main__')


if __name__ == '__main__':
    main()
