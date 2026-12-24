#!/usr/bin/env python3
"""Write relocated training lists and configurations from the bundled indices."""

import argparse
import csv
import gzip
import json
from pathlib import Path


def relocate(value, roots):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unexpected indexed asset path: {value}')
    label, *suffix = path.parts
    return str(roots[label].joinpath(*suffix))


def write_list(index, destination, roots, directory_format=False):
    count = 0
    with gzip.open(index, 'rt', newline='') as source, destination.open('x') as target:
        for row in csv.DictReader(source, delimiter='\t'):
            if directory_format:
                values = [relocate(row['sample_directory'], roots), row['scaffold_smiles'], row['molecule_smiles']]
            else:
                values = [relocate(row[key], roots) for key in
                          ['protein_density_path', 'ligand_density_path', 'ligand_sdf_path']]
            target.write('\t'.join(values) + '\n')
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--chembl-root', type=Path)
    parser.add_argument('--protein-root', type=Path)
    parser.add_argument('--stage', choices=['all', 'pretraining', 'finetuning'], default='all')
    args = parser.parse_args()
    bundle = args.bundle.resolve(strict=True)
    indices = bundle / '01_data/indices'
    if args.out.exists():
        raise FileExistsError(f'Choose a new runtime directory: {args.out}')
    roots = {}
    jobs = []
    if args.stage in ('all', 'pretraining'):
        location = args.chembl_root or bundle / '01_data/chembl'
        roots['chembl'] = location.resolve(strict=True)
        jobs.append(('filtered_pretraining', True))
    if args.stage in ('all', 'finetuning'):
        location = args.protein_root or bundle / '01_data/finetuning_assets/protein'
        roots['protein'] = location.resolve(strict=True)
        jobs.extend([('finetuning_train', False), ('finetuning_validation', False)])
    for name, _ in jobs:
        if not (indices / f'{name}.tsv.gz').is_file():
            parser.error(f'Missing index {name}.tsv.gz')
    args.out.mkdir(parents=True)
    out = args.out.resolve()
    counts = {}
    for name, directory_format in jobs:
        counts[name] = write_list(indices / f'{name}.tsv.gz', out / f'{name}.triplets.txt',
                                  roots, directory_format)
    checkpoints = json.loads((bundle / '02_weights/checkpoints.json').read_text())
    for model, info in checkpoints.items():
        config = json.loads((bundle / info['embedded_config']).read_text())
        pocket_model = model in ['protein_pocket_filtered', 'pocket_stage_a']
        if ('protein' if pocket_model else 'chembl') not in roots:
            continue
        if pocket_model:
            config['data']['train_list'] = str(out / 'finetuning_train.triplets.txt')
            config['data']['val_list'] = str(out / 'finetuning_validation.triplets.txt')
        else:
            config['data']['train_list'] = str(out / 'filtered_pretraining.triplets.txt')
            config['data']['path_prefix'] = str(roots['chembl'])
        config['device'] = 'cuda:0'
        (out / f'{model}.json').write_text(json.dumps(config, indent=2) + '\n')
    report = dict(bundle=str(bundle), list_counts=counts,
                  roots={k: str(v) for k, v in roots.items()},
                  configuration_basis='Embedded checkpoint configurations, with dataset and device paths relocated')
    (out / 'runtime_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
