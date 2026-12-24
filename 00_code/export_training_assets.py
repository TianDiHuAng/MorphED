#!/usr/bin/env python3
"""Copy the sample directories selected by a portable dataset index."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True, help='Dataset .tsv.gz index')
    parser.add_argument('--chembl-root', type=Path)
    parser.add_argument('--protein-root', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='New export directory')
    parser.add_argument('--limit', type=int, help='Optional sample cap for checking an export')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f'Export destination must be new: {args.out}')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    roots = {key: value.resolve(strict=True) for key, value in
             [('chembl', args.chembl_root), ('protein', args.protein_root)] if value is not None}
    # Ensure a destination cannot be nested inside an original dataset tree.
    for root in roots.values():
        if args.out.resolve().is_relative_to(root):
            parser.error('Choose an export directory outside the source asset roots')
    args.out.mkdir(parents=True)
    seen = set()
    count = 0
    complete = True
    with gzip.open(args.index, 'rt', newline='') as handle, (args.out / 'export_records.jsonl').open('x') as log:
        for row in csv.DictReader(handle, delimiter='\t'):
            value = row['sample_directory']
            if not value:
                value = str(Path(row['ligand_sdf_path']).parent.parent)
            sample = Path(value)
            if sample.is_absolute() or '..' in sample.parts or len(sample.parts) < 2:
                raise ValueError(f'Invalid portable sample directory: {value}')
            if value in seen:
                continue
            if args.limit is not None and count >= args.limit:
                complete = False
                break
            seen.add(value)
            label, *relative = sample.parts
            if label not in roots:
                raise ValueError(f'Missing --{label}-root for {value}')
            source = roots[label].joinpath(*relative)
            if not source.is_dir():
                raise FileNotFoundError(source)
            destination = args.out / sample
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
            log.write(json.dumps({'sample': value, 'source': str(source),
                                  'source_row_index': int(row['row_index'])}) + '\n')
            log.flush()
            count += 1
    report = {'index': str(args.index.resolve()), 'sample_directories_copied': count,
              'all_indexed_samples_exported': complete, 'roots': {k: str(v) for k, v in roots.items()}}
    (args.out / 'export_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
