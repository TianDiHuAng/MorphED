"""Verify benchmark order, split membership and optional training inputs."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = root / '01_data'


def require(condition, context):
    if not condition:
        raise ValueError(context)


def benchmark():
    rows = json.loads((data / 'test_manifest.portable.json').read_text())['rows']
    order = (data / 'test_set.relative.triplets.txt').read_text().splitlines()
    require(len(rows) == len(order) == 206, 'Expected 206 cases')
    require(Counter(r['dataset'] for r in rows) == {'ASB-E': 112, 'DUD-E': 94}, 'Dataset counts')
    require(len({r['bundle'] for r in rows}) == 206, 'Duplicate test case')
    n = 0
    for i, (record, line) in enumerate(zip(rows, order)):
        base = Path('01_data/test_set') / record['dataset'] / record['key']
        require(record['index'] == i and str(base) == record['bundle'], (i, base))
        mapping = record['mapping']
        require(line.split('\t') == [mapping[k] for k in ('pocket_ed','ligand_ed','sdf')], i)
        hashes = record['files_sha256']
        require(set(mapping.values()) <= {str(base / k) for k in hashes}, base)
        for name, digest in hashes.items():
            f = root / base / name
            require(f.resolve().is_relative_to(data / 'test_set'), f)
            require(hashlib.sha256(f.read_bytes()).hexdigest() == digest, f)
            n += 1
    require(n == 3914, n)
    print('PASS  206 ordered test cases, 3914 file digests')


def table(name):
    with gzip.open(data / 'indices' / (name + '.tsv.gz'), 'rt', newline='') as fp:
        yield from csv.DictReader(fp, delimiter='\t')


def finetuning():
    samples = set()
    for split, expected in [('train',8390), ('validation',1033)]:
        n = 0
        for row in table('finetuning_' + split):
            base = data / 'finetuning_assets'
            paths = [base / row[k] for k in ('protein_density_path','ligand_density_path','ligand_sdf_path')]
            folder = paths[0].parents[1]
            require(folder not in samples and folder.resolve().is_relative_to(base / 'protein'), folder)
            samples.add(folder)
            require(all(p.parents[1] == folder and p.is_file() for p in paths), paths)
            n += 1
        require(n == expected, (split,n))
    print('PASS  8390 training and 1033 validation sample directories, disjoint')


def pretraining(chembl, sample):
    total = 2609790
    mask = bytearray(total)
    for split, expected in [('train',2583488), ('validation',26302)]:
        n = 0
        for r in table('filtered_pretraining_' + split + '_rows'):
            i = int(r['row_index'])
            require(0 <= i < total and not mask[i], ('Duplicate or out of range',i))
            mask[i] = 1
            n += 1
        require(n == expected, (split,n))
    require(all(mask), 'Incomplete split')
    selected = {i * (total - 1) // max(1,sample-1) for i in range(sample)}
    checked = 0
    n = 0
    for i,r in enumerate(table('filtered_pretraining')):
        require(int(r['row_index']) == i, i)
        n += 1
        if chembl is None or (sample and i not in selected):
            continue
        directory = r['sample_directory']
        require(directory.startswith('chembl/') and '..' not in directory and directory.count('/') == 1, i)
        for key, suffix in [('ligand_density_path','ed_arrays/cctbx_ED.npy'),
                            ('ligand_sdf_path','structures/ligand.sdf')]:
            require(r[key] == directory + '/' + suffix, (i,key))
            f = chembl / r[key].removeprefix('chembl/')
            require(f.is_file() and f.stat().st_size > 0, f)
        checked += 1
    require(n == total, n)
    print('PASS  2609790 pretraining rows, complete and disjoint split indices')
    if chembl is None:
        print('SKIP  External ChEMBL files not requested')
    else:
        print(f'PASS  {checked}/{total} external density/SDF pairs present, contents not validated')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('section', choices=['benchmark','finetuning','pretraining'])
    parser.add_argument('--chembl-root', type=Path)
    parser.add_argument('--sample', type=int, help='Check this many evenly spaced pairs instead of every pair')
    a = parser.parse_args()
    if a.sample is not None and (not a.chembl_root or not 1 <= a.sample <= 2609790):
        parser.error('--sample requires --chembl-root and a count from 1 to 2609790')
    if a.chembl_root and a.section != 'pretraining':
        parser.error('--chembl-root applies only to pretraining')
    if a.section == 'benchmark':
        benchmark()
    elif a.section == 'finetuning':
        finetuning()
    else:
        pretraining(a.chembl_root, a.sample or 0)
