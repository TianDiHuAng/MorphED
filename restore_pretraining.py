"""Verify independent ChEMBL tar.zst volumes, and optionally restore their sample directories."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def verify_one(path, item):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    if path.stat().st_size != item['bytes'] or h.hexdigest() != item['sha256']:
        raise ValueError(f'Unexpected size or checksum for {path}')


def directory_matches(saved, staged):
    if not saved.is_dir() or saved.is_symlink():
        return False
    expected = {p.relative_to(staged): p for p in staged.rglob('*')}
    actual = {p.relative_to(saved): p for p in saved.rglob('*')}
    if expected.keys() != actual.keys():
        return False
    for name, source in expected.items():
        target = actual[name]
        if target.is_symlink() or source.is_dir() != target.is_dir():
            return False
        if source.is_file():
            if not target.is_file() or target.stat().st_size != source.stat().st_size:
                return False
            with source.open('rb') as left, target.open('rb') as right:
                for chunk in iter(lambda: left.read(1024 * 1024), b''):
                    if right.read(len(chunk)) != chunk:
                        return False
    return True


def extract_one(path, item, destination):
    # Each verified tar contains only regular files and intra-volume hard links.
    # Stage in the destination filesystem to avoid copying the density arrays twice.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.restore-') as temporary:
        with subprocess.Popen(['zstd', '-dq', '-c', '--', str(path)], stdout=subprocess.PIPE) as stream:
            result = subprocess.run(['tar', '--no-same-owner', '-xf', '-', '-C', temporary],
                                    stdin=stream.stdout)
            stream.stdout.close()
            if stream.wait() != 0 or result.returncode != 0:
                raise RuntimeError(f'Extraction failed for {path}')
        staged = Path(temporary) / '01_data/chembl'
        dirs = sorted(staged.iterdir())
        if len(dirs) != item['samples'] or any(not f.is_dir() or f.is_symlink() for f in dirs):
            raise ValueError(f'Unexpected directory contents in {path}')
        existing = set()
        for f in dirs:
            target = destination / f.name
            if os.path.lexists(target):
                if not directory_matches(target, f):
                    raise FileExistsError(f'Existing sample differs from archive: {target}')
                existing.add(f.name)
        for f in dirs:
            if f.name not in existing:
                f.rename(destination / f.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path, help='Location of the tar.zst archives')
    p.add_argument('--extract', action='store_true', help='Restore into 01_data/chembl')
    p.add_argument('--parts', nargs='+', type=int, help='One-based part numbers, default all')
    args = p.parse_args()
    records = json.loads((ROOT / 'pretraining.json').read_text())
    parts = records['parts']
    selected = list(dict.fromkeys(args.parts or range(1, len(parts)+1)))
    if any(i < 1 or i > len(parts) for i in selected):
        p.error('Part number outside the manifest')
    dest = ROOT / '01_data/chembl'
    if args.extract:
        if any(not shutil.which(tool) for tool in ('tar','zstd')):
            p.error('Extraction requires tar and zstd on PATH')
        if dest.resolve() != dest:
            p.error('Refusing to write through a symlink')
        dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for i in selected:
        item = parts[i-1]
        path = args.directory.resolve() / item['name']
        verify_one(path, item)
        if args.extract:
            with (ROOT / '.morphed-extract.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                extract_one(path, item, dest)
        count += item['samples']
        print(f'PASS  {item["name"]}  {item["samples"]} records', flush=True)
    print(f'{"Restored" if args.extract else "Verified"} {count:,} of {records["selected"]:,} filtered ChEMBL rows.')


if __name__ == '__main__':
    main()
