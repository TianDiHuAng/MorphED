"""Check selected attachments by name and optionally unpack without overwriting files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

root = Path(__file__).resolve().parent
records = json.loads((root / 'attachments.json').read_text())
optional = json.loads((root / 'optional.json').read_text())
default_names = [record['name'][8:-4] for record in records]
records += optional
by_name = {i['name'][8:-4]: i for i in records}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Folder containing the ZIP files')
    parser.add_argument('names', nargs='+', choices=[*by_name, 'all'], help='all selects the two primary ZIP files')
    parser.add_argument('--extract', action='store_true', help='Unpack in the repository root')
    args = parser.parse_args()
    selected = default_names if 'all' in args.names else list(dict.fromkeys(args.names))
    files = []
    seen = set()
    for name in selected:
        item = by_name[name]
        path = args.directory / item['name']
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError(f'Unexpected size or SHA-256 for {path}')
        files.append(path)
        with ZipFile(path) as archive:
            if len(archive.infolist()) != item['files']:
                raise ValueError(f'File count mismatch for {path}')
            for member in archive.namelist():
                if '\\' in member or '..' in Path(member).parts or Path(member).is_absolute():
                    raise ValueError(f'Unsafe member {member}')
                target = root / member
                if target.resolve() != target or target in seen:
                    raise ValueError(f'Conflicting destination {target}')
                if args.extract and target.exists():
                    raise FileExistsError(target)
                seen.add(target)
        print(f'PASS {path.name}')
    if args.extract:
        for path in files:
            with ZipFile(path) as archive:
                for name in archive.namelist():
                    target = root / name
                    target.parent.mkdir(exist_ok=True, parents=True)
                    with archive.open(name) as src, target.open('xb') as dst:
                        shutil.copyfileobj(src, dst)
        print(f'Extracted {len(seen)} files')

if __name__ == '__main__':
    main()
