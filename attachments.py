"""Verify release ZIP files and restore missing files without replacing existing data."""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

root = Path(__file__).resolve().parent
records = json.loads((root / 'attachments.json').read_text())
optional = json.loads((root / 'optional.json').read_text())
default_names = [record['name'][8:-4] for record in records]
by_name = {record['name'][8:-4]: record for record in records + optional}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def existing_matches(archive, member, target):
    if not target.is_file() or target.stat().st_size != member.file_size:
        return False
    with archive.open(member) as source, target.open('rb') as saved:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            if saved.read(len(chunk)) != chunk:
                return False
        return not saved.read(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Folder containing the ZIP files')
    parser.add_argument('names', nargs='+', choices=[*by_name, 'all'],
                        help='all selects benchmark and filtered-indices')
    parser.add_argument('--extract', action='store_true', help='Restore into the repository root')
    args = parser.parse_args()
    selected = default_names if 'all' in args.names else list(dict.fromkeys(args.names))
    lock = (root / '.morphed-extract.lock').open('a') if args.extract else nullcontext()
    with lock as handle:
        if args.extract:
            fcntl.flock(handle, fcntl.LOCK_EX)
        files = []
        seen = set()
        existing = set()
        for name in selected:
            item = by_name[name]
            path = args.directory / item['name']
            if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
                raise ValueError(f'Unexpected size or SHA-256 for {path}')
            with ZipFile(path) as archive:
                members = archive.infolist()
                if len(members) != item['files']:
                    raise ValueError(f'File count mismatch for {path}')
                for member in members:
                    name = member.filename
                    if ('\\' in name or '..' in Path(name).parts
                            or Path(name).is_absolute() or member.is_dir()):
                        raise ValueError(f'Unsafe file entry {name}')
                    target = root / name
                    if target.resolve() != target or target in seen:
                        raise ValueError(f'Conflicting destination {target}')
                    if args.extract and os.path.lexists(target):
                        if not existing_matches(archive, member, target):
                            raise FileExistsError(f'Existing file differs from archive: {target}')
                        existing.add(target)
                    seen.add(target)
            files.append(path)
            print(f'PASS {path.name}', flush=True)
        if not args.extract:
            return
        written = 0
        for path in files:
            with ZipFile(path) as archive:
                for member in archive.infolist():
                    target = root / member.filename
                    if target in existing:
                        continue
                    target.parent.mkdir(exist_ok=True, parents=True)
                    if target.resolve() != target:
                        raise ValueError(f'Conflicting destination {target}')
                    with tempfile.NamedTemporaryFile(dir=target.parent,
                                                     prefix='.morphed-', delete=False) as saved:
                        temporary = Path(saved.name)
                        try:
                            with archive.open(member) as source:
                                shutil.copyfileobj(source, saved)
                            saved.flush()
                            os.fsync(saved.fileno())
                            os.link(temporary, target)
                        finally:
                            temporary.unlink(missing_ok=True)
                    written += 1
        print(f'Restored {written} files, verified {len(existing)} existing files')


if __name__ == '__main__':
    main()
