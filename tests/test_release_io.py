"""Regression checks for interrupted and conflicting release restores."""
import importlib.util
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('restore_pretraining', ROOT / 'restore_pretraining.py')
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)


class ArchiveRestore(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.repo = self.folder / 'repo'
        self.repo.mkdir()
        shutil.copy2(ROOT / 'attachments.py', self.repo / 'attachments.py')
        self.archive = self.folder / 'MorphED-results.zip'
        with ZipFile(self.archive, 'w') as archive:
            archive.writestr('04_evaluation/first.txt', b'first')
            archive.writestr('04_evaluation/second.txt', b'second')
        record = {'name': self.archive.name, 'bytes': self.archive.stat().st_size,
                  'sha256': hashlib.sha256(self.archive.read_bytes()).hexdigest(), 'files': 2}
        (self.repo / 'attachments.json').write_text('[]')
        (self.repo / 'optional.json').write_text(json.dumps([record]))

    def run_restore(self):
        return subprocess.run([sys.executable, '-B', str(self.repo / 'attachments.py'),
                               str(self.folder), 'results', '--extract'],
                              text=True, capture_output=True)

    def test_retry_preserves_existing_files(self):
        result = self.run_restore()
        self.assertEqual(result.returncode, 0, result.stderr)
        target = self.repo / '04_evaluation/first.txt'
        inode = target.stat().st_ino
        result = self.run_restore()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(target.stat().st_ino, inode)
        self.assertIn('verified 2 existing files', result.stdout)

    def test_partial_restore_can_finish(self):
        target = self.repo / '04_evaluation/first.txt'
        target.parent.mkdir()
        target.write_bytes(b'first')
        inode = target.stat().st_ino
        result = self.run_restore()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(target.stat().st_ino, inode)
        self.assertEqual((target.parent / 'second.txt').read_bytes(), b'second')

    def test_conflict_fails_before_writing(self):
        target = self.repo / '04_evaluation/second.txt'
        target.parent.mkdir()
        target.write_bytes(b'changed')
        result = self.run_restore()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(target.read_bytes(), b'changed')
        self.assertFalse((target.parent / 'first.txt').exists())

    def test_concurrent_restores_agree(self):
        command = [sys.executable, '-B', str(self.repo / 'attachments.py'),
                   str(self.folder), 'results', '--extract']
        processes = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                     for _ in range(2)]
        for process in processes:
            stdout, stderr = process.communicate(timeout=20)
            self.assertEqual(process.returncode, 0, stderr.decode())
        self.assertEqual((self.repo / '04_evaluation/first.txt').read_bytes(), b'first')

    def test_symlink_target_is_rejected(self):
        outside = self.folder / 'outside'
        outside.mkdir()
        (self.repo / '04_evaluation').symlink_to(outside, target_is_directory=True)
        result = self.run_restore()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list(outside.iterdir()), [])

    def test_corrupt_archive_is_rejected(self):
        with self.archive.open('ab') as handle:
            handle.write(b'changed')
        result = self.run_restore()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.repo / '04_evaluation').exists())


class SampleComparison(unittest.TestCase):
    def test_exact_copy_and_modified_file(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / 'first'
            first.mkdir()
            (first / 'density.npy').write_bytes(b'density')
            second = Path(folder) / 'second'
            shutil.copytree(first, second)
            self.assertTrue(restore.directory_matches(first, second))
            (second / 'density.npy').write_bytes(b'changed')
            self.assertFalse(restore.directory_matches(first, second))

    def test_extra_file_and_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / 'first'
            first.mkdir()
            (first / 'grid.npy').write_bytes(b'grid')
            second = Path(folder) / 'second'
            shutil.copytree(first, second)
            (second / 'extra').write_text('extra')
            self.assertFalse(restore.directory_matches(second, first))
            (second / 'extra').unlink()
            (second / 'grid.npy').unlink()
            (second / 'grid.npy').symlink_to(first / 'grid.npy')
            self.assertFalse(restore.directory_matches(second, first))


if __name__ == '__main__':
    unittest.main()
