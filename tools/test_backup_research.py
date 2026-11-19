import json
from pathlib import Path
import tempfile
import unittest

from backup_research import copy_verified, digest, safe_path, verify


class BackupTests(unittest.TestCase):
    def test_copy_resume_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / 'model.pt'
            src.write_bytes(b'model checkpoint\x00' * 100)
            target = root / 'backup'
            target.mkdir()
            s = src.stat()
            entry = {'source': str(src), 'path': 'project/model.pt',
                     'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}
            copied = copy_verified(entry, target)
            original_time = (target / entry['path']).stat().st_mtime_ns
            self.assertEqual(copy_verified(entry, target), copied)
            self.assertEqual((target / entry['path']).stat().st_mtime_ns, original_time)
            bundle = target / 'source.bundle'
            bundle.write_bytes(b'test bundle')
            manifest = {'git_head': 'test', 'files': [copied], 'source_bundle':
                        {'path': bundle.name, 'bytes': bundle.stat().st_size, 'sha256': digest(bundle)}}
            (target / 'MANIFEST.json').write_text(json.dumps(manifest), encoding='utf-8')
            verify(target)
            (target / entry['path']).write_bytes(b'corrupted')
            with self.assertRaises(RuntimeError):
                verify(target)
            copy_verified(entry, target)
            verify(target)
            src.write_bytes(b'new model')
            with self.assertRaises(RuntimeError):
                copy_verified(entry, target)

    def test_manifest_cannot_escape_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                safe_path(Path(folder), '../outside.pt')


if __name__ == '__main__':
    unittest.main()
