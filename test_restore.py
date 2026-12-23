"""Проверки восстановления WiLI без обращения к сети."""
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wili import SPLITS, ensure_tables


def staged_tables(archive, target):
    for part in SPLITS:
        (target / f'{part}.csv').write_bytes(b'language,text\r\nen,Example\r\n')


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.data = Path('data/wili')
        self.data.mkdir(parents=True)
        self.train = self.data / 'train.csv'

    def test_complete_offline(self):
        staged_tables(None, self.data)
        with patch('wili.download') as download:
            ensure_tables()
            download.assert_not_called()

    def test_missing_external(self):
        original = b'language,text\nen,Example\n'
        self.train.write_bytes(original)
        with patch('wili.build_tables', side_effect=staged_tables):
            ensure_tables(Path('local.zip'))
        self.assertEqual(self.train.read_bytes(), original)
        self.assertEqual(len(list(self.data.glob('*.csv'))), 4)

    def test_conflict_prevents_partial_restore(self):
        original = b'language,text\nen,Custom\n'
        self.train.write_bytes(original)
        with patch('wili.build_tables', side_effect=staged_tables):
            with self.assertRaisesRegex(ValueError, 'train.csv'):
                ensure_tables(Path('local.zip'))
        self.assertEqual(list(self.data.iterdir()), [self.train])
        self.assertEqual(self.train.read_bytes(), original)

    def test_bad_archive(self):
        archive = Path('bad.zip')
        archive.write_bytes(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'WiLI'):
            ensure_tables(archive)
        self.assertFalse(list(self.data.iterdir()))

    def test_complete_but_different_from_explicit_archive(self):
        staged_tables(None, self.data)
        self.train.write_bytes(b'language,text\nen,Edited\n')
        with patch('wili.build_tables', side_effect=staged_tables):
            with self.assertRaisesRegex(ValueError, 'train.csv'):
                ensure_tables(Path('local.zip'))
