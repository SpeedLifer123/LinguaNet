"""Проверки сравнения по длине на одинаковых контрольных записях."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from desktop import length_table
from experiments import compare_files
from main import DEMO


class LengthTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = folder / 'sample.csv'
        self.target = folder / 'results.csv'
        self.source.write_text('language;text\nru;"1234567890 Сегодня библиотека открыта до вечера."\nen;no',
                               encoding='utf8')

    def test_prefix_rejection_and_full_text(self):
        with patch('experiments.FILES', {}):
            rows = compare_files(self.source, self.target, DEMO, by_length=True)
        self.assertEqual([r['length'] for r in rows], ['10', '30', 'full'])
        self.assertEqual([r['n'] for r in rows], [2, 2, 2])
        self.assertEqual(rows[0]['unknown'], 2)
        self.assertEqual(rows[0]['macro_f1'], 0)
        self.assertEqual(rows[-1]['correct'], 1)
        self.assertEqual(rows[-1]['group_accuracy'], .5)
        self.assertEqual(rows[-1]['macro_f1'], .5)
        with self.target.open(encoding='utf-8-sig', newline='') as stream:
            exported = list(csv.DictReader(stream))
        self.assertEqual(len(exported), 3)
        self.assertNotIn('text', exported[0])
        self.assertNotIn('библиотека', self.target.read_text(encoding='utf8'))

    def test_real_models_and_direct_group(self):
        rows = compare_files(self.source, self.target, by_length=True)
        self.assertEqual(len(rows), 21)
        direct = [r for r in rows if r['model'] == 'Прямая регрессия']
        self.assertEqual(len(direct), 3)
        self.assertTrue(all(r['language_accuracy'] is None for r in direct))
        self.assertTrue(all(r['unknown'] == 2 for r in rows if r['length'] == '10'))
        self.assertTrue(all(0 <= r['macro_f1'] <= 1 for r in rows))

    def test_legacy_columns(self):
        with patch('experiments.FILES', {}):
            rows = compare_files(self.source, self.target, DEMO)
        self.assertEqual(len(rows[0]), 5)
        self.assertEqual(self.target.read_text(encoding='utf-8-sig').splitlines()[0],
                         'model,n,language_accuracy,group_accuracy,unknown')

    def test_leaders_before_rounding(self):
        rows = [dict(model=name, length=key, unknown=count, group_accuracy=score)
                for key in ('10', '30', 'full')
                for name, count, score in [('A', 1, .834931), ('B', 2, .834932)]]
        self.assertEqual(length_table(rows, 'unknown')[1]['10'], 1)
        self.assertEqual(length_table(rows, 'group_accuracy')[1]['full'], .834932)

    def test_never_overwrite(self):
        self.target.write_bytes(b'old results')
        with self.assertRaises(FileExistsError):
            compare_files(self.source, self.target, by_length=True)
        self.assertEqual(self.target.read_bytes(), b'old results')
