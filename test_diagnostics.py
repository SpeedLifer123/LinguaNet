import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diagnostics import Decision, decisions, exact_test, inspect_file, summarize


class ComparisonTests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(exact_test(0, 0), 1)
        self.assertEqual(exact_test(5, 6), 1)
        self.assertEqual(exact_test(0, 6), 1/32)
        self.assertAlmostEqual(exact_test(1, 7), 18/256)
        self.assertEqual(exact_test(91, 48), exact_test(48, 91))

    def test_pairs(self):
        data = [Decision(i, 'a', l, r) for i, (l, r) in enumerate(
            [('a', 'a'), ('a', 'b'), ('b', 'a'), (None, None), (None, 'a')])]
        report = summarize(data)
        self.assertEqual(report['neither'], 1)
        self.assertEqual(report['left_only'], 1)
        self.assertEqual(report['right_only'], 2)
        self.assertEqual(report['delta_pp'], 20)
        self.assertEqual(report['left_accuracy'], 2/5)
        self.assertEqual(report['right_accuracy'], 3/5)
        self.assertEqual(report['p'], exact_test(1, 2))
        self.assertIn(['a', 'Отказ', 1], report['mistakes'])

    def test_empty(self):
        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            list(decisions([], None, 0))

    def test_export(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'source.csv'
            target = Path(folder) / 'out.csv'
            source.write_text('language,text\nru,Первый текст\nru,Второй текст', encoding='utf8')
            with patch('diagnostics.pair_models') as models:
                models.return_value.side_effect = [('Славянские', 'Славянские'),
                                                   ('Славянские', None)]
                inspect_file(source, target, 'cnn', 3)
                self.assertEqual(models.return_value.call_args.args[0], 'Вто')
                with self.assertRaises(FileExistsError):
                    inspect_file(source, target, 'cnn')
            raw = target.read_text(encoding='utf-8-sig')
            self.assertNotIn('текст', raw)
            rows = list(csv.DictReader(raw.splitlines()))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['row'], '2')
            self.assertEqual(rows[0]['outcome'], 'left')

    def test_saved_metrics(self):
        def read(name):
            path = Path(__file__).with_name(name + '_metrics.json')
            return json.loads(path.read_text(encoding='utf8'))
        for kind, sizes in read('paired').items():
            for size, data in sizes.items():
                a = read(kind)[size]
                b = read('mixed')[size] if kind == 'cnn' else a
                key = 'group_accuracy' if kind == 'cnn' else 'direct_group_accuracy'
                self.assertEqual(data['left_accuracy'], a['group_accuracy'])
                self.assertEqual(data['right_accuracy'], b[key])
                self.assertEqual(data['n'], a['n'])
