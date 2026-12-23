import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from desktop import train_file, import_profile, save_profile, export_predictions
from main import classify, load_model, SAMPLES
import linear


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.csv = Path(__file__).with_name('example.csv')
        self.model, self.report = train_file(self.csv)

    def test_profile(self):
        path = self.folder / 'example.json'
        save_profile(path, self.model)
        self.assertEqual(self.model, import_profile(path))
        with self.assertRaises(FileExistsError):
            save_profile(path, self.model)
        self.assertEqual(self.report['training_n'], 8)
        self.assertEqual(self.report['n'], 2)

    def test_bad_profile(self):
        path = self.folder / 'bad.json'
        self.model['weights']['a'] = float('inf')
        path.write_text(json.dumps(self.model), encoding='utf8')
        with self.assertRaises(ValueError):
            import_profile(path)

    def test_table(self):
        source = self.folder / 'input.csv'
        target = self.folder / 'output.csv'
        source.write_text('text\n"Мы читаем книги"\n123\n', encoding='utf8')
        self.assertEqual(export_predictions(source, target, self.model), 2)
        with target.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]['language'], 'Русский')
        self.assertEqual(rows[1]['language'], 'Не определён')
        with self.assertRaises(FileExistsError):
            export_predictions(source, source, self.model)

    def test_linear_roundtrip(self):
        path = self.folder / 'linear.npz'
        rows = [(n, v[1]) for n, v in SAMPLES.items()]
        linear.save(path, linear.fit(rows))
        model = load_model(path)
        for name, text in rows:
            self.assertEqual(classify(text, model), (name, SAMPLES[name][0]))
        self.assertEqual(linear.predict_both('123', model), (None, None))

    def test_sparse(self):
        matrix = linear.sparse([('', 'abc'), ('', '???'), ('', 'b')], {'a': 1, 'b': 1})
        values = linear.scores(matrix, np.eye(2))
        np.testing.assert_allclose(values, [[.5**.5, .5**.5], [0, 0], [0, 1]], atol=1e-6)


class ExperimentTests(unittest.TestCase):
    def test_splits(self):
        from experiments import save_split, labelled
        with TemporaryDirectory() as folder:
            source = Path(__file__).with_name('example.csv')
            self.assertEqual(save_split(source, folder), (8, 2))
            base = Path(folder) / 'LinguaNet-split'
            train = labelled(base / 'train.csv')
            test = labelled(base / 'test.csv')
            self.assertFalse(set(train).intersection(test))
            with self.assertRaises(FileExistsError):
                save_split(source, folder)

    def test_invalid_label(self):
        from experiments import labelled
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.csv'
            path.write_text('language,text\nxx,hello', encoding='utf8')
            with self.assertRaises(ValueError):
                labelled(path)

    def test_curve_format(self):
        from plots import chart
        from xml.etree import ElementTree as ET
        tree = ET.fromstring(chart())
        self.assertEqual(len(tree.findall('.//{*}polyline')), 4)
