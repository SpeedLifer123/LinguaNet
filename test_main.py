import unittest
from main import classify, SAMPLES


class PrototypeTests(unittest.TestCase):
    def test_examples(self):
        for name, (group, sample) in SAMPLES.items():
            with self.subTest(name=name):
                self.assertEqual(classify(sample), (name, group))

    def test_unseen(self):
        for text, expected in [('Мы читаем интересные книги', 'Русский'),
                               ('The children are playing in the garden', 'Английский'),
                               ('Ich bin heute zu Hause', 'Немецкий')]:
            with self.subTest(text=text):
                self.assertEqual(classify(text)[0], expected)

    def test_unknown(self):
        for text in ['', '123!', 'а', 'Ελληνικά']:
            self.assertIsNone(classify(text))


class TrainingTests(unittest.TestCase):
    def test_roundtrip(self):
        import json
        from pathlib import Path
        from main import split_data, train, evaluate
        data = Path(__file__).with_name('example.csv')
        training, testing = split_data(data)
        self.assertEqual((len(training), len(testing)), (8, 2))
        self.assertEqual((training, testing), split_data(data))
        self.assertFalse(set(training) & set(testing))
        model = json.loads(json.dumps(train(training)))
        self.assertEqual(evaluate(model, testing)['language_accuracy'], 1)
        self.assertEqual(evaluate(model, [('Русский', '123')])['group_accuracy'], 0)

    def test_duplicates(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from main import split_data
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'data.csv'
            data = 'language,text\nen,Hello!\nen,hello\nen,Good day\n'
            path.write_text(data, encoding='utf8')
            self.assertEqual(sum(map(len, split_data(path))), 2)
            path.write_text(data + 'ru,hello\n', encoding='utf8')
            with self.assertRaises(ValueError):
                split_data(path)


class BayesTests(unittest.TestCase):
    def test_roundtrip_and_rejection(self):
        import json
        from main import fit_bayes
        model = fit_bayes((name, sample) for name, (_, sample) in SAMPLES.items())
        saved = json.loads(json.dumps(model))
        for name, (group, sample) in SAMPLES.items():
            with self.subTest(name=name):
                self.assertEqual(classify(sample, saved), (name, group))
        self.assertIsNone(classify('123', saved))
        self.assertIsNone(classify('ελληνικά', saved))

    def test_ambiguity(self):
        from main import fit_bayes
        model = fit_bayes([('Английский', 'hello'), ('Немецкий', 'hello')])
        self.assertIsNone(classify('hello', model))

class JsonPredictionTests(unittest.TestCase):
    def test_jsonprediction(self):
        import subprocess, sys, json
        data = subprocess.check_output([sys.executable, 'main.py', '--json', '12'])
        self.assertEqual(json.loads(data), {'language': None, 'group': None})

class WindowsProfileTests(unittest.TestCase):
    def test_windowsprofile(self):
        from main import DEMO, load_model
        import json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.JSON'
            path.write_text(json.dumps(DEMO), encoding='utf-8-sig')
            self.assertEqual(load_model(path), DEMO)

class TruncatedWeightsTests(unittest.TestCase):
    def test_truncatedweights(self):
        import tempfile
        from pathlib import Path
        from main import load_model
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'test.GZ'
            path.write_bytes(bytes([31, 139, 8]))
            with self.assertRaisesRegex(ValueError, 'повреждён'):
                load_model(path)

class UnsupportedFormatTests(unittest.TestCase):
    def test_unsupportedformat(self):
        from main import load_model
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.json'
            for text in ('{"version":true}', '{"version":1,"algorithm":"other"}'):
                path.write_text(text, encoding='utf8')
                with self.assertRaises(ValueError):
                    load_model(path)

class ProfileVocabularyTests(unittest.TestCase):
    def test_profilevocabulary(self):
        from main import validate_profile
        bad = {'weights': {'a': 1}, 'profiles': {'Русский': {'b': 1}, 'Английский': {'a': 1}}}
        with self.assertRaisesRegex(ValueError, 'словарю'):
            validate_profile(bad)

class EmptyFeaturesTests(unittest.TestCase):
    def test_emptyfeatures(self):
        from main import train
        with self.assertRaisesRegex(ValueError, 'min_count'):
            train([('Русский', 'слово'), ('Английский', 'word')], min_count=99)

class BayesClassesTests(unittest.TestCase):
    def test_bayesclasses(self):
        from main import fit_bayes
        with self.assertRaises(ValueError):
            fit_bayes([('Русский', 'книга')])

class StreamingEvaluationTests(unittest.TestCase):
    def test_streamingevaluation(self):
        from main import DEMO, evaluate
        self.assertEqual(evaluate(DEMO, iter([('Русский', '123')]))['unknown'], 1)
        with self.assertRaises(ValueError):
            evaluate(DEMO, iter([]))

class InvalidClassMapTests(unittest.TestCase):
    def test_invalidclassmap(self):
        import tempfile, json
        from pathlib import Path
        from main import load_model
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'weights.json'
            path.write_text(json.dumps(dict(version=1, algorithm='bayes', counts={}, totals={})))
            with self.assertRaisesRegex(ValueError, 'классы'):
                load_model(path)


class BayesFileTests(unittest.TestCase):
    def test_bad_values(self):
        from main import validate_bayes
        for field, value in [('totals', float('nan')), ('totals', float('inf')),
                             ('totals', True), ('counts', {'я': -1}),
                             ('counts', {'я': True}), ('counts', {'я': '1'})]:
            model = dict(counts={'Русский': {'я': 1}, 'Английский': {'i': 1}},
                         totals={'Русский': 1.1, 'Английский': 1.1})
            model[field]['Русский'] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_bayes(model)

    def test_language_codes(self):
        from main import CODES, SAMPLES
        self.assertEqual(set(CODES.values()), set(SAMPLES))
        self.assertEqual(CODES['pt'], 'Португальский')
        self.assertEqual(CODES['id'], 'Индонезийский')
