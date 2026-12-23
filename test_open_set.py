import json
from pathlib import Path
import unittest
from audit import canonical
from main import classify, load_model
from open_set import DEV, NOVEL, FRESH, bucket, choose_threshold, split, read, fit, predict


class OpenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model('model6.json.gz')

    def test_decisions(self):
        for text in ('', '!?', 'Я', '123', 'Καλημέρα σε όλους τους φίλους μας.',
                     'Buongiorno a tutti gli studenti della scuola italiana.'):
            with self.subTest(text=text):
                self.assertIsNone(classify(text, self.model))
        self.assertEqual(classify('Солнце светит над рекой.', self.model),
                         ('Русский', 'Славянские'))

    def test_threshold(self):
        self.assertEqual(choose_threshold([(False, .2), (True, .8)]), .8)
        self.assertEqual(choose_threshold([(True, .4), (False, .4)]), .4)
        with self.assertRaises(ValueError):
            choose_threshold([(True, .3)])

    def test_buckets(self):
        self.assertEqual([bucket(n) for n in (14, 15, 49, 50)],
                         ['short', 'medium', 'medium', 'long'])

    def test_background_label_cannot_be_emitted(self):
        model = fit([('ita', 'ciao mondo'), ('ita', 'ciao mondo')])
        model['thresholds'] = {'short': 0}
        self.assertIsNone(predict('ciao mondo', model))

    def test_partition(self):
        rows = read('train')
        train, validation = split(rows)
        self.assertEqual(len(validation), 600)
        self.assertEqual(len(train), 5379)
        self.assertFalse(set(train).intersection(validation))
        self.assertEqual(split(rows), (train, validation))

    def test_corpora(self):
        background = read('outside_train')
        control = read('outside_test')
        self.assertEqual(set(c for c, _ in background), set(DEV))
        self.assertEqual(set(c for c, _ in control), set(DEV + NOVEL + FRESH))
        self.assertEqual(len(set(DEV + NOVEL + FRESH)), 24)
        self.assertEqual(len(background), 800)
        self.assertEqual(len(control), 2400)
        seen = {canonical(text) for name, text in read('train') + read('test')}
        for _, text in background + control:
            key = canonical(text)
            self.assertNotIn(key, seen)
            seen.add(key)

    def test_reports(self):
        metrics = json.loads(Path('open_metrics.json').read_text(encoding='utf8'))
        baseline = json.loads(Path('outside_comparison.json').read_text(encoding='utf8'))
        for key, sections in baseline.items():
            for length, records in sections.items():
                sample = metrics[key][length]
                self.assertEqual(sample['n'], sum(v['n'] for v in records.values()))
                self.assertEqual(sample['accepted'], sum(v['open'] for v in records.values()))
        for sample in metrics['known'].values():
            self.assertAlmostEqual(sample['accuracy_all'],
                                   sample['accuracy_accepted'] * (1 - sample['rejection']))
