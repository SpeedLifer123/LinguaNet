from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from main import DEMO, SAMPLES
from quality import assess, by_group, summarize, REJECT


class QualityTests(unittest.TestCase):
    def test_unequal_support(self):
        matrix = {'A': Counter({'A': 2, 'B': 1, REJECT: 1}), 'B': Counter({'B': 1})}
        stats = summarize(matrix)
        self.assertAlmostEqual(stats['accuracy'], 3/5)
        self.assertAlmostEqual(stats['accepted_accuracy'], 3/4)
        self.assertAlmostEqual(stats['balanced_accuracy'], 0.75)
        self.assertAlmostEqual(stats['macro_f1'], 2/3)
        self.assertEqual(stats['classes']['A']['false_negative'], 2)
        self.assertEqual(stats['errors'][0]['share_of_class'], 0.25)

    def test_unseen_prediction(self):
        stats = summarize({'A': Counter(A=1, C=1), 'B': Counter(A=1)})
        self.assertIsNone(stats['classes']['C']['recall'])
        self.assertIsNone(stats['classes']['B']['precision'])
        self.assertAlmostEqual(stats['macro_f1'], 0.25)
        self.assertAlmostEqual(stats['weighted_f1'], 1/3)
        self.assertEqual([x['expected'] for x in stats['errors']], ['A', 'B'])

    def test_reject_all(self):
        stats = summarize({'A': Counter({REJECT: 2})})
        self.assertIsNone(stats['accepted_accuracy'])
        self.assertEqual(stats['macro_f1'], 0)
        self.assertEqual(stats['errors'], [])
        self.assertEqual(stats['coverage'], 0)

    def test_groups(self):
        matrix = {'Английский': Counter({'Немецкий': 1, 'Русский': 1}),
                  'Немецкий': Counter({'Английский': 1, REJECT: 1})}
        groups = summarize(by_group(matrix))
        self.assertEqual(groups['accuracy'], 0.5)
        self.assertEqual(groups['rejected'], 1)
        self.assertEqual(groups['errors'][0]['count'], 1)
        self.assertEqual(groups['n'], 4)

    def test_empty(self):
        with self.assertRaises(ValueError):
            summarize({})

    def test_export(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'input.csv'
            target = Path(folder) / 'quality.json'
            text = SAMPLES['Английский'][1]
            source.write_text(f'language,text\nde,"{text}"\nru,я\n', encoding='utf8')
            result = assess(source, target, DEMO, 'Демо')
            self.assertEqual(result['within_group_errors'], 1)
            self.assertEqual(result['groups']['rejected'], 1)
            data = target.read_text(encoding='utf8')
            self.assertEqual(json.loads(data), result)
            self.assertNotIn(text, data)
            with self.assertRaises(FileExistsError):
                assess(source, target, DEMO, 'Демо')
            self.assertEqual(target.read_text(encoding='utf8'), data)

    def test_invalid_csv(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'input.csv'
            target = Path(folder) / 'quality.json'
            source.write_text('language,text\nxx,hello\n', encoding='utf8')
            with self.assertRaises(ValueError):
                assess(source, target, DEMO, 'Демо')
            self.assertFalse(target.exists())


class ReportConsistencyTests(unittest.TestCase):
    def test_group_scores_match_for_subset_with_rejections(self):
        from report import grouped, summary, LATIN
        matrix = {'Английский': {'Немецкий': 2, REJECT: 1},
                  'Испанский': {'Русский': 1}, 'Русский': {'Русский': 4}}
        result = summary(grouped(matrix, LATIN))
        self.assertEqual(result['n'], 4)
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['groups']['Романские']['precision'], 0)
        self.assertAlmostEqual(result['macro_f1'], 0.4)
        self.assertNotIn('Славянские', result['groups'])
