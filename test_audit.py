import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from audit import audit, canonical, export, grams, near_pairs, Record
from main import split_data
from sensitivity import filtered


class AuditTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, name, lines):
        path = self.root / name
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('language', 'text'))
            writer.writerows(lines)
        return path

    def test_normalization(self):
        self.assertEqual(canonical('École 15.'), canonical('e\u0301cole'))
        self.assertNotEqual(canonical('हिंदी'), canonical('हदी'))

    def test_issues(self):
        source = self.write('set.csv', [('EN', 'Hello!'), ('en', 'HELLO'),
                            ('ru', 'hello'), ('ru', ''), ('xx', 'Text'),
                            ('en', 'abc', 'extra'), ('ru', 'Я!'), ('en',)])
        data = audit(source)['train']
        self.assertEqual(data['issues'], dict(duplicate=1, conflict=1, empty=1,
                                              language=1, columns=2, short=1))
        self.assertFalse(data['can_split'])
        self.assertEqual(data['unique'], 1)
        with self.assertRaises(ValueError):
            split_data(source)

    def test_duplicate_header(self):
        path = self.root / 'bad.csv'
        path.write_text('language,text,text\nen,abc,def', encoding='utf8')
        for action in (audit, split_data):
            with self.assertRaises(ValueError):
                action(path)

    def test_separate_control(self):
        text = 'Подробный пример проверки длинного фрагмента на русском языке'
        source = self.write('train.csv', [('en', 'single\nline'), ('ru', text)])
        control = self.write('test.csv', [('de', 'Single line!'), ('ru', text+'а')])
        target = self.root / 'out.json'
        data = export(source, control, target)
        self.assertEqual(data['unseen_languages'], ['Немецкий'])
        cross = data['overlap']
        self.assertEqual(cross['affected_test_rows'], [1, 2])
        self.assertFalse(cross['exact'][0]['same_label'])
        self.assertEqual(len(cross['near']), 1)
        self.assertNotIn('фрагмента', target.read_text(encoding='utf8'))
        with self.assertRaises(FileExistsError):
            export(source, control, target)

    def test_prefix_index_against_all_pairs(self):
        words = ['Сравнение двух вариантов модели на одинаковых записях',
                 'Полнота отражает долю найденных объектов одного класса',
                 'Определение языковой группы пользовательского ввода']
        def records(items):
            return [Record(i, 'Русский', canonical(t), t) for i, t in enumerate(items)]
        train = records(words)
        test = records([w[:i] + 'я' + w[i:] for w in words for i in range(len(w))])
        expected = set()
        for a in train:
            for b in test:
                x, y = grams(a.key), grams(b.key)
                if len(x & y) / len(x | y) >= .85:
                    expected.add((a.number, b.number))
        self.assertTrue(expected)
        self.assertEqual(expected, {(d['train'], d['test']) for d in near_pairs(train, test)})

    def test_exclude_union_once(self):
        train = [('en', 'one two three')]
        test = [('en', 'ONE more'), ('en', 'new phrase'), ('en', 'two others')]
        self.assertEqual(list(filtered(train, test, {1, 3}, 3)), [('en', 'new')])

    def test_packaged_data(self):
        root = Path(__file__).parent
        audit_data = json.loads((root / 'data_audit.json').read_text(encoding='utf8'))
        results = json.loads((root / 'filtered_metrics.json').read_text(encoding='utf8'))
        self.assertFalse(audit_data['untested_languages'])
        self.assertFalse(audit_data['train']['insufficient'])
        self.assertFalse(audit_data['overlap']['conflicting_test_rows'])
        self.assertEqual(results['full']['excluded'], len(audit_data['overlap']['affected_test_rows']))
        for result in results.values():
            self.assertEqual(result['n'] + result['excluded'], audit_data['test']['total'])
