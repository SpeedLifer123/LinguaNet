"""Общий контракт CSV для обучения, контроля и пакетных прогнозов."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit import audit
from desktop import error_message, export_predictions, train_file
from experiments import labelled, compare_files
from main import DEMO, split_data


class CsvInputTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = folder / 'source.csv'
        self.target = folder / 'result.csv'

    def write(self, text):
        self.source.write_text(text, encoding='utf-8-sig', newline='')

    def test_delimiters(self):
        reference = None
        for sep in (',', ';', '\t'):
            with self.subTest(sep=sep):
                with self.source.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.writer(stream, delimiter=sep)
                    writer.writerows([(' Language ', 'TEXT'), ('ru', 'Я читаю, пишу; думаю'),
                                      ('ru', 'Книги на столе'), ('en', 'Here is a book'),
                                      ('en', 'Two\nlines of text')])
                result = train_file(self.source)
                if reference is None:
                    reference = result
                self.assertEqual(result, reference)
                self.assertEqual(audit(self.source)['train']['unique'], 4)
                self.assertEqual(labelled(self.source)[-1][1], 'Two\nlines of text')

    def test_quoted_and_blank(self):
        self.write('id;text\r\n1;"Мы читаем;\r\nкниги"\r\n2;\r\n')
        self.assertEqual(export_predictions(self.source, self.target, DEMO), 2)
        with self.target.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r['row'] for r in rows], ['1', '2'])
        self.assertEqual(rows[1]['language'], 'Не определён')
        self.assertNotIn('книги', self.target.read_text(encoding='utf8'))

    def test_duplicate_column(self):
        self.write('language,text, TEXT \nru,пример,другой')
        for action in (labelled, split_data, audit):
            with self.assertRaisesRegex(ValueError, 'повторяется'):
                action(self.source)
        with self.assertRaisesRegex(ValueError, 'повторяется'):
            export_predictions(self.source, self.target, DEMO)
        self.assertFalse(self.target.exists())

    def test_bad_width_after_multiline(self):
        for row in ('en', 'en,one,two'):
            self.write('language,text\nru,"две\nстроки"\n' + row)
            self.assertEqual(audit(self.source)['train']['issues'], {'columns': 1})
            for action in (split_data, labelled):
                with self.assertRaisesRegex(ValueError, 'Запись 2'):
                    action(self.source)
            with self.assertRaisesRegex(ValueError, 'Запись 2'):
                export_predictions(self.source, self.target, DEMO)
            self.assertFalse(self.target.exists())

    def test_unclosed_quote(self):
        self.write('language;text\nru;пример\nen;"never closed')
        with self.assertRaisesRegex(ValueError, 'Запись 2.*кавычки'):
            compare_files(self.source, self.target)
        self.assertFalse(self.target.exists())

    def test_unknown_encoding(self):
        self.source.write_bytes('text\nПривет'.encode('cp1251'))
        with self.assertRaisesRegex(ValueError, 'UTF-8'):
            export_predictions(self.source, self.target, DEMO)
        self.assertFalse(self.target.exists())

    def test_short_control(self):
        self.write('language;text\nen;no')
        self.assertEqual(labelled(self.source), [('Английский', 'no')])
        with self.assertRaisesRegex(ValueError, 'трёх букв'):
            split_data(self.source)

    def test_preexisting_target(self):
        self.write('text\nПример')
        self.target.write_bytes(b'original')
        with self.assertRaises(FileExistsError):
            export_predictions(self.source, self.target, DEMO)
        self.assertEqual(self.target.read_bytes(), b'original')

    def test_invalid_json_location(self):
        with self.assertRaises(json.JSONDecodeError) as caught:
            json.loads('{\n?}')
        self.assertIn('Строка 2, столбец 1', error_message(caught.exception))

class SplitRollbackTests(unittest.TestCase):
    def test_splitrollback(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        from experiments import save_split
        from unittest.mock import patch
        writer = csv.writer
        def interrupted(stream):
            if Path(stream.name).name == 'test.csv':
                raise OSError('disk full')
            return writer(stream)
        with patch('experiments.csv.writer', interrupted), self.assertRaises(OSError):
            save_split(Path(__file__).with_name('example.csv'), folder)
        self.assertFalse(list(folder.iterdir()))

class ExplicitDelimiterTests(unittest.TestCase):
    def test_explicitdelimiter(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        source.write_text('sep=;\nlanguage;text\nen;Hello, world', encoding='utf8')
        self.assertEqual(labelled(source), [('Английский', 'Hello, world')])
        source.write_text('sep=;\nlanguage,text\nen,hello', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'sep'):
            labelled(source)

class NullBytesTests(unittest.TestCase):
    def test_nullbytes(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        source.write_bytes(b'language,text\nen,hel\x00lo')
        with self.assertRaisesRegex(ValueError, 'Запись 1'):
            labelled(source)

class UnicodeSpreadsheetTests(unittest.TestCase):
    def test_unicodespreadsheet(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        source.write_text('language\ttext\nru\tТекст таблицы', encoding='utf-16')
        self.assertEqual(labelled(source), [('Русский', 'Текст таблицы')])

class CoverageGapTests(unittest.TestCase):
    def test_coveragegap(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        source.write_text('language,text\nen,hello\nru,привет', encoding='utf8')
        control = folder / 'control.csv'
        control.write_text('language,text\nen,world', encoding='utf8')
        self.assertEqual(audit(source, control)['untested_languages'], ['Русский'])

class InsufficientExamplesTests(unittest.TestCase):
    def test_insufficientexamples(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        source.write_text('language,text\nen,hello\nen,HELLO\nru,пример\nru,слово', encoding='utf8')
        self.assertEqual(audit(source)['train']['insufficient'], ['Английский'])

class CrossLabelsTests(unittest.TestCase):
    def test_crosslabels(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        source.write_text('language,text\nen,Hello', encoding='utf8')
        control = folder / 'control.csv'
        control.write_text('language,text\nde,HELLO!', encoding='utf8')
        self.assertEqual(audit(source, control)['overlap']['conflicting_test_rows'], [1])

class ShortOverlapTests(unittest.TestCase):
    def test_shortoverlap(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        source.write_text('language,text\nen,First line and more', encoding='utf8')
        control = folder / 'control.csv'
        control.write_text('language,text\nen,First line but different', encoding='utf8')
        self.assertEqual(audit(source, control)['overlap']['matching_starts'], {'10': 1, '30': 0})

class BatchRejectionsTests(unittest.TestCase):
    def test_batchrejections(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / 'data.csv'
        source.write_text('text\n123\nМы читаем книги', encoding='utf8')
        counts = export_predictions(source, folder / 'out.csv', DEMO, with_counts=True)
        self.assertEqual(counts, (2, 1))
