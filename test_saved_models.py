from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from shutil import copyfile
from unittest.mock import patch

from app import startup_model
from experiments import ALGORITHMS, FILES, load_saved, compare_files
from main import DEMO, MODEL_PATH


class SavedModelTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.bayes = self.folder / 'model2.json.gz'
        self.profile = self.folder / 'model1.json.gz'

    def test_inventory(self):
        self.assertEqual(set(ALGORITHMS), set(FILES.values()))
        for file in FILES.values():
            with self.subTest(file=file):
                model = load_saved(MODEL_PATH.with_name(file))
                self.assertEqual(model.get('algorithm'), ALGORITHMS[file])

    def test_default(self):
        copyfile(MODEL_PATH.with_name(self.bayes.name), self.bayes)
        model, warnings = startup_model(self.folder)
        self.assertEqual(model['algorithm'], 'bayes')
        self.assertFalse(warnings)

    def test_broken_default(self):
        self.bayes.write_bytes(b'broken')
        copyfile(MODEL_PATH, self.profile)
        model, warnings = startup_model(self.folder)
        self.assertIn('profiles', model)
        self.assertIsNot(model, DEMO)
        self.assertIn(self.bayes.name, warnings[0])

    def test_wrong_model_type(self):
        copyfile(MODEL_PATH, self.bayes)
        model, warnings = startup_model(self.folder)
        self.assertIs(model, DEMO)
        self.assertEqual(len(warnings), 2)

    def test_missing_both(self):
        model, warnings = startup_model(self.folder)
        self.assertIs(model, DEMO)
        self.assertEqual(len(warnings), 2)

    def test_damaged_npz(self):
        path = self.folder / 'model5.npz'
        path.write_bytes(b'bad data')
        with self.assertRaisesRegex(ValueError, 'model5.npz'):
            load_saved(path)

    def test_compare_does_not_substitute_demo(self):
        self.bayes.write_bytes(b'broken')
        source = self.folder / 'sample.csv'
        source.write_text('language,text\nru,Сегодня библиотека открыта', encoding='utf8')
        dest = self.folder / 'result.csv'
        with patch('experiments.MODEL_PATH', self.profile):
            with self.assertRaisesRegex(ValueError, 'model2.json.gz'):
                compare_files(source, dest)
        self.assertFalse(dest.exists())
