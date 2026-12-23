import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from experiments import FILES
from verify import REPORTS, differences, groups, verify


class VerificationTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(set(REPORTS), set(FILES.values()))

    def test_confusion_change_at_same_accuracy(self):
        old = {'accuracy': .5, 'confusion': {'a': {'b': 1}}}
        new = {'accuracy': .5, 'confusion': {'a': {'c': 1}}}
        changes = list(differences(old, new, 'model'))
        self.assertEqual(len(changes), 2)
        self.assertIn('model.confusion.a.b', changes[0])
        self.assertIn('model.confusion.a.c', changes[1])

    def test_missing_size(self):
        self.assertTrue(list(differences(None, {'n': 10}, 'full')))

    def test_partitions(self):
        outside = [('ita', 'a'), ('cat', 'b'), ('fin', 'c')]
        sets = dict(groups([], outside))
        self.assertEqual(sets['calibration_languages'], outside[:1])
        self.assertEqual(sets['novel'], outside[1:2])
        self.assertEqual(sets['fresh'], outside[2:])

    def test_report_mismatch(self):
        with patch('verify.read', return_value=[]), patch('verify.load_model'), \
                patch('verify.measure', return_value=[('known', {'n': 1})]), \
                patch('verify.Path.read_text', return_value='{"10":{"n":2}}'), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(verify(['model1.json.gz'], ['10']), 1)
            self.assertIn('known.n', output.getvalue())
