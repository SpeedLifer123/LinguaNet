import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import charcnn as cnn
import numpy as np
from main import classify, load_model


class CNNTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.params = [rng.normal(size=s) for s in
                       [(5, 2), (6, 4), (4,), (4, 12), (12,)]]
        self.params[0][0] = 0

    def test_derivatives(self):
        x = cnn.batch([[2, 3, 4], [3, 2]])
        y = [0, 3]
        _, grads = cnn.gradients(x, y, self.params)
        for param, grad in zip(self.params, grads):
            for index in np.ndindex(param.shape):
                if param is self.params[0] and index[0] == 0:
                    continue
                old = param[index]
                param[index] = old + 1e-5
                hi = cnn.gradients(x, y, self.params)[0]
                param[index] = old - 1e-5
                lo = cnn.gradients(x, y, self.params)[0]
                param[index] = old
                self.assertAlmostEqual(grad[index], (hi-lo)/2e-5, places=5)

    def test_padding(self):
        one = cnn.forward(cnn.batch([[2, 3]]), self.params)[0][0]
        two = cnn.forward(cnn.batch([[2, 3], [2, 3, 4, 3]]), self.params)[0][0]
        np.testing.assert_allclose(one, two)

    def test_roundtrip(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'cnn.npz'
            vocab = {'a': 2, 'b': 3, 'c': 4}
            cnn.save(path, vocab, self.params)
            loaded = load_model(path)
            self.assertEqual(classify('abc', loaded),
                             cnn.predict('abc', dict(vocab=vocab, params=self.params)))
            self.assertIsNone(classify('123', loaded))
