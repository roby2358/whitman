import unittest

import numpy as np

from compiler import MODEL, counts, encode, words
from model import ROUTED, Model, combine, routes


class Contracts(unittest.TestCase):
    def test_codec(self):
        self.assertEqual(
            words("O, loved! Pleas’d -- sailor's"), ["o", "loved", "pleasd", "sailors"]
        )
        (row,) = encode([["sea", "sand", "sea"]], ["<unk>", "sea"])
        self.assertEqual(row.tolist(), [1, 0, 1])

    def test_counts(self):
        c = counts([np.array([1, 0, 2]), np.array([3, 1])], 4, 2)
        self.assertEqual(c.sum(), 1)
        self.assertEqual(c[1, 2], 1)

    def test_exchange_and_order(self):
        for x, y in [(1, 2), (2, 1)]:
            for pairs in [[5, x, 6, y], [6, y, 5, x]]:
                row = np.array([1, 3, 2, 4, *pairs, 7, 8, 5, 9])
                direct, follow = routes(row, 2, 10)
                self.assertEqual(direct[x], 1)
                self.assertEqual(follow[x + 2], 0.5)
                self.assertEqual(follow[y + 2], 0)

    def test_partial_support(self):
        # 1 maps to 2 three times and 3 twice. Unknowns break unwanted edges.
        row = np.array([2, 4, 2, 5, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 3, 0, 1, 3, 0, 1])
        _, follow = routes(row, 1, 6)
        np.testing.assert_allclose(follow, [0, 0, 0, 0, 0.3, 0.3])
        base = np.eye(6)[1]
        np.testing.assert_allclose(
            combine(base, follow[None], np.array([0.5])), [0, 0.7, 0, 0, 0.15, 0.15]
        )

    def test_compiled(self):
        with np.load(MODEL) as bank:
            model = Model(bank)
        for ids in [[], [0], [1], [1, 2, 1], [0, 1, 2, 0] * 100]:
            p = combine(*model.inspect(ids), ROUTED)
            self.assertEqual(p[0], 0)
            self.assertAlmostEqual(p.sum(), 1)
            self.assertTrue(np.all(p >= 0))
        self.assertEqual(
            model.generate(["sea"], 12, 97), model.generate(["sea"], 12, 97)
        )


if __name__ == "__main__":
    unittest.main()
