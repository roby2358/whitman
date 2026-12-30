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

    def test_grounding(self):
        from grounding import generate

        sentences = list(generate())
        self.assertEqual(len(sentences), 7081)
        self.assertEqual(len(set(sentences)), len(sentences))
        self.assertEqual(sum(len(words(s)) for s in sentences), 50004)
        self.assertEqual(sentences, list(generate()))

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
            output = model.predict(ids)
            self.assertEqual(output[0], 0)
            self.assertAlmostEqual(output.sum(), 1)
            self.assertTrue(np.all(output >= 0))
            np.testing.assert_array_equal(output[ids], p[ids])
            self.assertEqual(p[0], 0)
            self.assertAlmostEqual(p.sum(), 1)
            self.assertTrue(np.all(p >= 0))
        self.assertEqual(
            model.generate(["sea"], 12, 97), model.generate(["sea"], 12, 97)
        )

    def test_invention_reference(self):
        from compiler import successor_tables

        with np.load(MODEL) as data:
            bank = dict(data)
        # The suffix contributes at most a quarter of the absent-word mass.
        a, b, c, d = 1, 2, 3, 4
        rows = [np.array([a, b, c])] * 50 + [np.array([a, b, d]), np.array([b, 0, c])]
        bank["pairs"], bank["triples"] = successor_tables(rows, len(bank["terms"]))
        model = Model(bank)
        x = np.array([a, b])
        base, reads = model.inspect(x)
        routed = combine(base, reads, ROUTED)
        actual = model.predict(x)
        model.invention.triples.clear()
        without = model.predict(x)
        suffix = np.zeros_like(base)
        suffix[c], suffix[d] = 50 / 51, 1 / 51
        expected = 0.75 * without + 0.25 * (1 - routed[x].sum()) * suffix
        expected[x] = routed[x]
        np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_writes(self):
        from writer import association, local_tables, reference

        rows = [np.array([1, 2, 3, 4, i, i]) for i in [5, 6] * 5]
        ref = reference(rows)
        self.assertFalse(reference(rows[:8])["supported"].any())
        self.assertTrue(ref["supported"][-1])
        frame, variation, gate = local_tables(ref, 7)
        self.assertEqual(frame[1, 2], 10)
        self.assertGreater(variation[5, 5], 0)
        self.assertAlmostEqual(gate.sum(), 10)
        np.testing.assert_allclose(gate[1:6, 5], 1)
        self.assertEqual(gate[6, 5], 0)
        table = association([np.array([1, 0, 2]), np.array([3])], np.zeros((4, 4)))
        self.assertEqual(table.sum(), 1)
        self.assertEqual(table[1, 2], 1)

    def test_forward_projection(self):
        with np.load(MODEL) as bank:
            model = Model(bank)
        # Exact EMA intertwiner: incremental update matches batch _ema.
        vecs = model.forward.uw[np.array([1, 2, 3, 4, 5])]
        g = model.forward.g_burst
        s = vecs[0].copy()
        for v in vecs[1:]:
            s = (1.0 - g) * s + g * v
        np.testing.assert_allclose(model.forward._ema(vecs, g), s, atol=1e-12)
        # Gated arch head: setting arch_weight=0 changes score on >=16-token prefixes.
        prefix = np.arange(1, 25)
        s_on = model.forward.score(prefix)
        model.forward.arch_weight = 0.0
        s_off = model.forward.score(prefix)
        self.assertFalse(np.allclose(s_on, s_off))
        # Exact-ID content carryover boosts prefix content words by copy_weight.
        content_ids = np.flatnonzero(model.forward.content_mask)
        cid = int(content_ids[0])
        model.forward.copy_weight = 0.0
        s_no_copy = model.forward.score(np.array([cid]))
        model.forward.copy_weight = 0.50
        s_copy = model.forward.score(np.array([cid]))
        self.assertAlmostEqual(s_copy[cid] - s_no_copy[cid], 0.50, places=6)


if __name__ == "__main__":
    unittest.main()
