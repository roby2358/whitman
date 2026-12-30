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
            p = combine(*model.inspect(ids), model.routed)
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
        routed = combine(base, reads, model.routed)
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
        # Permission-gated exact-ID content carryover (C_t >= 0.60).
        content_ids = np.flatnonzero(model.forward.content_mask)
        func_ids = np.flatnonzero(~model.forward.content_mask)
        cid, fid = int(content_ids[0]), int(func_ids[1])
        p_content = np.zeros(len(model.terms), dtype=np.float64)
        p_content[cid] = 1.0
        p_func = np.zeros(len(model.terms), dtype=np.float64)
        p_func[fid] = 1.0
        model.forward.copy_weight = 0.50
        s_open = model.forward.copy_score(np.array([cid]), p_content)
        s_closed = model.forward.copy_score(np.array([cid]), p_func)
        self.assertAlmostEqual(s_open[cid], 0.50, places=6)
        self.assertEqual(float(np.sum(s_closed)), 0.0)

    def test_event_read(self):
        with np.load(MODEL) as bank:
            m_off = Model(bank, event_weight=0.0)
            m_on = Model(bank, event_weight=0.20)
            for bad in (-0.1, 0.81, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    Model(bank, event_weight=bad)

        # Config isolation & disabled-mode 6-row contract
        self.assertEqual(m_off.routed[-1], 0.0)
        self.assertEqual(m_on.routed[-1], 0.20)
        rng = np.random.default_rng(97)
        x = rng.choice(np.arange(1, len(m_on.terms)), 128, replace=False)
        x[-17] = x[-49] = x[-1]
        b, d = int(x[-16]), int(x[-48])
        x_x, x_y = x.copy(), x.copy()
        x_x[-2], x_y[-2] = x[-18], x[-50]

        _, reads_off = m_off.inspect(x_x)
        self.assertEqual(reads_off.shape[0], 6)
        self.assertEqual(reads_off[5].sum(), 0.0)
        np.testing.assert_allclose(reads_off[0], m_off.pointer(x_x), atol=1e-12)

        # Paired-cue reversal with event_weight=0.20
        px = m_on.predict(x_x)
        py = m_on.predict(x_y)
        self.assertGreater(px[b], px[d])
        self.assertGreater(py[d], py[b])
        for p in (px, py):
            self.assertAlmostEqual(float(p.sum()), 1.0, places=10)
            self.assertEqual(p[0], 0.0)
            self.assertTrue(np.all(p >= 0.0))

        # Causal Zero r and Swap r via event_decode()
        rx, mx, ax = m_on.event_state(x_x)
        ry, my, ay = m_on.event_state(x_y)
        self.assertGreater(mx, 0.99)
        self.assertGreater(ax, 0.99)
        ev_zero = m_on.event_decode(x_x, np.zeros_like(rx), mx)
        self.assertAlmostEqual(ev_zero[b], ev_zero[d], places=12)
        ev_swap = m_on.event_decode(x_x, ry, mx)
        self.assertGreater(ev_swap[d], ev_swap[b])

        # Conflict attenuation: same cue X before both As
        x_conf = x_x.copy()
        x_conf[-50] = x_conf[-18]
        _, mc, ac = m_on.event_state(x_conf)
        self.assertGreater(mc, 0.99)
        self.assertLess(ac, 0.85)
        _, reads_conf = m_on.inspect(x_conf)
        self.assertLess(float(reads_conf[5].sum()), mc)

        # Structural abstention on short / unknown queries
        for short in ([], [1, 2], [1, 2, 0], [1, 0, 2]):
            r0, m0, a0 = m_on.event_state(short)
            self.assertEqual(m0, 0.0)
            self.assertEqual(a0, 0.0)
            self.assertTrue(np.all(r0 == 0.0))


if __name__ == "__main__":
    unittest.main()
