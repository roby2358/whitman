"""Vocabulary forecasts and prefix-only reads."""

import numpy as np

WINDOW = 257
# Pointer, direct and follow-up at the latest cue, then at the previous cue.
ROUTED = np.array([0.10, 0.06, 0.01, 0.01, 0.01])


def routes(x, lag, size):
    """Follow complete earlier edges. Missing second links abstain."""
    empty = np.zeros(size)
    if len(x) <= lag + 1 or not x[-lag]:
        return empty, empty
    a, b = x[: -lag - 1], x[1:-lag]
    valid = (a != 0) & (b != 0)
    a, b = a[valid], b[valid]
    degree = np.bincount(a, minlength=size)
    first = np.bincount(b[a == x[-lag]], minlength=size) / max(1, degree[x[-lag]])
    second = np.bincount(b, weights=first[a] / degree[a], minlength=size)
    return first, second


def combine(base, reads, weights):
    vote = weights @ reads
    return (1 - vote.sum()) * base + vote


class Invention:
    """Reallocate only the routed probability reserved for unseen words."""

    def __init__(self, bank):
        if "association" not in bank:
            raise SystemExit("Outdated checkpoint. Run just build again.")
        self.prior = 32 * bank["prior"]
        self.prior[0] = 0
        self.pairs = {}
        self.triples = {}
        for a, b, n in bank["pairs"]:
            if b:
                self.pairs.setdefault(a, {})[b] = n
        for a, b, c, n in bank["triples"]:
            self.triples.setdefault((a, b), {})[c] = n
        # The final pair of band factors addresses lags 1–64.
        width = bank["lag"].shape[-1]
        q, k = np.split(bank["embedding"] @ bank["association"], 2, axis=1)
        self.topic = (q @ k.T / np.sqrt(width)).astype("f")

    def apply(self, prefix, base, routed):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        if not len(x):
            return routed.copy()
        seen = np.unique(x)
        mass = 1 - routed[seen].sum()
        if mass <= 0 or len(seen[seen != 0]) == len(base) - 1:
            return routed.copy()
        context = x[-64:-4]
        lift = self.topic[context].mean(0) if len(context) else 0
        long = base**0.6 * np.exp(lift)
        local = self.prior.copy()
        for word, count in self.pairs.get(x[-1], {}).items():
            local[word] += count
        local[seen] = long[seen] = 0
        unseen = 0.5 * (local / local.sum() + long / long.sum())

        suffix = np.zeros_like(base)
        for word, count in self.triples.get(tuple(x[-2:]), {}).items():
            suffix[word] = count
        suffix[seen] = 0
        support = suffix.sum()
        if support:
            weight = min(0.25, support / (support + 32))
            unseen = (1 - weight) * unseen + weight * suffix / support
        result = mass * unseen
        result[seen] = routed[seen]
        return result


class ForwardProjection:
    """Exact-intertwiner EMA heads (Burst, Chiral, Arch) and exact-ID content carryover."""

    def __init__(
        self,
        bank,
        burst_weight=0.18,
        chiral_weight=0.06,
        arch_weight=0.04,
        copy_weight=0.50,
        content_idf=0.70,
    ):
        if "burst_h" not in bank or "chiral_j" not in bank:
            raise SystemExit("Outdated checkpoint. Run just build again.")
        self.burst_weight = burst_weight
        self.chiral_weight = chiral_weight
        self.arch_weight = arch_weight
        self.copy_weight = copy_weight
        u = bank["proj_unit"].astype(np.float64)
        idf = bank["proj_idf"].astype(np.float64)
        self.uw = u * idf[:, None]
        self.content_mask = idf >= content_idf
        self.content_mask[0] = False
        self.burst_map = (bank["burst_h"].astype(np.float64) @ u.T).astype("f")
        self.chiral_map = (bank["chiral_j"].astype(np.float64) @ u.T).astype("f")
        self.arch_map = u.T.astype("f")
        self.g_burst = 1.0 - 2.0 ** (-1.0 / 8.0)
        self.g_chiral = 1.0 - 2.0 ** (-1.0 / 16.0)

    @staticmethod
    def _ema(vecs, g):
        n = len(vecs)
        if n == 1:
            return vecs[0]
        # Exact intertwiner weights: oldest gets (1-g)^(n-1), newest gets g.
        pows = (1.0 - g) ** np.arange(n - 1, -1, -1, dtype=np.float64)
        w = pows * g
        w[0] = pows[0]
        return w @ vecs

    @staticmethod
    def _zscore(v):
        known = v[1:]
        std = float(known.std())
        if std < 1e-12:
            return np.zeros_like(v)
        out = (v - float(known.mean())) / std
        out[0] = 0.0
        return out

    def score(self, x):
        known = x[x != 0]
        if not len(known):
            return 0.0
        vecs = self.uw[known]
        total = np.zeros(self.burst_map.shape[1], dtype=np.float64)
        if self.burst_weight:
            s_b = self._ema(vecs[-64:], self.g_burst)
            total += self.burst_weight * self._zscore(s_b @ self.burst_map)
        if self.chiral_weight:
            s_c = self._ema(vecs[-64:], self.g_chiral)
            total += self.chiral_weight * self._zscore(s_c @ self.chiral_map)
        if self.arch_weight and len(known) >= 16:
            s_a = vecs[:16].mean(axis=0)
            total += self.arch_weight * self._zscore(s_a @ self.arch_map)
        if self.copy_weight:
            pref_content = np.unique(known[self.content_mask[known]])
            if len(pref_content):
                total[pref_content] += self.copy_weight
        return total


class Model:
    def __init__(self, bank):
        self.terms = bank["terms"]
        self.index = dict(zip(self.terms, range(len(self.terms))))
        self.logp = np.log(bank["prior"])
        self.logp[0] = -np.inf
        qk = bank["embedding"] @ bank["lag"]
        self.lags = [(q @ k.T / np.sqrt(q.shape[1])).astype("f") for q, k in qk]
        q = qk[0, 0]
        self.unit = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
        self.forward = ForwardProjection(bank)
        self.invention = Invention(bank)

    def pointer(self, x):
        if not len(x) or not x[-1]:
            return np.zeros(len(self.terms))
        cue = x[-1]
        score = 0.5 * self.lags[0][cue, x]
        score[1:] += 2 * (self.unit[x[:-1]] @ self.unit[cue]) * (x[:-1] != 0)
        score[x == 0] = -np.inf
        vote = np.exp(score - score.max()) / np.sqrt(np.arange(len(x), 0, -1))
        return np.bincount(x, weights=vote / vote.sum(), minlength=len(self.terms))

    def inspect(self, prefix):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        score = self.logp.copy()
        for k, token in enumerate(x[::-1][:4]):
            score += self.lags[k][token] / (k + 1)
        score += self.forward.score(x)
        base = np.exp(score - score.max())
        reads = np.array(
            [self.pointer(x), *routes(x, 1, len(score)), *routes(x, 2, len(score))]
        )
        return base / base.sum(), reads

    def predict(self, prefix):
        base, reads = self.inspect(prefix)
        return self.invention.apply(prefix, base, combine(base, reads, ROUTED))

    def generate(self, prompt, length, seed):
        rng = np.random.default_rng(seed)
        ids = [self.index.get(w, 0) for w in prompt]
        for _ in range(length):
            p = self.predict(ids)
            # Sampling policy only. Keep repeated words possible.
            p[ids[-8:]] *= 0.5
            top = np.argsort(-p, kind="stable")[:32]
            ids.append(rng.choice(top, p=p[top] / p[top].sum()))
        return " ".join(self.terms[ids[len(prompt) :]])


def cases(rows):
    for row in rows:
        for i in range(1, len(row)):
            if row[i]:
                yield row[max(0, i - WINDOW) : i], row[i]
