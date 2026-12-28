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
        self.calibrated = bank["weights"]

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
        base = np.exp(score - score.max())
        reads = np.array(
            [self.pointer(x), *routes(x, 1, len(score)), *routes(x, 2, len(score))]
        )
        return base / base.sum(), reads

    def generate(self, prompt, length, seed):
        rng = np.random.default_rng(seed)
        ids = [self.index.get(w, 0) for w in prompt]
        for _ in range(length):
            p = combine(*self.inspect(ids), ROUTED)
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


def allocations(model, rows):
    """One linear solve for mixture weights minimizing squared probability error."""
    gram = np.zeros((5, 5))
    rhs = np.zeros(5)
    for prefix, target in cases(rows):
        base, reads = model.inspect(prefix)
        delta = reads - reads.sum(1, keepdims=True) * base
        gram += delta @ delta.T
        rhs += delta[:, target] - delta @ base
    weights = np.linalg.lstsq(gram, rhs, rcond=None)[0].clip(0)
    return weights / max(1, weights.sum())
