"""Compile four fixed attention operations over frozen corpus evidence."""

from collections import defaultdict
from itertools import combinations

import numpy as np

WIDTH = 5
SLOTS = list(combinations(range(WIDTH), 3))


def contexts(rows):
    # Columns are current ID followed by predecessors, most recent first.
    return np.concatenate(
        [
            np.lib.stride_tricks.sliding_window_view(
                np.pad(row, (WIDTH, 0)), WIDTH + 1
            )[:, ::-1]
            for row in rows
        ]
    )


def pointers(row):
    for a, b, c in SLOTS:
        if row[a] and row[b] and row[c]:
            yield (a, b, c, int(row[a]), int(row[b]), int(row[c]))


def reference(rows):
    x = contexts(rows)
    valid = x[:, 0] != 0
    source = x[:, 1:]
    index = defaultdict(list)
    for i in np.flatnonzero(valid):
        for key in pointers(source[i]):
            index[key].append(i)
    stable = np.zeros(source.shape)
    shift = np.zeros_like(stable)
    supported = np.zeros(len(x), bool)
    for i in np.flatnonzero(valid):
        neighbors = set()
        for key in pointers(source[i]):
            neighbors.update(index[key])
        neighbors.discard(i)
        if len(neighbors) < 8:
            continue
        supported[i] = True
        matches = x[sorted(neighbors)]
        same = matches[:, 1:] == source[i]
        stable[i] = same.mean(0)
        _, ends = np.unique(matches[:, 0], return_inverse=True)
        marginal = np.bincount(ends) / len(ends)
        for j in range(WIDTH):
            freq = np.bincount(ends[same[:, j]], minlength=len(marginal))
            conditional = (freq + 4 * marginal) / (freq.sum() + 4)
            shift[i, j] = 0.5 * np.abs(conditional - marginal).sum()
    return {"x": x, "stable": stable, "shift": shift, "supported": supported}



def local_tables(ref, n):
    """The gate selects windows independently of credit within a window."""
    x = ref["x"]
    src, target = x[:, 1:], x[:, 0]
    mask = (src != 0) & (target[:, None] != 0)
    stable = ref["stable"]
    frame = stable.copy()
    frame[~ref["supported"]] = [1, 0, 0, 0, 0]
    variation = 1 - stable
    variation[(variation * mask).sum(1) == 0] = 1
    eligible = ref["supported"] & (ref["shift"].sum(1) > 0)
    addresses = (src * n + target[:, None]).ravel()
    for scores in (frame, variation, eligible[:, None]):
        weight = scores * mask
        shares = weight / weight.sum(1, keepdims=True).clip(1e-12)
        yield np.bincount(addresses, weights=shares.ravel(), minlength=n*n).reshape(n, n)


def association(rows, logits):
    """Softmax over known predecessors within each poem."""
    table = np.zeros_like(logits)
    for row in rows:
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(row, (64, 0)), 65)
        for start in range(0, len(row), 4096):
            chunk = windows[start:start + 4096]
            src, target = chunk[:, :64], chunk[:, 64, None]
            mask = (src != 0) & (target != 0)
            scores = np.where(mask, logits[src, target], -np.inf)
            maximum = scores.max(1, keepdims=True)
            weights = np.exp(scores - np.where(np.isfinite(maximum), maximum, 0))
            weights /= weights.sum(1, keepdims=True).clip(1e-30)
            np.add.at(table, (src, target), weights)
    return table
