"""Compile word relations from verse and grounding statements."""

import hashlib
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from grounding import generate
from writer import association, local_tables, reference

MODEL = Path(__file__).with_name("weights.npz")
BANDS = ((1, 1), (1, 5), (6, 16), (1, 64))
RANK = 64


def words(text):
    return re.findall(
        "[a-z]+",
        re.sub("(?<=[a-z])['’](?=[a-z])", "", text.lower().replace("&", " and ")),
    )


def poems(text):
    row = []
    note = False
    for line in text.splitlines():
        label = line.strip()
        if note or label.startswith("["):
            note = "]" not in line
        elif label and not label.isdigit() and label != "Walt Whitman":
            if line[0].isspace():
                row.extend(words(line))
            elif row:
                yield row
                row = []
    if row:
        yield row


def split(path):
    rows = list(poems(path.read_text(encoding="utf8")))
    if len(rows) < 10:
        raise ValueError("Expected indented verse with unindented titles")
    random.Random(97).shuffle(rows)
    cut = round(len(rows) / 10)
    return rows[cut:], rows[:cut]


def encode(rows, terms):
    index = {w: i for i, w in enumerate(terms)}
    return [np.array([index.get(w, 0) for w in row], dtype=int) for row in rows]


def counts(rows, n, lag):
    pairs = np.concatenate([row[:-lag] * n + row[lag:] for row in rows])
    return np.bincount(pairs, minlength=n * n).reshape(n, n)


def bootstrap_tables(rows, n):
    for start, stop in BANDS:
        table = np.zeros((n, n))
        events = []
        for lag in range(start, stop + 1):
            c = counts(rows, n, lag)
            if c.sum():
                events.append(c.sum())
                table += c / events[-1]
        if not events:
            raise ValueError("Need longer poems for the lag bands")
        table *= np.mean(events)
        yield table


def project(tables):
    blocks = []
    for table in tables:
        if not table.sum():
            raise ValueError("Insufficient recurring contexts to compile a relation")
        expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
        score = (
            np.log((table / expected.clip(1e-12)).clip(1)) * table / (table + 5) / 0.35
        )
        score -= score.mean(1, keepdims=True)
        eig, u = np.linalg.eigh(score @ score.T)
        left = u[:, -RANK:]
        root = eig[-RANK:].clip(1e-12) ** 0.25
        blocks.extend([left * root, (score.T @ left) / root])
    m = np.column_stack(blocks) * RANK**0.25
    _, axes = np.linalg.eigh(m.T @ m)
    projection = axes[:, -256:]
    return m @ projection, projection.T


def embedding(rows, n):
    seed, axes = project(bootstrap_tables(rows, n))
    q, k = np.split(seed @ axes[:, -2 * RANK:], 2, axis=1)
    ref = reference(rows)
    print("Supported histories:", ref["supported"].sum(),
          "with a shift:", (ref["shift"].sum(1) > 0).sum())

    def tables():
        yield from local_tables(ref, n)
        yield association(rows, q @ k.T / np.sqrt(RANK))

    return project(tables())


def forecast(e, c, prior):
    """Project a smoothed conditional lift in frequency-weighted coordinates."""
    table = np.log1p(c / (32 * prior))
    table -= (table @ prior)[:, None]
    rows = c.sum(1) + 1
    x = np.sqrt(rows / rows.sum())[:, None]
    y = np.sqrt(prior)[:, None]
    left, r = np.linalg.qr(x * e)
    right, s = np.linalg.qr(y * e)
    core = (left * x).T @ table @ (right * y)
    u, d, vt = np.linalg.svd(core, full_matrices=False)
    root = np.sqrt(d[:RANK]) * RANK**0.25
    return np.linalg.solve(r, u[:, :RANK] * root), np.linalg.solve(
        s, vt[:RANK].T * root
    )


def successor_tables(rows, n):
    # Store counts, never a dense vocabulary cube or cross-poem transitions.
    pairs = counts(rows, n, 1)
    i, j = np.nonzero(pairs)
    triples = np.concatenate(
        [np.column_stack((row[:-2], row[1:-1], row[2:])) for row in rows]
    )
    keys, frequency = np.unique(
        triples[triples.all(axis=1)], axis=0, return_counts=True
    )
    return np.column_stack((i, j, pairs[i, j])), np.column_stack((keys, frequency))


def corpus_digest(path, statements):
    extra = ("\n".join(statements) + "\n").encode()
    return hashlib.sha256(path.read_bytes() + extra).hexdigest()


def build(path):
    train, test = split(path)
    train = train[len(test) :]  # Reserve development poems as well.
    statements = list(generate())
    streams = train + [words(sentence) for sentence in statements]
    bank = compile_rows(streams, corpus_digest(path, statements))
    np.savez(MODEL, **bank)
    print(
        len(train), "construction poems,", len(statements), "grounding statements,",
        sum(map(len, streams)), "positions,", len(test), "held-out poems,",
        len(bank["terms"]) - 1, "words",
    )


def forward_operators(rows, e, p, dim=64):
    """Compile Burst (H_1..12) and Chiral (J_16) forward-projection operators."""
    # Top-dim coordinates of the embedding, unit-normalized per word, <unk> zeroed.
    u = e[:, -dim:].astype(np.float64)
    u = u / np.linalg.norm(u, axis=1, keepdims=True).clip(1e-12)
    u[0] = 0.0
    # IDF weights (negative log prior), normalized to mean 1 over known words.
    idf = -np.log(p.clip(1e-12))
    idf[0] = 0.0
    idf /= idf[1:].mean().clip(1e-12)
    uw = u * idf[:, None]

    # Burst operator H: symmetric short-range thematic covariance (lags 1..12).
    h_mat = np.zeros((dim, dim), dtype=np.float64)
    h_total = 0.0
    for lag in range(1, 13):
        w = 1.0 / np.sqrt(lag)
        c = np.zeros((dim, dim), dtype=np.float64)
        n_pairs = 0
        for row in rows:
            if len(row) > lag:
                a, b = row[:-lag], row[lag:]
                valid = (a != 0) & (b != 0)
                if valid.any():
                    c += uw[a[valid]].T @ u[b[valid]]
                    n_pairs += int(valid.sum())
        if n_pairs:
            h_mat += w * (c / n_pairs)
            h_total += w
    if h_total > 0:
        h_mat /= h_total
    h_mat = 0.5 * (h_mat + h_mat.T)

    # Chiral operator J_16: skew-symmetric directional sweep at lag 16.
    c16 = np.zeros((dim, dim), dtype=np.float64)
    n16 = 0
    for row in rows:
        if len(row) > 16:
            a, b = row[:-16], row[16:]
            valid = (a != 0) & (b != 0)
            if valid.any():
                c16 += uw[a[valid]].T @ u[b[valid]]
                n16 += int(valid.sum())
    if n16:
        c16 /= n16
    j_mat = 0.5 * (c16 - c16.T)

    # Long-range associative operator L_9..64 (compiled head_1 from ex124).
    long_h = np.zeros((dim, dim), dtype=np.float64)
    l_total = 0.0
    for lag in range(9, 65):
        w = 1.0 / np.sqrt(lag)
        c = np.zeros((dim, dim), dtype=np.float64)
        n_pairs = 0
        for row in rows:
            if len(row) > lag:
                a, b = row[:-lag], row[lag:]
                valid = (a != 0) & (b != 0)
                if valid.any():
                    c += uw[a[valid]].T @ u[b[valid]]
                    n_pairs += int(valid.sum())
        if n_pairs:
            long_h += w * (c / n_pairs)
            l_total += w
    if l_total > 0:
        long_h /= l_total

    # Causal Cause->Consequence space (ex123m): rank-32 asymmetric SVD of
    # non-repeating within-stream content-word transitions (lags 1..8).
    n_vocab = len(p)
    content = idf >= 0.70
    content[0] = False
    nc = np.zeros((n_vocab, n_vocab), dtype=np.float64)
    for lag in range(1, 9):
        w = 1.0 / np.sqrt(lag)
        for row in rows:
            if len(row) > lag:
                a, b = row[:-lag], row[lag:]
                valid = content[a] & content[b] & (a != b)
                if valid.any():
                    np.add.at(nc, (a[valid], b[valid]), w)
    total_nc = float(nc.sum())
    if total_nc > 0:
        rs = nc.sum(axis=1, keepdims=True)
        cs = nc.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi_c = np.log((nc * total_nc) / np.maximum(rs * cs, 1e-12))
        ppmi_c = np.where(nc > 0, np.maximum(pmi_c, 0.0) * (nc / (nc + 2.0)), 0.0)
        rng_c = np.random.default_rng(123)
        k_c = min(48, n_vocab)
        Y_c = ppmi_c @ rng_c.normal(size=(n_vocab, k_c))
        for _ in range(2):
            Y_c = ppmi_c @ (ppmi_c.T @ Y_c)
        Q_c, _ = np.linalg.qr(Y_c)
        Ub_c, s_c, Vt_c = np.linalg.svd(Q_c.T @ ppmi_c, full_matrices=False)
        U_c = Q_c @ Ub_c
        r_c = min(32, len(s_c))
        sq_c = np.sqrt(np.maximum(s_c[:r_c], 0.0))
        causal_u = U_c[:, :r_c] * sq_c[None, :]
        causal_v = Vt_c[:r_c, :].T * sq_c[None, :]
        causal_u[0] = 0.0
        causal_v[0] = 0.0
    else:
        causal_u = np.zeros((n_vocab, 32), dtype=np.float64)
        causal_v = np.zeros((n_vocab, 32), dtype=np.float64)

    return (
        u.astype("f"),
        idf.astype("f"),
        h_mat.astype("f"),
        j_mat.astype("f"),
        long_h.astype("f"),
        causal_u.astype("f"),
        causal_v.astype("f"),
    )


def compile_rows(train, digest):
    freq = Counter(w for row in train for w in row)
    terms = ["<unk>"] + [w for w, _ in freq.most_common(2048)]
    n = len(terms)
    if n < 257:
        raise ValueError("Need at least 256 distinct construction words")
    rows = encode(train, terms)
    freq = np.bincount(np.concatenate(rows), minlength=n) + 1
    p = freq / freq.sum()
    e, bands = embedding(rows, n)
    lag = [forecast(e, counts(rows, n, k), p) for k in range(1, 5)]
    pairs, triples = successor_tables(rows, n)
    proj_unit, proj_idf, burst_h, chiral_j, long_h, causal_u, causal_v = forward_operators(rows, e, p)
    bank = {
        "pairs": pairs,
        "triples": triples,
        "digest": digest,
        "terms": np.array(terms),
        "prior": p,
        "embedding": e,
        "association": bands[:, -2 * RANK:],
        "lag": np.array(lag),
        "proj_unit": proj_unit,
        "proj_idf": proj_idf,
        "burst_h": burst_h,
        "chiral_j": chiral_j,
        "long_h": long_h,
        "causal_u": causal_u,
        "causal_v": causal_v,
    }
    return bank


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
