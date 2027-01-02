"""Compile a three-layer pure-calculated language model from verse and grounding statements."""

import hashlib
import random
from pathlib import Path

import numpy as np

from bpe import BPECodec, VOCAB_SIZE, normalize, train_bpe
from ccg import compile_ccg
from grounding import generate_triples
from newton import compile_newton_residual
from permission import compile_permission
from writer import association, local_tables, reference

MODEL = Path(__file__).with_name("weights.npz")
BANDS = ((1, 1), (1, 5), (6, 16), (1, 64))
RANK = 128
EMBED_DIM = 512
PROJ_DIM = 128
ID_DIM = 64
N_LAGS = 6
RHO_FAST = 0.75
RHO_SLOW = 0.98
N_PROTOTYPES = 256
PROTO_BETA = 24.0
RESIDUAL_SAMPLES = 16000
MEM_ID_DIM = 32
MEM_MIN_COUNT = 2
MEM_TOP_K = 8


def words(text):
    return normalize(text)


def poems(text):
    lines = []
    note = False
    for line in text.splitlines():
        label = line.strip()
        if note or label.startswith("["):
            note = "]" not in line
        elif label and not label.isdigit() and label != "Walt Whitman":
            if line[0].isspace():
                lines.append(label)
            elif lines:
                yield "\n".join(lines)
                lines = []
    if lines:
        yield "\n".join(lines)


def split(path):
    rows = list(poems(path.read_text(encoding="utf8")))
    if len(rows) < 10:
        raise ValueError("Expected indented verse with unindented titles")
    random.Random(97).shuffle(rows)
    cut = round(len(rows) / 10)
    return rows[cut:], rows[:cut]


def encode(streams, terms, merges=None):
    """Encode text or word streams into token ID arrays."""
    if merges is not None and len(merges) > 0:
        codec = BPECodec(terms, merges)
        return [
            codec.encode_text(row) if isinstance(row, str) else codec.encode_words(row)
            for row in streams
        ]
    index = {w: i for i, w in enumerate(terms)}
    return [np.array([index.get(w, 0) for w in row], dtype=int) for row in streams]


def counts(rows, n, lag):
    parts = [row[:-lag] * n + row[lag:] for row in rows if len(row) > lag]
    if not parts:
        return np.zeros((n, n), dtype=int)
    pairs = np.concatenate(parts)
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
            raise ValueError("Need longer streams for the lag bands")
        table *= np.mean(events)
        yield table


def project(tables, rank=RANK, embed_dim=EMBED_DIM):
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
        r = min(rank, u.shape[1])
        left = u[:, -r:]
        root = eig[-r:].clip(1e-12) ** 0.25
        blocks.extend([left * root, (score.T @ left) / root])
    m = np.column_stack(blocks) * rank**0.25
    _, axes = np.linalg.eigh(m.T @ m)
    d = min(embed_dim, axes.shape[1])
    projection = axes[:, -d:]
    return m @ projection, projection.T


def embedding(rows, n):
    seed, axes = project(bootstrap_tables(rows, n))
    q, k = np.split(seed @ axes[:, -2 * RANK :], 2, axis=1)
    ref = reference(rows)
    print(
        "Supported histories:",
        ref["supported"].sum(),
        "with a shift:",
        (ref["shift"].sum(1) > 0).sum(),
    )

    def tables():
        yield from local_tables(ref, n)
        yield association(rows, q @ k.T / np.sqrt(RANK))

    return project(tables())


def forecast(e, c, prior, rank=RANK):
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
    k = min(rank, len(d))
    root = np.sqrt(d[:k]) * k**0.25
    return np.linalg.solve(r, u[:, :k] * root), np.linalg.solve(
        s, vt[:k].T * root
    )


def successor_tables(rows, n):
    pairs = counts(rows, n, 1)
    i, j = np.nonzero(pairs)
    parts = [
        np.column_stack((row[:-2], row[1:-1], row[2:])) for row in rows if len(row) > 2
    ]
    if parts:
        triples = np.concatenate(parts)
        keys, frequency = np.unique(
            triples[triples.all(axis=1)], axis=0, return_counts=True
        )
        triples_out = np.column_stack((keys, frequency))
    else:
        triples_out = np.zeros((0, 4), dtype=int)
    return np.column_stack((i, j, pairs[i, j])), triples_out


def compile_identity_codes(rows, n, dim=ID_DIM, sweeps=4):
    """Compile unit lexical identity codes by minimizing quadratic co-occurrence interference."""
    comp = np.zeros((n, n), dtype=np.float64)
    for row in rows:
        uniq = np.unique(row[row != 0])
        if len(uniq) > 1:
            # Weight by inverse stream length so long poems do not dominate.
            w = 1.0 / len(uniq)
            comp[np.ix_(uniq, uniq)] += w
    np.fill_diagonal(comp, 0.0)
    comp[0, :] = 0.0
    comp[:, 0] = 0.0

    rng = np.random.default_rng(27)
    codes = rng.normal(size=(n, dim))
    codes /= np.linalg.norm(codes, axis=1, keepdims=True).clip(1e-12)
    codes[0] = 0.0

    active = np.where(comp.sum(axis=1) > 0)[0]
    for _ in range(sweeps):
        for i in active:
            weights = comp[i]
            nz = np.nonzero(weights)[0]
            sub = codes[nz]
            gram = (sub * weights[nz, None]).T @ sub
            _, vecs = np.linalg.eigh(gram)
            codes[i] = vecs[:, 0]
    codes[0] = 0.0
    return codes.astype("f")


def forward_operators(rows, e, p, dim=PROJ_DIM):
    """Compile Layer-0 Burst, Chiral, Long, and asymmetric Cause->Consequence operators."""
    u = e[:, -dim:].astype(np.float64)
    u = u / np.linalg.norm(u, axis=1, keepdims=True).clip(1e-12)
    u[0] = 0.0

    idf = -np.log(p.clip(1e-12))
    idf[0] = 0.0
    idf /= idf[1:].mean().clip(1e-12)
    uw = u * idf[:, None]

    # Burst operator H: symmetric short-range covariance (lags 1..12).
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

    # Chiral operator J: skew-symmetric directional sweep at lag 16.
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

    # Long-range associative operator L (lags 9..64).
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

    # Asymmetric Cause->Consequence SVD over non-repeating content transitions (lags 1..8).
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
        k_c = min(80, n_vocab)
        y_c = ppmi_c @ rng_c.normal(size=(n_vocab, k_c))
        for _ in range(2):
            y_c = ppmi_c @ (ppmi_c.T @ y_c)
        q_c, _ = np.linalg.qr(y_c)
        ub_c, s_c, vt_c = np.linalg.svd(q_c.T @ ppmi_c, full_matrices=False)
        u_c = q_c @ ub_c
        r_c = min(64, len(s_c))
        sq_c = np.sqrt(np.maximum(s_c[:r_c], 0.0))
        causal_u = u_c[:, :r_c] * sq_c[None, :]
        causal_v = vt_c[:r_c, :].T * sq_c[None, :]
        causal_u[0] = 0.0
        causal_v[0] = 0.0
    else:
        causal_u = np.zeros((n_vocab, 64), dtype=np.float64)
        causal_v = np.zeros((n_vocab, 64), dtype=np.float64)

    return (
        u.astype("f"),
        idf.astype("f"),
        h_mat.astype("f"),
        j_mat.astype("f"),
        long_h.astype("f"),
        causal_u.astype("f"),
        causal_v.astype("f"),
    )


def _softmax(logits):
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / e.sum()


def _select_prototypes(states, n_proto=N_PROTOTYPES):
    """Deterministic farthest-point selection of unit situation prototypes."""
    norms = np.linalg.norm(states, axis=1, keepdims=True).clip(1e-12)
    unit = states / norms
    n = len(unit)
    k = min(n_proto, n)
    chosen = [0]
    min_dist = np.full(n, np.inf)
    for _ in range(1, k):
        sim = unit @ unit[chosen[-1]]
        dist = 1.0 - sim
        min_dist = np.minimum(min_dist, dist)
        chosen.append(int(np.argmax(min_dist)))
    return unit[chosen].astype("f")


def compile_deep_layers(
    rows,
    prior,
    e,
    lag_factors,
    proj_unit,
    proj_idf,
    id_codes,
    n_samples=RESIDUAL_SAMPLES,
):
    """Stage-wise closed-form compilation of Layer 1 (EMA + Projected-Delta) and Layer 2 (nonlinear bank)."""
    n_vocab = len(prior)
    logp = np.log(prior)
    logp[0] = -np.inf
    qk = e @ lag_factors
    lags = [(q @ k.T / np.sqrt(q.shape[1])).astype(np.float64) for q, k in qk]

    u = proj_unit.astype(np.float64)
    uw = u * proj_idf.astype(np.float64)[:, None]
    codes = id_codes.astype(np.float64)
    id_dim = codes.shape[1]
    proj_dim = u.shape[1]
    val_proj = u[:, :id_dim]
    val_proj = val_proj / np.linalg.norm(val_proj, axis=1, keepdims=True).clip(1e-12)
    val_proj[0] = 0.0

    # Collect stratified (state, target, layer0_logits) samples across streams.
    rng = np.random.default_rng(128)
    eligible = [idx for idx, r in enumerate(rows) if len(r) >= 4]
    rng.shuffle(eligible)

    h1_list = []
    targets = []
    l0_logits_list = []

    for r_idx in eligible:
        row = rows[r_idx]
        s_fast = np.zeros(proj_dim, dtype=np.float64)
        s_slow = np.zeros(proj_dim, dtype=np.float64)
        mat = np.zeros((id_dim, id_dim), dtype=np.float64)
        step = max(1, len(row) // 40)

        for t in range(len(row) - 1):
            tok = int(row[t])
            if tok != 0:
                vec = uw[tok]
                s_fast = RHO_FAST * s_fast + (1.0 - RHO_FAST) * vec
                s_slow = RHO_SLOW * s_slow + (1.0 - RHO_SLOW) * vec
                k_t = codes[tok]
                v_t = val_proj[tok]
                proj = float(v_t @ (mat @ k_t))
                mat += 0.5 * np.outer(v_t - proj * v_t, k_t)

            nxt = int(row[t + 1])
            if nxt != 0 and t >= 2 and (t % step == 0):
                k_q = codes[tok] if tok != 0 else np.zeros(id_dim)
                m_read = mat @ k_q
                h1 = np.concatenate([s_fast, s_slow, m_read])
                # Layer 0 base logits.
                z0 = logp.copy()
                for lag_i in range(min(N_LAGS, t + 1)):
                    z0 += lags[lag_i][int(row[t - lag_i])] / (lag_i + 1)
                h1_list.append(h1)
                targets.append(nxt)
                l0_logits_list.append(z0)
                if len(targets) >= n_samples:
                    break
        if len(targets) >= n_samples:
            break

    h1_mat = np.asarray(h1_list, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=int)
    z0_mat = np.asarray(l0_logits_list, dtype=np.float64)

    # Layer 1 closed-form ridge fit to Layer 0 residuals: r1 = onehot(y) - P0.
    p0 = np.exp(z0_mat - z0_mat.max(axis=1, keepdims=True))
    p0 /= p0.sum(axis=1, keepdims=True)
    r1 = -p0
    r1[np.arange(len(targets_arr)), targets_arr] += 1.0

    d1 = h1_mat.shape[1]
    reg1 = 1e-1 * len(h1_mat)
    gram1 = h1_mat.T @ h1_mat + reg1 * np.eye(d1)
    w1 = np.linalg.solve(gram1, h1_mat.T @ r1)
    w1[:, 0] = 0.0

    # Layer 2 nonlinear prototype bank on Layer 1 states, fitted to Layer 1 residuals.
    z1_mat = z0_mat + h1_mat @ w1
    p1 = np.exp(z1_mat - z1_mat.max(axis=1, keepdims=True))
    p1 /= p1.sum(axis=1, keepdims=True)
    r2 = -p1
    r2[np.arange(len(targets_arr)), targets_arr] += 1.0

    prototypes = _select_prototypes(h1_mat, N_PROTOTYPES)
    h1_unit = h1_mat / np.linalg.norm(h1_mat, axis=1, keepdims=True).clip(1e-12)
    sim = PROTO_BETA * (h1_unit @ prototypes.T)
    sim -= sim.max(axis=1, keepdims=True)
    proto_act = np.exp(sim)
    proto_act /= proto_act.sum(axis=1, keepdims=True)

    h2_mat = np.concatenate([h1_unit, proto_act], axis=1)
    d2 = h2_mat.shape[1]
    reg2 = 1e-1 * len(h2_mat)
    gram2 = h2_mat.T @ h2_mat + reg2 * np.eye(d2)
    w2 = np.linalg.solve(gram2, h2_mat.T @ r2)
    w2[:, 0] = 0.0

    return w1.astype("f"), prototypes.astype("f"), w2.astype("f")


def compile_memory_bank(rows, id_codes, min_count=MEM_MIN_COUNT, top_k=MEM_TOP_K):
    """Compile a separate 3-token context -> next-token key-value memory bank."""
    from collections import Counter

    ctx_counts = {}
    for row in rows:
        if len(row) < 4:
            continue
        for i in range(len(row) - 3):
            a, b, c, d = int(row[i]), int(row[i + 1]), int(row[i + 2]), int(row[i + 3])
            if a and b and c and d:
                bucket = ctx_counts.get((a, b, c))
                if bucket is None:
                    ctx_counts[(a, b, c)] = Counter({d: 1})
                else:
                    bucket[d] += 1

    # Unit-normalize the first MEM_ID_DIM coordinates of the identity codes.
    sub = id_codes[:, :MEM_ID_DIM].astype(np.float64)
    sub = sub / np.linalg.norm(sub, axis=1, keepdims=True).clip(1e-12)
    sub[0] = 0.0

    keys = []
    val_ids = []
    val_probs = []
    supports = []
    inv_root3 = 1.0 / np.sqrt(3.0)

    for (a, b, c), counter in ctx_counts.items():
        total = sum(counter.values())
        if total < min_count:
            continue
        key = np.concatenate([sub[a], sub[b], sub[c]]) * inv_root3
        top = counter.most_common(top_k)
        ids = np.zeros(top_k, dtype=np.int16)
        probs = np.zeros(top_k, dtype=np.float32)
        for j, (tok, cnt) in enumerate(top):
            ids[j] = tok
            probs[j] = cnt / total
        keys.append(key)
        val_ids.append(ids)
        val_probs.append(probs)
        supports.append(float(total))

    if not keys:
        return (
            np.zeros((0, 3 * MEM_ID_DIM), dtype="f"),
            np.zeros((0, top_k), dtype=np.int16),
            np.zeros((0, top_k), dtype="f"),
            np.zeros((0,), dtype="f"),
        )
    return (
        np.asarray(keys, dtype="f"),
        np.asarray(val_ids, dtype=np.int16),
        np.asarray(val_probs, dtype="f"),
        np.asarray(supports, dtype="f"),
    )


def corpus_digest(path, statements):
    extra = ("\n".join(statements) + "\n").encode()
    return hashlib.sha256(path.read_bytes() + extra).hexdigest()


def compile_rows(train_words, digest):
    terms, merges = train_bpe(train_words, vocab_size=VOCAB_SIZE)
    n = len(terms)
    if n < 257:
        raise ValueError("Need at least 256 distinct construction tokens")
    rows = encode(train_words, terms, merges)
    freq = np.bincount(np.concatenate(rows), minlength=n) + 1
    p = freq / freq.sum()

    # Layer 0: wide compiled semantic, directional, forward-projection, and identity operators.
    e, bands = embedding(rows, n)
    lag = np.array([forecast(e, counts(rows, n, k), p) for k in range(1, N_LAGS + 1)])
    pairs, triples = successor_tables(rows, n)
    proj_unit, proj_idf, burst_h, chiral_j, long_h, causal_u, causal_v = forward_operators(
        rows, e, p
    )
    id_codes = compile_identity_codes(rows, n)

    # Layers 1 & 2: stage-wise closed-form residual compilation + 3-token memory bank.
    layer1_w, layer2_proto, layer2_w = compile_deep_layers(
        rows, p, e, lag, proj_unit, proj_idf, id_codes
    )
    mem_keys, mem_val_ids, mem_val_probs, mem_support = compile_memory_bank(
        rows, id_codes
    )
    perm = compile_permission(rows, terms)
    ccg = compile_ccg(train_words, terms)

    return {
        "pairs": pairs,
        "triples": triples,
        "digest": digest,
        "terms": terms,
        "merges": merges,
        "prior": p,
        "embedding": e.astype("f"),
        "association": bands[:, -2 * RANK :].astype("f"),
        "lag": lag.astype("f"),
        "proj_unit": proj_unit,
        "proj_idf": proj_idf,
        "burst_h": burst_h,
        "chiral_j": chiral_j,
        "long_h": long_h,
        "causal_u": causal_u,
        "causal_v": causal_v,
        "id_codes": id_codes,
        "layer1_w": layer1_w,
        "layer2_proto": layer2_proto,
        "layer2_w": layer2_w,
        "mem_keys": mem_keys,
        "mem_val_ids": mem_val_ids,
        "mem_val_probs": mem_val_probs,
        "mem_support": mem_support,
        **perm,
        **ccg,
    }


def build(path):
    train, test = split(path)
    dev = train[: len(test)]
    train = train[len(test) :]  # Reserve development poems as well.
    statements = list(generate_triples())
    streams = train + statements
    bank = compile_rows(streams, corpus_digest(path, statements))
    bank.update(compile_newton_residual(bank, dev))
    np.savez(MODEL, **bank)
    print(
        len(train),
        "construction poems,",
        len(statements),
        "grounding statements,",
        len(test),
        "held-out poems,",
        len(bank["terms"]) - 1,
        "BPE tokens + <unk>",
    )


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
