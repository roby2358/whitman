"""Zero-gradient cross-world D4 relational intertwining, analogical projection,
and burstiness-bootstrapped raw-text relational matrix extraction."""

import re
from collections import Counter

import numpy as np


def _norm_frob(x):
    n = float(np.linalg.norm(x, "fro"))
    return x / max(n, 1e-12)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _tokenize_words(text):
    return re.findall(r"[a-z]+", re.sub(r"(?<=[a-z])['’](?=[a-z])", "", text.lower()))


def _split_clauses(text):
    return [c.strip() for c in re.split(r"[.!?;:\n]+", text) if c.strip()]


def write_pdelta(mat, key, val, beta=1.0):
    """Projected-Delta write: M <- M + beta * (v - (v^T M k) v) k^T."""
    proj = float(val @ (mat @ key))
    mat += beta * np.outer(val - proj * val, key)


def structural_signature(mats, code):
    """Coordinate-free structural signature over one or more relational matrices."""
    feats = []
    for m in mats:
        m1 = m @ code
        mt1 = m.T @ code
        m2 = m @ m1
        mt2 = m.T @ mt1
        feats.extend(
            [
                float(np.linalg.norm(m1)),
                float(np.linalg.norm(mt1)),
                float(np.linalg.norm(m2)),
                float(np.linalg.norm(mt2)),
            ]
        )
    return np.array(feats, dtype=np.float64)


def zero_anchor_init(codes, src_ids, tgt_ids, ms_list, mt_list, tau=0.25):
    """Initialize a cross-world correspondence S0 from structural signatures alone."""
    d = codes.shape[1]
    s0 = np.zeros((d, d), dtype=np.float64)
    s_sigs = np.array([structural_signature(ms_list, codes[i]) for i in src_ids])
    t_sigs = np.array([structural_signature(mt_list, codes[j]) for j in tgt_ids])
    for a_i, u in enumerate(src_ids):
        dists = np.sum((t_sigs - s_sigs[a_i]) ** 2, axis=1)
        w = np.exp(-dists / tau)
        w /= max(float(w.sum()), 1e-12)
        for b_j, v in enumerate(tgt_ids):
            s0 += w[b_j] * np.outer(codes[u], codes[v])
    return _norm_frob(s0)


def solve_intertwiner(ms_list, mt_list, s0, gamma=0.25, steps=50):
    """Solve the anchored multi-relation D4 intertwining objective in matrix space."""
    d = s0.shape[0]
    a_l = np.zeros((d, d), dtype=np.float64)
    a_r = np.zeros((d, d), dtype=np.float64)
    lip = gamma
    for ms, mt in zip(ms_list, mt_list):
        a_l += ms.T @ ms + ms @ ms.T
        a_r += mt @ mt.T + mt.T @ mt
        lip += 4.0 * float(np.linalg.norm(ms, 2) * np.linalg.norm(mt, 2))
    lip += float(np.linalg.norm(a_l, 2) + np.linalg.norm(a_r, 2))
    eta = 0.9 / max(lip, 1e-6)
    s = s0.copy()
    for _ in range(steps):
        cross = np.zeros((d, d), dtype=np.float64)
        for ms, mt in zip(ms_list, mt_list):
            cross += ms.T @ s @ mt + ms @ s @ mt.T
        grad = a_l @ s + s @ a_r - 2.0 * cross + gamma * (s - s0)
        s = s - eta * grad
    return _norm_frob(s)


def project_operator(s_mat, ms):
    """Project a source relational operator into target coordinates: S^T M_S S."""
    return s_mat.T @ ms @ s_mat


class RelationalExtractor:
    """Burstiness-bootstrapped raw-text -> typed {M^(r)} extractor and contextual endpoint scorer."""

    def __init__(self, vocab_size=2048, n_rel_types=4, dim=64):
        self.vocab_size = vocab_size
        self.n_rel_types = n_rel_types
        self.dim = dim
        self.terms = []
        self.w2i = {}
        self.b_pct = None
        self.f_tables = {}
        self.slot_mu = 0.5
        self.slot_sd = 1.0
        self.entities = set()
        self.bridge_to_rel = {}
        self.codes = None

    def fit(self, passages, seed=132):
        """Compile burstiness percentiles, slot tables, R relation clusters, and D27 identity codes."""
        freq = Counter()
        rows = []
        for text in passages:
            toks = _tokenize_words(text)
            freq.update(toks)
            rows.append(toks)

        self.terms = ["<unk>"] + [w for w, _ in freq.most_common(self.vocab_size - 1)]
        self.w2i = {w: i for i, w in enumerate(self.terms)}
        n = len(self.terms)
        id_rows = [np.array([self.w2i.get(w, 0) for w in toks], dtype=int) for toks in rows]

        # 1. Document-conditioned excess recurrence (burstiness B_w -> within-frequency percentile b_w).
        tok_c = np.bincount(np.concatenate(id_rows), minlength=n)
        obs_pairs = np.zeros(n, dtype=np.float64)
        doc_len_pairs = 0.0
        total_n = 0.0
        for r in id_rows:
            L = len(r)
            if L < 2:
                continue
            doc_len_pairs += L * (L - 1)
            total_n += L
            uniq, cnts = np.unique(r, return_counts=True)
            obs_pairs[uniq] += cnts * (cnts - 1)
        exp_pairs = tok_c * np.maximum(tok_c - 1, 0) * (doc_len_pairs / max(total_n * (total_n - 1), 1.0))
        burst_raw = np.log((obs_pairs + 5.0) / (exp_pairs + 5.0))
        burst_raw[0] = 0.0

        b_pct = np.full(n, 0.5, dtype=np.float64)
        b_pct[0] = 0.01
        log_f = np.log1p(tok_c[1:])
        bands = np.floor(log_f * 2.0).astype(int)
        for b_id in np.unique(bands):
            m_idx = np.where(bands == b_id)[0] + 1
            vals = burst_raw[m_idx]
            if len(vals) > 1:
                order = np.argsort(vals)
                ranks = np.empty_like(order, dtype=np.float64)
                ranks[order] = (np.arange(len(vals)) + 0.5) / len(vals)
                b_pct[m_idx] = np.clip(ranks, 0.02, 0.98)
        self.b_pct = b_pct

        # 2. Contextual endpoint slot tables F_delta(u) for delta in {-2, -1, +1, +2}.
        b_mean = float(np.sum(b_pct[1:] * tok_c[1:]) / max(tok_c[1:].sum(), 1))
        self.f_tables = {}
        for delta in (-2, -1, 1, 2):
            sum_b = np.zeros(n, dtype=np.float64)
            cnt_u = np.zeros(n, dtype=np.float64)
            for r in id_rows:
                if len(r) <= abs(delta):
                    continue
                u_toks = r[:delta] if delta < 0 else r[delta:]
                x_toks = r[-delta:] if delta < 0 else r[:-delta]
                valid = (u_toks != 0) & (x_toks != 0)
                if np.any(valid):
                    np.add.at(sum_b, u_toks[valid], b_pct[x_toks[valid]])
                    np.add.at(cnt_u, u_toks[valid], 1.0)
            self.f_tables[delta] = (sum_b + 20.0 * b_mean) / (cnt_u + 20.0)
            self.f_tables[delta][0] = b_mean

        slot_samples = []
        for r in id_rows[:300]:
            for j in range(1, len(r)):
                num, den = 0.0, 0.0
                for delta in (-2, -1):
                    if 0 <= j + delta < len(r) and r[j + delta] != 0:
                        w = 1.0 / abs(delta)
                        num += w * self.f_tables[delta][r[j + delta]]
                        den += w
                if den > 0:
                    slot_samples.append(num / den)
        self.slot_mu = float(np.mean(slot_samples)) if slot_samples else 0.5
        self.slot_sd = float(np.std(slot_samples) + 1e-8) if slot_samples else 1.0

        # 3. Burstiness-guided entity vs. bridge split and R-cluster relation discovery.
        bridges = [self.terms[i] for i in range(46, n) if tok_c[i] >= 10 and b_pct[i] < 0.40]
        bridge_set = set(bridges)
        self.entities = {self.terms[i] for i in range(46, n) if self.terms[i] not in bridge_set}

        top_ents = [w for w in self.terms[46:] if w in self.entities][:400]
        e2i = {e: i for i, e in enumerate(top_ents)}
        n_e = len(top_ents)
        b2i = {b: i for i, b in enumerate(bridges)}
        b_prof = np.zeros((len(bridges), 2 * n_e), dtype=np.float64)
        for text in passages:
            for cl in _split_clauses(text):
                toks = _tokenize_words(cl)
                epos = [(idx, t) for idx, t in enumerate(toks) if t in e2i]
                for idx, t in enumerate(toks):
                    if t in b2i:
                        pe = [e for p, e in epos if p < idx]
                        ne = [e for p, e in epos if p > idx]
                        if pe:
                            b_prof[b2i[t], e2i[pe[-1]]] += 1.0
                        if ne:
                            b_prof[b2i[t], n_e + e2i[ne[0]]] += 1.0

        b_unit = b_prof / np.linalg.norm(b_prof, axis=1, keepdims=True).clip(1e-12)
        k = min(self.n_rel_types, len(bridges))
        chosen = [0]
        min_d = np.full(len(bridges), np.inf)
        for _ in range(1, k):
            d = 1.0 - (b_unit @ b_unit[chosen[-1]])
            min_d = np.minimum(min_d, d)
            chosen.append(int(np.argmax(min_d)))
        centroids = b_unit[chosen].copy()
        for _ in range(12):
            assign = np.argmax(b_unit @ centroids.T, axis=1)
            for c_idx in range(k):
                members = b_unit[assign == c_idx]
                if len(members):
                    mv = members.mean(axis=0)
                    centroids[c_idx] = mv / max(float(np.linalg.norm(mv)), 1e-12)
        assign = np.argmax(b_unit @ centroids.T, axis=1)
        self.bridge_to_rel = {b: int(assign[i]) for i, b in enumerate(bridges)}

        # 4. Competition-compiled D27 identity codes.
        comp = np.zeros((n, n), dtype=np.float64)
        for r in id_rows:
            uniq = np.unique(r[r != 0])
            if len(uniq) > 1:
                comp[np.ix_(uniq, uniq)] += 1.0 / len(uniq)
        np.fill_diagonal(comp, 0.0)
        comp[0, :] = 0.0
        comp[:, 0] = 0.0
        rng = np.random.default_rng(seed)
        codes = rng.normal(size=(n, self.dim))
        codes /= np.linalg.norm(codes, axis=1, keepdims=True).clip(1e-12)
        codes[0] = 0.0
        active = np.where(comp.sum(axis=1) > 0)[0]
        for _ in range(3):
            for i in active:
                w = comp[i]
                nz = np.nonzero(w)[0]
                sub = codes[nz]
                gram = (sub * w[nz, None]).T @ sub
                _, vecs = np.linalg.eigh(gram)
                codes[i] = vecs[:, 0]
        codes[0] = 0.0
        self.codes = codes
        return self

    def endpoint_eligibility(self, toks, pos):
        """Prefix-only contextual endpoint eligibility E_ctx(pos) in (0, 1)."""
        ids = [self.w2i.get(w, 0) for w in toks]
        bw = self.b_pct[ids[pos]]
        num, den = 0.0, 0.0
        for delta in (-2, -1):
            nb = pos + delta
            if 0 <= nb < len(ids) and ids[nb] != 0:
                w = 1.0 / abs(delta)
                num += w * self.f_tables[delta][ids[nb]]
                den += w
        st = float(_sigmoid(((num / den) - self.slot_mu) / self.slot_sd)) if den > 0 else 0.5
        return float(_sigmoid(_logit(bw) + _logit(st)))

    def parse_text(self, text):
        """Extract typed 64x64 Projected-Delta matrices {M^(r)} directly from raw text."""
        typed = [np.zeros((self.dim, self.dim), dtype=np.float64) for _ in range(self.n_rel_types)]
        ents = []
        for cl in _split_clauses(text):
            toks = _tokenize_words(cl)
            epos = [(i, t) for i, t in enumerate(toks) if t in self.entities]
            for i, t in enumerate(toks):
                if t in self.bridge_to_rel:
                    r_id = self.bridge_to_rel[t]
                    pe = [e for p, e in epos if p < i]
                    ne = [e for p, e in epos if p > i]
                    if pe and ne and pe[-1] != ne[0]:
                        u, v = pe[-1], ne[0]
                        write_pdelta(typed[r_id], self.codes[self.w2i[u]], self.codes[self.w2i[v]], beta=1.0)
                        for e in (u, v):
                            if e not in ents:
                                ents.append(e)
        return typed, ents
