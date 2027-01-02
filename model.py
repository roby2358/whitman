"""Three-layer pure-calculated language model with prefix-only routing."""

import numpy as np

from bpe import BPECodec
from ccg import SoftCCG
from newton import NewtonResidual
from permission import EmissionPermission

WINDOW = 257
# Pointer, direct and follow-up at the latest cue, at the previous cue, then event read.
ROUTED = np.array([0.10, 0.06, 0.01, 0.01, 0.01, 0.20])
EVENT_BETA = 20.0
EVENT_SINK = 32.0
EVENT_GAMMA = 20.0
EVENT_EPS = 1e-12
RHO_FAST = 0.75
RHO_SLOW = 0.98
PROTO_BETA = 24.0
MEM_ID_DIM = 32
MEM_BETA = 18.0
MEM_MIN_SIM = 0.75
MEM_TOP_SLOTS = 32
CHAIN_TAU = 0.25
CHAIN_WEIGHT = 0.80


def _softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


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
    """Reallocate only the routed probability reserved for unseen tokens."""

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
        for tok, count in self.pairs.get(x[-1], {}).items():
            local[tok] += count
        local[seen] = long[seen] = 0
        unseen = 0.5 * (local / local.sum() + long / long.sum())

        suffix = np.zeros_like(base)
        for tok, count in self.triples.get(tuple(x[-2:]), {}).items():
            suffix[tok] = count
        suffix[seen] = 0
        support = suffix.sum()
        if support:
            weight = min(0.25, support / (support + 32))
            unseen = (1 - weight) * unseen + weight * suffix / support
        result = mass * unseen
        result[seen] = routed[seen]
        return result


class ForwardProjection:
    """Layer-0 EMA forward-projection heads (Burst, Chiral, Arch, Causal) and content carryover."""

    def __init__(
        self,
        bank,
        burst_weight=0.18,
        chiral_weight=0.06,
        arch_weight=0.04,
        long_weight=0.0,
        causal_weight=0.10,
        copy_weight=0.50,
        content_idf=0.70,
        content_gate=0.60,
    ):
        if "burst_h" not in bank or "chiral_j" not in bank:
            raise SystemExit("Outdated checkpoint. Run just build again.")
        self.burst_weight = burst_weight
        self.chiral_weight = chiral_weight
        self.arch_weight = arch_weight
        self.long_weight = long_weight
        self.causal_weight = causal_weight
        self.copy_weight = copy_weight
        self.content_gate = content_gate
        u = bank["proj_unit"].astype(np.float64)
        idf = bank["proj_idf"].astype(np.float64)
        self.u = u
        self.uw = u * idf[:, None]
        self.content_mask = idf >= content_idf
        self.content_mask[0] = False
        self.burst_map = (bank["burst_h"].astype(np.float64) @ u.T).astype("f")
        self.chiral_map = (bank["chiral_j"].astype(np.float64) @ u.T).astype("f")
        self.arch_map = u.T.astype("f")
        self.long_map = (
            (bank["long_h"].astype(np.float64) @ u.T).astype("f")
            if "long_h" in bank
            else None
        )
        self.causal_u = bank["causal_u"].astype(np.float64) if "causal_u" in bank else None
        self.causal_v = bank["causal_v"].astype("f") if "causal_v" in bank else None
        self.g_burst = 1.0 - 2.0 ** (-1.0 / 8.0)
        self.g_chiral = 1.0 - 2.0 ** (-1.0 / 16.0)

    @staticmethod
    def _ema(vecs, g):
        n = len(vecs)
        if n == 1:
            return vecs[0]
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
        if self.long_weight and self.long_map is not None and len(known) > 8:
            ctx_ids = known[-64:-8]
            q_vec = self.u[known[-1]]
            attn = _softmax(4.0 * (self.u[ctx_ids] @ q_vec))
            s_l = attn @ self.uw[ctx_ids]
            total += self.long_weight * self._zscore(s_l @ self.long_map)
        if self.causal_weight and self.causal_u is not None:
            content_known = known[self.content_mask[known]]
            if len(content_known):
                s_k = self._ema(self.causal_u[content_known[-32:]], self.g_burst)
                total += self.causal_weight * self._zscore(s_k @ self.causal_v.T)
        return total

    def copy_score(self, x, base_probs):
        """Permission-gated exact-ID prefix content carryover."""
        if not self.copy_weight:
            return 0.0
        known = x[x != 0]
        if not len(known):
            return 0.0
        c_t = float(base_probs[self.content_mask].sum())
        if c_t < self.content_gate:
            return 0.0
        pref_content = np.unique(known[self.content_mask[known]])
        if not len(pref_content):
            return 0.0
        total = np.zeros(self.burst_map.shape[1], dtype=np.float64)
        total[pref_content] = self.copy_weight
        return total


class DeepResidualStack:
    """Compiled Layer 1 (multiscale state EMA + Projected-Delta matrix) and Layer 2 (nonlinear bank + 3-token memory)."""

    def __init__(
        self,
        bank,
        layer1_weight=1.0,
        layer2_weight=1.0,
        mem_weight=0.35,
        chain_weight=CHAIN_WEIGHT,
    ):
        self.layer1_weight = float(layer1_weight)
        self.layer2_weight = float(layer2_weight)
        self.mem_weight = float(mem_weight)
        self.chain_weight = float(chain_weight)
        self.uw = (
            bank["proj_unit"].astype(np.float64)
            * bank["proj_idf"].astype(np.float64)[:, None]
        )
        self.codes = bank["id_codes"].astype(np.float64)
        self.content_mask = bank["proj_idf"].astype(np.float64) >= 0.70
        self.content_mask[0] = False
        id_dim = self.codes.shape[1]
        val_proj = bank["proj_unit"].astype(np.float64)[:, :id_dim]
        val_proj = val_proj / np.linalg.norm(val_proj, axis=1, keepdims=True).clip(1e-12)
        val_proj[0] = 0.0
        self.val_proj = val_proj
        self.w1 = bank["layer1_w"].astype(np.float64)
        self.proto = bank["layer2_proto"].astype(np.float64)
        self.w2 = bank["layer2_w"].astype(np.float64)

        if "mem_keys" in bank and len(bank["mem_keys"]):
            sub = self.codes[:, :MEM_ID_DIM]
            self.mem_code = (sub / np.linalg.norm(sub, axis=1, keepdims=True).clip(1e-12)).astype("f")
            self.mem_code[0] = 0.0
            self.mem_keys = bank["mem_keys"].astype("f")
            self.mem_val_ids = bank["mem_val_ids"]
            self.mem_val_probs = bank["mem_val_probs"].astype(np.float64)
            self.mem_support = bank["mem_support"].astype(np.float64)
        else:
            self.mem_keys = None

    def memory_score(self, x):
        """Query the separate 3-token context -> next-token key-value memory bank."""
        if not self.mem_weight or self.mem_keys is None or len(x) < 3:
            return 0.0
        a, b, c = int(x[-3]), int(x[-2]), int(x[-1])
        if not (a and b and c):
            return 0.0
        q = np.concatenate([self.mem_code[a], self.mem_code[b], self.mem_code[c]]) / np.sqrt(3.0)
        sims = self.mem_keys @ q
        k = min(MEM_TOP_SLOTS, len(sims))
        top_idx = np.argpartition(sims, -k)[-k:]
        top_sims = sims[top_idx]
        keep = top_sims >= MEM_MIN_SIM
        if not np.any(keep):
            return 0.0
        idx = top_idx[keep]
        s = top_sims[keep].astype(np.float64)
        w = _softmax(MEM_BETA * s) * (self.mem_support[idx] / (self.mem_support[idx] + 4.0))
        w_sum = float(w.sum())
        if w_sum <= 1e-12:
            return 0.0
        w /= w_sum
        p_mem = np.zeros(self.w1.shape[1], dtype=np.float64)
        ids = self.mem_val_ids[idx]
        probs = self.mem_val_probs[idx] * w[:, None]
        np.add.at(p_mem, ids, probs)
        p_mem[0] = 0.0
        strength = float(s.max())
        return self.mem_weight * strength * np.log1p(16.0 * p_mem)

    def state(self, x):
        """Compute Layer-1 multiscale EMA + Projected-Delta state over the prefix."""
        proj_dim = self.uw.shape[1]
        id_dim = self.codes.shape[1]
        s_fast = np.zeros(proj_dim, dtype=np.float64)
        s_slow = np.zeros(proj_dim, dtype=np.float64)
        mat = np.zeros((id_dim, id_dim), dtype=np.float64)
        known = x[x != 0]
        if not len(known):
            return np.zeros(2 * proj_dim + id_dim, dtype=np.float64)
        for tok in known[-64:]:
            vec = self.uw[tok]
            s_fast = RHO_FAST * s_fast + (1.0 - RHO_FAST) * vec
            s_slow = RHO_SLOW * s_slow + (1.0 - RHO_SLOW) * vec
            k_t = self.codes[tok]
            v_t = self.val_proj[tok]
            proj = float(v_t @ (mat @ k_t))
            mat += 0.5 * np.outer(v_t - proj * v_t, k_t)
        m_read = mat @ self.codes[known[-1]]
        return np.concatenate([s_fast, s_slow, m_read])

    def score(self, x):
        total = np.zeros(self.w1.shape[1], dtype=np.float64)
        if self.layer1_weight or self.layer2_weight:
            h1 = self.state(x)
            if self.layer1_weight:
                total += self.layer1_weight * (h1 @ self.w1)
            if self.layer2_weight:
                h1_unit = h1 / max(float(np.linalg.norm(h1)), 1e-12)
                proto_act = _softmax(PROTO_BETA * (self.proto @ h1_unit))
                h2 = np.concatenate([h1_unit, proto_act])
                total += self.layer2_weight * (h2 @ self.w2)
        total += self.memory_score(x)
        total[0] = 0.0
        return total

    def chain_score(self, x, base_probs, content_gate=0.60):
        """Permission-gated 3-head live Projected-Delta associative decode via codebook similarity."""
        if not self.chain_weight:
            return 0.0
        c_t = float(base_probs[self.content_mask].sum())
        if c_t < content_gate:
            return 0.0
        known = x[x != 0]
        if len(known) < 2:
            return 0.0
        ck_all = known[self.content_mask[known]]
        if len(ck_all) < 2:
            return 0.0

        dim = self.codes.shape[1]
        codes = self.codes

        def _pdelta(mat, u_id, v_id, beta):
            k_u = codes[u_id]
            v_v = codes[v_id]
            proj = float(v_v @ (mat @ k_u))
            mat += beta * np.outer(v_v - proj * v_v, k_u)

        # Head 1: Fast local directed chain (last 24 content tokens, beta=0.85).
        m_local = np.zeros((dim, dim), dtype=np.float64)
        ck_loc = ck_all[-24:]
        for u_id, v_id in zip(ck_loc[:-1], ck_loc[1:]):
            if u_id != v_id:
                _pdelta(m_local, u_id, v_id, 0.85)

        # Head 2: Long-range poem chainer (full window, beta=0.45, 2-hop).
        m_long = np.zeros((dim, dim), dtype=np.float64)
        for u_id, v_id in zip(ck_all[:-1], ck_all[1:]):
            if u_id != v_id:
                _pdelta(m_long, u_id, v_id, 0.45)

        # Head 3: Bidirectional + skip-1 thematic head (last 64 content tokens, beta=0.50).
        m_bidir = np.zeros((dim, dim), dtype=np.float64)
        ck_bi = ck_all[-64:]
        for u_id, v_id in zip(ck_bi[:-1], ck_bi[1:]):
            if u_id != v_id:
                _pdelta(m_bidir, u_id, v_id, 0.50)
                _pdelta(m_bidir, v_id, u_id, 0.50)
        for u_id, w_id in zip(ck_bi[:-2], ck_bi[2:]):
            if u_id != w_id:
                _pdelta(m_bidir, u_id, w_id, 0.35)

        uniq_c = np.unique(ck_all)
        sub_codes = codes[uniq_c]
        total = np.zeros(self.w1.shape[1], dtype=np.float64)
        q0 = codes[ck_all[-1]]

        # Decode Head 1 (1-hop local).
        r_loc = m_local @ q0
        if float(np.linalg.norm(r_loc)) > 1e-6:
            total[uniq_c] += (0.50 * self.chain_weight) * np.maximum(0.0, (sub_codes @ r_loc) - CHAIN_TAU)

        # Decode Head 2 (1-hop + 2-hop long-range).
        q = q0
        for hop_w in (0.35 * self.chain_weight, 0.175 * self.chain_weight):
            r = m_long @ q
            nrm = float(np.linalg.norm(r))
            if nrm <= 1e-6:
                break
            total[uniq_c] += hop_w * np.maximum(0.0, (sub_codes @ r) - CHAIN_TAU)
            q = r / nrm

        # Decode Head 3 (bidirectional + skip-1).
        r_bi = m_bidir @ q0
        if float(np.linalg.norm(r_bi)) > 1e-6:
            total[uniq_c] += (0.35 * self.chain_weight) * np.maximum(0.0, (sub_codes @ r_bi) - CHAIN_TAU)

        total[0] = 0.0
        return total


class Model:
    def __init__(self, bank, event_weight=0.0, layer1_weight=1.0, layer2_weight=1.0):
        if not np.isfinite(event_weight) or not (0.0 <= event_weight <= 0.80):
            raise ValueError("event_weight must be finite and in [0.0, 0.80]")
        self.terms = bank["terms"]
        merges = bank["merges"] if "merges" in bank else np.zeros((0, 2), dtype=str)
        self.codec = BPECodec(self.terms, merges)
        self.index = self.codec.index
        self.logp = np.log(bank["prior"])
        self.logp[0] = -np.inf
        qk = bank["embedding"] @ bank["lag"]
        self.lags = [(q @ k.T / np.sqrt(q.shape[1])).astype("f") for q, k in qk]
        q = qk[0, 0]
        self.unit = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
        emb = bank["embedding"].astype(np.float64)
        self.event_unit = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
        self.event_unit[0] = 0.0
        self.event_weight = float(event_weight)
        self.routed = ROUTED.copy()
        self.routed[-1] = self.event_weight
        self.forward = ForwardProjection(bank)
        self.deep = (
            DeepResidualStack(bank, layer1_weight=layer1_weight, layer2_weight=layer2_weight)
            if "layer1_w" in bank
            else None
        )
        self.invention = Invention(bank)
        self.permission = (
            EmissionPermission(bank) if "perm_trie_edges" in bank else None
        )
        self.ccg = SoftCCG(bank) if "ccg_tok_probs" in bank else None
        self.newton = NewtonResidual(bank) if "newton_u" in bank else None

    def encode(self, text_or_words):
        if isinstance(text_or_words, str):
            return self.codec.encode_text(text_or_words)
        return self.codec.encode_words(text_or_words)

    def decode(self, ids):
        return self.codec.decode(ids)

    def event_state(self, x):
        """Pass 1: two-token cosine occurrence read writing (r, m, a)."""
        x = np.asarray(x[-WINDOW:], dtype=int)
        dim = self.event_unit.shape[1]
        if len(x) < 3 or not x[-1] or not x[-2]:
            return np.zeros(dim, dtype=np.float64), 0.0, 0.0
        left, center, succ = x[:-2], x[1:-1], x[2:]
        valid = (left != 0) & (center != 0) & (succ != 0)
        if not valid.any():
            return np.zeros(dim, dtype=np.float64), 0.0, 0.0
        left, center, succ = left[valid], center[valid], succ[valid]
        e = self.event_unit
        c = (e[left] @ e[x[-2]]) + (e[center] @ e[x[-1]])
        logits = np.empty(len(c) + 1, dtype=np.float64)
        logits[0] = EVENT_SINK
        logits[1:] = EVENT_BETA * c
        w = _softmax(logits)[1:]
        m = float(w.sum())
        if m <= EVENT_EPS:
            return np.zeros(dim, dtype=np.float64), 0.0, 0.0
        r = w @ e[succ]
        a = min(1.0, float(np.linalg.norm(r / m)))
        return r, m, a

    def event_decode(self, x, r, m):
        """Pass 2: decode intermediate state (r, m) over unique known prefix IDs."""
        x = np.asarray(x[-WINDOW:], dtype=int)
        ev = np.zeros(len(self.terms), dtype=np.float64)
        ids = np.unique(x[x != 0])
        if m <= EVENT_EPS or not len(ids):
            return ev
        query = np.asarray(r, dtype=np.float64) / m
        if float(np.linalg.norm(query)) <= EVENT_EPS:
            ev[ids] = 1.0 / len(ids)
            return ev
        ev[ids] = _softmax(EVENT_GAMMA * (self.event_unit[ids] @ query))
        return ev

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
        for k, token in enumerate(x[::-1][: len(self.lags)]):
            score += self.lags[k][token] / (k + 1)
        score += self.forward.score(x)
        if self.deep is not None:
            score += self.deep.score(x)
        pre_probs = np.exp(score - score.max())
        pre_probs /= pre_probs.sum()
        score += self.forward.copy_score(x, pre_probs)
        if self.deep is not None:
            score += self.deep.chain_score(x, pre_probs, self.forward.content_gate)
        if self.permission is not None:
            score += self.permission.score(x)
        base = np.exp(score - score.max())
        base /= base.sum()
        if self.newton is not None:
            base = self.newton.apply(x, base)
        ptr = self.pointer(x)
        if self.event_weight > 0.0:
            r, m, a = self.event_state(x)
            m_eff = 0.0 if m <= EVENT_EPS else m
            ptr = (1.0 - m_eff) * ptr
            ev = (m_eff * a * a) * self.event_decode(x, r, m_eff)
        else:
            ev = np.zeros(len(score), dtype=np.float64)
        reads = np.array(
            [ptr, *routes(x, 1, len(score)), *routes(x, 2, len(score)), ev]
        )
        return base, reads

    def predict(self, prefix):
        base, reads = self.inspect(prefix)
        return self.invention.apply(prefix, base, combine(base, reads, self.routed))

    def parse_ccg(self, text_or_ids):
        """Parse input text or token IDs with the compiled K-beam soft CCG."""
        if self.ccg is None:
            return [], ()
        ids = self.encode(text_or_ids) if isinstance(text_or_ids, str) else text_or_ids
        beam = self.ccg.parse_ids(ids, self.terms)
        triples = beam[0][2] if beam else ()
        return beam, triples

    def generate(self, prompt, length, seed, ccg_weight=1.5):
        rng = np.random.default_rng(seed)
        ids = list(self.encode(prompt))
        start = len(ids)
        beam = self.ccg.parse_ids(ids, self.terms) if self.ccg is not None else None
        for _ in range(length):
            p = self.predict(ids)
            if beam is not None and ccg_weight > 0.0:
                bias = self.ccg.logit_bias(beam, weight=ccg_weight)
                p = p * np.exp(bias - bias.max())
                p /= p.sum()
            p[ids[-8:]] *= 0.5
            top = np.argsort(-p, kind="stable")[:32]
            nxt = int(rng.choice(top, p=p[top] / p[top].sum()))
            ids.append(nxt)
            if beam is not None:
                beam = self.ccg.step_beam(beam, nxt, str(self.terms[nxt]))
        return self.decode(ids[start:])


def cases(rows):
    for row in rows:
        for i in range(1, len(row)):
            if row[i]:
                yield row[max(0, i - WINDOW) : i], row[i]
