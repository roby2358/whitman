"""Zero-gradient emission permission: likelihood-ratio 2/3/4-gram suffix backoff
and BPE lexical subword-completion trie gate."""

from collections import Counter

import numpy as np

from bpe import NEWLINE, SPACE


def is_boundary_token(tok):
    """True if token starts a new word (▁), is newline (⏎), or is punctuation."""
    if not tok or tok == "<unk>":
        return True
    if tok.startswith(SPACE) or tok == NEWLINE:
        return True
    return not tok[0].isalnum()


def compile_permission(rows, terms):
    """Compile compact 4-gram suffix counts and BPE word-completion trie arrays."""
    is_bound = np.array([is_boundary_token(str(t)) for t in terms], dtype=bool)
    quad_counts = Counter()
    cont_counts = {}
    end_counts = Counter()

    for row in rows:
        L = len(row)
        # 4-gram counts (pairs and triples are already compiled in compiler.py).
        for i in range(3, L):
            a, b, c, d = int(row[i - 3]), int(row[i - 2]), int(row[i - 1]), int(row[i])
            if a and b and c and d:
                quad_counts[(a, b, c, d)] += 1

        # BPE word-completion trie over construction tokens.
        cur = []
        for t in row:
            tid = int(t)
            if tid == 0:
                cur = []
                continue
            if is_bound[tid]:
                if cur:
                    end_counts[tuple(cur)] += 1
                tok_s = str(terms[tid])
                cur = [tid] if (tok_s.startswith(SPACE) and len(tok_s) > 1 and tok_s[1].isalnum()) else []
            else:
                if cur:
                    cont_counts.setdefault(tuple(cur), Counter())[tid] += 1
                    cur.append(tid)
        if cur:
            end_counts[tuple(cur)] += 1

    # Keep 4-grams with count >= 2 for compactness.
    quads = np.array(
        [[a, b, c, d, cnt] for (a, b, c, d), cnt in quad_counts.items() if cnt >= 2],
        dtype=np.int32,
    )
    if not len(quads):
        quads = np.zeros((0, 5), dtype=np.int32)

    # Pack trie transitions as (key_len, k0..k5, next_id, cnt) and end counts as (key_len, k0..k5, cnt).
    trie_edges = []
    for key, counter in cont_counts.items():
        if len(key) > 6:
            continue
        pad = list(key) + [0] * (6 - len(key))
        for nxt, cnt in counter.items():
            trie_edges.append([len(key), *pad, int(nxt), int(cnt)])
    trie_ends = []
    for key, cnt in end_counts.items():
        if len(key) > 6 or key not in cont_counts:
            continue
        pad = list(key) + [0] * (6 - len(key))
        trie_ends.append([len(key), *pad, int(cnt)])

    return {
        "perm_quads": quads,
        "perm_trie_edges": np.array(trie_edges, dtype=np.int32) if trie_edges else np.zeros((0, 9), dtype=np.int32),
        "perm_trie_ends": np.array(trie_ends, dtype=np.int32) if trie_ends else np.zeros((0, 8), dtype=np.int32),
    }


class EmissionPermission:
    """Apply zero-gradient likelihood-ratio suffix backoff and BPE subword-completion gating."""

    def __init__(self, bank, suffix_weight=0.20, completion_weight=2.0, discount=0.75):
        self.suffix_weight = float(suffix_weight)
        self.completion_weight = float(completion_weight)
        self.discount = float(discount)
        self.terms = bank["terms"]
        self.n_vocab = len(self.terms)
        self.is_bound = np.array([is_boundary_token(str(t)) for t in self.terms], dtype=bool)

        self.unigram = bank["prior"].astype(np.float64).copy()
        self.unigram[0] = 1e-12
        self.unigram /= self.unigram.sum()
        self.log_uni = np.log(self.unigram + 1e-9)

        # Build 2/3/4-gram lookup tables from pairs, triples, and perm_quads.
        self.counts = {2: {}, 3: {}, 4: {}}
        self.totals = {2: Counter(), 3: Counter(), 4: Counter()}
        for a, b, n in bank["pairs"]:
            a, b, n = int(a), int(b), int(n)
            if a and b:
                self.counts[2].setdefault((a,), {})[b] = n
                self.totals[2][(a,)] += n
        for a, b, c, n in bank["triples"]:
            a, b, c, n = int(a), int(b), int(c), int(n)
            if a and b and c:
                self.counts[3].setdefault((a, b), {})[c] = n
                self.totals[3][(a, b)] += n
        if "perm_quads" in bank:
            for a, b, c, d, n in bank["perm_quads"]:
                a, b, c, d, n = int(a), int(b), int(c), int(d), int(n)
                self.counts[4].setdefault((a, b, c), {})[d] = n
                self.totals[4][(a, b, c)] += n

        # Unpack BPE word-completion trie.
        self.cont_counts = {}
        self.end_counts = {}
        if "perm_trie_edges" in bank:
            for row in bank["perm_trie_edges"]:
                klen = int(row[0])
                key = tuple(int(x) for x in row[1 : 1 + klen])
                self.cont_counts.setdefault(key, {})[int(row[7])] = int(row[8])
        if "perm_trie_ends" in bank:
            for row in bank["perm_trie_ends"]:
                klen = int(row[0])
                key = tuple(int(x) for x in row[1 : 1 + klen])
                self.end_counts[key] = int(row[7])

    def _suffix_delta(self, prefix):
        p = self.unigram.copy()
        n_h = 0
        for order in (2, 3, 4):
            if len(prefix) >= order - 1:
                ctx = tuple(int(x) for x in prefix[-(order - 1) :])
                tot = self.totals[order].get(ctx, 0)
                if tot > 0:
                    n_h = tot
                    b = self.counts[order][ctx]
                    d = self.discount
                    lam = (d * len(b)) / tot
                    p = lam * p
                    for tok, cnt in b.items():
                        p[tok] += max(cnt - d, 0.0) / tot
        if n_h == 0:
            return 0.0
        g = n_h / (n_h + 5.0)
        lr = np.clip(np.log(p + 1e-9) - self.log_uni, -6.0, 6.0)
        lr[0] = 0.0
        return self.suffix_weight * g * lr

    def _partial_word(self, prefix):
        cur = []
        for t in reversed(prefix[-8:]):
            tid = int(t)
            if tid == 0:
                return ()
            if self.is_bound[tid]:
                tok_s = str(self.terms[tid])
                if tok_s.startswith(SPACE) and len(tok_s) > 1 and tok_s[1].isalnum():
                    cur.append(tid)
                    cur.reverse()
                    return tuple(cur)
                return ()
            cur.append(tid)
        return ()

    def _completion_delta(self, prefix):
        pw = self._partial_word(prefix)
        if not pw:
            return 0.0
        cc = self.cont_counts.get(pw)
        if not cc:
            return 0.0
        n_cont = sum(cc.values())
        n_end = self.end_counts.get(pw, 0)
        p_cont = n_cont / (n_cont + n_end + 1.0)
        if p_cont < 0.55:
            return 0.0
        out = np.zeros(self.n_vocab, dtype=np.float64)
        strength = self.completion_weight * (p_cont - 0.5) * 2.0
        out[self.is_bound] = -strength
        for tid, cnt in cc.items():
            out[tid] = strength * (0.5 + 0.5 * cnt / n_cont)
        out[0] = 0.0
        return out

    def score(self, prefix):
        """Return additive emission-permission logit adjustment."""
        if not self.suffix_weight and not self.completion_weight:
            return 0.0
        total = np.zeros(self.n_vocab, dtype=np.float64)
        if self.suffix_weight:
            total = total + self._suffix_delta(prefix)
        if self.completion_weight and self.cont_counts:
            total = total + self._completion_delta(prefix)
        total[0] = 0.0
        return total

    def apply(self, prefix, probs):
        """Apply emission permission in log-probability space and renormalize."""
        if not self.suffix_weight and not self.completion_weight:
            return probs
        lp = np.log(np.clip(probs, 1e-12, 1.0)) + self.score(prefix)
        lp[0] = -np.inf
        lp -= lp.max()
        q = np.exp(lp)
        q[0] = 0.0
        return q / q.sum()
