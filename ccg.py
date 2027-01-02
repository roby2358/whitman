"""Compiled unsupervised 4-category soft CCG for input beam parsing and output decoding."""

import math
import re
from collections import Counter

import numpy as np

from bpe import NEWLINE, SPACE

CATS = ("N", "M", "T", "V", "PUNCT")
CAT_TO_IDX = {c: i for i, c in enumerate(CATS)}

# Legal next CCG categories for each open stack state.
LEGAL_NEXT = {
    "START": ("M", "N"),
    "M": ("M", "N"),
    "N": ("T", "V"),
    "O": ("M", "N"),
    "S": ("PUNCT", "M", "N"),
}

_PUNCT_RE = re.compile(r"^[.!?;:,\-\n]+$")
_TOKEN_RE = re.compile(r"[a-z]+|[.!?;:,\n]")


def _tokenize_stream(stream):
    text = stream if isinstance(stream, str) else " ".join(stream)
    text = re.sub(r"(?<=[a-z])['’](?=[a-z])", "", text.lower())
    return _TOKEN_RE.findall(text)


def _soft_cat_probs(bw, ln, rn, ef, count):
    """Compute a soft 4-category distribution over (N, M, T, V) from corpus statistics."""
    # Persistent bursty entities -> N (excluding ultra-frequent closed-class words).
    n_score = 3.2 * (bw - 0.45) - (1.8 if count >= 15000 else 0.0)
    # Pre-nominal modifiers sit to the left of high-burstiness nouns.
    m_score = 2.4 * (rn - ln) + 0.4 * rn
    # Transitive verbs sit between nouns and rarely end clauses.
    t_score = 3.0 * min(ln, rn) - 1.5 * ef
    # Intransitive / clause-final verbs sit to the right of nouns and often end clauses.
    v_score = 2.2 * (ln - rn) + 1.4 * ef + 0.4 * ln

    logits = np.array([n_score, m_score, t_score, v_score], dtype=np.float64)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    return probs


def compile_ccg(streams, terms):
    """Compile a zero-gradient soft CCG token-category table (V, 5) over (N, M, T, V, PUNCT)."""
    doc_freq = Counter()
    tot_freq = Counter()
    doc_sq = Counter()
    tokenized = []

    for stream in streams:
        toks = _tokenize_stream(stream)
        tokenized.append(toks)
        c = Counter(w for w in toks if w.isalpha())
        for w, k in c.items():
            doc_freq[w] += 1
            tot_freq[w] += k
            doc_sq[w] += k * k

    n_docs = max(len(tokenized), 1)
    # Document-conditioned burstiness percentile b_w in [0, 1].
    words = [w for w, c in tot_freq.items() if c >= 2]
    burst = {}
    for w in words:
        mean = tot_freq[w] / n_docs
        var = doc_sq[w] / n_docs - mean * mean
        burst[w] = var / max(mean, 1e-9)
    if burst:
        ranked = sorted(burst.items(), key=lambda kv: kv[1])
        denom = max(len(ranked) - 1, 1)
        b_pct = {w: i / denom for i, (w, _) in enumerate(ranked)}
    else:
        b_pct = {}

    high_n = {w for w, bp in b_pct.items() if bp >= 0.48 and tot_freq[w] < 15000}

    left_n, right_n, end_c = Counter(), Counter(), Counter()
    for toks in tokenized:
        m = len(toks)
        for i, w in enumerate(toks):
            if not w.isalpha():
                continue
            if i == m - 1 or not toks[i + 1].isalpha():
                end_c[w] += 1
            if i > 0 and toks[i - 1] in high_n:
                left_n[w] += 1
            if i + 1 < m and toks[i + 1] in high_n:
                right_n[w] += 1

    word_probs = {}
    for w, c in tot_freq.items():
        bw = b_pct.get(w, 0.5)
        ln = left_n[w] / max(c, 1)
        rn = right_n[w] / max(c, 1)
        ef = end_c[w] / max(c, 1)
        word_probs[w] = _soft_cat_probs(bw, ln, rn, ef, c)

    # Project word-level soft categories onto BPE vocabulary IDs.
    # Continuation subwords (not starting with SPACE and not punctuation/newline) stay neutral (zeros)
    # so BPE subword completion is never disrupted.
    n_vocab = len(terms)
    tok_probs = np.zeros((n_vocab, len(CATS)), dtype=np.float32)
    for idx in range(1, n_vocab):
        piece = str(terms[idx])
        if piece == NEWLINE:
            tok_probs[idx, CAT_TO_IDX["PUNCT"]] = 1.0
            continue
        is_word_start = piece.startswith(SPACE)
        clean = piece.lstrip(SPACE).strip()
        if not clean:
            continue
        if _PUNCT_RE.match(clean):
            tok_probs[idx, CAT_TO_IDX["PUNCT"]] = 1.0
            continue
        if not is_word_start:
            continue
        low = clean.lower()
        if low in word_probs:
            tok_probs[idx, :4] = word_probs[low].astype(np.float32)
        elif low.isalpha():
            # Unseen word-initial piece defaults to a mild noun-leaning prior.
            tok_probs[idx, :4] = np.array([0.45, 0.25, 0.15, 0.15], dtype=np.float32)

    return {"ccg_tok_probs": tok_probs}


def reduce_stack_step(stack, cat, token=None):
    """Apply one incremental 4-category CCG reduction step, tracking head words."""
    if cat == "PUNCT":
        return (), None
    st = list(stack)
    st.append((cat, token))
    triple = None
    changed = True
    while changed and len(st) >= 2:
        changed = False
        (c1, w1), (c2, w2) = st[-2], st[-1]
        if c1 == "M" and c2 == "N":
            st[-2:] = [("N", w2)]
            changed = True
        elif c1 == "M" and c2 == "M":
            st[-2:] = [("M", w2)]
            changed = True
        elif c1 == "N" and c2 == "T":
            st[-2:] = [("O", (w1, w2))]
            changed = True
        elif c1 == "O" and c2 == "N":
            subj, verb = w1
            triple = (subj, verb, w2)
            st[-2:] = [("S", w2)]
            changed = True
        elif c1 == "N" and c2 == "V":
            triple = (w1, w2, None)
            st[-2:] = [("S", w2)]
            changed = True
    return tuple(st[-6:]), triple


class SoftCCG:
    """K-beam soft CCG parser (input) and soft obligation bias (output)."""

    def __init__(self, bank, beam_width=6):
        self.tok_probs = np.asarray(bank["ccg_tok_probs"], dtype=np.float64)
        self.beam_width = int(beam_width)
        self.has_cat = self.tok_probs.sum(axis=1) > 0.0

    def step_beam(self, beam, tok_id, token_text=None):
        """Advance a K-beam of (log_prob, stack, triples) by one token ID."""
        if tok_id <= 0 or tok_id >= len(self.tok_probs) or not self.has_cat[tok_id]:
            return beam
        probs = self.tok_probs[tok_id]
        candidates = {}
        for logp, stack, triples in beam:
            for c_idx, p_c in enumerate(probs):
                if p_c < 0.05:
                    continue
                cat = CATS[c_idx]
                new_stack, triple = reduce_stack_step(stack, cat, token_text)
                new_lp = logp + math.log(max(float(p_c), 1e-9))
                new_triples = triples + (triple,) if triple is not None else triples
                prev = candidates.get(new_stack)
                if prev is None or new_lp > prev[0]:
                    candidates[new_stack] = (new_lp, new_stack, new_triples)
        if not candidates:
            return beam
        ranked = sorted(candidates.values(), key=lambda x: x[0], reverse=True)
        return ranked[: self.beam_width]

    def parse_ids(self, ids, terms=None):
        """Run K-beam soft CCG over a sequence of BPE token IDs (input side)."""
        beam = [(0.0, (), ())]
        for tok_id in ids:
            t_id = int(tok_id)
            text = str(terms[t_id]).lstrip(SPACE) if terms is not None and 0 < t_id < len(terms) else None
            beam = self.step_beam(beam, t_id, text)
        return beam

    def legal_cat_weights(self, beam):
        """Compute beam-weighted preference over next CCG categories (5,)."""
        if not beam:
            w = np.zeros(len(CATS), dtype=np.float64)
            w[CAT_TO_IDX["M"]] = 1.0
            w[CAT_TO_IDX["N"]] = 1.0
            return w
        lps = np.array([b[0] for b in beam], dtype=np.float64)
        lps -= lps.max()
        bw = np.exp(lps)
        bw /= bw.sum()
        cat_w = np.zeros(len(CATS), dtype=np.float64)
        for weight, (_, stack, _) in zip(bw, beam):
            state = stack[-1][0] if stack else "START"
            for cat in LEGAL_NEXT.get(state, CATS):
                cat_w[CAT_TO_IDX[cat]] += weight
        return cat_w

    def logit_bias(self, beam, weight=1.5):
        """Project beam-weighted legal next categories onto BPE vocabulary logits (output side)."""
        if weight <= 0.0:
            return np.zeros(len(self.tok_probs), dtype=np.float64)
        cat_w = self.legal_cat_weights(beam)
        # Expected legality score in [0, 1] for each token; continuation subwords stay 0.0.
        bias = self.tok_probs @ cat_w
        return weight * bias
