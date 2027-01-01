"""Deterministic byte-pair encoding for a 2,048-token vocabulary (2,047 BPE + <unk>)."""

import re
from collections import Counter

import numpy as np

UNK = "<unk>"
SPACE = "▁"
NEWLINE = "⏎"
VOCAB_SIZE = 2048

# Split text into words (with internal apostrophes), newlines, or punctuation runs.
_CHUNK_RE = re.compile(r"\n|[A-Za-z]+(?:['’][A-Za-z]+)*|[^\sA-Za-z]+")


def normalize(text):
    """Normalize text into lowercase word tokens with apostrophes stripped."""
    return re.findall(
        "[a-z]+",
        re.sub("(?<=[a-z])['’](?=[a-z])", "", text.lower().replace("&", " and ")),
    )


def pretokenize(text):
    """Split text into chunks preserving capitalization, punctuation, and line breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks = []
    pos = 0
    for match in _CHUNK_RE.finditer(text):
        start, end = match.span()
        tok = match.group(0)
        if tok == "\n":
            chunks.append(NEWLINE)
        else:
            leading_space = start > pos and text[pos:start].strip(" \t") == ""
            prefix = SPACE if (leading_space or (chunks and chunks[-1] != NEWLINE and tok[0].isalnum())) else ""
            chunks.append(prefix + tok)
        pos = end
    return chunks


def _chunk_symbols(chunk):
    return tuple(chunk)


def train_bpe(text_streams, vocab_size=VOCAB_SIZE):
    """Train deterministic BPE merges from text streams preserving punctuation and case."""
    chunk_freq = Counter()
    for stream in text_streams:
        if isinstance(stream, str):
            chunk_freq.update(pretokenize(stream))
        else:
            chunk_freq.update(pretokenize(" ".join(stream)))
    if not chunk_freq:
        raise ValueError("Cannot train BPE on empty corpus")

    vocab = [UNK]
    chars = sorted({sym for ch in chunk_freq for sym in _chunk_symbols(ch)})
    vocab.extend(chars)

    chunks_syms = {ch: list(_chunk_symbols(ch)) for ch in chunk_freq}
    merges = []

    while len(vocab) < vocab_size:
        pair_counts = Counter()
        for ch, syms in chunks_syms.items():
            if len(syms) < 2:
                continue
            freq = chunk_freq[ch]
            for a, b in zip(syms, syms[1:]):
                pair_counts[(a, b)] += freq
        if not pair_counts:
            break
        best_pair, best_count = max(
            pair_counts.items(), key=lambda kv: (kv[1], kv[0])
        )
        if best_count < 2:
            break
        a, b = best_pair
        merged = a + b
        merges.append((a, b))
        vocab.append(merged)

        for ch, syms in chunks_syms.items():
            if len(syms) < 2:
                continue
            out = []
            i = 0
            n = len(syms)
            while i < n:
                if i + 1 < n and syms[i] == a and syms[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            chunks_syms[ch] = out

    return np.array(vocab, dtype=str), np.array(merges, dtype=str).reshape(-1, 2)


class BPECodec:
    """Fast deterministic BPE encoder and decoder backed by (terms, merges)."""

    def __init__(self, terms, merges):
        self.terms = np.asarray(terms, dtype=str)
        self.merges = [tuple(pair) for pair in np.asarray(merges, dtype=str)]
        self.index = {tok: i for i, tok in enumerate(self.terms)}
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}

    def encode_chunk(self, chunk):
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        syms = list(_chunk_symbols(chunk))
        while len(syms) > 1:
            best_rank = None
            best_pos = -1
            for i in range(len(syms) - 1):
                r = self.rank.get((syms[i], syms[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = i
            if best_pos < 0:
                break
            syms[best_pos : best_pos + 2] = [syms[best_pos] + syms[best_pos + 1]]
        ids = tuple(self.index.get(s, 0) for s in syms)
        self._cache[chunk] = ids
        return ids

    def encode_text(self, text):
        out = []
        for ch in pretokenize(text):
            out.extend(self.encode_chunk(ch))
        return np.array(out, dtype=int)

    def encode_words(self, word_list):
        return self.encode_text(" ".join(word_list))

    def decode(self, ids):
        pieces = [self.terms[int(i)] for i in ids if 0 < int(i) < len(self.terms)]
        text = "".join(pieces).replace(NEWLINE, "\n").replace(SPACE, " ")
        return text.lstrip(" ")
