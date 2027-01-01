"""Score known next tokens after the same prefixes in each condition."""

import sys
from pathlib import Path

import numpy as np

from compiler import MODEL, corpus_digest, encode, split
from grounding import generate_triples
from model import Model, cases


def evaluate(path):
    with np.load(MODEL) as bank:
        if bank["digest"] != corpus_digest(path, generate_triples()):
            raise ValueError("Corpus changed. Run just build again.")
        model = Model(bank)
        merges = bank["merges"] if "merges" in bank else None
    _, held = split(path)
    rows = encode(held, model.terms, merges)
    totals = np.zeros((3, 4))
    n = np.zeros(3, dtype=int)
    for prefix, target in cases(rows):
        p = model.predict(prefix)
        repeated = target in prefix
        groups = [0, 1 if repeated else 2]
        n[groups] += 1
        conditional = p[target]
        if not repeated:
            conditional /= 1 - p[np.unique(prefix)].sum()
        totals[groups] += [
            -np.log2(p[target]),
            p.argmax() == target,
            (p > p[target]).sum() < 32,
            -np.log2(conditional),
        ]
    print(n[0], "known targets of", sum(len(row) - 1 for row in rows))
    print("group           count    bits    top1   top32")
    for label, count, total in zip(("All", "Repeated", "New to window"), n, totals):
        if count:
            loss, top1, top32, conditional = total / count
            print(f"{label:14} {count:5} {loss:7.4f} {top1:7.2%} {top32:7.2%}")
    if n[2]:
        print(f"Conditional bits per absent token: {conditional:.4f}")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
