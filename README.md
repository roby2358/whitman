# Whitman

**How few operations does a transformer need to carry meaning forward?**

Whitman is a research project about discovering reusable operations in a
stream of tokens and compiling them into a transformer. We use Walt
Whitman’s verse as a working corpus. The processor gets a sequence of
IDs from byte-pair encoding (BPE). It has to work even when nobody has
identified a word, a subject or a sentence.

## A small example

Suppose a stream introduces pairs of tokens. At the end, a cue asks
for the token paired with it earlier.

| Earlier pairs | Same ending | Expected continuation |
|---|---|---|
| `a x b y` | `r s a k` | `x` |
| `a y b x` | `r s a k` | `y` |
| `b y a x` | `r s a k` | `x` |

All three prefixes contain the same tokens in the same quantities.
Exchanging the pairings changes the answer. Reordering intact pairs
leaves it alone.

Here we supplied the pairing rule. The harder question is whether a
compiler can discover it from completed examples, then use it when
the symbols and their arrangement are unfamiliar.

## From a corpus to a transformer

We treat the corpus as a collection of worked examples. We count
relationships, factor the resulting matrices and calculate attention
and feed-forward weights directly. We then compare the behavior of
the compiled transformer with the operation we intended it to perform.

Our hypothesis is that a small **generating set** of transformations
can support many different constructions. A useful abstraction lets us
discard detail while preserving the effect of those transformations.
We test what survives when several operations run in sequence.

Poetry gives us a demanding test. If two people experience the same
event differently, can a new line evoke one person’s experience without
repeating the words that introduced it? A correct lookup is one step.
Giving a reader enough evidence to recognize the connection is another.

## Project status

This repository contains the design and evaluation criteria. The
general processor is still a research proposal. The runnable verse
prototype and experimental results live in `poyaysis/ex97` in the
separate `agi2` repository. Links to those local files assume that
`agi2/` and `whitman/` are sibling directories.

- [Ontology](ONTOLOGY.md) defines the state, transformations and processing rules.
- [Criteria](CRITERIA.md) gives test cases and identifies what remains unverified.
- [Decisions](DECISIONS.md) records the evidence, alternatives and open proposals.

## License

[MIT](LICENSE) © 2026 Rob Young
