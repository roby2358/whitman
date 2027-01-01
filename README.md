# Whitman

**How few operations does a transformer need to carry meaning forward?**

Whitman is a research project about discovering reusable operations in a
stream of tokens and compiling them into a transformer with zero gradient
descent. We use Walt Whitman’s verse as a working corpus. Whitman uses
2,047 deterministic BPE tokens plus `<unk>` (2,048 tokens total) compiled
from the combined corpus. The attention operations see ordered token IDs.

## Run Whitman

Use Python 3.11 or newer, uv and just. From this directory run

```sh
just build
just check
just evaluate
./repl.py < example.txt
./repl.py
```

The build reads the local indented edition of *Leaves of Grass* at
`../agi2/samples/whitman.txt`. To use another copy of this edition run
`just corpus=/path/to/whitman.txt build` and supply the same override
for evaluation. Unindented titles separate poems. Plain flush-left
text needs a different reader. Only the build and evaluation need the
source. The REPL loads local `weights.npz`.

Enter a prompt or try `/inspect the sea and the land and the` to see
the five strongest words from each channel before sampling. Each prompt
starts fresh with the current seed. Use `/seed 97`, `/length 48`,
`/arch W`, `/event W`, `/help` and `/exit`. Generation halves the weight
of words in the last eight positions, then samples among the top 32.
Evaluation uses the unmodified distribution.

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
weights directly. We then compare the behavior of
the compiled transformer with the operation we intended it to perform.

Our hypothesis is that a small **generating set** of transformations
can support many different constructions. A useful abstraction lets us
discard detail while preserving the effect of those transformations.
We test what survives when several operations run in sequence.

Poetry gives us a demanding test. If two people experience the same
event differently, can a new line evoke one person’s experience without
repeating the words that introduced it? A correct lookup is one step.
Giving a reader enough evidence to recognize the connection is another.

## How Whitman works

The compiler shuffles poems with seed 97 and sets aside development
and evaluation poems. It pools 93,836 verse words with 50,004 words
from 7,081 [grounding statements](grounding.py) generated in memory.
Every stage uses the same 143,840 positions, from vocabulary selection
through forecast and successor counts. Each poem or sentence starts a
new stream. No source label reaches the model.
It lowercases text, joins internal apostrophes, expands & to and, and
keeps unknown words as positions with ID zero. They cannot be emitted
or copied. The [compiler](compiler.py) first builds a space from lag
bands 1, 1–5, 6–16 and 1–64. Its long-range scores guide a second
pass through the combined corpus.

The [writers](writer.py) collect four source-to-ending matrices.
For each five-word history, find other occurrences with at least
three aligned known words in common. Exclude the occurrence itself.
Eight neighbors supply enough support for the local estimates.

| Writer | How a history contributes |
|---|---|
| Frame | Favor positions that match across neighbors. Without support use the immediate predecessor if known. |
| Variation | Favor positions that change. Fall back to uniform over known positions. |
| Distinction | If a supported history shows a shift in likely endings, divide one vote equally among known positions. Otherwise abstain. |
| Association | Spread one vote over up to 64 earlier positions by compatibility with the observed ending. |

[Relevance](RELEVANCE.md) explains the shift test. The writers can
see completed streams during construction. At runtime only the prefix
is available. Whitman compiles three wide layers with zero gradient
descent:

- **Layer 0 (Static semantic, directional, and identity operators):**
  Each writer matrix contributes rank-128 factors of centered, shrunk
  positive PMI into a shared 512-dimensional token embedding. Six
  directional forecasts predict the next token from lags 1 through 6.
  Forward projection adds 128-dimensional EMA heads (Burst $H_{1..12}$,
  Chiral $J_{16}$, Arch on prefixes of at least 16 known tokens, and
  rank-64 asymmetric Cause→Consequence transitions) plus permission-gated
  exact-ID content carryover (+0.50 logit when content probability mass
  $\ge 0.60$). A 64-dimensional lexical identity codebook is compiled
  by minimizing quadratic co-occurrence interference across streams.
- **Layer 1 (Parallel multiscale state EMA + Projected-Delta matrix):**
  Combines fast ($\rho_f=0.75$) and slow ($\rho_s=0.98$) 128-dimensional
  state EMAs with a 64-dimensional Projected-Delta associative matrix
  keyed by the compiled identity codes. Its 320-dimensional readout is
  fitted in closed form via ridge regression directly to Layer 0's
  prediction residuals.
- **Layer 2 (Nonlinear prototype transition bank + 3-token memory bank):**
  Selects 256 unit situation prototypes from Layer 1 states via
  farthest-point sampling, expands each state with softmax prototype
  activations, and fits a 576-dimensional closed-form ridge readout to
  Layer 1's prediction residuals. Alongside it, a separate compiled
  3-token context → next-token key–value memory bank keyed by
  concatenated identity codes supplies sharp local-context retrieval
  without blurring the semantic embedding space.

The association factors also guide invention.

One pointer shares the immediate forecast's query and key factors. It
allocates 10% to earlier words by compatibility, recency and predecessor
similarity. For the last two cues, direct reads vote for earlier
successors (6% and 1%). Two dependent reads follow those successors
once more (1% each). An optional sixth route (`event`, default
`event_weight=0.0`, toggleable with `/event W`) performs a two-pass
occurrence-preserving read in the 256-dim embedding space with a fixed
zero-value sink and agreement-weighted participation
($g = m \cdot \|r/m\|^2$), scaling Pointer by $(1-m)$ as a fallback.
Unmatched mass returns to the forecast. The window covers 257 words.
These routes are supplied. A repeated ID can mix unrelated occurrences
in the type-level routes. Learning when to follow a link remains open.

### Invention

Whitman allocates probability to absent words after retrieval.
In `/inspect`, compare `routed` with `output`. Every word in the window
keeps its routed probability. Whitman divides the remaining mass equally
between two normalized proposals over absent words.

- Soften the forecast with exponent 0.6 and multiply by the exponential
  of the mean long-band score from positions 5–64 back.
- Use successor counts for the last word with 32 prior observations.

A matching two-word suffix contributes up to 25% of that combined
proposal. Its weight is the smaller of 0.25 and n/(n+32), where n counts
known successor occurrences outside the visible vocabulary. The compiler
saves sparse pair and triple counts from both sources. Rebuild
older weights with `just build`. The REPL needs no corpus at runtime.

### Measurements on Leaves of Grass

The split reserves 38 poems for development and 38 for evaluation.
The remaining 307 poems join the grounding statements. Of 9,269 noninitial
evaluation words, 7,627 had known IDs. Each prediction saw the true
preceding words.

| Target | Count | Bits per word | Top 1 | Top 32 |
|---|---:|---:|---:|---:|
| All known | 7,627 | 7.6275 | 13.20% | 57.36% |
| In window | 3,741 | 4.9718 | 25.07% | 87.09% |
| Outside window | 3,886 | 10.1840 | 1.78% | 28.74% |

Given that the next word is absent, the conditional loss is 9.0502
bits. These poems have informed model selection. Generated lines
can repeat phrases and lose the subject. See [criteria](CRITERIA.md)
for the separate question of whether a continuation preserves meaning.
