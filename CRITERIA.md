# How to test Whitman

Use the [ontology](ONTOLOGY.md) to identify the operation under test. The primary fixtures are sequences of opaque IDs. A reader may interpret decoded verse in a separate test. No core criterion requires the stream to contain people, objects, grammatical clauses or words.

## A minimal contrast [P]

Each letter below names an arbitrary BPE ID. Spaces show token boundaries for the tester. The processor receives no spaces, arrows, category labels or answers. For this fixture alone, define the operation as returning the token paired with the last occurrence of the query ID **before** the common ending. Here the pair is the cue and its immediate successor.

| Prefix | Expected preference | Controlled change |
|---|---|---|
| `a x b y r s a k` | x over y | Reference |
| `a y b x r s a k` | y over x | Exchange the pairings |
| `b y a x r s a k` | x over y | Reorder the pairs |
| `b x a y r s a k` | y over x | Exchange and reorder |
| `a x b y r s b k` | y over x | Change the query |
| `a x b y r s c k` | Unsupported read | No pair for c |

The final query occupies the penultimate position by construction. In the first four rows the suffix `r s a k` and the token multiset are identical. Shuffle the codebook consistently, insert unrelated runs, vary the gap and repeat with unfamiliar combinations. This is a test of a supplied operation. A processor cannot infer a unique intended operation from these prefixes alone.

For a **discovery** run, give the compiler only complete example streams, including their continuations. Separate the generator of examples from the learner. Reserve unseen combinations and layouts. Compare rules that fit the same examples, including a position rule and a local-frequency rule. Record whether the learner was given the query position, candidate set or grouping. Then look for naturally occurring contrasts in a corpus and measure coverage separately.

## R · Rules

Each row specifies a behavior of the general processor. The instrument records coverage of the full contract. A narrower check in a poetry experiment does not establish that coverage.

| ID | Given | Expect | Instrument |
|---|---|---|---|
| R-1 | Empty stream, then `a a b`, then a batch containing an invalid ID | The two a occurrences have distinct positions. Reject the invalid batch without consuming its valid prefix. No spelling lookup. | not yet covered |
| R-2 | Construction streams `a b a` and `b c`, held stream `c a`, adjacent ordered counts | Each of a→b, b→a and b→c contributes once. Neither a cross-stream edge nor c→a contributes. Batch and incremental counts agree. | not yet covered |
| R-3 | Bridge observations `a x c`, `a x c`, `a y c` and a direct read of row (a,c) | The sparse value assigns x two thirds and y one third. Compare a compiled read with identical addressing and report error and storage separately. | not yet covered |
| R-4 | Minimal contrast, including a query with no matching earlier occurrence | Retrieve the supporting earlier occurrence under exchange and reordering. Return no supported source for c. | not yet covered |
| R-5 | Equal candidates x, y and z. Add evidence against y only. | Before normalization only y loses support. x and z still tie. A unique-answer request abstains. | not yet covered |
| R-6 | Two traces share an address. Expire one, inspect the other, then reset. | The surviving value remains recoverable until reset. No trace crosses the reset. | not yet covered |
| R-7 | Same suffix with a supporting trace, its exchanged counterpart and no supported read | The declared conditional vote changes direction under exchange. With no read the local distribution is unchanged. | not yet covered |
| R-8 | Same prefix in two complete sequences with different unseen continuations | At the cut, keys, query, read and next-token probabilities match within declared numerical tolerance. | not yet covered |
| R-9 | Allowed set containing only x, then empty set, then a fresh seeded replay | Emit x with probability one. Empty set fails without consuming randomness or changing the prefix. Replay matches. | not yet covered |
| R-10 | A map retaining pair ownership and a constant map, both tested under exchange | Report commutation and ownership separately. The constant map fails recovery even if its defect is zero. | not yet covered |
| R-11 | Two equal seeded states, one inspected before a draw | Reported scores agree with the generation path. Both draws and subsequent states agree. | not yet covered |
| R-12 | Exchange, reorder and missing-cue cases in one evaluation | Report correct reads, wrong reads, abstentions and continuation preferences separately. Retain the missing-cue case in the denominator. | not yet covered |
| R-13 | On residues modulo five, updates A adds one, B doubles and C doubles then adds one. Permit two calls per step. | Replace C by A after B. At input zero the reverse order yields two instead of one. Reject that substitution. Include selector and storage costs. | not yet covered |
| R-14 | Two prefixes agree under a token-count probe. A common continuation exposes opposite pairings in the minimal contrast. | Store the continuation as a witness and split the class. A map returning the same result for every prefix fails the independent pairing test. | not yet covered |
| R-15 | Three successive sets of readings are {x}, {x,y}, {y}. Only identity transitions are allowed. Repeat with both readings initially possible. | The first construction fails at the final step even though each neighboring pair shares a reading. The second retains y throughout. | not yet covered |

Each automated row owns `test/R-n/` in the implementing package. Each test asserts one rule. The suite must check directory ownership in both directions and validate instrument cells before reporting automated coverage. Shared fixtures and integration walks live outside those directories. Retain retired IDs as tombstones.

| R-16 | Construction and evaluation streams with a frequent pair unique to evaluation, then an incompatible token map | Changing evaluation frequencies leaves construction merges and IDs unchanged. Reject a mismatched lexical inventory. | not yet covered |
| R-17 | A pair at a lag in TOPIC_LAGS, its reversal, and a predecessor absent from construction | The pair contributes symmetrically to topical counts. Only immediate successors contribute to directed lift. The unseen predecessor leaves the topic unchanged. | not yet covered |
| R-18 | Append a batch that changes a column marginal without touching every count row. Factor again at the same rank. | Recomputed incremental and batch scores agree under the same weighting. Compare Gram matrices and reconstructed scores, allowing basis sign flips and ties at the cutoff. | not yet covered |
| R-19 | A single unit detector with opposite sign inputs, then zero attention and feed-forward writes | Positive and negative activations produce FF_POS and FF_NEG along that axis. Zero writes preserve the residual before final normalization. | not yet covered |
| R-20 | Fixed construction prefixes and direct design matrices for later addresses and readout | Accumulated solves match direct regularized solutions within declared tolerance. First-pass states supply address inputs. Full-loop states supply vocabulary inputs. | not yet covered |
| R-21 | A repeated source ID, an illegal source and a prefix with no eligible copy source | Repeated contributions add. Illegal sources receive zero. An empty copy channel leaves vocabulary mass one. Auxiliary votes preserve vocabulary log-sum-exp before masking. | not yet covered |

## U · Readability and inspection

| ID | Given | Expect | Instrument |
|---|---|---|---|
| U-1 | A scored token sequence | A reader can identify inputs and predictions without decoding any token. | manual — inspect the raw ID trace |
| U-2 | An experiment with a supplied answer or a restricted candidate set | The report identifies the assistance and where it enters. | manual — compare the report with the fixture |
| U-3 | A tie or an unsupported read followed by ordinary sampling | The observer can distinguish abstention from a sampled guess. | manual — inspect the read and output separately |
| U-4 | A claim about meaning in generated text | Paired examples include failures and inconclusive cases with comparable prompts. | manual — inspect the sample set before reading the conclusion |

## X · Outcomes [P]

| ID | Criterion | Serves |
|---|---|---|
| X-1 | On unseen configurations, the relevant exchange changes the preference in both directions. Reordering alone preserves it. Fail if a positional baseline performs as well on the complete paired task. | G-1, G-2 |
| X-2 | Relevant evidence remains recoverable after intervening material. Report performance by gap, including beyond WINDOW. Fail if the selected trace cannot be distinguished from the most recent distractor. | G-3 |
| X-3 | Given a common start, the right trace improves the relative probability of the fitting continuation beyond the first guided choice. Fail if exchanging the trace leaves the advantage unchanged. | G-3 |
| X-4 | On the verse application, blinded readers can assign both intelligible lines to their intended openings more often than under the local and one-step controls. Fail if the advantage disappears after removing the direct cue. | G-3, continuity |
| X-5 | A frozen candidate abstraction preserves the independently defined operation and retained distinction on reserved families. Fail if it needs the very annotation it claims to discover. | G-1, G-2 |
| X-6 | The compiled read preserves the direct implementation's required distinctions within a declared tolerance and resource budget. Fail if compression merges answers that the direct rule separates. | G-4, legibility |
| X-7 | A smaller shared repertoire matches the direct reference on reserved compositions under the same budgets. Fail if the selector needs the expected answer, unaccounted storage hides task-specific solutions, or error exceeds the declared limit at longer lengths. | G-2, G-4 |
| X-8 | The path test accepts valid alternatives and rejects incompatible combinations with equally plausible local steps. Fail if it accepts every path or requires a unique reading where the evidence leaves several. | G-1, G-3 |

### Composition protocol

Reserve some orders and lengths while showing each primitive during construction. Evaluate the same cases with the operation sequence supplied and with the selector acting on its own. Compare direct execution followed by F against execution on the abstract state. Report the first divergent step, final defect, recovered distinction and task error by length. A selector that loses the deciding bit of state can fail even when every supplied sequence passes.

Compare the full library, each single removal, allowed replacements by composition and a table of observed cases. Freeze the cost convention first. Report primitive count, distinct observed effects, total stored bits, peak state and calls per example separately. Head count and matrix rank are implementation measurements.

## Measurement protocol

- Declare the candidate operation, support, independent unit, controls, budget, tolerance and success measure before confirmation. Reserve fresh streams or whole families. Treat permutations of one stream and draws from one seed as related observations.
- Compare a supplied operation, a corpus-derived operation and a compiled execution of that operation. Report the evidence used for each. Report any test that supplies the true future endpoint as an oracle comparison.
- Compare local frequency, ordinal position, unordered similarity, shuffled evidence and the direct uncompressed operation. Change one factor at a time. Count nonzero values, exceptions, dimensions and retained state.
- For phrase tests, hold the first draw fixed. Match total intervention strength across one-step and sustained policies. Report where the preference changes, literal borrowing, repetition, abstention and performance on unfamiliar transitions. Score raw probabilities separately from client-constrained generation.
- Report paired outcomes, sample sizes and uncertainty over independent examples. If the available evidence cannot distinguish the alternatives, mark the result inconclusive.

### Optional verse probe

Exchange *heard* and *saw* between two witnesses of the same event. Request a continuation about each witness. Reverse the order of presentation too. Give blinded readers the two possible openings, the request and one generated line. Ask whether it makes sense, whether it fits the first, second, either or neither opening, and what wording supports that judgment.

Count a pair as successful only when both lines make sense and both are assigned correctly. Repeat with the first direct cue hidden or a shared natural beginning. Keep ambiguous and nonsensical outcomes separate. This tests one application of the processor. A stream without witnesses still admits the ID-level tests.

## Status

2026-12-27 · R-1 through R-21 are not yet covered as general contracts. U-1 through U-4 are manual. X-1 through X-8 require measured outcomes. No retired or partially automated rows. The reference generator's template checks do not certify a general stream processor.

| Coverage work | pjpd |
|---|---|
| R-1, R-2, R-3, R-8, X-6 | `stream-check-9tcx` |
| R-4 through R-7, R-10, X-1, X-2, X-5 | `trace-check-v23i` |
| R-9, R-11, R-12, U-1 through U-4, X-3, X-4 | `contrast-tvwb` |
| R-13 through R-15, X-7, X-8 | `generators-7wvq` |
| R-16 through R-21 | `compile-test-48zr` |
