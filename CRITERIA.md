# How to test Whitman

Use the [ontology](ONTOLOGY.md) to identify the operation under test. The primary fixtures are sequences of opaque IDs. A reader may interpret decoded verse in a separate test. No core criterion requires the stream to contain people, objects, grammatical clauses or words.

## What would count as progress?

**First test whether the processor carries the right relationship forward.** Give two streams the same local ending and the same IDs in different pairings. Ask for a consequence that changes when the pairing changes. If a local model can answer both correctly, the fixture has leaked a clue. If both continuations are equally defensible, score the item as ambiguous.

| Claim | Required comparison | What the result can establish |
|---|---|---|
| Better prediction | Rank the observed next ID on a genuine prefix, including a direct count baseline. | Availability, ranking and calibration under supplied history |
| Better recognition | Choose between complete continuations while removing easy clues. | Sensitivity to the particular distinction varied |
| Better binding | Reverse a pairing, reorder the intact pairs and change the query. | Which earlier occurrence affects the response |
| Better composition | Hold the first link fixed and exchange the second. Disable or reverse the second read. | Whether a later read depends on the retrieved result |
| Better selection | Change only the requested operation. Inspect the unrestricted distribution before sampling. | Whether the prefix directs the processor to express the requested result |
| Better construction | Generate from the same calls without the future text. Judge later consequences independently. | Whether a distinction actually survives the processor's own choices |

A gain in one row justifies a claim about that row. Report direct execution and compiled execution separately.

## A minimal contrast [P]

Each letter below names an arbitrary token ID. The text adapter currently supplies one ID per whole word. Spaces show token boundaries for the tester. The processor receives no spaces, arrows, category labels or answers. For this fixture alone, define the operation as returning the token paired with the last occurrence of the query ID **before** the common ending. Here the pair is the cue and its immediate successor.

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

### A second test for the consequence of a binding [P]

Extend the fixture with independent evidence that x leads to u and y leads to v. Give both alternatives the same two-word opening and omit x and y from the answers. For example, supply the same `x u y v` demonstration to both rows, then compare the two prefixes below.

| Prefix after demonstration | Answer 1 | Answer 2 | Required under the supplied rule |
|---|---|---|---|
| `a x b y r s a k` | `m n u` | `m n v` | Prefer answer 1 |
| `a y b x r s a k` | `m n u` | `m n v` | Prefer answer 2 |

First supply `m n` and measure the difference in log probability of u versus v. Then let the processor generate and test the consequence without requiring that wording. Also exchange the demonstration to `x v y u` while holding the prefix fixed, reorder the earlier pairs, rename all IDs, vary the gap and include an unsupported query. Hold out whole combinations. A hit requires both directions of the exchange and stability under reordering. Report the number of complete fixtures, including those where the processor abstained. A correct answer with a wrong source is a retrieval failure.

The supplied rule tests mechanism. For discovery, hide the pairing instruction and expose only worked examples. For natural passages, use independent judgments of which consequences are supported. An arbitrary name exchange can still yield a plausible story.

### Can the processor choose the right depth? [P]

The same prefix can support both x and u. If it contains no request distinguishing them, compare the two preference pairs separately. A single next-word distribution cannot put both different answers uniquely first. Use the following additional fixture to make selection testable.

Prepend one opaque request ID to the same demonstration and query. Put the request before the facts so that the final words remain identical. D and C are arbitrary IDs whose meanings are supplied for the mechanism test. In the discovery test only completed construction examples establish their use.

| Visible request | Demonstration | Earlier pairs | Common ending | Unique target |
|---|---|---|---|---|
| D | `x u y v` | `a x b y` | `r s a k` | x |
| C | `x u y v` | `a x b y` | `r s a k` | u |
| D | `x u y v` | `a y b x` | `r s a k` | y |
| C | `x u y v` | `a y b x` | `r s a k` | v |

For the supplied route, restrict second-link evidence to the demonstration. For the discovery test, expose only the stream and report interference from other occurrences of x and y.

Exchange u and v while keeping the earlier pairs fixed. Only the C answer should change. Reorder the pairs, vary the gap, randomize filler IDs and reserve unseen combinations. Include an absent second link, conflicting successors and no request. Give ambiguous cases their own supported set. Never tell the generator which two IDs the evaluator plans to compare.

Score each stage on the same trials.

1. **Read.** Record the first source, its filler and the next read's input. Trace the second source and any unsupported mass. Test a reversed second read and an independently shuffled intermediate result.
2. **Preference.** Compare x against y and u against v in the full distribution. For each request report wins, losses, ties and the fraction of fixtures correct across both assignments and both orders. A complete fixture requires four strict wins. Chance for a single binary choice does not apply to this aggregate.
3. **Selection.** Compare the requested ID with the other depth's answer, then with every eligible word. Report probability, rank, top-1 and top-32 before any client mask, then shortlist survival and actual emission. Count neither a pairwise win nor a forced emission as an unrestricted top-1 hit.
4. **Transfer.** On reserved natural text, score the first position where two participant assignments differ, using only the actual earlier prefix. Counterbalance names across the whole example. Report independently judged consequences, ambiguity and ordinary new-content recall. A synthetic lookup score cannot certify this transfer.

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
| R-16 | Construction and evaluation streams with a frequent pair unique to evaluation, then an incompatible token map | Changing evaluation frequencies leaves construction word counts, cutoff and IDs unchanged. Preserve a separate position for every unknown word. Reject a mismatched lexical inventory. | not yet covered |
| R-17 | Two streams with identical word counts and different order. Compile both the story and directed views. | Whole-stream incidence agrees. Ordered counts change at the declared lags. For the ex97 reference also check symmetric topical counts and zero unsupported predecessor shift. | not yet covered |
| R-18 | Append a batch that changes a column marginal without touching every count row. Factor again at the same rank. | Recomputed incremental and batch scores agree under the same weighting. Compare Gram matrices and reconstructed scores. Check direct rank truncation before measuring the additional loss from shared coordinates. Allow basis rotations within tied spaces and compare errors at a tied cutoff. | not yet covered |
| R-19 | A single unit detector with opposite sign inputs, then zero attention and feed-forward writes | Positive and negative activations produce FF_POS and FF_NEG along that axis. Zero writes preserve the residual before final normalization. | not yet covered |
| R-20 | Fixed construction prefixes and direct design matrices for later addresses and readout | Accumulated solves match direct regularized solutions within declared tolerance. First-pass states supply address inputs. Full-loop states supply vocabulary inputs. | not yet covered |
| R-21 | A repeated source ID, an illegal source and a prefix with no eligible copy source. Vary the hidden answer. | Repeated contributions add. Illegal sources receive zero. An empty copy channel leaves vocabulary mass one. The gate is invariant to the hidden answer. Auxiliary votes preserve vocabulary log-sum-exp before masking. | not yet covered |
| R-22 | Two links share a cue. Change only the relevant occurrence, then expire it. | The trace identifies the correct source and changes its consequence. Preserve unresolved alternatives and report missing support after expiry. | not yet covered |
| R-23 | Four distinguishable lag tables, a short prefix, a reset and a deliberately omitted target | Each forecast reads exactly its own lag. Missing lags supply no vote. Count the prior once. Flag a shortlist miss before scoring the surviving proposals. | not yet covered |
| R-24 | Compare two proposed endings in both orders. Include a mismatched profile and a zero vector. | Running sums match direct pooling. Votes and scores survive proposal reordering. Report unsupported calibration explicitly. Only the selected ending changes the state. | not yet covered |
| R-25 | First read assigns 0.6 to x and 0.4 to y. Only x has eligible successors, u and v once each. | A follow-up gives 0.3 to each successor and leaves 0.4 unsupported. Changing the y evidence cannot redirect x. No intermediate ID is emitted. | not yet covered |
| R-26 | Give that second read an allocation of 0.5 with no other channel active. Then remove all matches. | The forecast retains 0.7 total mass and the read adds 0.15 to each successor. With no match the forecast is unchanged. Changing a hidden answer leaves the gate unchanged. | not yet covered |

Each automated row owns `test/R-n/` in the implementing package. Each test asserts one rule. The suite must check directory ownership in both directions and validate instrument cells before reporting automated coverage. Shared fixtures and integration walks live outside those directories. Retain retired IDs as tombstones.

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
| X-9 | At a fixed vocabulary and storage budget, aligned forecasts improve the declared ranking measure over lag exchange and immediate-only controls. Report loss in new-content access and compare the uncompressed table. | G-2, G-4 |
| X-10 | A prefix-controlled pointer improves retrieval of supported repeats without exceeding a predeclared loss on new content. Fail if the gain requires knowing which targets will repeat. | G-1, G-3 |
| X-11 | The fuzzy preferences improve an independent measure of later continuation quality at matched proposal coverage. Fail if only the model's own correspondence score improves. | G-3 |
| X-12 | A continuity measure remains sensitive to a consequential exchange after the opening and lexical clues are controlled. Fail if local or overlap-only controls explain the advantage. | G-1, G-3 |
| X-13 | A dependent read follows the exchanged second link on held-out configurations. Fail the mechanism claim if disabling the dependency preserves the same behavior. Report supplied and inferred routes separately. | G-2, G-4 |
| X-14 | Across both requests, the prefix-controlled selector improves unrestricted target recovery over a fixed mixture within a declared new-content loss budget. Fail if it succeeds only after restricting the answer set. | G-1, G-3 |

### Composition protocol

Reserve some orders and lengths while showing each primitive during construction. Evaluate the same cases with the operation sequence supplied and with the selector acting on its own. Compare direct execution followed by F against execution on the abstract state. Report the first divergent step, final defect, recovered distinction and task error by length. A selector that loses the deciding bit of state can fail even when every supplied sequence passes.

Compare a parallel group, the same number of reads with a dependency, the reversed dependency and a smaller routed group. Keep the accessible prefix and candidate set fixed. Include the four aligned forecasts plus a single pointer for ordinary prediction. Report dense factor pairs, hard equality reads, pointer reads, shared weights and serial steps separately. A forecast whose lag cannot reach the evidence is a locality control.

Compare the full library, each single removal, allowed replacements by composition and a table of observed cases. Freeze the cost convention first. Report primitive count, distinct observed effects, total stored bits, peak state and calls per example separately. Head count and matrix rank are implementation measurements.

## Measurement protocol

- Declare the candidate operation, support, independent unit, controls, budget, tolerance and success measure before confirmation. Reserve fresh streams or whole families. Treat permutations of one stream and draws from one seed as related observations.
- Compare a supplied operation, a corpus-derived operation and a compiled execution of that operation. Report the evidence used for each. Report any test that supplies the true future endpoint as an oracle comparison.
- Compare local frequency, ordinal position, unordered similarity, shuffled evidence and the direct uncompressed operation. Change one factor at a time. Count nonzero values, exceptions, dimensions and retained state.
- For phrase tests, hold the first draw fixed. Match total intervention strength across one-step and sustained policies. Report where the preference changes, literal borrowing, repetition, abstention and performance on unfamiliar transitions. Score raw probabilities separately from client-constrained generation.
- Report paired outcomes, sample sizes and uncertainty over independent examples. If the available evidence cannot distinguish the alternatives, mark the result inconclusive.

### Prediction and compilation protocol

1. Freeze the vocabulary and count only construction streams. For a TinyStories comparison use the [head study protocol](../agi2/poyaysis/ex106/HEADS.md). For a Whitman claim reserve whole poems before fitting. A full-corpus literary build is a demonstration.
2. On genuine prefixes score the next known ID over the whole vocabulary before sampling. Report unknown coverage, bits per known target, first choice, reciprocal rank and top-32 recall. Break out targets already present, new content and all content. Declare the content mask and visible window. Diagnostic categories stay outside generation. Count ties fractionally and report denominators.
3. Compare the full distribution with the shortlist. Record whether the observed word was absent, present but displaced, or sampled away. A missing target has no rank within the shortlist. Keep that case in overall coverage. For a generated continuation an alternative word may be valid.
4. With the same inputs compare the prior alone, smoothed bigram, suffix memory alone, the original band heads, immediate conditional head, aligned lag heads and exchanged lag addresses. Test query and key normalization separately. Compare raw and calibrated probability scores. Select calibration on construction data only.
5. For copying, compare no pointer, uniform copying, fixed mass, exact successor induction and the proposed gate. Hold vocabulary logits fixed. Report repeated-target gains together with new-content losses. Charge stored suffix counts and exceptions even if called attention. Report dense, external and live storage separately.
6. For an operator check, verify $E T_h E^\top$ against $(E W_{Q,h})(E W_{K,h})^\top/\sqrt d$. Check score fidelity and mean row total variation separately from retrieval on unseen links. For missing links, match both candidates on absence of direct edges and compare full and projected row cosine. Record the convention for row offsets in reversal tests.

### Recognition protocol

Use this sequence of controls to localize the evidence. Report pairwise win rates with half credit for ties, tie counts, eligibility, exclusions and paired differences. A genuine source passage is an observed continuation. Its rival need not be incoherent.

| Control | Question it answers |
|---|---|
| Random passage, then overlap-matched passage | Does the advantage survive matching the number, identity and rarity of shared words? Report which were matched. |
| Permutation and literal copy | Can the score detect ordering and distinguish repetition from progression? Mean and max pooling of independent token transforms should tie on permutations. |
| Later passage from the same stream | Does it identify where the answer fits when much of the topic is shared? |
| Same first word, then same first two words | How much survives after immediate and trigram boundary clues are held fixed? |
| Counterbalanced substitution | Does exchanging two fillers change the preferred consequence after renaming and reordering? |
| Missing evidence, compatible alternatives and contradiction under a declared rule | Does the processor distinguish uncertainty, genuine choice and violation? |

Compare against frequency-weighted overlap, trigram coding gain at the join, within-answer fluency, signed directional counts with and without lag one, and broad transformed cosine. Include the whole eligible sample alongside overlap-selected subsets where possible. A causal generator may score its own proposed extensions. Keep the observed future and any supplied bridge out of that calculation.

### Construction protocol

- Compare the unmodified sampler, direction alone, direction plus semantic support, and support plus exclusion. For causal attribution, hold proposal size, eligible tokens, reuse policy, temperature, prompt, seed and length fixed between the last three. Measure the unmodified sampler as a system reference.
- Estimate profiles for each combination of call length and partial answer length on construction streams only. Record the head weights, percentile curves, treatment of zero norms and exclusion rule. Compare genuine and mismatched pairs. A continuation close to the population mean can still fail the binding test.
- Use separate streams for independent topic association and local bigram cost. Report final-segment association, participant continuity, first failure, novel content, literal borrowing and repeated transitions. Separate exact copying, repetition that later resolves and a cycle persisting through the final position. State generation length and cycle definition.
- Review the same preselected prompts across methods, including failures. Ask whether a consequence followed from the earlier evidence after the local cue disappeared. Keep fluent but irrelevant, topical but unintelligible, and plausible alternatives distinct. Report blinded reader judgments separately from exploratory readings.

### What motivated the controls

These measurements guide test design. They are not acceptance thresholds for Whitman.

- [Ex107d](../agi2/poyaysis/ex107/ex107d/NOTES.md) reached 91.57% against later text using two words on either side of the join. Fixing the first two answer words forced ties. [The ten primary scores](../agi2/poyaysis/ex107/COHERENCE.md) ranged from 47.49% to 51.74% on 518 counterbalanced name substitutions.
- [Ex106n](../agi2/poyaysis/ex106/ex106n/NOTES.md) increased first-choice accuracy from 8.38% to 20.55% on 4,000 known targets. The [bigram reference](../agi2/poyaysis/ex106/ex106p/NOTES.md) reached 20.75%. [The fixed pointer](../agi2/poyaysis/ex106/ex106k/NOTES.md) improved repeated-target first choices from 8.31% to 36.31% but reduced first choices on new content from 6.68% to 0.09%.
- [Ex108](../agi2/poyaysis/ex108/NOTES.md) improved the independent topic score from .0165 to .0306 by adding semantic support. The original sampler reached .0461. Only 49.08% of known content targets were available in the direction-only shortlist on genuine prefixes. A negative result after reranking can start at proposal time.
- [Ex106q](../agi2/poyaysis/ex106/ex106q/NOTES.md) found 0, 247 and 249 complete delayed consequence successes out of 256 for parallel sixteen, routed sixteen and routed eight respectively. The routed sixteen won 98.24% of individual delayed comparisons yet put the intended consequence first in 0 of 1,024 unrestricted rankings. There was no depth cue. It scored 45.75% on the counterbalanced natural name probe. On the first prediction bank, four forecasts plus one pointer achieved 6.033 bits per known target versus 6.065 for routed sixteen. These results motivate the separate tests for access, composition, selection and cost.

### Optional verse probe

Exchange *heard* and *saw* between two witnesses of the same event. Request a continuation about each witness. Reverse the order of presentation too. Give blinded readers the two possible openings, the request and one generated line. Ask whether it makes sense, whether it fits the first, second, either or neither opening, and what wording supports that judgment.

Count a pair as successful only when both lines make sense and both are assigned correctly. Repeat with the first direct cue hidden or a shared natural beginning. Keep ambiguous and nonsensical outcomes separate. This tests one application of the processor. A stream without witnesses still admits the ID-level tests.

## Status

2026-12-28 · R-1 through R-26 are not yet covered as general contracts. U-1 through U-4 are manual. X-1 through X-14 require measured outcomes. The current build checks codec, lag, window exclusion, vote allocation, route and probability cases in [unit tests](test/test_whitman.py). See [measurements](README.md#measurements-on-leaves-of-grass) for the current evaluation. The reference generator's template checks do not certify a general stream processor.

| Coverage work | pjpd |
|---|---|
| R-1, R-2, R-3, R-8, X-6 | `stream-check-9tcx` |
| R-4 through R-7, R-10, X-1, X-2, X-5 | `trace-check-v23i` |
| R-9, R-11, R-12, U-1 through U-4, X-3, X-4 | `contrast-tvwb` |
| R-13 through R-15, X-7, X-8 | `generators-7wvq` |
| R-16 through R-21 | `compile-test-48zr` |
| R-22 through R-26, X-9 through X-14 | Proposed checks, unassigned |
