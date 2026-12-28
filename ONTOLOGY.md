# Whitman · Ontology

This is the implementation reference for the general processor we want to derive from a corpus. **[D]** marks a designer decision, **[D, unbuilt]** a decided capability still to build, **[P]** a proposal awaiting review and **[T]** a tunable quantity. A proposal describes a mechanism to investigate. It carries no claim that the mechanism works.

**Implemented path.** [Whitman](README.md#how-whitman-works) uses whole words, two passes of evidence construction, a shared embedding, lag forecasts, routed retrieval and an absent-word decoder. The broader contracts below describe research goals. The generator has no general binding solver.

## §0 Purpose [D]

**Discover reusable operations over whole words, then compile them into a transformer that can carry a pattern forward in a new context.** Whitman's verse and generated grounding statements form one corpus. The processor receives one ID per word in order. It gets no punctuation, verse breaks, grammatical labels or named themes.

**Working unit [D].** We supply word boundaries so we can study how meaning carries across words. A word may have several senses. Several words may express one idea. Discovering which occurrences belong together remains part of the problem.

**Stream BPE is deferred [D].** Resume byte-pair encoding over the stream when we have a transformation that groups fragments into semantic wholes. The test is whether those wholes preserve distinctions that affect continuations in unfamiliar contexts. Recovering spelling alone would leave that question open.

**Central research question [D].** How small a set of transformations can we derive from the corpus and compose to handle unfamiliar passages? The test is whether the same operations still work when the tokens, the order of operations and the required consequences change.

**Working hypothesis [P].** A rich representation and a small generating set may account for many coherent continuations. A model that succeeds with a given head count shows that this architecture suffices for the tested behavior. It places no corresponding bound on the number of transformations. A head can behave differently with different inputs. Several heads, feed-forward maps and residual updates can cooperate on one operation.

### Goals in priority order

| ID | Goal | Concrete meaning |
|---|---|---|
| G-1 [D] | Generality | The same processor can operate on an unfamiliar stream without someone naming the things in it. |
| G-2 [D] | Discovery | Derive candidate relations, abstractions and a small generating set from worked examples. Identify every assumption we supply. |
| G-3 [D] | Construction | Use what the stream has established to constrain and extend it. Permit a new continuation that preserves a useful distinction. |
| G-4 [D] | Compilation | Calculate transformer parameters from the evidence. Make it possible to check which operations survive compression and execution. |

**Qualities [P].** *Continuity* means earlier distinctions can affect later choices. *Freedom* means several continuations can remain available. *Legibility* means we can identify the observations and operations behind a particular choice.

**Tie-break [P].** Prefer the order above. A gain on one named task does not justify requiring its labels throughout the processor. Retain a simple direct calculation as a reference when judging a compressed one.

**Outside the core [D].** No required parts of speech, named participants, predefined themes, privileged language, fixed verse form or exact reproduction of the source. A client renders the output as space-separated words. A study may supply labels to isolate a mechanism. Report both separately.

### The processing chain

**Build once.** Split independent streams → freeze the whole-word vocabulary → count declared relationships → factor their score matrices → derive a common embedding from the factors → calculate readouts in that space → estimate continuation profiles on construction prefixes → freeze the build. Charge any retained lookup memory to the build. A recurrent variant also needs value writes, feed-forward maps and later addresses.

**Repeat for every emitted ID.** Read the prefix → align forecasts on the next position → retrieve earlier occurrences → follow supported links if requested → allocate influence to the reads → propose alternatives → evaluate each tentative extension → combine evidence → apply client constraints → select one ID. Only the chosen extension updates the prefix, bindings and running sums. Decode at the client boundary.

### What the experiments changed

**The next question is how the prefix tells the processor which relationship should control the next word.** A processor can recover the topic and join a phrase smoothly while giving the consequence to the wrong participant. Use opaque IDs for this question. A participant can be any recurring element of a relation. A name is only one example.

| Evidence from the sibling research project | Consequence for Whitman |
|---|---|
| [Ex106 and the rank sweep](../agi2/poyaysis/ex106/ex106e/NOTES.md) recovered some missing links. Ordinary neighborhood cosine did even better. | Keep direct scores, row similarity and low-rank reads separate. Measure which distinctions survive each projection. |
| [Joint construction](../agi2/poyaysis/ex106/ex106f/NOTES.md) supported several relations in one space. Specialist spaces still won individual tasks. | Specify the relations before choosing the shared coordinates. Keep a private-space control at equal vocabulary storage. |
| [Head studies](../agi2/poyaysis/ex106/HEADS.md) found gains from aligned forecasts, mixed effects from copying and strong performance from suffix memory. | Record what each channel contributes and whether it displaces new possibilities. Count stored examples separately from dense parameters. |
| [Coherence studies](../agi2/poyaysis/ex107/COHERENCE.md) exposed shortcuts through the immediate join and lexical overlap. | Test recovery of a particular association after holding the local ending and available symbols fixed. |
| [Profiles](../agi2/poyaysis/ex107/ex107a/NOTES.md) detected literal copying. [The fuzzy solver](../agi2/poyaysis/ex108/NOTES.md) improved topic scores over direction alone but lost to the original generator on that measure. | Treat correspondence as evidence for individual decisions. Test whether the output actually advances the requested relation. |

[Ex106q](../agi2/poyaysis/ex106/ex106q/NOTES.md) separates width from composition. Sixteen parallel reads recovered an earlier pairing after a delay in 245 of 256 complete fixtures. They recovered its two-link consequence in none. Routing two reads through earlier results raised the latter count to 247. Eight reads with the same routing passed 249. Yet the intended delayed consequence was the highest-probability word in zero of 1,024 individual trials. The fixture supplied the lookup algorithm and left the desired depth unspecified in the input. It showed that the operation was available. Whether the prefix can select it remains open.

The corpus measurements above use TinyStories. The exchange fixtures use sampled IDs. [The Whitman demonstration](../agi2/poyaysis/ex106/ex106c/NOTES.md) used the entire literary corpus. Its neighborhoods and samples motivate tests on reserved poems. They supply no held-out verse result. The combined architecture below is a proposal.

## §1 Entities

The field names below describe logical state. **[P]** applies to the proposed structures. Arrays, sparse tables and attention states may implement the same logical field. A field marked *build* can be discarded after compilation unless a measurement needs it.

### Processor [P]

*Serves:* G-1, G-4

| Field | Type | Meaning |
|---|---|---|
| vocabulary | Set of TokenId | Opaque symbols admitted by this build |
| parameters | Parameters | Frozen operations shared across streams |
| active | StreamState or empty | The current independent stream |
| evidence | Evidence or empty | Build input and optional audit material, unavailable to ordinary inference |

### StreamState [P]

*Serves:* G-1, G-3

| Field | Type | Meaning |
|---|---|---|
| stream | StreamId | Scope for positions and reset |
| next | Position | Index of the next occurrence |
| prefix | Ordered sequence of TokenId | Only observations and emissions already accepted |
| retained | Sequence of Trace | Selected evidence still available beyond immediate context |
| viable | Set of interpretations, possibly implicit | Readings reachable through the accepted prefix under the declared update relations |
| alternatives | Sequence of Candidate | Competing continuations or interpretations of the prefix |
| randomState | Generator state or empty | Used only when sampling |

### Occurrence and span [D input, P addressing]

*Serves:* G-1, G-2

| Field | Type | Meaning |
|---|---|---|
| occurrence | (StreamId, Position, TokenId) | A symbol at a particular location |
| span | (StreamId, start, stop) | A nonempty half-open interval of occurrences |
| components | Ordered sequence of spans | Optional address for a pattern with gaps |

Two occurrences of the same ID are distinct. A single occurrence is a valid span. Spans may overlap, nest or include several complete words. A span is an address we can try. It need not be a meaningful unit.

### Evidence [P]

*Serves:* G-2, legibility

| Field | Type | Meaning |
|---|---|---|
| construction | Set of StreamId | Eligible source streams, build |
| observation | Sequence of (addresses, relation family, weight) | Observed configurations, build |
| support | Sparse map from configuration to count and independent sources | Distinguishes repetition from recurrence across streams |
| supplied | List of assumptions and external inputs | Tokenization, ranges, candidate families, annotations or restrictions supplied by the experiment |
| audit | Map from statistic to example addresses | Optional inspection data kept outside the inference path |

### Relation [P]

*Serves:* G-2, G-4

| Field | Type | Meaning |
|---|---|---|
| domain, range | Typed sets of addresses or representations | Define a row and a column before building a matrix |
| observation rule | Function of ordered occurrences | Which observations contribute to a cell |
| A | Sparse statistics, virtual matrix or factors | Strength of the relation under the stated rule |
| support | Reference to Evidence | Sample size and scope of the estimate |
| default | Explicit fallback | Behavior when evidence is missing |

A relation may concern order, distance, recurrence, substitution or a change between contexts. These are candidate families. A high frequency does not identify which property the relation will preserve.

### Abstraction [P]

*Serves:* G-2, G-3

| Field | Type | Meaning |
|---|---|---|
| F | Map between representations | A candidate way to identify configurations that behave alike |
| T_X, T_Y | Operations on the respective representations | Changes whose correspondence we want to test |
| retained | Observable distinction | What must remain recoverable after applying F |
| ignored | Set of variations | What may change without affecting that distinction |
| scope | Conditions and support | Where the correspondence has been observed |

Several maps can apply to the same passage. A self-intertwiner uses the same space and operation on both sides. A useful map can compress differences while preserving an operation. Compression alone establishes neither which operation survived nor whether it matters.

### Generating set [P]

*Serves:* G-1, G-2, G-4

| Field | Type | Meaning |
|---|---|---|
| stateSpace | Set S | Representations on which operations act, including any working memory they can read |
| generators | Finite family of maps from S to S | Reusable updates with fixed parameters and declared inputs |
| selector | Causal rule | Chooses the next update or stops using only the visible state |
| composition | Ordered sequence of generator IDs | The updates applied in a particular case, with repetitions allowed |
| cost | Resource account | Stored bits for the full processor, peak live state and steps per construction |

A relation A describes evidence. A transformation T acts on state. Call T a generator when we choose it as a primitive in a candidate set. Whether it can be replaced by a composition of cheaper operations is an empirical question.

### Probe [P]

*Serves:* G-2, G-3, legibility

| Field | Type | Meaning |
|---|---|---|
| continuation | Sequence of TokenId, possibly empty | Additional context supplied by the evaluator |
| observable | Function of state | A distinction to read, such as the ranking of two extensions |
| expectation | Allowed results or independently estimated distribution | What the fixture or reserved evidence supports |
| scope | Conditions and expiry | When the distinction matters and which changes should leave it intact |

The evaluator fixes the probes independently of the candidate processor. The selector cannot see the expected answer.

### Trace [P]

*Serves:* G-3, continuity

| Field | Type | Meaning |
|---|---|---|
| source | One or more occurrence addresses | Where this evidence arose |
| key | Representation | What can retrieve it |
| value | Representation or distribution | What retrieval contributes |
| strength | Finite score | Current support for retaining this trace |
| scope | StreamId and validity condition | Where the trace may influence processing |

Distinct occurrences can have identical keys and different values. Keep that ambiguity observable when testing retrieval. A topic average, a remembered transition and a participant binding are possible specializations.

### Binding [P]

*Serves:* G-1, G-3

A binding records **which occurrence filled which place in a relation**. In the minimal contrast in [CRITERIA.md](CRITERIA.md), the two observed pairs contain the same four IDs under exchange. The binding changes. A bag of those IDs cannot describe that change.

| Field | Meaning |
|---|---|
| relation and slot | The observed operation and the place being queried |
| source and filler | Occurrence addresses that supplied the link and its value |
| support and scope | Competing links, validity conditions and evidence for revision |
| consequence | A prediction or probe that should change if the link changes |

A trace can carry a candidate binding. Retrieving a familiar word, retaining a binding and expressing its consequence are three independently testable behaviors. Preserve competing links when a query cannot distinguish them. No inventory of people or grammatical roles is part of this definition.

### Route and output selection [P]

*Serves:* G-2, G-3, G-4

A **route** records which read supplied the query for a later read. A parallel group shares an incoming state. A dependent read consumes a result produced inside this decision, before any new ID enters the stream. One operator can run twice. Record the number of simultaneous reads, the longest chain of dependent reads and the number of distinct parameter sets separately.

| Field | Meaning |
|---|---|
| query source | A visible prefix position, a trace or an earlier read in this decision |
| intermediate result | Distribution over possible keys, with source addresses and unsupported mass |
| next operation | Stop, follow a declared relation, or abstain from this route |
| output weight | Share of the next-token distribution allocated to this route |
| decision evidence | Visible cues and state that determined the route and its weight |

The selector in the generating set chooses **which computation to run**. An output gate decides **how much its result should affect emission**. The sampler then chooses a word. A supplied route tests execution. A rule inferred from construction examples must also show when to stop, when to continue and when to leave the ordinary forecast alone.

### Correspondence profile [P]

*Serves:* G-2, G-3

For one frozen build, record the call length, answer length, operator IDs, pooling rule and construction distribution of the resulting scores. Record a mismatched distribution separately. The profile describes what scores are common under a sampling rule. It supplies neither a truth value nor a universal coherence threshold. A change of codec, embedding, projections, pooling or lengths requires a new profile or an explicitly marked extrapolation.

### Candidate [P]

*Serves:* G-3, freedom

| Field | Type | Meaning |
|---|---|---|
| extension | Nonempty sequence of TokenId | A possible continuation, including a single token |
| evidence | References to active traces and relations | What favors or weakens this possibility |
| proposedBy | Set of channels | Which sources admitted the candidate before ranking |
| components | Named scores | Direction, source address and copy mass, correspondence, exclusion and any external memory contribution |
| score | Finite real number | Relative support before normalization |
| allowed | Boolean | Explicit legality, independent of statistical preference |

### Codec [D text adapter]

*Serves:* G-1, G-4

| Field | Type | Meaning |
|---|---|---|
| vocabulary | Ordered list of retained words | Rank by frequency in the construction split, breaking ties by first occurrence |
| tokens | Bijection between retained words and IDs 1–2048 | Same identity in embeddings, attention, copying and readout |
| unknown | TokenId 0 | Each word outside the vocabulary occupies one position with this shared ID |
| separator | Single space | Used only to separate words in normalized and rendered text |

The adapter owns spelling. The processor receives no space tokens. A copied unknown ID carries no evidence that two rare words have the same spelling or meaning.

### Compiler workspace [P]

*Serves:* G-2, G-4

| Field | Type | Meaning |
|---|---|---|
| split | Disjoint sets of StreamId | Construction and evaluation membership, fixed before fitting |
| counts | Map from relation family to row statistics | Sparse when possible, with marginal totals for normalization |
| scores | Row transform and support policy | Defines the virtual matrix A for each family |
| gram | Symmetric matrix per factored relation | Accumulated products of score rows |
| solves | Map from fit to input Gram and input–target cross-product | Sufficient statistics for direct projections |
| assumptions | Build manifest | Supplied markers, boundaries, precision, random seeds and dimensions |

These are build fields. Only the vocabulary, compiled parameters and explicitly retained tables enter generation. Keep a separate manifest for reproducibility.

### Attention operator [P]

*Serves:* G-3, G-4

| Field | Type | Meaning |
|---|---|---|
| address | Query map Q, key map K | How a state or token configuration accesses a source |
| eligibility | Mask and positional bias | Which sources are available and how distance affects scores |
| payload | Value map V or sparse rows | What each source can return |
| write | Output map O and target | Where the pooled information goes, including a residual register or vocabulary vote |

### Pass state [P]

*Serves:* G-3, legibility

| Field | Type | Meaning |
|---|---|---|
| positions | Visible occurrence addresses | Preserves the link from each state to the prefix |
| residual | Matrix of position states | Shared input to the heads and destination of their writes |
| weights | Attention distributions per head | Temporary, with zero output for an empty eligible set |
| messages | Projected value sums | Temporary additions to the residual |
| trace | Context summary | Opening and decayed recent evidence in the reference loop |
| scores | Vocabulary logits and copy-source logits | Separate channels until their masses are combined |

### Parameters [P]

*Serves:* G-4

| Field | Type | Meaning |
|---|---|---|
| embedding | TokenId → vector | Initial representation, shared by occurrences of an ID |
| repertoire | Generating set | Shared updates and the rule for composing them |
| operators | Sequence of Attention operators | Query, key, value and output maps, or an explicitly named external operation |
| update | Normalization, residual and feed-forward maps | How a read changes state for subsequent operations |
| readout | State → token scores | Vocabulary projection, log prior, auxiliary votes and pointer maps |
| adapters | Optional lexical, role and experience tables | Supplied domain-specific operations accounted for separately |
| limits | Build configuration | Precision, dimensions, context limits and sampling settings |

## §2 Relations and invariants

*Serves:* G-1 through G-4

- **[D]** Token identity supplies equality. Arithmetic distance between token IDs has no prescribed meaning.
- **[D]** Ordering and occurrence identity are available without decoding. A missing annotation never makes a valid stream illegal.
- **[D]** The compiler may examine complete construction passages. At inference position t, only positions earlier than t and frozen parameters are visible. A proposed future token is a hypothesis.
- **[P]** No source span crosses an independent stream reset. An empty prefix is legal and has no prior occurrence to retrieve.
- **[P]** Unsupported, contradicted and prohibited are different states. Lack of evidence contributes no signed evidence unless a smoothing rule is declared.
- **[P]** A local exclusion affects only the stated candidate and scope. It does not delete the occurrence or revise the corpus.
- **[P]** The same frozen build, environment, prefix, generator state and commands reproduce a draw. Inspection does not consume randomness.
- **[P]** A distribution over a nonempty allowed set is finite, nonnegative and normalized. An empty allowed set produces a visible failure without advancing the stream.

## §3 From abstraction to meaning and coherence [P]

*Serves:* G-1 through G-4

### How a few operations could cover many cases

Let $\mathcal G=\{T_1,\ldots,T_m\}$ act on S. Its closure under composition, including the identity, is the transformation monoid

$$
\langle\mathcal G\rangle =
\{T_{i_k}\circ\cdots\circ T_{i_1}: k\geq 0,\ T_{i_j}\in\mathcal G\}.
$$

Order can matter. A write followed by a read can give a different answer from the same read followed by the write. Different sequences can also have the same effect. Count distinct effects on reserved probes separately from the number of sequences.

Suppose F maps concrete states to abstract ones. If each generator has a corresponding abstract update $U_i$ with $F\circ T_i=U_i\circ F$, then

$$
F\circ T_{i_k}\circ\cdots\circ T_{i_1}
=U_{i_k}\circ\cdots\circ U_{i_1}\circ F.
$$

This is the payoff of finding generators. Exact intertwining on each primitive extends to every fixed composition. If the processor selects operations from the current state, also check that abstraction preserves the selection or its observable effect. With approximate intertwiners, measure the error after the whole composition. Later updates may amplify a small early loss.

### Meaning as a distinction that can matter later

Let $s(p)$ be the state after prefix p. A probe $(w,o)$ appends a continuation w and reads an observable o. Write $T_w$ for the processor's update over w. Relative to a declared probe family $\mathcal P$, define

$$
p\sim_{\mathcal P}q
\quad\Longleftrightarrow\quad
o(T_w(s(p)))=o(T_w(s(q)))\quad
\text{for every }(w,o)\in\mathcal P.
$$

**The operational meaning of a prefix is its equivalence class under these probes.** A span contributes meaning in context when replacing it changes a later observable. Two different spans can have the same effect. The same span can have different effects in different contexts.

[Predictive relevance](RELEVANCE.md) measures how much learning a distinction changes the distribution of a chosen consequence in context. The distinction head estimates this quantity from comparable windows.

For example, compare the prefixes `a x b y` and `a y b x`. They have the same token counts. Append `r s a k` and ask which continuation the earlier pairing supports. A preference for x in one case and y in the other witnesses a distinction. A probe that only counts tokens misses it.

For equivalence classes to serve as states, equivalent prefixes must stay equivalent after the same next token. This follows if the probe family includes each future test preceded by every possible next token. With finite probes, look for counterexamples. If a later test splits a class, refine the abstraction. A small numerical distance is useful evidence of similarity but need not be transitive.

### Coherence as consistency through change

Let $K(p)$ be the set of interpretations still compatible with the evidence in prefix p. Declare an update relation $L_{p,d}$ between interpretations before and after extension d. It specifies which distinctions must survive, which may change and which can expire. Fix these requirements independently of the generated answer.

**A construction is coherent relative to those requirements when at least one consistent path of interpretations survives the entire construction.** For successive prefixes $p_{t+1}=p_t d_t$, propagate

$$
C_0=K(p_0),\qquad
C_{t+1}=\{v\in K(p_{t+1}):\exists u\in C_t,\ (u,v)\in L_{p_t,d_t}\}.
$$

The final set must be nonempty. Several paths may survive. For instance, if an early observation rules out one interpretation and a later choice requires it, individually plausible neighboring transitions can still fail the whole path. A correction may reopen a reading only when the declared update permits revision.

An unconstrained relation accepts everything. Require controls that it rejects, and test separately whether the output **expresses** a required distinction. A vague line can remain compatible with either opening while giving a reader no way to tell them apart. These definitions concern observable consequences in a specified domain. They leave grounding outside the stream open.

### Four questions about a continuation

| Question | Observable | What can fool it |
|---|---|---|
| Does the next token fit here? | Directional probability or bits saved by the prefix | The last two words alone may explain the gain. |
| Does it stay on topic? | Association, alignment or transformed cosine | A copied passage or list of related nouns can score highly. |
| Does it preserve the relevant link? | Exchange one earlier pairing and test for a reversal | Repeating the nearest ID or guessing from word frequency can appear to retrieve a link. |
| Does it develop the link? | A later consequence follows the right source after a shared opening | A single forced token can reveal the cue without carrying its effect forward. |

These are probes of the path definition above. A low score may leave a relationship unresolved. A high score on one probe cannot establish that a compatible interpretation survives the whole passage. A binding test applies only where a distinction has consequences.

### What could populate A?

*Serves:* G-2, G-3, G-4 · **[P]**

| Row | Column | Evidence to accumulate | What a read might supply |
|---|---|---|---|
| Suffix ending at i | Token at i+1 | Counts across occurrences | Local continuations |
| Token at i | Token at i+k | Ordered counts with declared lag or range | A possible direction |
| Two endpoints | Intervening token or span | Counts of different interiors for a shared exterior | A bridge given a proposed destination |
| Observed context | Span occupying a gap | Alternatives in comparable surroundings | A candidate class of substitutable spans |
| Transition in one passage | Transition in another | Agreement under an independently specified change | A candidate operation shared by two passages |
| Local context and retrieved trace | Later continuation | Change in support relative to local context alone | A consequence of information beyond the suffix |

For example, the last row could score a continuation d by
$B[(h,e),d]=\log P(d\mid h,e)-\log P(d\mid h)$
with local context h, retrieved evidence e and declared smoothing. Nothing requires e to have a human-readable name. A may be a family of relations with different shapes. Record the information each one consumes and produces.

### Candidate compiler for whole words [P]

Start with a compact vocabulary readout. It lets us inspect the effect of a relation before introducing residual writes or a feed-forward loop. The [ex97 compiler](../agi2/poyaysis/ex97/compile_model.py) remains a reference for those additional mechanisms. Its parameters describe a separate configuration.

#### Derive the space from the relations

Use row embeddings. Denote counts by $C_h$, a strictly positive row distribution by $A_h$ and its row-centered log by $S_h$. Earlier experiments also use A for raw evidence. Record the representation of each matrix explicitly. In [ex106b](../agi2/poyaysis/ex106/ex106b/heads.py), each lag contributes equal total weight within its band. Shrink positive PMI by $c/(c+5)$, divide by 0.35 and take row softmax. The four bands are 1, 1–5, 6–16 and 1–64. These supplied bands initialize association. The second pass uses frame, variation, window eligibility and association as defined in [the writer](writer.py). Each admitted observation supplies unit mass, independently of the number of eligible positions. Refit the shared projection on those four matrices.

For $S_h\approx U_h\Sigma_h V_h^\top$, calculate $Q_h=d^{1/4}U_h\Sigma_h^{1/2}$ and $K_h=d^{1/4}V_h\Sigma_h^{1/2}$. Stack the factor columns in $M=[Q_1,K_1,\ldots,Q_H,K_H]$. With the leading w right singular vectors R of M, set $E=MR$. Split $R^\top$ into per-head blocks $W_{Q,h}$ and $W_{K,h}$. Report the effects of rank d and shared width w separately. A subsequent bilinear readout in frozen E can only use its column space.

Keep the following operator available, either as factors or as a materialized matrix.

$$
T_h=W_{Q,h}W_{K,h}^\top/\sqrt d,\qquad s_h(x,y)=xT_h y^\top .
$$

Here x and y are embedding rows. The row $xT_h$ describes a transformed query. The vector $xT_h E^\top$ scores possible vocabulary entries. A softmax over these entries has a different meaning from attention over source positions. An operator $T_h$ earns an intertwining claim only through R-10 with a specified map F and operations. A high cosine alone cannot establish commutation.

#### Align forecasts at one destination

[Ex106n](../agi2/poyaysis/ex106/ex106n/NOTES.md) refits four rank-64 interactions in the frozen width-256 space. At next position t, the lag-k head reads the occurrence at $t-k$ and predicts the ID at t. The lag is part of the relation. The 1–64 association head above answers a different question.

For a smoothed construction prior p and lag counts $C_k$, project $\log(1+C_k(i,j)/(32p_j))$ after subtracting its p-weighted row mean. Fit row and column factors in E by weighted least squares and rank truncation as in [ex106m](../agi2/poyaysis/ex106/ex106m/study.py). A candidate forecast is

$$
\ell_t(j)=\log p_j+\sum_{k\in\{1,2,3,4\},\ t-k\ \mathrm{visible}} k^{-1} E_{x_{t-k}} T^{\mathrm{lag}}_k E_j^\top .
$$

Add the prior once. With no available lag the forecast is the prior. The runtime retains only the association projection alongside the forecasts. Correspondence probes would require retaining the other projections. When both sets are used, count both. A direct suffix table is a strong independent reference. If used at inference it becomes an additional memory with a declared fallback.

#### Decide when to retrieve

A pointer first distributes mass over earlier occurrences. Aggregate repeated destinations by ID. A separate gate $g\in[0,1]$ sets the total copy mass in $(1-g)P_{\mathrm{vocab}}+gP_{\mathrm{copy}}$. Set g to zero for an empty eligible source set. An induction read votes for a past cue's successor. A pointer may vote for the source itself. A binding supplies a reason to choose among competing sources. Preserve the source addresses until after inspection.

Test whether evidence for a specific supported link can control g. A fixed mass is the comparison. Never use whether the **observed future** repeats as a gate input. New words may need probability even when a familiar source is available.

#### Follow a retrieved relationship

Suppose a prefix associates a with x and x with u. An immediate query about a can return x. A second read can use that x to recover u, even if the second link appeared earlier in the passage. Both reads occur before emission. Repeating the original query over the same unchanged state cannot implement this dependency by itself.

Let $r_1(z)$ be the first read's mass on key z. Let $P_p(j\mid z)$ be the distribution of eligible successors of z in the visible prefix p, with an all-zero row for an unsupported key. The supplied successor route is

$$
r_2(j)=\sum_z r_1(z)P_p(j\mid z).
$$

Split each key's mass among its own eligible occurrences. If only half the first read has a supported continuation, the second read returns half the mass. Preserve that shortfall. Keep occurrence provenance when merging by token would conflate two bindings. Ex106q grouped by ID, so it could still mix incompatible uses.

For a proposed gate, let $g_i$ be nonnegative allocations summing to at most one. With each read carrying at most unit mass, one conservative combination is

$$
P(j)=\left(1-\sum_i g_i\sum_z r_i(z)\right)P_{\mathrm{vocab}}(j)+\sum_i g_i r_i(j).
$$

Unused mass returns to the forecast. Measure both the change in preference between designated rivals and the rank of the intended word across the vocabulary. A small vote can change the former while leaving a different word first. Retain the ungated forecast as a control.

**First candidate [P].** On construction examples, group prefixes by visible query cues, support and ambiguity. Compare the observed continuations under the forecast, direct read and composed read. Estimate the channel weights from these groups with a declared fallback for sparse evidence. Freeze them before evaluation. A cue may specify the requested operation in a controlled fixture. A stream with no such cue may support several readings. No feed-forward implementation or particular head count is assumed.

#### Score a tentative extension

For call X and proposed answer Y, form one score per band:

$$
c_h(X,Y)=\cos\big(\mathrm{mean}(XT_h),\mathrm{mean}(YT_h)\big).
$$

X and Y contain rows of E. Pool over positions before comparing, with a declared zero-vector fallback. Mean and coordinate-wise maximum both discard order. Maximum also depends on the coordinate basis. The directed join instead averages $xT_h y^\top$ over pairs straddling the cut at each eligible lag and averages the eligible lags.

[Ex108](../agi2/poyaysis/ex108/solver.py) computed genuine and shifted profiles from 24-word calls for each answer length 1–12. Its semantic term rewards rising percentiles until they saturate. Its separate exclusion term attenuates extreme average similarity. Each term multiplies a candidate's weight before normalization. These are soft preferences. Keep client prohibitions separate. A search can only choose candidates it receives, so inspect the full vocabulary before attributing a failure to ranking.

### Text adapter and recurrent reference

#### Build the token inventory

Separate poems before counting words. Remove editorial material, lowercase the verse and normalize runs of whitespace and line breaks to one space. Treat punctuation between words as a boundary so adjacent words cannot fuse. Drop punctuation from the normalized text. Split on spaces and discard empty fields. For example, `Ocean, beach!\nField.` gives `ocean beach field` and exactly three IDs.

Add each [grounding statement](grounding.py) as an independent construction stream. Pool both sources without labels or source-specific weights for all compiler operations. Keep the 2,048 most frequent construction words plus one shared placeholder. Freeze the map for evaluation and generation. Replace each excluded occurrence separately so token distances survive. Keep poem boundaries outside the stream and reset context between streams. Rebuild all ID-indexed tables when the inventory changes.

[Ex98](../agi2/poyaysis/ex98/NOTES.md) motivates this simplification. It retained internal apostrophes in spellings. For the punctuation-free target, remove an internal apostrophe without splitting the word. Recount the vocabulary after normalization. Results varied by context window and probe. Whole words let us control for fragmentation while we study semantic transfer.

#### Ex97 reference · Build the semantic space

[The compiler](../agi2/poyaysis/ex97/compile_model.py) builds two views of the same tokens. Let $p_j$ be the smoothed frequency of j as a successor. For any count matrix C, write $C_{i+}$ for the row total.

| View | Observation | Score before factorization |
|---|---|---|
| Immediate continuation | $C_{ij}$ counts j directly after i | Smoothed log lift $\log[(C_{ij}+\alpha p_j)/((C_{i+}+\alpha)p_j)]$ |
| Topical association | $M_{ij}$ sums inverse-lag weights over TOPIC_LAGS and adds the reverse direction | Positive pointwise mutual information relative to the successor prior, $\max(0,\log[M_{ij}/(M_{i+}p_j)])$, with numerical smoothing |

The first view asks what follows i more often than the base rate predicts. The second asks what occurs nearby in either direction. The topical score uses a successor prior, so it can differ from textbook PMI computed using M's column marginal.

Here $\alpha$ is LIFT_SUPPORT. Center the local scores within rows. Apply a seeded range sketch, QR and a small singular value decomposition (SVD) to each view. The embedding uses normalized rows of $U\sqrt{\Sigma}$. Its registers hold local behavior, topical association, space for a structural write, and boundary and strength signals. A separate topic table discounts frequent tokens. At each occurrence, the predecessor can shift the topic by the supported difference between the successor centroids of the longer and shorter suffixes.

#### Ex97 reference · Build the attention addresses

**A score matrix specifies how to find evidence.** It is distinct from the normalized attention weights over the particular positions available at inference.

| Operator | Query row | Key column | Reference score |
|---|---|---|---|
| Short | Observed suffix up to SHORT | Possible successor ID | $\log(1+C)$, with longer suffix evidence mixed by support |
| Long | Current destination ID | Earlier source ID | $\log(1+C)$ for directed pairs through PAIR_LIMIT, transposed into query order |
| Bridge | Current ID and prefix-derived topic query | Candidate endpoint ID | Log support of the endpoint pair plus compatibility with its continuation key |

For short relations, revisiting a row changes its entire contribution. Given old and new score rows $a$ and $b$, update

$$
G \leftarrow G-a^\top a+b^\top b.
$$

For the long relation, accumulate pair counts by batch, then sum the finalized score blocks' Gram matrices. Marginal-dependent scores such as PMI can change even in untouched rows when the corpus grows. An incremental PMI variant must update those dependencies or freeze its reference marginals and report the approximation.

**[P] PMI address experiment.** Hold the occurrence counts, rank, eligibility, value targets and evaluation cases fixed. Compare the reference score with signed and positive PMI. For positive cells the unsmoothed score is $\log(C_{ij}C_{++}/(C_{i+}C_{+j}))$. Declare smoothing or masking for zero cells before factoring. The reference compiler's optional signed score uses $\log(1+C_{ij})-\log(1+C_{i+}C_{+j}/C_{++})$. Its positive variant clips below zero. Report which convention produced the factors.

Let $H=I-\mathbf{1}\mathbf{1}^\top/n$ center the n possible keys. Extract the leading eigenvectors Z of $HGH$ at build time. When $G=A^\top A$, these are right singular directions of $AH$. For key width r, the factorization

$$
Q=r^{1/4}AZ,\qquad K=r^{1/4}Z,\qquad
QK^\top/\sqrt r=AZZ^\top
$$

approximates the centered scores. This is incremental accumulation of sufficient statistics followed by a spectral solve. The singular vectors stay fixed during generation. The bridge uses compact destination keys with exact sparse conditional frequencies as values. It does not factor its middle-token values.

#### Compile the writes, feed-forward layers and recurrence

**A value specifies what the selected evidence contributes.** Use the actual first-pass attention maps on construction prefixes. Regress the next occurrence's topic coordinates jointly on the current state and both retrieved pools. Retain the pool coefficients, scale their writes by measured energy and reserve a structural write in the short head. The current state already travels through the residual path.

For a design matrix X and target Y, a direct ridge solve with regularization RIDGE uses
$W=(X^\top X+\lambda I)^{-1}X^\top Y$. Accumulate products and solve the linear system. The targets differ across compilation steps.

| Projection | Input X | Target Y |
|---|---|---|
| Topical messages | Current and retrieved states | Next token's topical embedding |
| Later addresses | Normalized state after the first write and feed-forward update | The initial short and long queries and keys |
| Vocabulary readout | Normalized state after the complete loop | Smoothed successor log-lift row of the current ID |

The **feed-forward update** acts separately at each position. Construct a feature matrix P from leading right singular directions of the content embedding and identity directions on the structural registers. Pair each detector with its negative. For normalized row h the write is

$$
\operatorname{FF}(h)=g_+\operatorname{ReLU}(hP)P^\top
+g_-\operatorname{ReLU}(-hP)P^\top.
$$

The gains come from FF_POS and FF_NEG. Both signs matter. Unequal magnitudes let a positive activation and a negative activation of equal size have different effects. The reference passes share the value, output and feed-forward maps. Later addressing reads the updated residual. The later long map also reweights earlier occurrences by trace compatibility.

#### Construct and emit a continuation

[The loop](../agi2/poyaysis/ex97/model.py) combines the vocabulary projection and log prior with topical similarity, directional continuation, retrieved transition differences and the bridge vote. It restores the total vocabulary mass before mixing with the copy channel. The pointer compares a query with split keys carrying the previous and current source states. Its distribution over source positions and the total mass assigned to copying are separate quantities.

Accumulate copy contributions for each ID and combine them with the vocabulary scores. Each selected ID advances the stream by one word position. The client renders successive entries separated by one space. No spelling completion step is needed. Measure any role or experience intervention separately from the core.

## §4 Rules

The contracts tagged **[D]** express the research constraints. Algorithms tagged **[P]** are candidate implementations. [CRITERIA.md](CRITERIA.md) gives the corresponding checks.

### R-1 · Admit occurrences [D]

*Serves:* G-1

```text
validate every incoming ID against the vocabulary
assign each accepted occurrence the next position in this stream
advance next in input order
do not consult token spelling or a linguistic parser
```

### R-2 · Accumulate evidence [D]

*Serves:* G-2, G-4

```text
declare construction streams, observation rule and supplied assumptions
enumerate eligible configurations within each construction stream
add their contributions to the corresponding statistics
keep enough provenance to audit sampled cells
```

### R-3 · Compile a relation [D method, P layout]

*Serves:* G-4

```text
define the direct read of A and its fallback
accumulate sparse counts or sufficient statistics in batches
calculate keys and queries from the score relation
calculate values separately from the information to return
freeze the maps and compare the compiled read with the direct read
```

### R-4 · Retrieve by context [P]

*Serves:* G-1, G-3

```text
build a query from the current prefix state
select eligible past addresses in this stream
score their keys and retain the sources of competing values
return no read when no address is supported
```

### R-5 · Narrow alternatives [P]

*Serves:* G-2, G-3

```text
for each active candidate, gather evidence in the current scope
add support and subtract contradiction
leave unrelated candidates unchanged before normalization
preserve ties or abstain when a unique answer is required
```

### R-6 · Preserve or release a trace [P]

*Serves:* G-3

```text
on accepting an occurrence, update supported traces
keep mutually compatible traces available
release only the part whose validity condition has ended
clear all local traces and alternatives on stream reset
```

### R-7 · Project a consequence [P]

*Serves:* G-3

```text
score candidate extensions under the same local prefix
read the contribution of each relevant trace
combine local and conditional evidence using the declared rule
if there is no supported read, use the local distribution
```

### R-8 · Execute a causal pass [D method, P layout]

*Serves:* G-3, G-4

```text
embed the visible occurrences
read earlier states and write retrieved values to the residual
let subsequent reads use the updated state
decode the final state without reading the actual continuation
```

### R-9 · Emit and advance [P]

*Serves:* G-1, G-3

```text
apply explicit client restrictions, if any
if nothing is allowed, report failure without mutation
normalize eligible scores and select one token using randomState
accept only that token through R-1 and update traces through R-6
```

### R-10 · Check a proposed intertwiner [P]

*Serves:* G-2, G-4

```text
define T_X, T_Y and the required distinction independently of the fit
freeze F before the confirmation cases
compare F(T_X(x)) with T_Y(F(x)) on those cases
measure whether the required distinction can still be recovered
reject a collapsed map even if the two paths agree
```

### R-11 · Inspect without writing [P]

*Serves:* G-4, legibility

```text
evaluate the same reads and candidate scores used for generation
report source addresses, contributions and unsupported choices
leave prefix, traces, parameters and randomState untouched
```

### R-12 · Compare counterfactual streams [P]

*Serves:* G-1, G-3

```text
hold the local ending and sampling stream fixed
change one earlier relation, then apply an irrelevant variation separately
measure retrieval, preference and later output independently
keep failures, ties and abstentions in the record
```

### R-13 · Search for a small generating set [D objective, P method]

*Serves:* G-2, G-4

```text
fix the representation, primitive family, probe targets and resource limits
derive candidate updates from recurring changes in construction passages
try replacing each update with compositions of the remaining updates
recheck the selector, retained distinctions and full paths on validation cases
keep a reduction only if it meets the limits and reduces the declared cost
freeze the result and test held-out orders, lengths and combinations
```

Minimize the generator count subject to a fixed total storage budget, execution budget and per-task error limits. Include the embedding, selector, tables, exceptions and readout in the storage account. Otherwise one universal operation with a table of answers wins by definition. Report the smallest set found under these conditions. Removing each member separately can show that this set is irredundant under the search procedure. It cannot prove a global minimum.

### R-14 · Refine a proposed meaning class [P]

*Serves:* G-1, G-2, G-3

```text
group prefixes with identical results on the declared construction probes
append the same token to two members and compare their subsequent results
if they diverge, save the distinguishing continuation and split the class
check the refined map against independent expectations on fresh streams
```

### R-15 · Carry compatible interpretations forward [P]

*Serves:* G-3, continuity, freedom

```text
start from the interpretations supported by the given prefix
for each extension propagate only from the currently viable set
intersect with the interpretations supported by the extended prefix
record the first empty set as a failed path and retain the conflicting evidence
score recovery of the requested distinction separately from path survival
```

### R-16 · Fit and freeze the codec [D text adapter]

*Serves:* G-1, G-2
```text
partition poems before counting words
normalize to lowercase words separated by single spaces
rank construction words by decreasing count, then first occurrence
assign IDs 1 through 2048 and reserve 0 for all remaining words
freeze the map and encode one ID per word in every split
verify that the loaded lexical inventory agrees with the embedding IDs
```

### R-17 · Construct the semantic space [D method, P representation]

*Serves:* G-2, G-4
```text
declare the relation families, vocabulary, weighting and dimensions
for the joint build
    factor each relation and record its direct rank-limited approximation
    project the concatenated factors onto shared vocabulary coordinates
    verify each read again after sharing
for the ex97 reference
    count directed successors and weighted topical neighbors separately
    derive the prior, smoothed successor lift and positive topical scores
    factor both views and allocate distinct residual registers
    compile predecessor-dependent shifts from successor centroids
    leave an unsupported shift at zero
```

### R-18 · Factor addresses from accumulated statistics [D method, P weighting]

*Serves:* G-2, G-4
```text
declare orientation, weighting, marginal policy and rank for each relation
accumulate counts without crossing independent streams
replace every changed score row's Gram contribution, or finalize by blocks
use the declared centering convention and factor the resulting scores
form scaled queries and keys and check their product against the direct scores
apply positional terms and eligibility before the attention softmax
```

### R-19 · Compile and apply residual writes [P]

*Serves:* G-3, G-4
```text
solve jointly for value writes from construction pools and their targets
build positive and negative detectors from content and structural directions
read both heads from the same normalized incoming state
add their projected writes to the incoming residual
normalize the result, apply the signed feed-forward map and add its write
reuse the resulting state when forming the next pass's addresses
```

### R-20 · Compile later addresses and vocabulary readout [P]

*Serves:* G-3, G-4
```text
collect first-pass states and the original address factors
solve for the projection producing the later queries and keys
run the complete loop over construction prefixes with those maps fixed
solve for the vocabulary readout against the corresponding lift rows
freeze the readout, prior, continuation keys and auxiliary tables
```

### R-21 · Combine vocabulary and copy evidence [P]

*Serves:* G-3, G-4
```text
form vocabulary logits, counting the vocabulary prior exactly once
add the auxiliary votes and restore the original log-sum-exp
score eligible pointer sources using the declared keys
calculate copy mass from prefix evidence only, zero for no eligible source
use the same whole-word inventory for both channels
mix by copy mass and sum all source votes with the same token ID
apply declared client interventions and pass the distribution to R-9
```

### R-22 · Preserve a binding [P]

*Serves:* G-1, G-3

```text
record competing links by occurrence and declared slot
retrieve from the available query, preserving ties and missing evidence
expose source addresses, the selected link and the consequence separately
expire or revise only under the declared scope and update rule
```

### R-23 · Align predictive reads [P]

*Serves:* G-3, G-4

```text
name the destination and all visible lag sources
score each source with the operator for that distance
combine the contributions with one vocabulary prior
record the full scores and which IDs survive proposal selection
```

### R-24 · Evaluate without committing [P]

*Serves:* G-3, G-4

```text
check the profile against the build and passage lengths
compute support and exclusion for each proposed extension on isolated state
expose individual votes, soft weights and eligibility
normalize once after combining the declared candidate weights
commit only the selected extension and its updated evidence
```

### R-25 · Route a read through another read [P]

*Serves:* G-2, G-3, G-4

```text
identify the query and the eligible earlier evidence at the current cut
retain first-read weights and occurrence addresses
use the supported intermediate keys as queries for the next relation
keep unsupported mass separate and stop at the declared step limit
report each dependency without advancing the prefix
```

### R-26 · Select which result controls emission [P]

*Serves:* G-1, G-3, G-4

```text
choose the route and its stopping point from visible evidence
allocate output weights and return unused mass to the vocabulary forecast
record the ungated forecast, read contributions and resulting distribution
apply the proposal policy, client restrictions and ordinary emission once
```

## §5 Information boundaries

*Serves:* G-1, G-2 · **[D]**

The compiler receives construction streams. The generator sees frozen parameters and its prefix. The evaluator alone sees held continuations, experimental labels and interventions. A study that supplies the answer, a future endpoint or a candidate mask must identify that assistance. It tests sufficiency under that condition.

## §6 Numbers [T]

*Serves:* G-4. Vocabulary settings follow ex98. The compact study uses shared width 256, head rank 64 and four forecast lags. Its 24-word calls, 12-word answers and 32 proposals are experimental settings. The residual dimensions and other values below are starting points from [ex97](../agi2/poyaysis/ex97/NOTES.md). Count every offset, window and draw in word positions, including unknown occurrences. Recheck these ranges because the same number of words spans more text than the earlier pieces.

| Name | Value | Unit or meaning |
|---|---:|---|
| WORD_LIMIT | 2048 | Retained construction words |
| V | 2049 | Retained words plus the shared unknown ID |
| D | 128 | Residual coordinates |
| HEAD_WIDTH | 64 | Query and key coordinates |
| SHORT | 2 | Maximum suffix length in tokens |
| PAIR_LIMIT | 256 | Maximum directed lag in tokens |
| WINDOW | PAIR_LIMIT + 1 | Visible positions including the current one |
| PASSES | 2 | Sequence passes |
| TRANSITION_RANK | 32 | Transition coordinates |
| RECENT_DECAY | 0.96 | Retained fraction per token |
| OPENING_LIMIT | 16 | Prompt tokens in the opening trace |
| BUILD_SEED | 97 | Construction split and sketch seed |
| TOPIC_LAGS | 2–16 | Inclusive token offsets, weighted by inverse distance |
| LIFT_SUPPORT | 8 | Prior observations for successor lift |
| LOCAL_WIDTH | 80 | Local embedding coordinates |
| TOPIC_WIDTH | 24 | Topical embedding coordinates |
| STRUCTURE_WIDTH | 16 | Reserved short-head write coordinates |
| SIGNAL_WIDTH | 8 | Boundary and strength coordinates |
| FF_CONTENT | 40 | Leading content directions paired with their negatives |
| FF_POS | 0.2 | Positive activation gain |
| FF_NEG | −0.05 | Negative detector gain |
| RIDGE | 10 | Diagonal regularization in message, address and readout solves |
| DRAW_LENGTH | 96 | Requested word positions per draw |

## §7 Interface [P]

*Serves:* G-1, G-4. This is a logical contract for experiments. The reference REPL is a text client. Every mutating command validates its inputs before changing state. Return `{ok, events, error?}`. An invalid command returns failure and leaves state unchanged.

| Command | Legal when | Effect | Side effect |
|---|---|---|---|
| compile(streams, config) | Construction set and relation definitions are valid | Freeze Parameters | Release setup buffers after audit capture |
| begin(streamId, seed) | A build is loaded | Initialize empty StreamState | Reset all prompt-local state |
| accept(ids) | Stream active, all IDs valid | Apply R-1 and R-6 | Prefix grows |
| emit(allowed) | Stream active, allowed set valid | Apply R-9 | Prefix and generator state advance on success |

| Read-only query | Returns |
|---|---|
| inspect() | R-11 snapshot of the current read |
| compare(cases) | R-12 report using isolated stream copies |
| audit(relation, cell) | Construction support and supplied assumptions, when retained |

| Event | Fields | Visibility |
|---|---|---|
| Compiled | build identifier, limits | Experiment runner |
| Accepted | stream, position, token | Client and evaluator |
| Read | query, sources, scores, abstention | Inspector and evaluator |
| Emitted | stream, position, token, probability | Client and evaluator |
| Rejected | command, reason | Requesting client |

The client can encode and display text. It must disclose restrictions that change sampling. It cannot supply a future observation as if the processor had inferred it.

## §8 Use and misuse

*Serves:* G-1 through G-4

A researcher supplies a stream, declares the relation to test and compares a direct operation with its compiled form. A poem gives a reader one way to examine the result. The same experiment can run on anonymized IDs.

| Misleading success | Prevention | Criteria |
|---|---|---|
| A parser supplies the distinction | Run on opaque IDs and inventory supplied inputs | R-1, R-2 |
| A later token leaks into a query | Change the unseen suffix while holding the prefix fixed | R-8 |
| The read follows position | Swap bindings and vary order independently | R-4, R-12 |
| A constant representation commutes perfectly | Require recovery of the retained distinction | R-10 |
| A forced choice earns semantic credit | Report raw scores and client interventions separately | R-9, R-11 |
| Evaluation text influences the vocabulary | Freeze the codec before encoding evaluation text | R-16 |
| An updated row leaves stale factors | Recompute affected marginals and compare with a batch reference | R-17, R-18 |
| Correct addresses conceal a wrong write | Check residual updates, later addresses and decoded scores separately | R-19, R-20, R-21 |
| A small generator count hides a lookup table | Charge the entire frozen processor and bound execution | R-13 |
| All prefixes appear equivalent | Include independent probes that demand different outcomes | R-10, R-14 |
| Every adjacent pair passes while the full path fails | Propagate only from reachable interpretations | R-15 |

## Open questions

**Next three tests, in order**

1. Can one visible cue request the direct answer and another request the consequence? Keep the final words identical and test both requests under exchange and reordering. Compare a supplied route with selection derived from examples.
2. Can the selected result win across the vocabulary while preserving new content on ordinary calls? Compare fixed and prefix-dependent weights. Include unsupported queries and a smaller routed model.
3. Does the benefit survive generation on reserved Whitman poems? Hold the proposal set fixed first, then vary coverage. Inspect the first point where the intended distinction is lost.

**Other open questions**

- **Q-1 [P]** Which configurations should become candidate units? Compare fixed spans with recurring spans that admit multiple substitutions. Start with both on the same streams and charge each for storage.
- **Q-2 [P]** How should conflicting traces coexist? Compare a pooled vector with individually retrievable occurrences. Start with the latter as a reference and measure what pooling loses.
- **Q-3 [P]** When is a consequence expressed? Compare fixed expiry, a structural boundary and a measurable reduction in uncertainty. Use fixed expiry as the control since a boundary may be absent.
- **Q-4 [P]** Which operation should establish generality first? Start with a change of context that reverses a continuation preference while the local ending stays identical. Compare against an equally frequent irrelevant change. Use witness exchange as one human-readable instance.
- **Q-5 [P]** What counts as a primitive? Compare fixed state updates with parameterized families. Start with fixed updates under a common representation and budget. Charge every independently stored parameter and every selector instruction.
- **Q-6 [P]** Does marginal correction improve retrieval of reusable transformations? Compare log counts, signed PMI and positive PMI under R-18. Start with a batch reference and require incremental agreement before interpreting differences in the generated text.
- **Q-7 [P]** What transformation could group stream BPE fragments into a semantic whole? Compare grouped spans against whole words and simple fragment sums on held-out continuation contrasts. Include fragments shared by unrelated words and report whether changing the fragmentation changes the decision.
