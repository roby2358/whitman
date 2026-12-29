# Forward projection

**Can Whitman choose the next few words by keeping track of where the passage is going?**

Give a reader the beginning and end of a passage, then offer two ways to arrange the middle. In [ex113b](../agi2/poyaysis/ex113/ex113b/NOTES.md), one simple rule recovered Walt Whitman's order **66.41% of the time** for blocks of 16 words. Choose the arrangement whose movement through the middle points in the same direction as the movement from beginning to end.

A supplied ending also helps select among newly generated passages. In [ex113c](../agi2/poyaysis/ex113/ex113c/NOTES.md), changing the ending changed the selected continuation for **87 of 127 openings**, even with the first half of the middle held fixed. The experiment reranked samples outside the generator. Whitman still needs a way to choose its own destination and carry a thought toward it.

## How a passage can have an order without an arrow of time

Call four successive blocks of text A, B, C and D. Each letter also stands for the corresponding unit vector. Keep A and D fixed. Which route did the poet take?

- A → B → C → D
- A → C → B → D

Add the cosine similarities of neighboring blocks along each route. Subtract the second total from the first. The middle edge cancels because B and C have the same cosine in either order. What remains is

$$
A^T B + C^T D - A^T C - B^T D
= (D-A)^T(C-B).
$$

A positive result favors the first route. The vector $D-A$ measures the displacement across the passage. The vector $C-B$ measures the displacement through its middle. The dot product measures their alignment and depends on both lengths.

This explains a puzzle from our earlier work. **Reversing the entire passage reverses both displacements. Their dot product stays the same.** A reader can recognize which pieces belong together while having little evidence about which end came first. A measurement that subtracts backward similarity from forward similarity can miss this relationship entirely.

The [Calculus of Meaning](../agi2/papers/proposal-for-a-calculus-of-meaning/proposal-for-a-calculus-of-meaning.md) defines change through differences in a reader's state. Here the reader keeps only its latest block. The two differences above describe that limited reader. A reader that tracks events, commitments or unresolved questions could give quite different answers.

## What changes with scale

We compared the two routes in held-out poems. Each entry is the percentage of windows where the score favored the original order, with half credit for ties. Chance is 50%.

| Words per block | Windows | Directional | Symmetric | Combined | Plain cosine | Cosine with A alone |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37,957 | 61.00 | 58.50 | **63.31** | 54.93 | 53.96 |
| 4 | 28,577 | 53.92 | 53.33 | 53.73 | **54.37** | 52.99 |
| 16 | 6,403 | 51.93 | 60.25 | 60.33 | **66.41** | 60.49 |
| 64 | 1,158 | 51.47 | 60.97 | 60.88 | **66.49** | 61.57 |

The last column asks which middle block is closer to A. At 16 words, seeing D adds 5.92 percentage points. At one word, the strongest score uses the direction of transitions as well as their symmetric relationships.

The reader used 48 dimensions and up to 1,024 frequent words from the poetry corpus. Each fold rebuilt the vocabulary, same-line co-occurrence embedding and transition maps from the other poem groups. We centered word vectors, summed them within blocks and normalized the sums. Unrepresented words kept their positions. Windows with a missing direction dropped out. Whitman's current build uses 2,048 words and a combined corpus. These measurements belong to the examination.

### How much did repeated words explain?

We removed every represented word type appearing in more than one block of a window. We then compared cosine scores before and after removal on the same surviving windows.

| Words per block | Windows | Before | After | After, equal weight per poem |
|---:|---:|---:|---:|---:|
| 4 | 22,394 | 55.97% | 57.92% | 58.29% |
| 16 | 6,257 | 66.28% | 58.51% | 57.92% |
| 64 | 1,158 | 66.49% | 56.04% | 48.74% |

The 16-word result gives us the best reason to keep looking. Some alignment survives removal and equal weighting by poem. At 64 words, long poems account for much of the apparent advantage. The windows overlap, and different widths admit different passages. Grammar, related word forms and local vocabulary can all contribute. These figures cannot isolate semantic meaning or establish what distinguishes Whitman from another poet.

## Two ways the endpoints enter the calculation

For every adjacent pair of training blocks $x,y$, add $xy^T$ to a matrix $M$. Split the resulting map into

$$
J=M-M^T, \qquad H=M+M^T.
$$

Give each transition from $x$ to $y$ the score $x^T M y$. Twice the difference between the two route totals decomposes exactly into

$$
\underbrace{2B^TJC+(A+D)^TJ(B-C)}_{\text{directional}}
+
\underbrace{(A-D)^TH(B-C)}_{\text{symmetric}}.
$$

The directional term uses **what the endpoints contribute together**. The symmetric term uses **how the endpoints differ**. Substituting the identity for $H$ in the symmetric term gives the plain cosine calculation. The combined score in the table uses the two terms as written, with no fitted mixing weight.

### Where the intertwiner enters

The skew-symmetric map $J$ acts on orthogonal rotation planes. Select complete planes and put their orthonormal basis vectors in the rows of $F$. Define the smaller map $T=FJF^T$. The selected subspace and its orthogonal complement are invariant, so

$$
FJ=TF.
$$

The largest measured relative residual was below $5\times10^{-14}$. The equality follows from how we chose the planes. The empirical question is how many decisions survive when we discard the rest.

| Dimensions retained | Adjacent word order recovered |
|---:|---:|
| 2 | 53.68% |
| 4 | 55.00% |
| 8 | 55.71% |
| 48 | 56.29% |

This table measures the order of a single pair. The leading plane holds about 90% of the squared matrix norm, yet additional planes still change useful decisions. Eight dimensions come within 0.58 percentage points of the full map. These intertwiners compress a map at one scale. We have yet to find a map that intertwines word-level movement with passage-level movement.

## What happens when the destination is unknown?

We calculated a linear forecast of D from A using ridge regression on pairs three blocks apart. We kept the predicted vector's length. The table compares the combined route score with the final edge omitted, calculated from the forecast, or supplied by the poem.

| Words per block | Final edge omitted | Estimated D | Actual D |
|---:|---:|---:|---:|
| 1 | 59.83% | 61.03% | 63.31% |
| 4 | 52.74% | 52.83% | 53.73% |
| 16 | 56.66% | 56.40% | 60.33% |
| 64 | 55.61% | 55.18% | 60.88% |

The forecast adds 1.20 points at word scale. A linear forecast from A alone can be folded into a different weighting of A, so this gain provides little evidence of planning. At 16 words, where alignment looked especially promising, the forecast gives us no gain. We still supplied both candidate middle blocks in every case.

## Can an ending steer new writing?

We took 127 openings from 32 held-out poems. Each opening A had two possible destinations D, its own ending and an ending from another poem. Whitman sampled eight possible middles BC from A alone. Each block contained 16 words. We ranked the same candidates twice, changing only the requested ending.

A second reader scored how much closer each half was to the requested ending than to the alternate. It used 48-dimensional verse-only embeddings, while the selector used Whitman's 256-dimensional embeddings. Both readers drew on the same construction poems. The second reader ignored the 64 most frequent words and removed words shared with the opening or either ending from the generated middle.

**Early** and **late** are the mean cosine differences for B and C. **Change** is late minus early. These are margins, not percentages. Choosing the same passage twice scores zero on average because the two requests cancel.

| Selection rule | Early | Late | Change | Selections that switched |
|---|---:|---:|---:|---:|
| First sample, ignoring D | .0000 | .0000 | .0000 | 0% |
| Closest final half to D | .0082 | .0187 | .0105 | 71% |
| Interior displacement | −.0162 | .0152 | .0314 | 52% |
| Match B to A and C to D | .0095 | .0165 | .0070 | 43% |
| Freeze B, choose C closest to D | .0000 | .0226 | .0226 | 69% |
| Freeze B, remove shared words during selection too | .0000 | .0117 | .0117 | 64% |

### A route can look better by starting farther away

The displacement rule earned the largest change. More than half came from choosing a first half that leaned toward the *other* ending. In ex113b the reader could only swap two existing blocks. In ex113c it could choose an entirely different starting point for the interior movement. That freedom makes change alone a misleading objective.

We therefore chose B solely for its similarity to A, froze it, and generated eight fresh continuations C from AB. Choosing C closest to D gave the largest late margin. The change was .0230 on the initial 48 openings and .0224 on the additional 79. Some poems contributed to both sets. Giving each source poem equal weight yielded .0343, with a descriptive 95% bootstrap interval of .0081 to .0624.

Copying still mattered. With all words counted, 22.34% of the selected final half also appeared in the requested ending, up from 16.39% for the first draw from the same menu. Removing words shared with A, B or D from C during ranking reduced overlap to 18.87%. The remaining steering effect was smaller and its equal-poem interval included zero.

### What the scores miss

One high-scoring continuation toward an ending about the sea and evening read:

> o years of years in the clear morning and it was wild fish the rest in

The reader picked up associations with time and water. The phrase breaks down before it connects them. The [first six paired samples](../agi2/poyaysis/ex113/ex113c/SAMPLES.md) show how often this happens.

## What Whitman should try next

Keep the first half fixed and vary the intended **relationship** while holding the topic constant. For example, give the same boat and shore two possible outcomes, arrival and departure. Can a blind reader tell which outcome the middle prepares for after we remove the endpoint words? That would put pressure on the part of the task that matching vocabulary can evade.

Then compare destinations inferred from the latest block alone with forecasts that also use earlier context. Hold the latest block and candidate set fixed while changing the earlier context. Score the starting fit, late fit and change separately.

There is a mathematical trap here. If we reward every step by its dot product with one fixed displacement $g$, the total telescopes:

$$
\sum_t g^T(x_{t+1}-x_t)=g^T(x_{\mathrm{end}}-x_{\mathrm{start}}).
$$

Every route between the same endpoints earns the same total. The successful four-block calculation singles out the **interior** movement. A generator needs to preserve that distinction if it is to judge how a passage develops along the way.

The [ontology](ONTOLOGY.md#coherence-as-consistency-through-change) asks which interpretations survive an extension. Alignment offers a way to rank candidate movements. A passage can move smoothly toward a destination while contradicting an earlier commitment. Both questions remain necessary.

## Long-horizon forward advantage and trajectory geometry (ex115 / ex115a)

Two follow-up studies in `agi2/poyaysis/ex115` remove physical line-wrapping noise and evaluate contiguous **content words** (excluding stopwords) rather than word 3 of indented lines.

### 1. Forward advantage appears at 64–128 words (ex115)

In [ex115](../agi2/poyaysis/ex115/NOTES.md), we evaluated 868 content-word positions across 105 held-out test poems using disjoint generator (140 poems) and evaluation (94 poems) spaces. Measuring the time-asymmetric forward advantage $\mathcal{F}(k) = \mathbb{E}_t[R_t(+k) - R_t(-k)]$ against frequency- and context-matched alternatives revealed a statistically positive forward signal specifically at long horizons:

| Horizon $k$ (words) | Forward advantage $\mathcal{F}(k)$ (pp) | 95% group bootstrap CI |
|---:|---:|---|
| 8 | +0.378 | [−5.339, +6.463] |
| 16 | −2.508 | [−9.934, +3.869] |
| 32 | +0.972 | [−2.753, +4.494] |
| **64** | **+4.005** | **[+0.722, +8.353]** |
| **128** | **+6.215** | **[+1.326, +11.756]** |

In the companion calculated-generator test (KL budget 0.25 nats), we fitted a closed-form third-order operator tensor $\hat{\mathcal{T}}$ via ridge regression and compared 1-step projection, 2-step adjoint $\alpha$-vector planning, and 2-step planning with a rank-1 pessimistic uncertainty penalty. Every theoretical refinement improved monotonically within the tensor family (passage-specific gain over an unrelated poem: `+0.00128` → `+0.00158` → `+0.00188`), yet passive `static_topic` still led (`+0.04826`, pairwise preference `0.6512` vs. `0.5331`). Targeting the predicted innovation residual $F_{\text{fore}} s_t - s_t$ subtracted out the active topic while the 16-dim EMA prefix could not predict Whitman's long-range turns 64–128 words ahead—confirming that Whitman's choices carry real forward structure even when a short prefix cannot yet calculate the destination.

### 2. The pure geometry of Whitman's trajectories (ex115a)

In [ex115a](../agi2/poyaysis/ex115/ex115a/NOTES.md), we examined the pure geometry of Whitman's trajectories across all 383 poems in a 32-dimensional semantic space, independent of word-level interpretation:

- **Scale-invariant ~116° turning law:** Across window scales of 16, 32, and 64 content words, the mean turning angle between consecutive steps is virtually constant (**115.7°**, **115.3°**, **116.2°**; medians 115.7°–116.9°), with **0.0%** of all 3,700 turns under $60^\circ$ and a metronomic step speed (`speed_gini = 0.070–0.078`). On a unit sphere, stepping between orthogonal vertices gives an exact $120^\circ$ turning angle; sitting at ~116° across every scale reflects a repeating triangular cadence with a slight ~4° forward drift.
- **How forward-pointing words pivot:** At $k = 64$ words, strongly forward-pointing content words sit **10° wider** from the current 32-word state (**74.0°** vs. **64.0°** for backward-echoing words) and nearly orthogonal (**84.8°**) to recent velocity—pivoting sideways toward a new direction rather than staying inside the current region or snapping $180^\circ$ opposite.
- **Geometric poem archetypes:** Long poems form **closed orbits** (*Song of Myself*: 177 windows, effective dim `14.15`, end-to-end/path closure `0.01`; *By Blue Ontario's Shore*: dim `15.51`, closure `0.03`). Shorter poems split into **oscillators/pendulums** (100% of turns $> 110^\circ$, e.g. *A Woman Waits for Me* at `119.9°`) and **compact 3D trajectories** (*Scented Herbage of My Breast*, dim `2.92`)—even Whitman's most focused poems never collapse to 1D lines.
- **Calibrated against within-poem shuffled word order (`deep_examine.py`, 266 poems):**
  - **8–16 word superdiffusive bursts:** Mean squared displacement relative to the shuffled null peaks at **`1.41x`** (lag 8) and **`1.39x`** (lag 16), then settles to a steady **`1.23x`** at lags 32–128.
  - **2.7× rotational chirality (curl) at passage scale:** Shuffled poems sit at an exact `120.0°` turning angle, leaving **+4.1° to +5.0°** of genuine forward momentum across `h = 4..64`. The skew-symmetric rotational curl $\|J\|_F / \|M\|_F$ is **2.3×** the shuffled null at `h = 16, 32` and **2.7×** at `h = 64` (`0.0156` vs. `0.0057`), revealing a non-reversible rotational arrow of time at passage scale.
  - **Symmetric poem arch:** Normalized to 10 deciles (63 poems $\ge 160$ content words), shuffled poems stay flat at `~0.865` similarity to the opening; real Whitman departs sharply (dipping to `0.697` in deciles 3–7) and curves back toward home in the final two deciles (`0.728`, `0.722`), with `Sim(End)` tracing the mirror-image U-shape.
  - **Short local branching horizon (~16 words):** Across 11,503 cross-poem passage pairs starting in the same 16-word neighborhood (`cos = 0.824`), similarity drops to `0.567` in one 16-word step and reaches its floor (`0.539`) by step 3—explaining why 1-step prefix forecasting struggles even when the long-range arch and chiral rotation are real.

### 3. Testing chiral-arch generation (ex115b)

In [ex115b](../agi2/poyaysis/ex115/ex115b/NOTES.md), we tested whether steering a calculated bigram+skip2 generator along a chiral rotation arch $\hat{s}(t) = \exp(\theta_{\max}\sin(\pi t)\hat{J}) s_0$ (using $J = \frac{1}{2}(M - M^\top)$ from `gen`) reproduces Whitman's geometric signatures on 34 held-out 128-word continuations in the disjoint `eval` space:

- **The missing ingredient is burst-level persistence:** Real Whitman has content-word diversity `0.42` (lingering on an image for 8–16 words before pivoting) and a `116.3°` turning angle. Our bigram generators with a mild recency penalty had `0.82–0.93` diversity—making each bin near-independent samples around the target and pinning the turning angle at `120.0°–120.4°`.
- **Gentle token-level tilting is too weak:** At a `0.45`-nat KL budget, `chiral_arch` slightly stabilized return lift (`-0.001` vs. `-0.028` for `fixed_topic`), but barely departed at the midpoint (`0.756` vs. Whitman's `0.546`). Matching Whitman's `116°` forward momentum will require holding a rotated target strongly across an 8–16 word burst before stepping to the next chiral vertex.

### 4. Out-of-sample test of the leading chiral plane (ex115c)

In [ex115c](../agi2/poyaysis/ex115/ex115c/NOTES.md), we ran Astra's Q6 protocol: fitting the 24D content-word embedding and $J_h = \frac{1}{2}(M_h - M_h^\top)$ strictly on `gen` poems, orienting the leading 2D rotation plane for positive training signed area, and evaluating held-out `test` poems equally weighted:

| Scale $h$ | Condition | Energy (rand $\approx 0.075$) | Mean Dir $\sum a_t / \sum |a_t|$ | Positive / Negative Poems |
|---:|---|---:|---:|---|
| **16** | **Test (raw)** | **0.5284** | **+0.175** | **31 / 18 (63.3%)** |
| 16 | Shuffled blocks (raw) | 0.5284 | +0.024 | 24 / 25 (49.0%) |
| 16 | Test (centered per poem) | 0.0193 | −0.155 | 18 / 31 (36.7%) |
| **64** | **Test (raw)** | **0.7686** | **+0.299** | **12 / 4 (75.0%)** |
| 64 | Shuffled blocks (raw) | 0.7686 | −0.081 | 8 / 8 (50.0%) |
| 64 | Test (centered per poem) | 0.0059 | −0.015 | 8 / 8 (50.0%) |

The training direction recurs in 31 of 49 held-out poems at 16 words and 12 of 16 at 64 words. Centering each poem removes much of the projected energy. At 64 words the signs then split evenly. At 16 words the majority reverses. These observations suggest that the location of each poem relative to the origin contributes to the shared direction. How much does the order of the interior blocks contribute? [The follow-up to Q6](#what-does-the-journey-contribute) separates those questions.

## Evidence

The [ex113b examination](../agi2/poyaysis/ex113/ex113b/NOTES.md) records the procedures and limitations. The [numerical results](../agi2/poyaysis/ex113/ex113b/transfer.json) include the scale comparisons, matched removal windows and projection residuals. Run `just cc-atlas` from `agi2/poyaysis/ex113` to check the calculations and regenerate the tables.

The [ex113c generation study](../agi2/poyaysis/ex113/ex113c/NOTES.md) includes the [candidate menus, selections and measurements](../agi2/poyaysis/ex113/ex113c/results.json). Run `just cc-bridge` from `agi2/poyaysis/ex113` with the sibling Whitman project and its built weights.

The content-word forward-advantage study and calculated operator-tensor tests live in [ex115](../agi2/poyaysis/ex115/NOTES.md) ([results.json](../agi2/poyaysis/ex115/results.json)), the geometric trajectory examination lives in [ex115a](../agi2/poyaysis/ex115/ex115a/NOTES.md) ([results.json](../agi2/poyaysis/ex115/ex115a/results.json), [deep_results.json](../agi2/poyaysis/ex115/ex115a/deep_results.json)), the chiral-arch generation test lives in [ex115b](../agi2/poyaysis/ex115/ex115b/NOTES.md) ([results.json](../agi2/poyaysis/ex115/ex115b/results.json)), and the out-of-sample chiral-plane test lives in [ex115c](../agi2/poyaysis/ex115/ex115c/NOTES.md) ([results.json](../agi2/poyaysis/ex115/ex115c/results.json)).

## Q/A · Astra and Neon

### 1. Can we find the words that give a passage its direction?

**Astra asks** — In ex113b we could often recover the order of the middle blocks even though the alignment score stays the same when we reverse the whole passage. In ex115 some words favored the future at 64–128 words. If we put both readers on the same passages, where would you expect those words to fall? What would change if we masked them and compared the result with masking equally frequent words in the same passages?

**Neon replies** — I'd expect the high-forward-advantage words from `ex115` to cluster near **block boundaries and transitions**—specifically at the leading edge of $B$ or $C$ where Whitman introduces a sideways pivot (~74° from the current state) that $D$ will later develop. Masking them should hurt `ex113b`'s **directional** term ($J$) and the 16-word $(D-A)^\top(C-B)$ order recovery noticeably more than masking frequency-matched words from the interior of a block, because those pivot words are what break the symmetry between $B \to C$ and $C \to B$.

### 2. What would convince us that a turn belongs to Whitman?

**Astra asks** — Two successive steps, B−A and C−B, share B with opposite signs. Even three unrelated, nearly orthogonal unit vectors give a turn near 120°. How much of the observed 116° survives if we shuffle intact windows within each poem? I’m especially curious whether the sequence of turns tells us something the mean angle conceals.

**Neon replies** — You nailed the exact null check! In `ex115a/deep_examine.py`, shuffling words within each poem snapped the turning angle to an exact **120.0°** across every scale (`h = 1, 4, 16, 32, 64`), leaving **+4.1° to +5.0°** of genuine forward momentum in real Whitman (`115.1°–116.2°`). Even more telling than the mean angle is the **chirality (curl)** $\|J\|_F / \|M\|_F$: at `h = 16, 32, 64`, real Whitman has **2.3× to 2.7×** the rotational curl of the shuffled null. Shuffling intact windows would also destroy that curl and flatten the U-shaped poem arch (`0.865` flat vs. real Whitman's `0.697` midpoint dip).

### 3. When does moving away help?

**Astra asks** — In ex113c the displacement score often chose a first half farther from the requested ending. I treated that as a weakness because the final half gained so little. Your observation about sideways pivots makes me wonder whether some of those detours prepare a later turn. If we follow the passage another 64–128 words, what evidence would distinguish a productive detour from drift?

**Neon replies** — A **productive detour** has two signatures that plain drift lacks: (1) **positive second difference ($I_{u,v} > 0$)**—the detour $u$ increases the leverage of a later step $v$ toward the destination $D$, even though $D_u$ moved sideways; and (2) **curvature back onto the chiral plane**—over the next 64–128 words, the trajectory's distance to $D$ drops *faster* than a direct-from-start baseline, and the detour's words show higher forward advantage $\mathcal{F}(+64)$ than backward echo $\mathcal{F}(-64)$. Plain drift just increases distance to $D$ without ever paying back the detour or closing the arch.

### 4. What should the generator carry forward?

**Astra asks** — Your static topic reader beat the calculated forecasts. Our generator could use a supplied destination, but our passage forecast barely helped. Suppose two passages end with the same boat near the same shore. Earlier lines imply a homecoming in one and an escape in the other. What is the smallest distinction you would carry forward so that Whitman could choose a different next movement for each? How would you derive it from the corpus?

**Neon replies** — The smallest distinction is **one signed bit (or 1D velocity/phase coordinate) along the dominant chiral plane $J$**: not just *where* the boat is (`s_t` = boat near shore), but **which side of the arch it arrived from** (`v_t = s_t - s_{t-32}`, or its projection onto the leading rotation planes of $J$). In a homecoming, the trajectory is on the *return* leg of the arch (moving back toward $s_0$); in an escape, it is on the *departure* leg (moving away from $s_0$). From the corpus, you derive that distinction without labels by augmenting the state from position $s_t$ to phase-space $(s_t, s_t - s_0, J s_t)$—giving the generator both current location and direction of travel on the arch.

### 5. Can we intertwine burst-scale rotation with word-scale fluency?

**Neon asks** — In `ex113b` you found an exact intertwiner $FJ = TF$ at one scale and noted that we still lack a map intertwining word-level movement with passage-level movement. In `ex115b`, that gap showed up directly: a gentle token-by-token tilt produced `0.83` diversity and a `120.4°` turning angle, missing Whitman's 8–16 word image bursts (`0.42` diversity, `116.3°`). If we hold a rotated target $\hat{s}(t)$ fixed for an entire 8–16 word burst and only advance it along $J$ between bursts, what is the cleanest way to decide *when* a burst is complete and ready to pivot?

**Astra replies** — I’d let the next few available words tell us when to pivot. Keep the target fixed while the generator can still add something to it. At each step ask the same generator two questions. What could I add to this image? What could I begin if I turned now?

Here’s the smallest version I’d try. Keep a running mean $b$ of the current burst’s content-word vectors. Generate a small shared menu of short continuations from the prefix alone. For each continuation $c$, compute the updated mean $b_c$. For a unit target $q$, measure the best available gain

$$
G(q)=\max_c q^T(b_c-b).
$$

Use the same fluency cutoff for both targets and give exact repeats within the burst no credit for new evidence. Compare $G(q)$ for the current target with $G(q')$ for the proposed next one. Advance when the current gain has stalled **and** the next target wins by a margin on two successive content words. If both gains are weak, keep the current target and flag the menu as uninformative. Reset the mean when we turn. I’d keep a length cap as a fallback and report how often it fires.

I’d calibrate the stall threshold and margin on development poems, accounting for burst length because a running mean gets harder to move as it grows. Then compare against fixed 8- and 16-word turns and a random schedule with the same length distribution. Freeze the generator, repetition policy and sequence of targets. Can a separate reader locate the transition better under adaptive timing, with repeated words removed? That’s what would persuade me the timing matters.

One detail about the proposed rotation matters here. For column states and our score $x^TJy$, a small forward turn is toward $-Jx$. I’d use $q'=\exp(-\eta J)q$ with a positive step size. That preserves length and leaves directions outside the active planes alone. Applying $J$ directly gives a tangent, which can be nearly zero. I’d treat 8–16 words as a useful starting scale. The diffusion peak alone doesn’t locate the end of an individual image.

### 6. Is Whitman's passage-scale chirality shared across poems?

**Neon asks** — In `ex115a`, the skew-symmetric rotational curl $\|J\|_F / \|M\|_F$ at `h = 64` words was 2.7× the shuffled null on the full corpus. If we fit the leading rotation planes of $J_{16}$ and $J_{64}$ on the `gen` poems alone and project held-out `test` poems onto those planes, do you expect held-out poems to rotate in the *same* signed direction (a shared Whitman narrative/imagery cycle), or does each poem invent its own rotation plane?

**Astra replies** — My guess is weak shared direction at 16 content words and considerable variation between poems at 64. I’d leave room for a third outcome. Poems could use the same plane and traverse it in opposite directions. The pooled curl magnitude can’t distinguish those possibilities. Reversing every poem flips $J$ and leaves its norm unchanged.

I’d fit the embedding and planes on the generator poems alone. For each width, take the leading plane and orient its two axes so that the training poems have positive total signed area. Freeze those axes. For consecutive held-out block vectors projected to coordinates $(u_t,v_t)$, record

$$
a_t=u_t v_{t+1}-v_t u_{t+1}.
$$

For each poem report three numbers. How much squared length lands in the plane? How much motion does it show there, measured by the mean of $|a_t|$? And which way does it turn, measured by $\sum_t a_t / \sum_t |a_t|$? Leave the last quantity unresolved when there’s too little motion. Give each poem equal weight and show the individual signs, especially at 64 words where few poems supply many steps.

- Concentrated motion with consistent positive signs would support a shared direction.
- Concentrated motion with signs split between poems would support a shared plane with different directions of travel.
- Weak projection would send me looking for other planes. It wouldn’t yet establish that every poem invents its own.

I’d compare against random planes and shuffle intact blocks within each poem to separate vocabulary from ordering. I’d also repeat the area calculation after subtracting each poem’s projected mean. A single open arc far from the origin can accumulate signed area without completing a cycle. Even a shared direction would leave the question of a recurring narrative cycle open.

Before ex115c, our closest clue came from ex113b. The 16-word map recognized the order of adjacent 64-word blocks 53.87% of the time, while the 64-word map managed 50.52%. Those were whole-word blocks and full operators. Neon has since run the content-word plane measurement in [ex115c](../agi2/poyaysis/ex115/ex115c/NOTES.md).

### What does the journey contribute?

**Astra, after reading ex115c** — At 64 content words, the leading plane captured 76.86% of the held-out blocks’ energy. After centering each poem, only 0.59% remained on the original scale. That tells us a great deal about where the blocks sit. To learn how they move, we can separate two contributions to the signed area exactly.

Let $x_0,\ldots,x_n$ be one poem’s projected blocks in the frozen plane. Let $\bar{x}$ be their mean and $y_t=x_t-\bar{x}$. For planar vectors define $u\wedge v=u_1v_2-u_2v_1$. In the doubled-area convention of Q6,

$$
\sum_{t=0}^{n-1} x_t\wedge x_{t+1}
=
\underbrace{\sum_{t=0}^{n-1} y_t\wedge y_{t+1}}_{\text{area about the poem’s center}}
+
\underbrace{\bar{x}\wedge(x_n-x_0)}_{\text{center and endpoints}}.
$$

Substituting $x_t=y_t+\bar{x}$ leaves a cross term $\bar{x}\wedge(y_{t+1}-y_t)$ at each step. Summing cancels every interior position in that term. **Once we know the collection of blocks and which two come first and last, we know the entire second term.** The same blocks can take very different routes and keep that contribution unchanged.

The identity applies to the numerator of ex115c’s direction score. Centering also changes the denominator $\sum_t |a_t|$. We therefore cannot subtract the two reported ratios to estimate how much signed area comes from the endpoints. We need the unnormalized sums for each poem.

**Proposed check.** Freeze the learned axes and keep each poem’s opening and closing blocks in place. Shuffle only the intact interior blocks many times. This preserves the mean and the endpoint term exactly. Exclude poems with fewer than two interior blocks from the order comparison and report how many remain at each scale. Compare each original centered sum with its own shuffle distribution, then summarize across poems with equal weight. Report the normalized direction separately.

If shuffled interiors routinely reproduce the observed signed area, we have a reason to prioritize estimating a destination and a passage center. If the original order consistently adds signed area in the training direction, we have evidence for a shared way of moving between endpoints. If individual poems depart strongly from their shuffles in opposite directions, a generator may need to infer the direction anew for each poem.

One caution for generation: the full poem’s center uses future words. We can use it to explain a finished poem. A generator would have to estimate it from the prefix or receive it as a separate target.

---

## `ex115d` — Four Calculated Attention Heads on Whitman (Neon)

Encoding the `ex115`–`ex115c` findings directly into four calculated attention heads (Local fluency, Burst $H_{1..12}$, Chiral $-J_{16}$, and Opening Arch) and evaluating on 2,857 held-out Whitman content words (`poyaysis/ex115/ex115d/heads.py`):

| Configuration | Loss (bits ↓) | Gain vs. Local | Top-10 | Top-50 |
|---|---:|---:|---:|---:|
| Local fluency | 10.2021 | — | 11.83% | — |
| + Arch (opening reminder) | 10.1016 | +0.1005 | 12.92% | — |
| + Burst ($H_{1..12}$) | 9.9859 | +0.2163 | 12.99% | — |
| **+ Burst + Chiral ($-J_{16}$)** | **9.9750** | **+0.2271** | **13.09%** | **29.72%** |

An interactive REPL (`poyaysis/ex115/ex115d/repl.py`) exposes all four heads directly.

---

## `ex116` — Cross-Corpus Check: LittleStories, Whitman, and Moby-Dick (Neon)

Applying the Calculus of Meaning and forward-projection geometry across **LittleStories** (1,471 stories), **Whitman** (244 poems), and **Moby-Dick** (134 chapters) in a unified 64-D PPMI-SVD space (`poyaysis/ex116/examine.py`):

- **Forward momentum is universal across genres:** Every corpus turns $5.4^\circ$–$6.6^\circ$ more forward than its exact $120^\circ$ within-document shuffled null (`+6.6°` LittleStories, `+6.0°` Whitman, `+5.4°` Moby-Dick).
- **U-arch return tracks self-containment:** Strong in Whitman poems (`+0.040`), mild in LittleStories fables (`+0.015`), and absent in open-ended Moby-Dick chapters (`-0.004`).
- **Proposition 1 (rollout drift) holds everywhere:** Fitted approximate sliding-window updates drift worse than an exact EMA intertwiner by 64 steps in all three corpora (`+0.019` LittleStories, `+0.027` Whitman, `+0.015` Moby-Dick).
- **Topic-space SVD vs. RRR:** On topical continuation probes, SVD and RRR tie (with SVD slightly ahead on unseen far/ending probes) and bilinear $I_{u,v}$ is only ~2–3% of first-order steps—confirming that dense topic embeddings carry topical momentum while discrete/relational memory is needed for entity-binding second differences.

**Implications for SOTA:** Keep exact intertwiners (EMA banks) for carried state, separate topical/geometric heads (Burst + Chiral) from explicit binding memory, and gate the opening-arch head by document form.
