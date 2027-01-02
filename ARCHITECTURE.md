# Whitman Architecture

Whitman is a pure-calculated (zero-gradient) three-layer language model
implemented in Python and NumPy. All parameters are compiled offline from
*Leaves of Grass* and synthetic grounding streams into `weights.npz` and
executed deterministically at runtime.

## 1. Module Map

| File | Role |
|---|---|
| `bpe.py` | Deterministic 2,047-token BPE + `<unk>` codec (`2,048` tokens total) preserving capitalization, punctuation, and line breaks. |
| `grounding.py` | Generates `7,081` deterministic grounding statements in memory and groups them by subject noun into `2,361` triples (`A, b, and c.`). |
| `writer.py` | Five-token history indexing and four offline evidence writers (`Frame`, `Variation`, `Distinction`, `Association`). |
| `compiler.py` | Full offline compilation pipeline producing `weights.npz` (Layer 0, Layer 1, Layer 2, successor tables, and 3-token memory bank). |
| `model.py` | Runtime inference (`Model`, `ForwardProjection`, `DeepResidualStack`, `Invention`, prefix routing, and sampling). |
| `permission.py` | Zero-gradient emission permission (`EmissionPermission`): likelihood-ratio 2/3/4-gram suffix backoff (`w=0.20`) and BPE lexical subword-completion trie gate (`w=2.0`). |
| `ccg.py` | Zero-gradient 4-category soft CCG (`SoftCCG`): compiles soft token-category probabilities `(V, 5)` over `(N, M, T, V, PUNCT)` from document burstiness and directional slots; runs `K=6` beam parsing on input (`parse_ccg`) and soft next-category logit biasing (`w=1.5`) on output (`generate`). |
| `analogy.py` | Zero-gradient cross-world `D4` relational intertwining (`zero_anchor_init`, `solve_intertwiner`, `project_operator`) and burstiness-bootstrapped `RelationalExtractor` (prefix-only contextual endpoint eligibility $E_{\text{ctx}}$, autonomous entity/bridge discovery, and raw-text → typed `64 × 64` `{M^(r)}` parsing). |
| `evaluate.py` | Held-out evaluation on the 38 reserved poems (bits/token, Top-1, Top-32, and conditional bits per absent token). |
| `repl.py` | Interactive prompt, `/inspect` channel breakdown, and runtime weight toggles (`/arch`, `/event`, `/length`, `/seed`). |

## 2. Corpus & Codec (`bpe.py`)

- **Corpus split:** `compiler.py` parses indented verse poems separated by
  unindented titles, shuffles them with seed `97`, reserves 10% (`38` poems)
  for held-out evaluation and 10% (`38` poems) for development, and pools
  the remaining `307` construction poems with `2,361` subject-grouped
  grounding triples (`A, b, and c.`). Each poem or triple is an independent
  stream; no transitions cross stream boundaries.
- **Pretokenization:** Splits text into words (keeping internal apostrophes),
  punctuation runs, and newlines (`⏎`), prefixing word-initial spaces with `▁`.
- **Vocabulary (`V = 2,048`):** Index `0` is `<unk>`. Base characters are
  followed by deterministic BPE merges up to `2,048` tokens. Both `terms`
  and `merges` are stored inside `weights.npz`.

## 3. Offline Compilation (`compiler.py`)

All operators are computed in closed form with zero gradient descent:

### Layer 0 · Static Semantic, Directional, Forward-Projection, and Identity Operators
1. **Bootstrap & 4-writer embedding (`512-D`):**
   - Computes lag-band co-occurrence tables over lags `(1..1)`, `(1..5)`,
     `(6..16)`, and `(1..64)` to form an initial long-range compatibility
     score.
   - Indexes 5-token histories (`writer.py`: ≥3 aligned known tokens, ≥8
     neighbors) and accumulates four `V × V` evidence matrices:
     - **Frame:** weights stable positions across neighbors.
     - **Variation:** weights changing positions across neighbors.
     - **Distinction:** uniform credit over known positions when a supported
       history exhibits an ending-distribution shift.
     - **Association:** compatibility-weighted lookback up to 64 positions.
   - Applies shrunk, centered positive PMI (`log(p_ij / p_i p_j) * c / (c + 5) / 0.35`)
     and rank-`128` eigendecomposition per writer, projecting the stacked
     factors to a shared **`512-D`** token embedding (`embedding`).
2. **Directional lag forecasts (`lags 1..6`):**
   - For each lag $k \in \{1,\dots,6\}$, projects smoothed conditional lift
     $\log(1 + c_k / (32 p))$ in frequency-weighted coordinates via QR +
     rank-`128` SVD (`lag`, shape `(6, 2, 512, 128)`).
3. **Forward-projection operators (`128-D`):**
   - Uses the top `128` unit-normalized embedding coordinates (`proj_unit`)
     weighted by normalized negative log prior (`proj_idf`).
   - **Burst (`burst_h`, `128 × 128`):** symmetric short-range covariance
     over lags `1..12` ($1/\sqrt{\text{lag}}$ weighted).
   - **Chiral (`chiral_j`, `128 × 128`):** skew-symmetric directional sweep
     at lag `16`.
   - **Long (`long_h`, `128 × 128`):** associative covariance over lags `9..64`.
   - **Cause→Consequence (`causal_u`, `causal_v`, `V × 64`):** rank-`64`
     asymmetric SVD of non-repeating content-token ($\mathrm{IDF} \ge 0.70$)
     transitions over lags `1..8`.
4. **Competition-compiled lexical identity codebook (`id_codes`, `V × 64`):**
   - Accumulates symmetric stream-level co-occurrence competition counts
     $C_{ij}$ ($C_{ii} = 0$, weighted by $1 / |\text{unique tokens}|$).
   - Minimizes quadratic write interference $\sum_{i<j} C_{ij}(c_i^\top c_j)^2$
     via 4 sweeps of coordinate-wise minimum eigenvectors
     ($G_i = \sum_{j \ne i} C_{ij} c_j c_j^\top$, $c_i \leftarrow \mathrm{eigvec}_{\min}(G_i)$).

### Layer 1 · Parallel Multiscale State EMA + Projected-Delta Matrix
- Over a stratified sample of `16,000` construction positions, constructs a
  **`320-D`** recurrent state $h_1 = [s_{\text{fast}};\; s_{\text{slow}};\; m_{\text{read}}]$:
  - **Fast State EMA (`128-D`):** $s_{\text{fast}} \leftarrow 0.75\, s_{\text{fast}} + 0.25\, u_w(x_t)$.
  - **Slow State EMA (`128-D`):** $s_{\text{slow}} \leftarrow 0.98\, s_{\text{slow}} + 0.02\, u_w(x_t)$.
  - **Projected-Delta Matrix (`64 × 64` → `64-D` read):**
    $M \leftarrow M + 0.5\big(v_t - (v_t^\top M k_t) v_t\big) k_t^\top$ with
    unit identity key $k_t = c_{x_t}$ and unit semantic value $v_t$; read
    out as $m_{\text{read}} = M c_{x_t}$.
- Fits a closed-form ridge readout `layer1_w` (`320 × V`, $\lambda = 0.1 N$)
  directly to Layer 0 prediction residuals $r^{(1)} = \mathrm{onehot}(y_t) - P^{(0)}$.

### Layer 2 · Nonlinear Prototype Transition Bank + Separate 3-Token Memory Bank
1. **Nonlinear prototype bank (`layer2_proto`: `256 × 320`, `layer2_w`: `576 × V`):**
   - Selects `256` unit situation prototypes from Layer 1 states via
     deterministic farthest-point sampling.
   - Expands each unit Layer 1 state into a `576-D` nonlinear feature
     vector $[h_1 / \|h_1\|;\; \mathrm{softmax}(24.0 \cdot P\, h_1 / \|h_1\|)]$.
   - Fits a closed-form ridge readout `layer2_w` to Layer 1 prediction
     residuals $r^{(2)} = \mathrm{onehot}(y_t) - P^{(1)}$.
2. **Separate 3-token context → next-token memory bank (`mem_keys`, `mem_val_ids`, `mem_val_probs`, `mem_support`):**
   - Collects all recurring 3-token contexts $(a, b, c)$ (count $\ge 2$)
     separately from the semantic embedding space.
   - Keys each slot with the `96-D` unit concatenation of the first `32`
     coordinates of `id_codes`: $\mathrm{unit}([c_a;\; c_b;\; c_c])$.
   - Stores the top `8` observed next-token IDs, their empirical
     probabilities, and total context support count.

## 4. Runtime Forward Pass (`model.py`)

Given a prefix (truncated to the last `WINDOW = 257` tokens):

1. **Layer 0 logits:** Sum `log(prior)`, the 6 directional lag bilinear
   scores weighted by $1/k$, and `ForwardProjection.score(x)` (z-scored
   Burst `0.18`, Chiral `0.06`, Arch `0.04` on prefixes $\ge 16$, and
   Causal `0.10`).
2. **Layer 1 + Layer 2 + 3-token memory logits (`DeepResidualStack.score(x)`):**
   - Computes the 64-token recurrent state $h_1$, adds `h1 @ layer1_w` and
     `h2 @ layer2_w` ($\beta = 24.0$).
   - Queries the separate 3-token memory bank with the last 3 known tokens,
     taking top-`32` slots with cosine similarity $\ge 0.75$, weighting by
     $\mathrm{softmax}(18.0 \cdot s) \cdot \frac{n}{n + 4}$, and adding
     $0.35 \cdot s_{\max} \cdot \log(1 + 16\, p_{\text{mem}})$.
3. **One-step per-token Newton residual (`newton.py`, `NewtonResidual`):**
   - Compiled in closed form on the reserved development split via
     covariance-aware rank-`32` SVD of $G(C + \lambda I)^{-1}$ over
     $[u_t;\; q_t;\; l_t]$ (32-token uniform context mean, predictive
     expectation $\mathrm{RMSNorm}(E^\top p_{\text{base}})$, and latest
     token embedding) using per-token diagonal Newton residuals
     $(y_{t,v} - p_{t,v}) / (p_{t,v}(1 - p_{t,v}) + 0.05)$.
   - Applied as a low-rank signed logit correction to `base` before
     prefix routing and unseen reallocation.
3. **Permission-gated content carryover & 3-head live associative decode:**
   Computes pre-copy probabilities $P_{\text{pre}}$; if total content-token
   probability mass $\sum_{w \in \mathcal{C}} P_{\text{pre}}(w) \ge 0.60$,
   adds `+0.50` logit to unique content tokens present in the prefix and
   adds three specialized live Projected-Delta associative heads
   (`chain_score`), all decoded via codebook similarity ($r^{(h)} \cdot C^\top$,
   $\tau = 0.25$):
   - **Head 1 (Fast local directed):** last 24 content tokens, $\beta = 0.85$, 1-hop.
   - **Head 2 (Long-range poem chainer):** full 257-token window, $\beta = 0.45$, 2-hop.
   - **Head 3 (Bidirectional + skip-1):** last 64 content tokens, symmetric `u ↔ v` ($\beta = 0.50$) and skip-1 `u → w` ($\beta = 0.35$).
4. **Prefix routing (`combine`):** Blends the softmax `base` distribution
   with prefix-only routes: Pointer (`10%`), direct/follow-up successor
   routes at lag 1 (`6%`, `1%`) and lag 2 (`1%`, `1%`), and an optional
   two-pass occurrence-preserving `event` read (`event_weight`, default `0.0`).
5. **Absent-word reallocation (`Invention.apply`):** Preserves the exact
   probability mass of every token already visible in the 257-token window,
   and redistributes the remaining mass over unseen tokens using equal parts
   smoothed immediate bigram succession (`pairs`) and long-range topic lift
   (`association`, positions `-64:-4`), blended with observed trigram
   suffixes (`triples`, up to `25%` share).
6. **Sampling (`Model.generate`):** Halves the weights of tokens seen in
   the last 8 positions and samples from the top `32` tokens. Evaluation
   (`evaluate.py`) scores the unmodified distribution prior to sampling.

## 5. Checkpoint Inventory (`weights.npz`)

| Key | Shape / Type | Description |
|---|---|---|
| `terms`, `merges` | `(2048,)`, `(M, 2)` str | BPE vocabulary (`<unk>` + 2,047 tokens) and merge table. |
| `prior` | `(2048,)` float64 | Smoothed token prior. |
| `embedding` | `(2048, 512)` float32 | Shared 4-writer PMI-SVD token embedding. |
| `association` | `(512, 256)` float32 | Long-range association projection for `Invention`. |
| `lag` | `(6, 2, 512, 128)` float32 | Directional Q/K factors for lags `1..6`. |
| `proj_unit`, `proj_idf` | `(2048, 128)`, `(2048,)` float32 | Unit forward-projection coordinates and normalized IDF weights. |
| `burst_h`, `chiral_j`, `long_h` | `(128, 128)` float32 | Compiled Burst, Chiral, and Long covariance operators. |
| `causal_u`, `causal_v` | `(2048, 64)` float32 | Asymmetric Cause→Consequence SVD factors. |
| `id_codes` | `(2048, 64)` float32 | Competition-compiled lexical identity codebook. |
| `layer1_w` | `(320, 2048)` float32 | Closed-form Layer 1 ridge readout. |
| `layer2_proto`, `layer2_w` | `(256, 320)`, `(576, 2048)` float32 | Situation prototypes and Layer 2 ridge readout. |
| `mem_keys`, `mem_val_ids`, `mem_val_probs`, `mem_support` | `(K, 96)`, `(K, 8)`, `(K, 8)`, `(K,)` | Separate 3-token context → next-token key–value memory bank. |
| `pairs`, `triples` | `(P, 3)`, `(T, 4)` int | Sparse immediate bigram and trigram successor counts. |
| `digest` | str | SHA-256 digest of corpus + grounding statements. |
