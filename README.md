<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

<p align="center"><img src="img/logo.png" alt="OptiQ" width="480"></p>

# OptiQ

OptiQ is a quantizer for GGUF models. It searches the parameters of supported ggml K, legacy and IQ types (codes or codebook entries, signs, sub-block multipliers,
fp16 scales) row by row on the GPU, so that the **output of the layer** stays close to the bf16 output on real activations. Every candidate move is scored
against the empirical distribution of the output error over a sample set of tokens, and the worst tokens are protected first, not the average. The result is an ordinary
GGUF, the size of the stock quantization with the same recipe.

**Searched formats:** `Q2_K`–`Q6_K`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`,
`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `TQ1_0` and `TQ2_0` ([details](#supported-formats)).
Only staged layer tensors are searched. Unsearched tensors follow the recipe's stock or keep policy, and unsearched
tensors that are already quantized are copied from the source GGUF.
Routers are searched in their own stages before expert inputs are captured.

> [!IMPORTANT]
> **A tensor that takes long to heal: stop the run, give it more bits in that layer, resume.**
> The log shows it: a stage sits on one tensor for many minutes and the broken rows hardly move between the passes (`member broken rows A -> B` with B close to A).
> The type cannot hold some token under the bound of the tail (outlier activations), and the search cannot add precision the format does not have.
>
> 1. Raise the type of that tensor in that layer in the recipe: `ffn_down_exps` q6_K to q8_0, for example; if q8_0 does not converge either, keep it in bf16 (`type: bf16, method: keep`).
> 2. Move the rows of that layer and of the later ones out of the output directory.
> 3. Resume with `--ol-from N --ol-load-rows <dir> --ol-recipe <edited recipe>` and export with the same recipe.

> [!TIP]
> **Measure the quality with `optiq-quality`** ([docs](docs/optiq-quality.md)): the reference model writes the answers (150 built-in chat prompts in 25 languages, or windows of a text with `-f`),
> and every quantized model is compared with it at every position of the answer, with no teacher forcing. For perplexity and KL divergence use `llama-perplexity` as it is.

The tree is a trimmed llama.cpp (upstream commit `8e821c7`, CPU and CUDA backends only) plus the OptiQ tools in
`tools/optiq`. It builds and runs natively on Linux and Windows (MSVC + CUDA); see [Build and usage](#build-and-usage). The engine only needs a weight matrix, the inputs of its matmul and, for MoE, the routing; what is specific
to a model family (its stages, the nodes of its graph, the layer cut) is a small per-architecture entry, see
[Architectures](#architectures).

<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

**Relation to GPTQ.** GPTQ and OptiQ start from the same object. The squared output error of a row is $`e^\top G e`$, with $`G`$ the Gram
matrix of the inputs, which GPTQ calls the Hessian of the layer's reconstruction error. GPTQ rounds the columns of a weight one after another
on a uniform integer grid and passes each rounding error on to the columns still to come. OptiQ searches the parameters of the ggml
formats directly (codes or codebook entries, sub-block multipliers, fp16 scales). Its block search uses local curvature and checks proposals on the
empirical output error, including its tail. The result is an ordinary GGUF.

<!-- END mathematical exposition. -->

- [What it optimises](#what-it-optimises)
- [The search](#the-search)
- [Output groups: the MoE down projection](#output-groups-the-moe-down-projection)
- [The pipeline](#the-pipeline)
- [Architectures](#architectures)
- [Engine implementation](#engine-implementation)
- [Performance](#performance)
- [Supported formats](#supported-formats)
- [Build and usage](#build-and-usage)
- [Repository layout](#repository-layout)
- [Changes against upstream llama.cpp](#changes-against-upstream-llamacpp)
- [Verification](#verification)
- [Licensing](#licensing)

<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

## What it optimises

Take one row $`w \in \mathbb{R}^n`$ of a weight (one output channel) and its quantized version $`\hat w`$, $`e = \hat w - w`$.
The inputs of the matmul over the sample set are the rows $`a_t \in \mathbb{R}^n`$, $`t = 1 \dots T`$, with an optional
per-token factor $`c_t`$ (router weight of an expert, gate of the shared expert, otherwise $`1`$). The output error of the
row on token $`t`$ is

```math
D_t = c_t \, a_t^{\top} e \; (+ R_t)
```

where $`R_t`$ is the error that the rounding of the *other* members of an output group puts on the same output (see
[below](#output-groups-the-moe-down-projection)). For a single tensor $`R_t = 0`$ in J. A reference pull, of a single tensor or of a group,
enters only the secondary energy.

<details><summary>The energy κ2, the bound t_r and the tail J</summary>

Two quantities of the vector $`D = (D_1, \dots, D_{T_O})`$ over the $`T_O`$ tokens of the output are used.
For a dense tensor with paired inputs, the secondary energy uses $`D+u`$, where the clipped reference pull
$`u=cW(A_q-A_v)+S`$ adds a linear term and a constant to the same Gram form. J still uses local D.

**Second moment** (secondary objective). With $`\tilde A = \mathrm{diag}(c)\,A`$ and the Gram matrix
$`G = \tilde A^{\top}\tilde A / T_O`$

```math
\kappa_2 = \frac{1}{T_O}\sum_t D_t^2 \;=\; e^{\top} G e + 2\, v^{\top} e + \mathrm{const},
\qquad v = \tilde A^{\top} R / T_O .
```

This is exact over the sample set: the full $`n \times n`$ matrix $`G`$ is used, not its diagonal (the diagonal is what an
imatrix keeps), so correlations between input channels are accounted for. A slice that fewer than $`n`$ tokens reach has a
rank-deficient $`G`$; there $`G`$ is shrunk towards its diagonal (see [Engine implementation](docs/engine.md)).

**Tail of the output error** (primary objective). Let $`t_r`$ be the size of the *bf16* output of the row: its root mean
square over the output tokens, $`t_r^2 = \frac{1}{T_O}\sum_t y_t^2`$ (no mean is subtracted; channel means are not
zero). With a paired vanilla capture, the reference $`y_t`$ is the output of the bf16 weights on the vanilla
input $`a_{v,t}`$, reconstructed as $`a_t - \mathrm{Ad}_t`$. Without that capture it uses $`a_t`$.
The local error tested by $`J`$ still uses the actual input $`a_t`$: upstream drift must not redefine the reference
signal's size. The same threshold gates the pull; neither residual drift $`S`$ nor normalized-ray projection changes it.

MoE references retain BF16 activations with their own routing. For a matching token and expert, an actual FP32
activation inside the reference's BF16 rounding cell is treated as equal before multiplication. The pull therefore
does not fit compression noise; differences outside that cell and changes in routing or gate weights remain.

$`t_r`$ never counts below the error that no representation of the format avoids: the smallest step of an fp16 scale,
$`2^{-24}`$, applied to every input channel, in root mean square over the tokens,
$`t_{\min} = 2^{-24}\sqrt{\frac{1}{T}\sum_t \bigl(c_t \lVert a_t\rVert_1\bigr)^2}`$, and $`t_r \leftarrow \max(t_r, t_{\min})`$.
A row whose weights are below $`2^{-24}`$ (Nemotron has rows of $`10^{-30}`$) is wrong by its whole output in any
quantization, and without the floor its ratio $`\lvert D\rvert / t_r`$ is infinite. A token whose error exceeds $`t_r`$ has an error as large as the signal itself; a row
with at least one such token is called *broken*. Rather than count tokens, OptiQ uses the large-deviation exponent of
the empirical distribution. For each sign $`\pm`$ let $`z_t = \pm D_t`$ and

```math
K_{\pm}(s) = \ln \frac{1}{T_O}\sum_t e^{\, s z_t}
```

be the exact empirical cumulant function. If some token reaches $`t_r`$ on that side, the saddle point $`s^{*}`$ is the
solution of $`K'(s^{*}) = t_r`$ and

```math
J_{\pm} = K_{\pm}(s^{*}) - s^{*} t_r ,
\qquad
J = \ln\left(e^{J_{+}} + e^{J_{-}}\right).
```

$`J`$ is the saddle-point (large-deviation) estimate of $`\ln P(\lvert D\rvert > t_r)`$, $`\ln P_{\pm} \approx K_{\pm}(s^{*}) - s^{*} t_r`$,
computed on the actual token distribution: no Gaussian assumption, no independence between channels. If no token reaches $`t_r`$ then $`J = -\infty`$ (the row is not broken);
if the mean of the tilted distribution is already above $`t_r`$ at $`s = 0`$ the side contributes $`0`$. The two saddle
points are found per row by safeguarded Newton iterations on the GPU, with sums in compensated (two-float) arithmetic, both sides in one pass
over the tokens and from the saddle points the row had at its previous evaluation ($`K'`$ increases with $`s`$, so the root does not depend on
the start: about 1.2 passes a solve instead of 10).

</details>

**Why this and not a mean error.** A single token whose error is as large as the signal can send the whole generated
trajectory away from the bf16 one, so what has to be protected is the worst tokens over the whole vocabulary, not the
average. The tail is governed by the largest contributions, not by the sum of squares, and a Gaussian error model
misses it by orders of magnitude; an average KL divergence or perplexity hides it. The objective therefore looks at the
tail of the real distribution, and the quality of a row is judged by the quantiles of $`\lvert D\rvert / t_r`$ over
(token, row) pairs (p99.9, p99.99, maximum, share of pairs above 0.5 and above 1), not by a mean.

The order of preference is lexicographic: a row without broken tokens beats one with, then lower $`J`$, then lower
$`\kappa_2`$. Rows that are fine minimise $`\kappa_2`$ *subject to staying unbroken*; rows with broken tokens first descend
on $`J`$. For a row with no token beyond $`t_r`$ the tail objective is flat ($`-\infty`$), and the exact output-energy
$`\kappa_2`$ is the objective that remains. There are no tuned constants in the objectives: the only thresholds are
numerical floors (below).

### Why a root-mean-square does not describe the tail

<details><summary>A sum of heavy-tailed terms, against the Gaussian of the same RMS</summary>

The error of a row is a sum $`\Delta = \sum_l e_l a_l`$ of many heavy-tailed terms. Treat each term as Laplace with
scale $`b_l`$ ($`b_l^2 = w_l e_l^2 / 2`$ for an input of variance $`w_l`$). The moment generating function of a Laplace variable is
$`1/(1 - b^2 s^2)`$, so for the sum

```math
K(s) = -\sum_l \ln\bigl(1 - b_l^2 s^2\bigr)
     = s^2 \sum_l b_l^2 + \frac{s^4}{2}\sum_l b_l^4 + \frac{s^6}{3}\sum_l b_l^6 + \dots
```

The first term is the Gaussian approximation, whose scale is exactly the root mean square (and the mean squared error);
the rest are the cumulants it drops. $`K`$ has a pole at $`s = 1/b_{\max}`$: the tail is set by the *largest* weighted
error, not by $`\sum_l b_l^2`$. Equivalently a sum of $`n`$ equal Laplace terms is a Gaussian scale mixture,
$`X = b\sqrt{2V}\,Z`$ with $`V \sim \mathrm{Gamma}(n)`$, with $`\kappa_2 = 2nb^2`$, $`\kappa_4 = 12\,n\,b^4`$, so the excess kurtosis is $`3/n`$.
For $`n = 2`$ the exact tail against the Gaussian of the same RMS, $`P(\lvert X\rvert > k\sigma)`$ over $`P(\lvert Z\rvert > k)`$, is
about 3.7 at $`k = 3`$, 475 at $`k = 5`$ and $`2.2 \cdot 10^{4}`$ at $`k = 6`$. Minimising a mean squared error (or a root mean
square, which is its Gaussian maximum-likelihood scale) therefore optimises a quantity that does not see the tail. In
the saddle-point form, the loss of a sub-block is $`-\sum_l \ln(1 - \hat s^2 w_l e_l^2/2)`$ and reduces to
$`\tfrac{\hat s^2}{2}\sum_l w_l e_l^2`$, the mean squared error, only when $`\hat s\, b_l`$ is small.

Inside one output
vector the bulk of the error is Gaussian; the tail comes from the scale varying between tokens and from rare single
elements, which is why no fixed parametric family fits and the engine uses the empirical $`K`$ (next subsection).

</details>

### Channel-wise form and the empirical cumulant

<details><summary>Why the engine takes the empirical cumulant of the output itself</summary>

Written through its channels the output error is $`D = \sum_l e_l a_l`$, and if the channels were independent
$`K_D(s) = \sum_l K_l(s e_l)`$ with $`K_l(u) = \ln \mathbb{E}\, e^{u a_l}`$ per input channel (per expert). For Laplace-distributed
inputs of variance $`w_l`$ this is $`K_D(s) = -\sum_l \ln(1 - s^2 w_l e_l^2 / 2)`$. By the envelope theorem, with the saddle
point $`s^{*}`$ held fixed, the loss splits over the elements, $`\sum_l \lambda_l(e_l)`$ with
$`\lambda_l(e) = \sum_{\pm}\pi_{\pm} K_l(s e)`$, and $`(d, d_{\min})`$ of a sub-block is set by this loss rather than by a mean squared
error.

Real activations do not fit this form. Input channels have very different scales (5 to 50 times), a shared per-token
scale, non-zero means and heavy tails, and the distributions of different experts differ, so no fixed parametric family
(two-point or three-point quadratures, mixtures) covers them: some channels "switch on" for a few tokens and the moment
matrices stop being positive. And channels are **not** independent within a token; assuming they are gives a tail worse
than the plain quantizer's. The engine therefore uses the exact empirical cumulant function
$`K(s) = \ln \frac{1}{T_O}\sum_t e^{s D_t}`$ of the output itself, with $`D_t = \sum_l e_l a_{tl}`$ computed per token.

</details>

## The search

All K-quants share one parametrisation. A super-block of 256 weights has an fp16 scale $`d`$ (and for the affine types an
fp16 min $`d_{\min}`$), sub-blocks of $`S`$ weights have integer multipliers $`\ell_j`$ (and $`m_j`$), every weight has an
integer code $`q`$:

```math
\hat w_i = d\,(\ell_{j(i)} - o_s)\,(q_i - o_q) \;-\; d_{\min}\, m_{j(i)} .
```

The search works on these integers directly (`optiq-fmt.h` unpacks a ggml block into this form and packs it back, bit
exact), so every state it visits is a valid ggml block and nothing is re-quantized afterwards.

<details><summary>The moves: line searches, moves on J, IQ moves, starts, the pull to the vanilla output</summary>

**Local line searches.** Let $`g = Ge + v`$ and $`f(e) = e^{\top}Ge + 2v^{\top}e`$. A move changes $`e`$ by
$`s\,u`$ for a direction $`u`$ with a fixed support; along it $`f`$ is an exact quadratic

```math
f(e + s u) - f(e) = 2 s\, u^{\top} g + s^2\, u^{\top} G u ,
```

so the best step is $`s^{*} = -\,u^{\top} g \,/\, u^{\top} G u`$, rounded to the integer or fp16 grid and clipped to the
valid range. Three kinds of directions, tried in this order:

| tier | move | direction $`u`$ | support | needs |
|---|---|---|---|---|
| 1 | code $`q_i \pm 1`$ | $`d(\ell_j - o_s)\,\mathbf{e}_i`$ | 1 weight | $`g_i`$, $`G_{ii}`$ |
| 2 | multiplier $`\ell_j`$ or $`m_j`$ by an integer | $`d\,(q_i - o_q)`$ for $`\ell_j`$; $`-d_{\min}`$ for $`m_j`$ | sub-block | $`G_{jj}`$ ($`S \times S`$) |
| 3 | $`d`$ or $`d_{\min}`$ to the best fp16 | $`(\ell_j - o_s)(q_i - o_q)`$ for $`d`$; $`-m_j`$ for $`d_{\min}`$ | super-block | $`G_{bb}`$ ($`256 \times 256`$) |

Phase 2 runs one search for K, legacy, IQ, MXFP4 and TQ weights. If $`B`$ maps a row's weight error to the output tokens,
the engine obtains the current gradient by applying its adjoint to the output error and adding the clipped dense pull
when present. Each block proposes moves using its own curvature block of $`B^\top B/T_O`$. The full Gram is unnecessary.
The grid formats keep their existing enumeration of codebook entries, valid sign moves and joint multiplier changes
inside each sub-block. Both grid and scalar formats use the same super-block scale search and row-level acceptance.

The engine batches promising blocks, then checks the actual output error of each touched row. After a rejected batch
it retries a smaller share using the same proposals. An accepted batch refreshes the gradient and makes both tiers
eligible again. Phase 2 returns the best state under the existing order of J followed by kappa2.

**Moves on $`J`$.** For rows with broken tokens the tilted token weights $`w_{\pm,t} = e^{\,s_\pm z_t - K_\pm}/T_O`$ give,
by the envelope theorem, the linearisation of $`J`$ along $`\delta D_t = c_t a_t^{\top}\delta e`$:

```math
\delta J \approx \sum_t W^{(1)}_t\, \delta D_t + \tfrac12 \sum_t W^{(2)}_t\, \delta D_t^2 ,
\qquad
W^{(1)}_t = \sum_{\pm}\pi_{\pm}\, s_{\pm}\, w_{\pm,t},\;\;
W^{(2)}_t = \sum_{\pm}\pi_{\pm}\, s_{\pm}^2\, w_{\pm,t},
```

with $`\pi_{\pm}`$ the side weights $`e^{J_{\pm} - J}`$. Two GEMMs give $`g^{J} = \tilde A^{\top} W^{(1)}`$ and
$`h^{J}_i = \sum_t c_t^2 W^{(2)}_t a_{ti}^2`$, so a code move $`\delta`$ of weight $`i`$ has the second-order gain
$`\delta\, g^{J}_i + \tfrac12 \delta^2 h^{J}_i`$. Every element takes its best move when its predicted gain is within a
factor $`\theta`$ of the best of the row; the batch is then evaluated on the **exact** $`J`$ and $`\theta`$ is moved towards
1 (fewer moves) until the exact $`J`$ improves. The linearisation only proposes, the exact distribution decides.

**IQ moves.** IQ4 codes index a nonlinear value table. Grid IQ2/IQ3 formats move entire codebook entries and valid
sign patterns, then try joint sub-block multiplier/entry changes and fp16 scales. Phase 1 uses the tilted curvature
blocks of sub-blocks; each 8-weight unit's block is extracted from them. The default proposes the best model candidate.
`OPTIQ_J_EXACT` additionally evaluates the three shortlisted unit candidates on actual tokens. Combined row proposals
are always checked by recomputing J. Accepted rows leave subsequent probe packets; a broken row retires between
iterations only when its model has no positive proposal. Rejecting all finite probes alone does not retire it.

**Starting points and safety.** K and legacy rows compare plain ggml and imatrix-path starts by the lexicographic order.
IQ rows use the imatrix-path start only. After a Phase 2 pass the exact D is recomputed; a row with a worse objective
keeps its previous state. Phase 1 stops after at most 64 iterations, or after `OPTIQ_J_STALL` iterations without a new
minimum broken-row count (default 4; 0 disables this early stop).

**Pull to the vanilla output.** With a paired vanilla capture the upstream error that the input already carries is
$`u = c\,W(A_q - A_v) + S`$ per row and token. It enters the search only through the energy: with $`D`$ the error of the tensor
itself, $`\frac{1}{T_O}\sum_t (D_t + u_t)^2 = e^{\top}Ge + 2\,v^{\top}e + \frac{1}{T_O}\sum_t u_t^2`$ with $`v = \tilde A^{\top}u / T_O`$,
so the descent keeps its $`G`$ and gets a linear term and a constant (`k_pull_k2`). The tail $`J`$, the broken tokens and the
bound $`t_r`$ are evaluated on the local $`D`$ alone: the tail protects what the rounding of this tensor does, the pull
only compensates what the upstream did. A token is left out of the pull of a row (its $`u_t`$ is set to zero) when

- the pull alone is beyond $`t_r`$ (no weight of this tensor takes back an offset as large as the signal; the tail calls such a
  token an outlier and protects it), or it is the first token of its sequence (the sink is never pulled);
- after the tail has been searched, its own error is still beyond $`t_r`$: the tail could not bring it inside, and the energy will not.

Both rules use the bound the search already has, no extra constant. The pull is built before phase 1 and rebuilt after it
with the second rule, and the energy of every row is evaluated again. For projections consumed directly by RMSNorm the
target is projected onto the reference ray per head, see [docs/pipeline.md](docs/pipeline.md).

</details>

## Output groups: the MoE down projection

The routed experts and the shared expert add up before anything non-linear happens, so the error that matters is the
error of the *sum*:

```math
D_{r,t} = \sum_{k \in \text{members}} c_{k,t}\; a_{k,t}^{\top} e_{k,r}
```

with the actual router weights and shared-expert gate as $`c_{k,t}`$. The architecture's group stage
(`ffn_down_exps`, optionally with `ffn_down_shexp`) treats all routed and compatible shared experts as one **output group**.

<details><summary>The pull of the group, its memory, the search of a member</summary>

With a reference the group also has a **pull** $`P_{r,t}`$: the difference of the original-weight outputs on Aq and Av, each with its own
routing, plus residual drift in writer units, zero on the first position of a sequence. It is what the output already is from the
vanilla one before any member is rounded. As for a single tensor, the tail $`J`$, the broken tokens and the bound $`t_r`$ are those
of $`D`$, the error of the rounding of the members, and the pull enters only the energy,

```math
\kappa_2 = \frac{1}{T_O}\sum_t \bigl(D_t + \tilde P_t\bigr)^2, \qquad \tilde P_t = P_t \ \text{if}\ \lvert P_t\rvert \le t_r,\ \text{else}\ 0 .
```

A token whose pull alone is beyond $`t_r`$ is not pulled: the rounding of the down projection does not take back an offset as large as
its signal. A group whose $`J`$ also held the pull spent its search on such tokens (the drift of the stream, a changed routing) and
paid in the energy of all others: its $`\kappa_2`$ ended above its start and the stream after the layer was farther from the vanilla one than with
the pull in the energy only, in several times the time.

- $`D`$ (rows $`\times`$ all tokens, fp32) lives on the GPU for the whole stage. $`P`$ does not: it enters the energy only,

  ```math
  \sum_t (D_t + \tilde P_t)^2 = \sum_t D_t^2 + 2 \sum_{k} T_O\, e_k^{\top} v_k + \sum_t \tilde P_t^2, \qquad v_k = \frac{1}{T_O}\sum_t c_{k,t}\, a_{k,t}\, \tilde P_{t},
  ```

  so a member needs only its vector $`v_k`$ (one adjoint product of the clipped pull, $`n`$ numbers a row), the sum of $`\tilde P^2`$ and
  the part of $`\sum_t D_t \tilde P_t`$ that the other members hold. The memory of a group stays that of $`D`$ and does not grow with the pull.
- A member is taken out of the group, searched against the rest of the group ($`R_t`$ above), and put back. The host
  never sees $`D`$.
- With a reference the group is built in four passes over the members in one buffer: minus the vanilla output (its RMS per row is
  $`t_r`$), then the bf16 members on the quantized inputs and the drift, which make $`P`$ (clipped at $`t_r`$ in place), then the adjoint
  product of $`\tilde P`$ for every member ($`v_k`$), and, after the buffer is cleared, the imatrix-path quantization of every member, which
  makes $`D`$. After a sweep the output against the vanilla one (for the log) is made in the same buffer again, and $`D`$ rebuilt.
  Then two sweeps, shared expert first, then the experts in reverse index order. K/legacy members compare current and plain starts;
  IQ members use current rows only.
- **A row leaves a member's search early.** The descent only goes down. What a row can still gain is the energy $`m`$ of the rest of its way to the
  minimum of the quadratic, and the gain of a state over the $`T_O`$ tokens of the sample has the standard error $`2\sqrt{f m / T_O}`$ (with the kurtosis
  of $`D`$ over the tokens about 4, 3 for a Gaussian), so a rest $`R \le 4 f / T_O`$ cannot be told from the noise of the sample. $`R`$ is
  estimated from the gains of the last two windows of 8 iterations (a cycle of the move tiers), $`G_k\rho/(1-\rho)`$ with $`\rho = G_k / G_{k-1} < 1`$.
  This is an estimate, not a bound (the gains of a quadratic decay ever more slowly). A row whose gains do not decay is never stopped.
- While one member is searched only its own $`T`$ tokens change. What the others put on the remaining tokens is constant,
  so its maximum, minimum and sum of squares are computed once; the objective of a candidate reads the $`T`$ slice
  tokens and the full token set is read only by rows whose error reaches the size of the output.
- Rows (output channels) of the group never interact, which is what lets the stage be sharded by rows.

`OPTIQ_CHECK=1` recomputes $`\kappa_2`$ from the group buffer after every member and compares it with the engine's own
value: the relative difference is $`10^{-14}`$ in the runs of [docs/verification.md](docs/verification.md).

</details>

<!-- END mathematical exposition. -->

**Rows that end broken.** In a model with few experts many rows of the down group can end with a token above $`t_r`$. Their peak is a token whose set of experts changed
between the quantized and the bf16 run: the expert that dropped out is as large as the output of such a token, and no rounding of the other members takes it back (a pull held
whole on those tokens raised $`\kappa_2`$ and the drift of the stream several times over). The router stays f32, so what changes is its input, the stream. The first suspect is
the precision of the writers of the stream, `attn_output` and `ffn_down`: where a writer cancels what the stream already has (an attention head that copies its own token and
takes the embedding back out of some channels, for example), the stream keeps a small difference of two large terms, the rounding error of the writer, a share of its own output,
is a large share of what is left, and a norm that weighs those channels up hands it to the router. That is the precision of the type: the lever is the type of the writer in the
recipe (q8_0 or bf16 for the attention of such a layer). The count of broken rows on the tokens with the same set of experts is the one that measures the rounding.

### The router: fit and co-fit

The router that reads the stream after the attention of a layer is a small tensor that is not rounded, so its rows are free to follow the input they now read. A recipe that gives it
`method: fit` (and type `f32`; the router must be float in the model file, else it is kept) has the stage of the router replace it by the router fitted to the quantized input, and
the attention writer of the layer searched again for what the fitted router leaves:

```yaml
  - {name: blk.3.ffn_gate_inp.weight, type: f32, method: fit}
```

<details><summary>The fit, the offsets of the writer, the two runs of the stage</summary>

<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

With $`x_q = x_v + d`$ the input of the router ($`x_v`$ the one of the vanilla model, $`d`$ the distance the capture pairs with it) the logits of the vanilla router on the vanilla input are
$`W x_q - W d`$, and the router $`W + \Delta W`$ reads $`x_q`$ the way $`W`$ read $`x_v`$ when $`\Delta W x_q = -W d`$ in the least squares over the tokens:
```math
\Delta W = -\Big(\sum_t W d_t\, x_{q,t}^\top\Big)\Big(\sum_t x_{q,t}\, x_{q,t}^\top\Big)^{-1}.
```
The fit takes the part of $`d`$ that is a linear function of $`x_q`$, with a ridge of $`10^{-9}`$ of the mean diagonal of the Gram matrix (the rounding of its factor only). What the
router is asked is the choice of its top-$`k`$ experts, and the choice of a token changes only when the error of the logits crosses the gap $`\mu_t`$ between the $`k`$-th and the
$`(k{+}1)`$-th of the vanilla logits, so every term of the sum is weighed with $`1/(\mu_t^2 + \sigma^2)`$, $`\sigma^2`$ being the measured variance over the tokens of the error of that
pair. The first tokens of the sequences are in the fit: the writers are not pulled on them, and the router still reads them.

The writers answer what is left, $`\ell_t = W d_t + \Delta W x_{q,t}`$. The error of a writer at the token $`t`$ reaches the router as $`Z_t = R_t G_t`$ ($`G`$ the error of the channels of the
stream, $`R_t`$ the router with the norm weight in front of it and the gain of the writer folded in), through a scale of the token that the norm makes. The writer has to change $`Z`$ where it has to
change the distance by $`-\ell_t`$, and the scale of the token is the ratio of the norms of the logits of the error and of the distance, $`c_t = \|Z_t\| / \|W d_t\|`$ (a token where they do not agree
in sign, $`\langle W d_t, Z_t\rangle \le 0`$, is asked nothing). The offset of the pull of every row is the one that moves $`Z`$ by
$`-c_t \ell_t`$ with the least sum of the squared changes of the channels, $`u_t = R^\top (R R^\top)^{-1} c_t \ell_t`$: the rows answer it by $`G \to G - u`$ in the span of their inputs, and a move of
a code is taken only where the exact energy of the row with the offset goes down.

<!-- END mathematical exposition. -->

The offset is added to the pull after it is clipped at $`t_r`$ (it is asked at the tokens where the reader leaves most, and the clip is for what no weight takes back), except on the first
tokens of the sequences and the tokens the tail leaves out. The stage of the router runs twice: it fits the router and searches the writer again, the writer is swapped into the model,
the router input is captured on it and the router is fitted once more. The rows of the router are written as float (`<tensor>.q`), and `optiq.yaml` lists it with `method: fit`.
The log of the stage has the router-visible energy and the share of the tokens whose set of experts is not the vanilla one, with the router as it was and fitted.

</details>

## The pipeline

`optiq-layer` loads the model once and quantizes layer by layer using samples from the vocabulary and a text file.
Stages capture inputs and quantize weights in graph order, carrying the quantized residual and its distance from the vanilla stream when applicable.
The engine writes raw rows that `llama-quantize --optiq-dir` assembles into a GGUF.

Details: [docs/pipeline.md](docs/pipeline.md).

## Architectures

An architecture is one folder, `tools/optiq/arch/<name>/arch.cpp`, with a stage table; the graph side is `src/models/optiq-cut.h`.
The full description, per-model notes and how to add an architecture are in [docs/architectures.md](docs/architectures.md).

<details><summary>Supported architectures</summary>

| GGUF names | stage description |
|---|---|
| `qwen4exp` | [Qwen4](tools/optiq/arch/qwen4exp/arch.cpp): PLE, HC mixers, attention/GDN, router, dense/MoE FFN |
| `qwen3`, `qwen35`, `qwen35moe` | [Qwen3/3.5](tools/optiq/arch/qwen35/arch.cpp) |
| `qwen3moe`, `qwen3next` | [Qwen3 MoE](tools/optiq/arch/qwen3moe/arch.cpp), [Qwen3Next](tools/optiq/arch/qwen3next/arch.cpp) |
| `deepseek4`, `deepseek41` | [DeepSeek4](tools/optiq/arch/deepseek4/arch.cpp), [DeepSeek4.1](tools/optiq/arch/deepseek41/arch.cpp) |
| `deepseek2`, `mistral4`, `mistral-large4` | [DeepSeek2/Mistral4](tools/optiq/arch/mistral4/arch.cpp), [Mistral Large4](tools/optiq/arch/mistral_large4/arch.cpp) |
| `glm4moe`, `glm5-next` | [GLM4 MoE](tools/optiq/arch/glm4_moe/arch.cpp), [GLM5 Next](tools/optiq/arch/glm5_next/arch.cpp) |
| `granitemoe`, `hy_v4_flash`, `laguna` | [Granite MoE](tools/optiq/arch/granite_moe/arch.cpp), [HY V4](tools/optiq/arch/hy_v4_flash/arch.cpp), [Laguna](tools/optiq/arch/laguna/arch.cpp) |
| `minimax-m2`, `minimax-m3`, `muse-glimmer` | [MiniMax M2](tools/optiq/arch/minimax_m2/arch.cpp), [M3](tools/optiq/arch/minimax_m3/arch.cpp), [Muse Glimmer](tools/optiq/arch/muse_glimmer/arch.cpp) |
| `nemotron`, `nemotron_h`, `nemotron_h_moe` | [Nemotron](tools/optiq/arch/nemotron/arch.cpp), [H](tools/optiq/arch/nemotron_h/arch.cpp), [H MoE](tools/optiq/arch/nemotron_h_moe/arch.cpp) |
| `phi3`, `phimoe` | [Phi3](tools/optiq/arch/phi3/arch.cpp), [Phi MoE](tools/optiq/arch/phimoe/arch.cpp) |
| `rwkv7`, `arwkv7` | [RWKV7](tools/optiq/arch/rwkv7/arch.cpp), [ARWKV7](tools/optiq/arch/arwkv7/arch.cpp), with a shared time-mix helper |
| `inkling2`, `inkling2_loop` | [Inkling2](tools/optiq/arch/inkling2/arch.cpp) |
| `lfm2`, `lfm2moe`, `lfm3` | [Liquid LFM](tools/optiq/arch/lfm/arch.cpp) |
| `gemma4` | [Gemma4](tools/optiq/arch/gemma4/arch.cpp) |

</details>

## Engine implementation

The descent proposes moves in parallel over the blocks of each row and recomputes the gradient with the adjoint of the output operator.
Each worker thread has its own stream and cuBLAS handle, with stream-ordered memory; MoE groups are sharded over GPUs in two build passes (four with a reference) and two search sweeps.
The default path builds only local curvature blocks in fp32 with cuBLAS.
The RAM budget offloads to file mappings, while transfers use pinned buffers and DMA.

Details: [docs/engine.md](docs/engine.md), [memory and transfers](docs/engine.md#memory-and-transfers).

## Performance

Per-stage capture and search times for Qwen4-35B-A3B on two GPUs and the time of a layer by quantization type.

Details: [docs/performance.md](docs/performance.md).

## Supported formats

| type | sub-block $`S`$ | code $`q`$ | $`o_q`$ | multiplier $`\ell`$ (offset $`o_s`$) | min multiplier $`m`$ | $`d_{\min}`$ |
|---|---|---|---|---|---|---|
| Q2_K | 16 | 0..3 | 0 | 0..15 (0) | 0..15 | yes |
| Q3_K | 16 | 0..7 | 4 | 0..63 (32) | none | no |
| Q4_K | 32 | 0..15 | 0 | 0..63 (0) | 0..63 | yes |
| Q5_K | 32 | 0..31 | 0 | 0..63 (0) | 0..63 | yes |
| Q6_K | 16 | 0..63 | 32 | 0..255 (128) | none | no |

<details><summary>Legacy, IQ, MXFP4 and ternary types</summary>

The legacy block types are searched too, so a tensor whose row width is not a multiple of 256 gets a portable
quantization (the vanilla rules fall back to them: Q4_K to q5_0, Q5_K to q5_1, Q6_K to q8_0). One fp16 scale per block of
32 weights, nothing between scale and code, so there are no multiplier moves, only code moves and the scale:

| type | block | code $`q`$ | $`o_q`$ | scale | min $`d_{\min}`$ with $`m = 1`$ |
|---|---|---|---|---|---|
| q4_0 | 32 | 0..15 | 8 | $`d`$ | no |
| q4_1 | 32 | 0..15 | 0 | $`d`$ | yes (ggml keeps $`-d_{\min}`$) |
| q5_0 | 32 | 0..31 | 16 | $`d`$ | no |
| q5_1 | 32 | 0..31 | 0 | $`d`$ | yes |
| q8_0 | 32 | 0..255 (int8 + 128) | 128 | $`d`$ | no |

IQ formats have dedicated moves:

| types | block | sub-block | representation |
|---|---:|---:|---|
| IQ4_NL | 32 | 32 | 16-value nonlinear table; one fp16 scale |
| IQ4_XS | 256 | 32 | same table; signed 6-bit sub-block multipliers |
| IQ2_XXS | 256 | 32 | 8-weight codebook entries; even sign parity |
| IQ2_XS | 256 | 16 | 8-weight codebook entries; even sign parity |
| IQ2_S | 256 | 16 | 8-weight codebook entries; free signs |
| IQ3_XXS | 256 | 32 | 4-weight codebook entries; even sign parity per 8 weights |
| IQ3_S | 256 | 32 | 4-weight codebook entries; free signs |

MXFP4 uses one shared E8M0 power-of-two scale per block of 32 E2M1 values.

**Ternary types.** TQ1_0 and TQ2_0 store a trit per weight, $`\hat w_i = d\,(q_i - 1)`$ with $`q_i \in \{0, 1, 2\}`$ and one fp16 scale $`d`$ per block of 256 weights.
The two differ only in the packing:

| type | block | bytes | code $`q`$ | $`o_q`$ | scale | packing |
|---|---:|---:|---|---:|---|---|
| TQ1_0 | 256 | 54 | 0..2 | 1 | $`d`$ | five trits to a byte: 32 bytes for weights 0..159, 16 bytes for 160..239, and 4 bytes of four trits (kept shifted up by one trit) for 240..255 |
| TQ2_0 | 256 | 66 | 0..2 | 1 | $`d`$ | two bits to a weight; ggml reads the code 3 as $`2d`$, it is never written |

The engine sees them as sub-blocks of 32 with the constant multiplier 1, so the search has no multiplier moves (as for the legacy types), only the code
move $`q_i \pm 1`$ (from $`-d`$ to $`+d`$ takes two moves, through $`0`$) and the line search of $`d`$ over the super-block; the rows, the tail objective, the
pull and the output groups are the same as for the other formats. A direct move from $`-1`$ to $`+1`$ made the tail worse and is not there.

<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

**Start.** ggml's quantizer takes $`d = \max\lvert x\rvert`$, rounds, and reads no importance. With the importance $`w_i`$ of the weights (the diagonal of $`E\,a a^\top`$ of the
inputs, the imatrix or the second moments of the captures) the best block is the exact minimum of

```math
\sum_i w_i\,(x_i - d\,t_i)^2 \qquad \text{over } d \text{ and } t_i \in \{-1, 0, 1\}.
```

For a given $`d`$ the best trits are $`\mathrm{sign}(x_i)\,[\lvert x_i\rvert > d/2]`$, whose support is the $`k`$ weights of largest $`\lvert x\rvert`$ for some $`k`$. For such a support with
$`A = \sum w\lvert x\rvert`$ and $`B = \sum w`$ the gain over the zero block is $`2Ad - Bd^2`$, largest at $`d = A/B`$ (the nearest finite fp16 value, both neighbours of the
rounding are compared). The $`256`$ supports are compared by their gain in one pass over the weights sorted by $`\lvert x\rvert`$ and the best one wins. A block of zero
importance uses equal weights. As for the K types, the search compares this start with ggml's plain one by the order of J and $`\kappa_2`$.

<!-- END mathematical exposition. -->

**Hard-Concrete refit (`OPTIQ_TQ_HC`, 16 steps by default, 0: none).** After the descent the trits of a row are refitted by gradient on the exact output: every weight $`i`$ gets a gate
$`z_i = \mathrm{clip}(1.2\,\sigma(s(\ell_i + \ln u - \ln(1-u))) - 0.1,\,0,\,1)`$ (Louizos et al., arXiv:1712.01312; $`s = 1.5`$, $`u`$ a uniform draw from the weight and the step), a gated weight is
$`d\,\epsilon_i z_i`$ with $`\epsilon_i`$ the sign of the searched trit (the sign of $`x_i`$ for a zero one), and the logits $`\ell_i`$ follow the gradient of half the output energy (the same linear operators, with the clipped pull of the
slice) by RMS-normalised momentum. After the steps a trit is hardened to $`0`$ where $`\ell_i \le 0`$. The scales stay those of the search, and a row takes the hardened candidate only when its
exact objective (J, then $`\kappa_2`$) is better, so the refit cannot make a row worse.

**Recipe.** The type of a tensor is `tq1_0` or `tq2_0` (also `--ol-type`), with `method: optiq`:

```yaml
  - {name: blk.3.ffn_up.weight, type: tq2_0, method: optiq}
```

The layer driver rebuilds the graph when a tensor changes to or from a ternary type, because the matmuls of these types can run on the CPU.

`optiq-fmt-test` checks all supported layouts against ggml: byte-exact unpack/repack and independently decoded values.

</details>

## Build and usage

```bash
./build.sh              # CUDA for the native GPU plus CPU
ARCH=89 ./build.sh      # CUDA for a given compute capability
CUDA=0 ./build.sh       # CPU only (the engine and optiq-layer need CUDA)
```

Needs cmake, a C++17 compiler and the CUDA toolkit (and Python with the `gguf-py` of this tree for the recipe helper).
Binaries land in `build/bin`: `llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-gguf-split`, `llama-server`,
`llama-mtmd-cli`, `optiq-layer`, `optiq-stage`, `optiq-quality`, `optiq-fmt-test`. To rebuild only what OptiQ needs:
`cmake --build build -j --target llama-quantize optiq-layer optiq-stage optiq-quality llama-perplexity`; add `llama-server` and
`llama-mtmd-cli` to run the quantized files (the server is built by `build.sh`, `-DLLAMA_BUILD_SERVER=ON`; its chat UI is
downloaded at the build, and without it the server has the API only). Models are passed as files
(`-hf` downloads are disabled).

### Windows

Native Windows builds are supported with Visual Studio 2022 (MSVC) and the CUDA Toolkit (verified with VS 2022 and CUDA 13.3):

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 `
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native `
  -DLLAMA_OPTIQ_TESTS=ON -DLLAMA_CURL=OFF
cmake --build build --config Release -j --target llama-quantize llama-imatrix llama-perplexity optiq-layer optiq-stage optiq-quality optiq-tests
ctest --test-dir build -C Release --output-on-failure
```

Binaries land in `build\bin\Release\`. When spilling large activation buffers to disk, set `OPTIQ_OFFLOAD_DIR` to a drive with ample free space (by default OptiQ falls back to `TEMP`, which on Windows usually points to `C:`). Non-ASCII paths work on Windows 10 1903+: the tools embed `llama.cpp`'s UTF-8 manifest (`activeCodePage`). On older Windows keep paths ASCII.

Known differences from Linux on Windows:
- **RAM and residency accounting are slightly more conservative:** `process_rss()` uses `WorkingSetSize` (which includes DLL and CUDA pages, unlike Linux `RssAnon + RssShmem`), and `nonresident_bytes()` uses `QueryWorkingSetEx.Valid` (working-set membership rather than physical RAM residency, so standby pages count as nonresident).
- **`trim_tail`:** `VirtualAlloc` RAM blocks (`>= 64 KiB`) decommit unused tail pages in place via `VirtualFree(..., MEM_DECOMMIT)`; file-backed mappings and `< 64 KiB` heap blocks leave their tail intact until destruction (so `legacy_q_backing` keeps its full allocation while the block is alive).
- **Random sequence order across OSes:** `std::mt19937_64` is identical, but `std::shuffle` (`tools/optiq/layer/samples.cpp`) and `std::normal_distribution` (`tools/optiq/layer-sens/layer-sens.cpp`) differ between libstdc++ and MSVC STL. Full `optiq-layer` runs with random vocabulary sequences therefore draw different permutations under the same `--seed` on Windows vs Linux (producing normal sampling-variance differences in `.q` rows), whereas `optiq-stage` on the same captured activation dumps is bit-identical.
- **Commit limit:** the RAM budget reads free physical memory (`ullAvailPhys`), not the commit limit. When Windows refuses to commit a buffer the budget admitted (`VirtualAlloc(MEM_COMMIT)` fails), the buffer goes to a scratch file in `OPTIQ_OFFLOAD_DIR`, as a buffer over the budget does; a looped run that refuses offload stops with the size it was refused.
- **`--ol-out` must be on NTFS (or another file system with hard links):** when coadaptation accepts new weights, it keeps the old rows as hard links in a staging directory under `--ol-out` before it publishes the new ones. exFAT and FAT32 have no hard links, so a run with `--ol-out` there stops at that step, after the layers were quantized.
- **Huge pages and glibc tuning:** `OPTIQ_HUGEPAGES` and `OPTIQ_MALLOC_TUNE` (`mallopt`/`malloc_trim`) are Linux-only.
- **Empty environment values:** Win32 `setenv(name, "", 1)` unsets the variable via `_putenv_s`; OptiQ knobs treat empty and unset identically.

### Step by step

The whole way from nothing to a GGUF that is measured against the stock one. The example is LFM2.5-350M-Base (a small
model: the search takes about a minute on one GPU); for another model change the names and the number of the last layer.

<details><summary>Steps 0 to 6: build, a bf16 GGUF, the texts, the recipe, the search, the GGUF, the measurement</summary>

**Step 0. Build** (once).

```bash
git clone https://github.com/srose69/optiq && cd optiq
./build.sh
export PATH=$PWD/build/bin:$PATH        # llama-quantize, optiq-layer, llama-perplexity ... from here on
```

**Step 1. The model as a bf16 GGUF.** Download one or convert one:

```bash
hf download unsloth/LFM2.5-8B-A1B-GGUF LFM2.5-8B-A1B-BF16.gguf --local-dir models      # a ready bf16 GGUF
python convert_hf_to_gguf.py /path/to/hf-model --outtype bf16 --outfile models/model-bf16.gguf    # or your own
```

Check that the architecture is one OptiQ knows (the list is in [Architectures](#architectures)):

```bash
python gguf-py/gguf/scripts/gguf_dump.py --no-tensors models/model-bf16.gguf | grep general.architecture
#  general.architecture = 'lfm2'
```

**Step 2. Two texts** from [Pansophia](https://huggingface.co/datasets/kernovantresearch/pansophia), an open calibration corpus of 626 subdomains of 30 datasets and 42 languages: a blend for the search
(step 4) and its held-out set for the measurement (step 6). The held-out rows are never in a blend by construction, so the measured text is one the search has not seen:

```python
from datasets import load_dataset
def write(config, split, path):
    ds = load_dataset("kernovantresearch/pansophia", config, split=split)
    open(path, "w", encoding="utf8").write("\n\n".join(ds["text"]) + "\n")      # ds["text_chatml"] for ChatML
write("balanced-10mb", "train", "pansophia.txt")           # the search, step 4 (other blends and sizes: 1 to 100 MB)
write("heldout", "test", "pansophia-heldout.txt")          # the measurement, step 6
```

**Step 3. The recipe**: the type of every tensor. Pick one:

```bash
# a. what stock llama-quantize would do for a format (Q4_K_M here); same options as you will give in step 5
llama-quantize --dry-run --recipe-out recipe.yaml models/model-bf16.gguf Q4_K_M
# b. the exact recipe of a quantized file you want to match (unsloth UD-*, for example): straight from the Hugging Face
#    repository, only the header of the file is read (8 MB of 5 GB), nothing is downloaded; a local path works too
python tools/optiq/recipe/gguf-to-recipe.py hf://unsloth/LFM2.5-8B-A1B-GGUF/LFM2.5-8B-A1B-UD-Q4_K_XL.gguf > recipe.yaml
# c. a sample from recipes/, or your own: copy one and edit the types by hand
```

Open `recipe.yaml`: one line per tensor, `type` is what you get and `method` says who quantizes it: `optiq` is searched
by OptiQ, `plain` goes through ggml, `keep` stays as it is. Change a type by editing the line.

**Step 4. The search**, layer by layer (the slow step). The default sample set is the whole vocabulary once (random sequences, as many as cover it) and 100 chunks of
the text (`--ol-chunks 100`). The search takes the first chunks of its file and `llama-perplexity --chunks N` the first chunks of its own, so the search text and the measured text
must be different files: Pansophia's blends and its held-out set are. On one 48 GB GPU a whole model takes about a minute for 350M parameters, four minutes for 1.7B and eight minutes for an 8B MoE
with `--ol-seqs 100 --ol-chunks 20`.

```bash
optiq-layer -m models/model-bf16.gguf -f pansophia.txt -c 512 -ngl 99 \
    --ol-model models/model-bf16.gguf --ol-recipe recipe.yaml
```

All layers of the model are searched and the result goes to the directory `rows/` (`--ol-from`, `--ol-to` and `--ol-out`
change that). A model in several files gets every file as `-m` (the first) and as a separate
`--ol-model`. `CUDA_VISIBLE_DEVICES=0` keeps it on one card (otherwise all cards are used). You see one line per tensor
(`blk.3.ffn_up.weight rows ... mean kappa2 ...`) and `layer N done in ... s` per layer. The result is in `rows/`: one
`<tensor>.q` per searched tensor and `rows/optiq.yaml`, the recipe of what was actually searched. A model can be searched in parts:
resume with `--ol-from N --ol-load-rows rows` to carry the already searched prefix into the next part. For
`inkling2_loop`, the starting layer must be at or before the first physical layer of the core.

**Step 5. The GGUF.** The same `llama-quantize` as in step 3a, with the recipe and the rows:

```bash
llama-quantize --recipe recipe.yaml --optiq-dir rows models/model-bf16.gguf model-optiq Q4_K_M
#  -> model-optiq-Q4_K_M.gguf   (the format is added to the name; with --keep-split: model-optiq-Q4_K_M-00001-of-0000N.gguf)
```

It prints `OptiQ rows (q4_K)` for tensors that use those rows. The export rules for other tensors are described under
[A quantized GGUF](#a-quantized-gguf-like-the-vanilla-one).

**Step 6. Measure it** against the bf16 model, with the stock file next to it. `optiq-quality` ([docs/optiq-quality.md](docs/optiq-quality.md)): the bf16 model answers 150 built-in chat prompts
(25 languages, the usual kinds of tasks) greedily, and every quantized model is compared with it at every position of the answer:

- **TV**, the chance that it picks another token, and **CVaR**, the same chance in the worst 10 % and 1 % of the positions;
- **LDD**, the move of the state before the vocabulary over its room to the nearest decision boundary;
- the chance that a whole answer stays on the path of bf16, the preserved continuations and the flipped tokens.

Several models go into one table and one image (`-f text` takes windows of a text instead, `--prompts file` your own prompts):

```bash
optiq-quality --ref-model models/model-bf16.gguf -m model-optiq-Q4_K_M.gguf -m stock-Q4_K_M.gguf -ngl 99 --out quality     # quality.png
```

For the mainstream metrics, perplexity and KL divergence, which is what quantizations are usually reported in, use `llama-perplexity` as it is:

```bash
W=pansophia-heldout.txt
llama-perplexity -m models/model-bf16.gguf -f $W -c 512 -ngl 99 --chunks 20 --kl-divergence-base base.kld
llama-perplexity -m model-optiq-Q4_K_M.gguf -f $W -c 512 -ngl 99 --chunks 20 --kl-divergence-base base.kld --kl-divergence
llama-perplexity -m stock-Q4_K_M.gguf       -f $W -c 512 -ngl 99 --chunks 20 --kl-divergence-base base.kld --kl-divergence
```

Look at `Mean KLD`, `99.9% KLD`, `RMS Δp` and `Same top p` at the end of the last two runs (lower KLD is closer to bf16).
A quantized layer range can also be measured without a GGUF, see *Evaluating the result* below.

The sections below describe every option and the details of each step.

</details>

<details><summary>The options of optiq-layer and optiq-stage</summary>

**Whole model, layer by layer**

```bash
optiq-layer -m model-bf16-00001-of-00003.gguf -f pansophia.txt -c 512 -ngl 99 \
    --ol-model model-bf16-00001-of-00003.gguf --ol-model model-bf16-00002-of-00003.gguf --ol-model model-bf16-00003-of-00003.gguf \
    --ol-chunks 100 --ol-type q4_K
```

`-m` loads the model for the forward passes; `--ol-model` lists every shard again for the weight reader of the engine.
`--ol-from` and `--ol-to` are the first and the last layer (default: the whole model), `--ol-out` the directory of the
results (default `rows`). `--ol-type` selects any [supported format](#supported-formats), default `q4_K`; `--ol-recipe` gives a
type per tensor instead (below). `--ol-par N` decodes N sequences per batch (default 4), `--ol-seed` the random sample
set, `--ol-device` one GPU (default all; `CUDA_VISIBLE_DEVICES=0` keeps a small model on one card). `--ol-no-quant --ol-dir dir` only captures the stage inputs to `dir/L<layer>.s<stage>/` for analysis.

`--ol-imatrix path` supplies statistics from `llama-imatrix` for the K-quant search's starting point. For tensors without
a usable entry, the search uses moments from its own captures. To also use the matrix for stock quantization during
export, pass it to `llama-quantize --imatrix`.

**One stage from dumped inputs**

The standalone `optiq-stage --qtype` parser currently accepts `q2_K` through `q6_K`. Its disk-input path has no paired
vanilla capture. The layer driver supports the full format list and passes its paired reference in memory.

```bash
optiq-stage --model shard1.gguf --model shard2.gguf --layer 0 --dump /dev/shm/ol/L0.s7/ad. --out out --stage 7 --qtype q4_K
optiq-stage --model ... --layer 0 --out out --baseline plain|imat [--imatrix imatrix.gguf]    # ggml's own quantization
```

</details>

<details><summary>Environment variables</summary>

**Environment**

How a knob is read (`tools/optiq/stage/util/optiq-env.h`): a switch takes `0`/`false`/`no`/`off` or `1`/`true`/`yes`/`on` (unset or empty: its
default; `=0` no longer switches a switch on). A number is a whole number inside the range of the knob; one that is not (`abc`, `3x`,
out of range) is not taken: the run says so on stderr once and uses the default. A knob that cannot apply to the run (`OPTIQ_J_EXACT`
off the grid formats, `OPTIQ_BD_LOCAL` on grid formats, `OPTIQ_FOLD_SKETCH` without the folded search, `OPTIQ_TQ_HC` off ternary
formats, `OPTIQ_GROUP_TAIL_SWEEPS` without a reference) says that it has no effect. `OPTIQ_RAM_MB`, `OPTIQ_COPY_THREADS`,
`OPTIQ_TAP_GRAM` and `OPTIQ_STREAM` check their values themselves.

**Search and stages**

| variable | effect |
|---|---|
| `OPTIQ_DEVICES` | use at most this many GPUs |
| `OPTIQ_WORKERS` | worker threads per device for experts (default 4) |
| `OPTIQ_SHARDS` | MoE group: requested minimum number of row shards (default 1; the memory budget can require more) |
| `OPTIQ_AHEAD` | MoE group: members gathered on the CPU ahead of each shard (default 4; each holds one member's input rows, subject to the host memory gate) |
| `OPTIQ_GROUP_WORKERS` | MoE group: row shards of the MoE group that run at the same time on a device (default 2; 1: one shard per device and one engine call at a time; every shard gathers and uploads its own copy of a member, so the group builds slower) |
| `OPTIQ_J_STALL` | phase 1 stops when the count of broken rows has not reached a new minimum in this many iterations in a row (default 4, 0 never) |
| `OPTIQ_J_EXACT` | the grid I-quants: every unit takes the candidate with the lowest exact bound of J over the real tokens among the three best of the model (a second pass over A per batch) instead of the best of the model |
| `OPTIQ_ACT_FACTOR` | `1`: the rows of a gate or an up are scored at the output of the activation, [the factor of a row](docs/engine.md#the-factor-of-a-row-after-an-activation-optiq_factor) (off by default: it lowers the output error of the block at a multiple of the time of those stages) |
| `OPTIQ_SEQ_SEARCH` | phase 1 line search: evaluate probes individually instead of sharing a pass over A within each packet |
| `OPTIQ_PROGRESS` | `silent` (default) shows summaries and progress bars, `full` adds engine progress and memory details, `verbose` adds per-slice diagnostics. Set with `--ol-progress` on `optiq-layer` or `--progress` on `optiq-stage`; `0` disables the bars. MoE and GDP show reference, starts, and both search sweeps. `med\|D\|/t` is the median of the per-row token peaks shown by `max\|D\|/t` |
| `OPTIQ_COLOR` | log colors in the logo palette: by default only on a terminal (`NO_COLOR` or `TERM=dumb` turn them off); `always`/`1` forces them, `never`/`0` disables them |
| `OPTIQ_SHRINK` | `always` enables Ledoit–Wolf shrinkage for every slice without taps, `never` disables it; default: only when $`T < n`$. VJP applies it to the proposal gradient and local curvature while checking the actual output error |

**Memory and transfers**

| variable | effect |
|---|---|
| `OPTIQ_RAM_MB` | RAM budget for OptiQ buffers, including pinned staging (default 75% of what is available); eligible buffers spill to file mappings |
| `OPTIQ_RAM_RESERVE_MB` | memory that is never handed out (default the larger of 8 GiB and a twelfth of the memory) |
| `OPTIQ_RAM_CEILING_MB` | ceiling of the resident memory of the process (default 80% of the memory the machine reports) |
| `OPTIQ_RAM_WAIT_S` | how long a reservation waits for memory before it goes on (default 120) |
| `OPTIQ_RAM_ABORT_S` | stop the run when the available memory has been below a quarter of the reserve for this long (default 30; 0: never) |
| `OPTIQ_MALLOC_TUNE` | Linux only: `0` leaves the glibc allocator as it is (default: fixed `mmap` threshold, few arenas, trim after every stage) |
| `OPTIQ_OFFLOAD_DIR` | where the scratch files go (default: the temporary directory; on Windows `TEMP`, usually on `C:`); needs the space of what does not fit the budget |
| `OPTIQ_COPY_THREADS` | CPU copy workers (default: up to 8 from the CPU affinity; 0: serial copies) |
| `OPTIQ_TILE_MB` | size of one of the two activation tiles (default 32 MiB) |
| `OPTIQ_VRAM_MB` | cap on the engine workspace of one call (also limited by the free memory less 512 MiB) |
| `OPTIQ_POOL_KEEP_MB` | what the device memory pool keeps after a free (default 1024) |
| `OPTIQ_RESIDENT` | by default, load the active graph's layer weights onto GPUs as needed. Set to `0` for standard llama weight placement and to use `--override-tensor` |
| `OPTIQ_RESIDENT_MARGIN_MB` | free GPU memory to leave when placing layer weights (default 1024 MiB) |
| `OPTIQ_A16` | set to `0` to keep dense search inputs in FP32 where the layer driver would use BF16 |
| `OPTIQ_TF32` | set to `1` to enable TF32 for the engine's FP32 GEMMs on supported GPUs. This can change the searched rows |
| `OPTIQ_STREAM` | `1` forces tiled activation transfers, `0` the resident path; unset: automatic. Any value, `0` too, also turns the folded search off (it needs the resident path chosen by the engine) |
| `OPTIQ_NO_PIN` | do not register big activation matrices with the driver (staging copy instead) |
| `OPTIQ_HUGEPAGES` | Linux only: 2 MiB pages for the big RAM blocks (off by default: with the memory full of page cache every fault compacts it and the capture slows down) |

**Other tools**

| variable | effect |
|---|---|
| `IMATRIX_CPU` | `llama-imatrix`: set, the sums of every tensor are taken on the host, not on the device |
| `OPTIQ_SWAP_DIR`, `OPTIQ_SWAP_TYPE` | `llama-perplexity` only: replace tensors by `<dir>/<tensor>.q` rows of this type |
| `QS_START`, `QS_STOP` | graph layer range (qwen4exp), set by the tools |

**Diagnostics**

| variable | effect |
|---|---|
| `OPTIQ_ROWS` | debug: only the first rows of non-expert tensors |
| `OPTIQ_GROUP_TAIL_SWEEPS` | MoE group with a reference: 1–4 repair sweeps after the two searches (default 0). They work on the whole output error and lower the squared excess of $`\lvert D\rvert`$ over $`t_r`$ without raising the energy or the peak of a row. The rows that stay over $`t_r`$ are broken by tokens whose set of experts changed, which no rounding of the members takes back |
| `OPTIQ_BD_ITERS` | maximum number of block-search iterations per slice (default 600) |
| `OPTIQ_MAXMOVES` | stop a row after this many accepted block moves in the block search |
| `OPTIQ_CHECK` | verify the output group against the engine's $`\kappa_2`$ |
| `OPTIQ_PROFILE` | host-side phase times (capture, worker phases) |
| `OPTIQ_FOLDED` | `0`: no folded search (the exact output check on every iteration); default: the folded search for a slice of at least `OPTIQ_FOLDED_MIN` tokens |
| `OPTIQ_FOLDED_MIN` | the fewest tokens of a slice for the folded search (default 16384) |
| `OPTIQ_FOLDED_GROUP` | `0`: no folded search for the members of an output group (the folded search alone ends above the exact one on the synthetic group of the engine test, and close to it with the exact polish) |
| `OPTIQ_FOLD_SKETCH` | `1`: the folded search takes the random sketch of its curvature instead of the exact Gram matrix (which it takes when $`n^2`$ floats fit a sixth of the budget) |
| `OPTIQ_BD_LOCAL` | most local moves of a sub-block in one iteration of the block search (default 48; scalar formats only, the grid formats move units) |
| `OPTIQ_TQ_HC` | TQ1_0 and TQ2_0: the number of Hard-Concrete steps of the refit of the trits after the descent (0..256, default 16; 0: none); see [Supported formats](#supported-formats) |
| `OPTIQ_PAIR_TOKENS` | test hook: the most tokens of one piece of the curvature of the rows with a factor (default: what fits 64 MiB), so that a small slice runs in many pieces |
| `OPTIQ_BENCH_SEARCH` | test hook: `optiq-engine-test` also runs the groups of the size of a member of a real MoE (slow on a small GPU) |
| `OPTIQ_BD_POLISH` | iterations of the exact polish after a folded search (default 16; 0 with the exact Gram, whose model is the objective itself) |
| `OPTIQ_TAP_GRAM` | tensors with a convolution: `full` (default, the stack of one matrix per pair of taps) or `lag` (one per lag, the token factor taken as stationary) |
| `OPTIQ_GDP_WORKERS` | worker threads per device for the values of a gated delta product (default 4, at most 8) |
| `OPTIQ_NO_PREFETCH` | read by the model loader: `1` (what `optiq-layer` sets unless it is set) faults the weights in as the graph touches them, `0` populates the whole file up front |
| `OPTIQ_DEBUG_ALLOC` | debug: every device allocation of 16 MiB or more, and the live ones when the workspace budget is exceeded |
| `OPTIQ_TEST_OOM_ATTEMPTS` | test hook: the first attempts of an engine call fail as if the device had no memory |

Residency of the activations, the batch of output rows and the shard layout follow from the free GPU memory at the time of the
call; the log says which (`resident` or `double-buffered`, rows of D, input scans per evaluation, `pinned` or `cannot pin`).
The progress lines name the stage and the phase (capture, CPU moments, kappa2 search); the ETA of a run is `learning` until the
first layer has been timed, and then adds up the measured times of the stages.

</details>

Regression tests are built on request. CUDA tests need a visible GPU; CPU-only builds omit them:

```bash
cmake -S . -B build -DLLAMA_OPTIQ_TESTS=ON
cmake --build build -j --target optiq-tests
ctest --test-dir build -R '^optiq-' --output-on-failure    # add -C Release with Visual Studio
```

Tests cover decoded formats, CPU-reference energies and tails, vanilla J bounds, masked ray pull, MoE/BOS handling,
reference compression, HC scatter, capture layouts, transfers, storage and failure cleanup. They do not establish model quality.

A layer can be taken up again from rows already written: `--ol-from N --ol-load-rows rows` installs the rows of layers 0..N-1
(all searched tensors must be there, the same model, recipe, sample and seed) and recomputes the carried stream through them; the recipe
`<out>/optiq.yaml` is rewritten after every layer.

#### A quantized GGUF, like the vanilla one

`llama-quantize` writes the file, with `--keep-split` available for sharded output. With a BF16 source, OptiQ supplies
the searched rows and the stock quantizer handles the remaining tensors according to the recipe.
The types of the tensors come from a **recipe**, a YAML file. The recipe of a stock file that is already quantized
(unsloth's `UD-*`, for example) is read off the file by `python tools/optiq/recipe/gguf-to-recipe.py <file> > recipe.yaml`,
where the file is a path or `hf://<owner>/<repo>/<file>.gguf` (the header only is fetched, by range requests; `HF_TOKEN` for a
private repository), and OptiQ then quantizes with exactly its types:

```bash
# 1. the recipe the vanilla rules give (a dry run); edit it if you like
llama-quantize --dry-run --recipe-out recipe.yaml [options] model-bf16.gguf Q4_K_M
# 2. OptiQ searches staged tensors marked method: optiq
optiq-layer -m model-bf16.gguf -f pansophia.txt -c 512 -ngl 99 --ol-model model-bf16.gguf --ol-recipe recipe.yaml
# 3. the GGUF: the rows of OptiQ where there are any, the vanilla quantization elsewhere (same options as in 1)
llama-quantize --optiq-dir rows [options] model-bf16.gguf model-Q4_K_M.gguf Q4_K_M
```

```yaml
version: 1
default_type: q4_K
tensors:                      # first match is by exact name
  - {name: blk.0.attn_q.weight, type: q5_K, method: optiq}
  - {name: blk.0.ffn_down.weight, type: q6_K, method: optiq, shape: 9216x2560}
  - {name: blk.0.ffn_up.weight, type: iq3_xxs, method: plain}    # ggml quantization (with the imatrix)
  - {name: output_norm.weight, type: f32, method: keep}
```

`method` is `optiq` (the OptiQ search), `plain` (ggml), `keep`, `fit` (the router of a mixture of experts fitted to its input, with the writer searched again for what it leaves, [see](#the-router-fit-and-co-fit); type `f32`), or `rows` (`optiq-layer` only: the rows of the tensor are taken as they are from `--ol-load-rows`, `<tensor>.q`, and its stages are not run, for a layer that is already searched); without it a supported search format on a layer matrix is `optiq`, any other
type `plain`. `llama-quantize --recipe recipe.yaml` reads the same file as per-tensor type overrides (`--tensor-type` on the
command line wins), and `--recipe-out` writes it, also from a real run. `optiq-layer` writes the recipe of what it
quantized to `rows/optiq.yaml`, which `llama-quantize --optiq-dir` takes as authoritative for those tensors.
With a quantized source such as Q8_0 or MXFP4, the layer driver keeps a searchable source type when its blocks are
no larger per weight than the requested type. Export installs the searched rows even when the source and output types
match. Already quantized tensors without an entry in the OptiQ manifest are copied byte for byte.

<details><summary>Name and metadata of the export, rows padded to whole blocks</summary>

**Name and metadata of the export.** The name of the file ends with its format, which is where the Hugging Face parser
looks for it: whatever output name is given gets `-<FTYPE>` (if it does not end with it already, or with a format label of
its own such as `Q4_K_XL`) and `.gguf`, so `model-optiq-mixed` becomes `model-optiq-mixed-Q4_K_M.gguf`.
With `--optiq-dir`, `OptiQ` is added before the format in the output filename unless already present (case-insensitive, filename only).
The default output is `ggml-model-OptiQ-<FTYPE>.gguf` beside the input; `model-Q4_K_M.gguf` becomes `model-OptiQ-Q4_K_M.gguf`.
`model-OptiQ-Q4_K_XL` stays `model-OptiQ-Q4_K_XL.gguf` (`general.file_type` is still that of the ftype given), and with `--keep-split` the shards are
`model-optiq-mixed-Q4_K_M-00001-of-0000N.gguf`. The file carries the vanilla metadata (`general.file_type`,
`general.quantization_version`, the imatrix keys with file names only) and, from the rows of OptiQ,

| key | example |
|---|---|
| `general.quantized_by` | `OptiQ` (`--quantized-by`) |
| `quantize.optiq.repo_url` | `https://github.com/srose69/optiq` (`--optiq-repo-url`) |
| `quantize.optiq.version` | `1` |
| `quantize.optiq.tensors` | `16` |
| `quantize.optiq.types` | `q4_K:12 q6_K:4` |

No path of the machine is written: only names (the imatrix by file name, the recipe not at all). What the file inherits
from the source GGUF (`general.tags`, `general.name`, ...) is overridden with `--override-kv general.tags=...` like with
any `llama-quantize`; an `--override-kv` of `general.quantized_by` or `quantize.optiq.repo_url` wins over the two flags. Several runs of `optiq-layer` into the same
directory are merged in `rows/optiq.yaml`, so a model can be searched in parts (layers 0-19, then 20-39).

A K type on a tensor whose row width is not a multiple of 256 can still be forced by a recipe; its rows are then padded
with zero channels, which only this build reads (`llama-quantize` warns). The portable way is a type whose block fits
(q4_0 ... q8_0), which is what the vanilla recipe picks for such tensors.

</details>

<details><summary>Evaluating the result without a GGUF, the stock llama.cpp pipeline</summary>

**Evaluating the result.** The `.q` files can be put into the loaded model by `llama-perplexity`, so perplexity and KL
divergence of the quantized layers are measured without assembling a GGUF:

```bash
OPTIQ_SWAP_DIR=rows OPTIQ_SWAP_TYPE=q4_K llama-perplexity -m model-bf16.gguf -f pansophia-heldout.txt -c 512 -ngl 99 \
    --chunks 200 --kl-divergence-base base.kld --kl-divergence
```

Every tensor with a file `<OPTIQ_SWAP_DIR>/<tensor>.q` is replaced in place (the file size must match the type
`OPTIQ_SWAP_TYPE`, default `q4_K`); all other tensors stay bf16, so a partial run (`--ol-from` / `--ol-to`) can be
evaluated layer range by layer range.

**The stock llama.cpp pipeline:**

```bash
python convert_hf_to_gguf.py /path/to/hf-model --outtype bf16 --outfile model-bf16.gguf
llama-imatrix -m model-bf16.gguf -f calib.txt -c 1024 -ngl 99 --no-ppl -o imatrix.gguf
llama-quantize --dry-run --imatrix imatrix.gguf --tensor-type-file recipe.txt model-bf16.gguf out.gguf IQ3_XXS
llama-perplexity -m model-bf16.gguf -f pansophia-heldout.txt -c 512 -ngl 99 --chunks 200 --kl-divergence-base base.kld
llama-perplexity -m out.gguf        -f pansophia-heldout.txt -c 512 -ngl 99 --chunks 200 --kl-divergence-base base.kld --kl-divergence
```

`--tensor-type` patterns are regexes; the first match wins.

</details>

## Repository layout

<details><summary>The directories</summary>

| path | contents |
|---|---|
| `ggml/`, `src/`, `common/`, `vendor/`, … | trimmed llama.cpp: ggml (core, CPU, CUDA), libllama, common, vendor; the tools `quantize`, `imatrix`, `perplexity`, `gguf-split`, `llama-bench`, `mtmd` (multimodal) and `server` (`llama-server`, with its chat UI in `ui/`) |
| `tools/optiq/stage` | `engine/*.cu` (the GPU search, by topic: `run.cu` is one call, `descent.cu` the block descent, `grid.cu` the I-quant codebooks, `group.cu` output groups); `driver/` (the stage driver behind `optiq-stage`, one file per topic: weights, dumps, prefetch, the vanilla reference and drift, starts, slices, the plain, group and gated-delta-product stages); `format/` (`optiq-fmt.h` / `optiq-iqgrid.h`: K, legacy, IQ, MXFP4 and ternary block layouts, and `optiq-fmt-test`); `memory/` (the RAM budget, copy workers, device pool); `capture/` (the capture queue, its layout, the vanilla reference pairing, drift); `geometry/` (the pull of the writers: convolution fold, residual, ray geometry, tap stack); `util/` (environment, log, progress) |
| `tools/optiq/layer` | `optiq-layer`: `sweep.cpp` (the layers one after the other, the carried stream, the swap into the model), `capture.cpp` / `dump.cpp` / `observer.cpp` (the state of a capture and the callback of the graph), `residency.cpp` (the layers on the devices), `options.cpp` (command line and recipe), `samples.cpp` (the sample set) |
| `tools/optiq/recipe` | `recipe-yaml.h`: the YAML recipe, read by `llama-quantize` and `optiq-layer`; `gguf-to-recipe.py`: the recipe of an already quantized GGUF |
| `recipes` | sample recipes (the stock `Q4_K_M` of two LFM models, the exact `UD-Q4_K_XL` of LFM2.5-8B-A1B) |
| `tools/optiq/arch` | architecture stage tables, graph nodes, normalization consumers and state requirements; `registry.cpp` lists the supported GGUF names |
| `tools/optiq/quality` | `optiq-quality`: how far a quantized model is from its reference (TV, CVaR, LDD, the chance of a whole answer); `prompts.txt`, the 150 chat prompts built into it; `plot-quality.py`, the comparison image |
| `docs` | [optiq-quality.md](docs/optiq-quality.md), [architectures.md](docs/architectures.md), [engine.md](docs/engine.md), [pipeline.md](docs/pipeline.md), [performance.md](docs/performance.md), [upstream-changes.md](docs/upstream-changes.md), [verification.md](docs/verification.md) |
| `tools/optiq/layer-sweep`, `layer-sens`, `err-dump`, `act-stats` | analysis: per-layer type selection with a carried stream (`llama-layer-sweep -m model-bf16.gguf -f text.txt -ngl 99 --gbfit 14` fits the picks to 14 GiB; `--ls-help`), KLD sensitivity of a layer to output noise, element-wise error dumps, activation statistics |

</details>

`optiq-layer` cuts the graph with `QS_START` / `QS_STOP` through `src/models/optiq-cut.h`, wired into the graph builders
of the architectures above; `layer-sweep` and `layer-sens` take the nodes, the tensors of a layer and the width of the stream from
`tools/optiq/arch`. `layer-sens` observes full graphs; `layer-sweep` rejects block-input and prefix-replay architectures;
`err-dump` uses the cut of `qwen4exp` only. Normal model execution is unchanged when `QS_START` / `QS_STOP` are unset.

## Changes against upstream llama.cpp

The changes include graph layer cuts, quantization recipe and row support, and changes to imatrix and perplexity.
They also relax checks for the analysis tools and are not meant for upstream.

Details: [docs/upstream-changes.md](docs/upstream-changes.md).

## Verification

Checks cover quantization layouts, output groups, batched decode, real-model runs, and `optiq-quality`.

Details: [docs/verification.md](docs/verification.md).

## Licensing

OptiQ is by Ivan K (aka srose69 and srs6901). The author's changes to
inherited llama.cpp and ggml files are under MITNC. Original OptiQ files
and mathematical descriptions are under OptiQ-RG-1.0. Section 3 covers
mathematical descriptions. Inherited code retains its original licenses.

The [license index](LICENSE) lists the full texts in [licenses/](licenses/).
See [LICENSING.md](LICENSING.md) for scope and [GRANTS.md](GRANTS.md) to
request additional permission.
Run `optiq-layer --license`, `optiq-stage --license` or
`optiq-quality --license` to print the embedded license texts.
