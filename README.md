# OptiQ

OptiQ quantizes the rows of a weight matrix so that the **output of the layer** stays close to the bf16 output on real
activations, and does it directly on the structure of the ggml K-quants (codes, sub-block multipliers, fp16
super-block scales). It is a GPU search, not a closed-form rounding rule: every candidate move is scored on the exact
empirical distribution of the output error over a sample set of tokens.

The tree is a trimmed llama.cpp (upstream commit `8e821c7`, CPU and CUDA backends only) plus the OptiQ tools in
`tools/optiq`. The engine only needs a weight matrix, the inputs of its matmul and, for MoE, the routing; what is specific
to a model family (its stages, the nodes of its graph, the layer cut) is a small per-architecture entry, see
[Architectures](#architectures).

**Relation to GPTQ.** GPTQ and OptiQ start from the same object. The squared output error of a row is $`e^\top G e`$, with $`G`$ the Gram
matrix of the inputs, which GPTQ calls the Hessian of the layer's reconstruction error. GPTQ rounds the columns of a weight one after another
on a uniform integer grid and passes each rounding error on to the columns still to come. OptiQ keeps $`G`$ and searches the parameters of the ggml
K-quants directly (codes, sub-block multipliers, fp16 scales), scoring every move on the exact empirical distribution of the output error and not
only on its second moment, so the worst tokens are protected as well. The result is an ordinary GGUF.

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

## What it optimises

Take one row $`w \in \mathbb{R}^n`$ of a weight (one output channel) and its quantized version $`\hat w`$, $`e = \hat w - w`$.
The inputs of the matmul over the sample set are the rows $`a_t \in \mathbb{R}^n`$, $`t = 1 \dots T`$, with an optional
per-token factor $`c_t`$ (router weight of an expert, gate of the shared expert, otherwise $`1`$). The output error of the
row on token $`t`$ is

```math
D_t = c_t \, a_t^{\top} e \; (+ R_t)
```

where $`R_t`$ is the error that the *other* members of an output group put on the same output (see
[below](#output-groups-the-moe-down-projection)); for a single tensor $`R_t = 0`$.

Two quantities of the vector $`D = (D_1, \dots, D_{T_O})`$ over the $`T_O`$ tokens of the output are used.

**Second moment** (secondary objective). With $`\tilde A = \mathrm{diag}(c)\,A`$ and the Gram matrix
$`G = \tilde A^{\top}\tilde A / T_O`$

```math
\kappa_2 = \frac{1}{T_O}\sum_t D_t^2 \;=\; e^{\top} G e + 2\, v^{\top} e + \mathrm{const},
\qquad v = \tilde A^{\top} R / T_O .
```

This is exact over the sample set: the full $`n \times n`$ matrix $`G`$ is used, not its diagonal (the diagonal is what an
imatrix keeps), so correlations between input channels are accounted for. A slice that fewer than $`n`$ tokens reach has a
rank-deficient $`G`$; there $`G`$ is shrunk towards its diagonal (see [Engine implementation](#engine-implementation)).

**Tail of the output error** (primary objective). Let $`t_r`$ be the size of the *bf16* output of the row: its root mean
square over the output tokens, $`t_r^2 = \frac{1}{T_O}\sum_t y_t^2`$ (no mean is subtracted; channel means are not
zero). The reference $`y_t`$ is the output of the bf16 weights on the inputs the layer actually sees (see
[the pipeline](#the-pipeline)).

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
points are found per row by safeguarded Newton iterations on the GPU, with sums in compensated (two-float) arithmetic.

**Why this and not a mean error.** A single token whose error is as large as the signal can send the whole generated
trajectory away from the bf16 one, so what has to be protected is the worst tokens over the whole vocabulary, not the
average. The tail is governed by the largest contributions, not by the sum of squares, and a Gaussian error model
misses it by orders of magnitude; an average KL divergence or perplexity hides it. The objective therefore looks at the
tail of the real distribution, and the quality of a row is judged by the quantiles of $`\lvert D\rvert / t_r`$ over
(token, row) pairs (p99.9, p99.99, maximum, share of pairs above 0.5 and above 1), not by a mean.

The order of preference is lexicographic: a row without broken tokens beats one with, then lower $`J`$, then lower
$`\kappa_2`$. Rows that are fine minimise $`\kappa_2`$ *subject to staying unbroken*; rows with broken tokens first descend
on $`J`$. For a row with no token beyond $`t_r`$ the tail objective is flat ($`-\infty`$), and the exact full-Gram
$`\kappa_2`$ is the objective that remains. There are no tuned constants in the objectives: the only thresholds are
numerical floors (below).

### Why a root-mean-square does not describe the tail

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

On measured layer errors the Gaussian of the same RMS misses the tail by factors from 10 to $`10^{12}`$. Inside one output
vector the bulk of the error is Gaussian; the tail comes from the scale varying between tokens and from rare single
elements, which is why no fixed parametric family fits and the engine uses the empirical $`K`$ (next subsection).

### Channel-wise form and the empirical cumulant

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

## The search

All K-quants share one parametrisation. A super-block of 256 weights has an fp16 scale $`d`$ (and for the affine types an
fp16 min $`d_{\min}`$), sub-blocks of $`S`$ weights have integer multipliers $`\ell_j`$ (and $`m_j`$), every weight has an
integer code $`q`$:

```math
\hat w_i = d\,(\ell_{j(i)} - o_s)\,(q_i - o_q) \;-\; d_{\min}\, m_{j(i)} .
```

The search works on these integers directly (`optiq-fmt.h` unpacks a ggml block into this form and packs it back, bit
exact), so every state it visits is a valid ggml block and nothing is re-quantized afterwards.

**Exact line searches.** Let $`g = Ge + v`$ (kept up to date) and $`f(e) = e^{\top}Ge + 2v^{\top}e`$. A move changes $`e`$ by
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

Each tier takes the *best* candidate among all its candidates (a parallel arg-min over the row), and any accepted move
returns the search to tier 1. A move is accepted only if it lowers $`f`$ by more than a tolerance
$`\mathrm{tol} = 10^{-7}\sum_i \bigl(\lvert e_i (g_i - v_i)\rvert + 2\lvert v_i e_i\rvert\bigr) + 10^{-9}\sum_i G_{ii} x_i^2`$
(a floor at the rounding noise of the output energy), so the descent terminates: the state space is finite and $`f`$
strictly decreases. The result is a coordinate-wise local minimum of $`\kappa_2`$ on the real quantization lattice.

After a tier-1 move $`g`$ changes by $`\delta\, G_{i,:}`$ (one row of $`G`$); after a multiplier move by $`S`$ rows; after an
fp16 move by 256 rows, or, with $`z = G_{:,b}\,u`$ kept per super-block, by one scaled vector.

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

**Starting points and safety.** Each row starts from the better of two quantizations by the lexicographic order above:
the plain ggml quantization and ggml's imatrix path with $`\mathbb{E}\,a_i^2`$ of the slice inputs as weights (the plain
start wins on about 40% of the rows of the experts of layer 0, so it is kept). After every pass of phase 2 the exact
$`D`$ is recomputed with a GEMM; a row that broke or got worse keeps its previous state.

## Output groups: the MoE down projection

The routed experts and the shared expert add up before anything non-linear happens, so the error that matters is the
error of the *sum*:

```math
D_{r,t} = \sum_{k \in \text{members}} c_{k,t}\; a_{k,t}^{\top} e_{k,r}
```

with the real router weights and shared-expert gate as $`c_{k,t}`$. Stage 8 (`ffn_down_exps` with `ffn_down_shexp`)
therefore treats the 256 experts and the shared expert as one **output group**:

- $`D`$ (rows $`\times`$ all tokens) lives on the GPU for the whole stage.
- A member is taken out of the group, searched against the rest of the group ($`R_t`$ above), and put back. The host
  never sees $`D`$.
- The group is first built from the imatrix-path quantization of every member. Then two sweeps, shared expert first,
  then the experts; in a sweep a member starts from its current state and from the plain quantization.
- While one member is searched only its own $`T`$ tokens change. What the others put on the remaining tokens is constant,
  so its maximum, minimum and sum of squares are computed once; the objective of a candidate reads the $`T`$ slice
  tokens and the full token set is read only by rows whose error reaches the size of the output.
- Rows (output channels) of the group never interact, which is what lets the stage be sharded by rows.

`OPTIQ_CHECK=1` recomputes $`\kappa_2`$ from the group buffer after every member and compares it with the engine's own
value: the relative difference is $`10^{-14}`$ in the runs below.

## The pipeline

`optiq-layer` loads the model once and quantizes layer by layer.

1. **Sample set.** The protected set is the whole vocabulary, not a corpus (a corpus is a special case of it, and tokens
   cannot be weighted by frequency). Sequences of tokens cut from a stream of random permutations of the vocabulary (control and
   end-of-generation tokens excluded, BOS in front), so every token of it appears once before any token appears twice; by default
   there are enough of them to cover the whole vocabulary once (`--ol-seqs N` sets a number of your own), plus `--ol-chunks` chunks of a text
   file, all of length `-c`. Every position of every sequence is one sample of the state the layer sees. For a vocabulary of 65 536 tokens and
   chunks of 512 this is 128 random sequences, with 20 chunks of text 148 sequences, 75 776 tokens.
2. **Carried stream.** The target of a row is the bf16 weights applied to the inputs the layer really gets. The
   residual stream entering layer $`L`$ is the output of the already quantized layer $`L-1`$
   (the graph is cut with `QS_START` / `QS_STOP`; the stream is injected over the `hc_init` node). Layers
   $`0 \dots L-1`$ are not recomputed, so the cost of a layer does not depend on its depth.
3. **Stages in graph order.** The weights of a layer are quantized in the order the graph uses them, and *earlier
   stages are already swapped into the loaded model* when the inputs of a later stage are captured. A stage holds
   weights none of which reads the output of another; it scores each weight at its own output, except a MoE group,
   which is scored at the MoE output as one [output group](#output-groups-the-moe-down-projection). The stages of each
   architecture are listed in [Architectures](#architectures); a layer skips the weights it does not have.
4. **Capture.** Before each stage the layer is run over the whole sample set and the inputs of the stage's matmuls are
   copied into RAM (nothing goes through files). The observer callback returns `false` as soon as the stage has what it
   needs, ggml aborts the rest of the graph, and llama reports status 2; the "failed to compute graph" lines in the log
   are this early stop, not errors. Weights fed by the same graph node (gate and up of an expert) share one dump.
5. **Quantize and swap.** The engine returns raw ggml rows; they are written into the loaded model's tensors, and the
   next stage and layer see them. Rows are also written to `--ol-out/<tensor>.q`.
6. The weights of the next layer (bf16 to float and the plain quantization, which does not depend on activations) are
   prepared by a background thread while the GPU works on this one.

The result of a run is a set of raw row files `<tensor>.q`; this tree does not contain a GGUF writer for them.

## Architectures

An architecture is one folder, `tools/optiq/arch/<name>/arch.cpp`, with one table (`optiq_arch`, `arch/arch.h`):

| field | meaning |
|---|---|
| `names` | `general.architecture` values of the GGUF it serves |
| `stages` | weights per stage in graph order (names without `blk.<L>.` and `.weight`), and which stage is a MoE group |
| `out_node` | graph node of the stream that leaves layer $`L`$ (`<out_node>-<L>`) |
| `inject_node` | node overwritten with the carried stream when the graph starts above layer 0 |
| `moe_weights_node`, `shexp_gate_node` | where the router weights and the shared expert gate are read (an empty gate: not gated) |

`arch/registry.cpp` includes the folders and looks an entry up by the architecture of the model; the layer driver and
`optiq-stage` take everything else from it.

The graph side is one helper, `src/models/optiq-cut.h`: `QS_START` / `QS_STOP` cut the graph to the layers $`[first, last]`$,
the stream entering $`first`$ is a node `optiq_in` that the tool overwrites from its eval callback, and the graph ends at
the output of layer $`last`$. In a graph builder this is three lines (`enter` after the embedding, the loop bounds, `leave`
after the loop); with the variables unset nothing changes.

| architecture (`general.architecture`) | models | stages (graph order) |
|---|---|---|
| `qwen4exp` | Qwen3.8 / Qwen4 | `hc_attn_down_inject`; `hc_attn_up`; `attn_qkv_gate`, `ssm_beta_alpha`; `ssm_out`; `hc_ffn_down_inject`; `hc_ffn_up`; gate and up of the experts and the shared expert; **group** (`ffn_down_exps`, `ffn_down_shexp`) |
| `qwen35`, `qwen35moe` | Qwen3.5, Qwen3.6 | qkv / z / beta / alpha (gated delta net) or q / k / v (attention); `ssm_out`, `attn_output`; gate and up (dense, experts, shared expert); `ffn_down`; **group** |
| `nemotron_h`, `nemotron_h_moe` | Nemotron 3 Nano, Nemotron 3.5 | `ssm_in`, attention q / k / v, `ffn_up`, `ffn_latent_down`, `ffn_up_shexp`; `ssm_out`, `attn_output`, `ffn_down`, `ffn_up_exps`; **group** (`ffn_down_exps`, `ffn_down_shexp`); `ffn_latent_up` |
| `inkling2`, `inkling2_loop` | Inkling 2 (Mini is a looped model) | q, k, v, relative-position, sink and gate projections, K / V convolution projections; `attn_output`; `ffn_gate_up_exps`; **group** (`ffn_down_exps`) |
| `lfm2`, `lfm2moe`, `lfm3` | Liquid LFM2, LFM2.5, LFM3 | short convolution `in_proj` or attention q / k / v (and the head gate `attn_gate` of `lfm3`); `shortconv.out_proj`, `attn_output`; gate and up (dense, experts); `ffn_down`; **group** (`ffn_down_exps`, no shared expert) |
| `gemma4` | Gemma 4 | q / k / v; `attn_output`; gate and up (dense branch, experts); `ffn_down`; **group** (`ffn_down_exps`, no shared expert); per-layer embedding gate and projection |

Details that follow from the models:

- **Rows that are not whole super-blocks.** The K-quants store blocks of 256 inputs. A weight whose input width is not a
  multiple of 256 (Nemotron 3 Nano has 3136) is padded with zero channels to the next multiple, and the activations
  get the same zero channels, so the padded channels change neither the output error nor $`G`$. `llm_graph_context`
  pads the activation with zeros before a matmul whose weight is wider than it, so a model with padded rows runs.
- **Latent MoE.** When the routed experts work in a narrower space than the model (Nemotron: `ffn_latent_down` /
  `ffn_latent_up`), the group is scored at the latent output and the shared expert, which writes to the full width, is
  scored at its own output.
- **MTP / NextN blocks stay as they are.** The extra block after the last layer (the draft head for speculative decoding,
  `blk.<n_layer>.nextn.*` and its own attention and MoE) is not part of the main graph; the loader reports it as "unused
  tensor ... ignoring" and OptiQ does not touch it. It is small next to the model, and the acceptance rate of the drafted
  tokens depends on its accuracy.
- **Gemma 4 26B-A4B-it has a defect of its own.** Its bf16 perplexity on wikitext is 22 653 (512 tokens), and swapping a
  single tensor to q6_K already gives a KL divergence of about 0.4: the reference distribution of the instruction-tuned
  model on plain text is degenerate. This comes from the model, not from the quantization or from OptiQ; the layers run
  through every stage, but a comparison against the bf16 model on raw text says nothing for it.
- **Shared KV (Gemma 4).** The last layers of the small models read the KV cache of an earlier layer instead of
  computing their own. The graph of such a layer starts at the layer it reads from, and the stream entering that layer
  is kept from the sweep. Their `attn_k` / `attn_v` are not used by the graph and get the plain quantization.
- **Looped models (Inkling 2 Mini, `inkling2_loop`).** The core layers $`[s, e)`$ run $`P`$ times, once per pass, with the same
  weights, and the passes depend on each other through a bank of the earlier pass. The weights of a core layer therefore see
  the inputs of every pass: the driver runs the whole graph from the embeddings (the layers below are already quantized),
  dumps a core weight on every use (the nodes of the later passes are named after the cache slot, which is mapped back to
  the physical layer), and stops the graph when the stage has all $`P`$ visits. A group stage treats the visits as more
  samples. The layers outside the core run once. Layers of the cache slots are placed on the devices of the layers whose
  weights they use, so `-ts` splits the physical layers.
- **Attention residuals over blocks (Inkling 2).** A layer reads a learned mix of the inputs of the block starts
  (layers $`0, b, 2b, \dots`$, $`b`$ = `attn_res_block_size`) and of its own stream. The state between layers is therefore
  the stream plus those inputs: the driver keeps the streams entering the block starts and the cut graph takes them in
  nodes `optiq_blk<j>` next to `optiq_in`.
- **Per-layer inputs** (the embedding path of the small Gemma 4 models) are built from the embeddings, not from the
  carried stream; the cut injects after them.

### Adding an architecture

1. Its graph builder in `src/models`: include `optiq-cut.h`, `inpL = cut.enter(ctx0, inpL)` after the embedding, loop
   `for (int il = cut.first; il < cut.end(n_layer); ++il)`, `if (cut.leave(gf, res, inpL)) return;` after the loop.
   Note the cb name of the stream that leaves a layer.
2. `tools/optiq/arch/<name>/arch.cpp`: the table above (list the weights per stage in the order the graph reads them).
3. Add it to `arch/registry.cpp`.

## Engine implementation

`tools/optiq/stage/optiq-engine.cu`, driven by `optiq-stage.cpp`.

- **One block per row** for the descent. Rows of 512, 1024, 2048 and 4096 weights use the register kernel `k_k2_reg`:
  a thread owns groups of four consecutive weights (`float4` loads of $`G`$, $`G_{jj}`$, $`G_{bb}`$), keeps $`g`$, the
  effective step $`d(\ell - o_s)`$ and $`w_q = G_{jj}(q - o_q)`$ in registers and the four codes of a group in one 32-bit
  register; $`G_{ii}`$ and the block sums of $`G_{jj}`$ are in shared memory. All indices are 32-bit. Other widths use the
  plain kernel `k_k2_descent`. A move is evaluated with warp shuffles and ping-pong shared slots, so a tier-1 move
  needs few barriers.
- **Tier 2 without a matrix-vector product.** For a multiplier $`\ell_j`$ both $`u^{\top}g`$ and $`u^{\top}G_{jj}u`$ reduce
  to segmented sums over the sub-block of $`(q-o_q)\,g`$ and $`(q-o_q)\,w_q`$; for $`m_j`$ to $`\sum g`$ and the sum of the
  entries of $`G_{jj}`$. Tier 3 reads $`w_d = G_{bb}u_d`$ and $`w_m = G_{bb}u_m`$, which the moves maintain incrementally;
  for rows of 512 weights the vectors $`z = G_{:,b}u`$ are kept in shared memory, so an fp16 move updates $`g`$ with one
  vector instead of 256 rows of $`G`$.
- **Host.** Every worker thread has its own default stream (`--default-stream per-thread`), cuBLAS handle and cached
  device state; memory comes from the stream-ordered pool (`cudaMallocAsync`, no device-wide synchronisation on
  free). Four workers per device keep both the CPU (starting points) and the GPU (descent) busy.
  The gate and up tensors of one expert share one upload of $`A`$ and one Gram matrix.
- **Stage 8** shards the rows of the group (`OPTIQ_SHARDS`), and the host side of each member (gather, imatrix start,
  its error) runs six members ahead of the device.
- **Gram matrices** are built with cuBLAS SGEMM in fp32 with the $`1/T_O`$ normalisation (shrunk as described next for slices with $`T < n`$); reductions that feed the
  saddle points use two-float compensated sums.
- **Shrinkage of $`G`$ for slices that few tokens reach.** With $`T < n`$ tokens $`G`$ has rank at most $`T`$: $`\kappa_2`$ is blind to
  the directions outside the span of the tokens, and a move along one of them costs nothing (an fp16 scale can run
  away to a value that is exact on the sample and meaningless elsewhere). For such slices $`G`$ is replaced by
  $`G_{\mathrm{eff}} = (1-\rho)\,G + \rho\,\mathrm{diag}(G)`$ with the Ledoit-Wolf intensity $`\rho`$ of the estimator of
  $`S = (c \circ A)^{\top}(c \circ A)/T`$ (the summed sampling variances of its off-diagonal entries over their squared
  size; $`\rho = 1`$ for one token), a closed form without tuned constants. Slices with $`T \ge n`$ keep the exact $`G`$.

## Performance

Hardware: one server with 2 x RTX 4080 (sm_89), CUDA 12.4. Model: Qwen4-35B-A3B bf16. Sample set: 61 440 tokens
(120 sequences of 512), q4_K, layers 0 and 1.

| what | time |
|---|---|
| stage 8, down experts + shared expert, 2 sweeps, one GPU | 7.4 s ($`\kappa_2`$ 9.63e-7 / 7.40e-7 after the sweeps) |
| stage 7, gate and up of all experts, standalone | 12.7 s ($`\kappa_2`$ 6.8174e-5 / 6.4097e-5) |
| stage 7 inside `optiq-layer` (weights and plain starts prefetched) | 5.3 s |
| capture, 8 stages of one layer | about 10 s |
| layer 0, all 8 stages, 2 GPUs | 32.1 s |
| layer 1 (includes the PLE layer), 2 GPUs | 48.6 s |

What the speed rests on:

1. The error of the output group stays on the device for the whole stage; members are swapped in and out there, and row
   copies are one masked kernel. Device memory comes from a pool and every worker has its own stream.
2. The capture builds the PLE embedding gather (a 20 GB table) only when the PLE layer is inside `QS_START..QS_STOP`.
3. Four workers per device keep the CPU (starting points) and the GPU (descent) busy together.
4. The weights and their plain quantization depend on nothing the capture produces, so a background thread prepares
   them for the next layer while this one runs.
5. The register kernel, 32-bit indices, `float4` loads and the maintained vectors $`w_d, w_m, w_q`$ and $`z`$ (see
   [Engine implementation](#engine-implementation)).

Where the time goes: in stage 7 about three quarters of the descent time is the update of $`g`$ by rows of $`G`$, and the
wall time is bound by the CPU side, the two starting quantizations per slice. Several sequences per decode (`--ol-par`)
give the same $`\kappa_2`$ and the same time as one.

Quantization types on the same dump (stage 4, `ssm_out`, 2048 rows): mean $`\kappa_2`$ falls monotonically with the width,

| type | q2_K | q3_K | q4_K | q5_K | q6_K |
|---|---|---|---|---|---|
| $`\kappa_2`$ | 1.64e-3 | 4.38e-4 | 1.14e-4 | 2.84e-5 | 7.27e-6 |
| broken rows at the start, at the end | 1214, 153 | 151, 3 | 0, 0 | 0, 0 | 0, 0 |

q2_K and q3_K are heavier: more broken rows and longer descents (stage 7 of layer 0 took about 40 s for q2_K against
about 11 s for q4_K in the same driver).

## Supported formats

| type | sub-block $`S`$ | code $`q`$ | $`o_q`$ | multiplier $`\ell`$ (offset $`o_s`$) | min multiplier $`m`$ | $`d_{\min}`$ |
|---|---|---|---|---|---|---|
| Q2_K | 16 | 0..3 | 0 | 0..15 (0) | 0..15 | yes |
| Q3_K | 16 | 0..7 | 4 | 0..63 (32) | none | no |
| Q4_K | 32 | 0..15 | 0 | 0..63 (0) | 0..63 | yes |
| Q5_K | 32 | 0..31 | 0 | 0..63 (0) | 0..63 | yes |
| Q6_K | 16 | 0..63 | 32 | 0..255 (128) | none | no |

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

The IQ types are **not** supported: there a code is an index into a codebook, so "$`q \pm 1`$" is not a defined move and
a different move set would be needed. `optiq-fmt-test` checks the layouts against ggml: for each type it quantizes
random rows with ggml, unpacks and repacks them (bytes must come back unchanged) and rebuilds the weights from the
fields with the formula above (they must equal ggml's dequantization).

## Build and usage

```
./build.sh              # CUDA for the native GPU plus CPU
ARCH=89 ./build.sh      # CUDA for a given compute capability
CUDA=0 ./build.sh       # CPU only (the engine and optiq-layer need CUDA)
```

Needs cmake, a C++17 compiler and the CUDA toolkit (and Python with the `gguf-py` of this tree for the recipe helper).
Binaries land in `build/bin`: `llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-gguf-split`, `optiq-layer`,
`optiq-stage`, `optiq-fmt-test`. To rebuild only what OptiQ needs:
`cmake --build build -j --target llama-quantize optiq-layer optiq-stage llama-perplexity`. Models are passed as files
(`-hf` downloads are disabled).

### Step by step

The whole way from nothing to a GGUF that is measured against the stock one. The example is LFM2.5-350M-Base (a small
model: the search takes about a minute on one GPU); for another model change the names and the number of the last layer.

**Step 0. Build** (once).

```
git clone https://github.com/srose69/optiq && cd optiq
./build.sh
export PATH=$PWD/build/bin:$PATH        # llama-quantize, optiq-layer, llama-perplexity ... from here on
```

**Step 1. The model as a bf16 GGUF.** Download one or convert one:

```
hf download unsloth/LFM2.5-8B-A1B-GGUF LFM2.5-8B-A1B-BF16.gguf --local-dir models      # a ready bf16 GGUF
python convert_hf_to_gguf.py /path/to/hf-model --outtype bf16 --outfile models/model-bf16.gguf    # or your own
```

Check that the architecture is one OptiQ knows (the list is in [Architectures](#architectures)):

```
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

```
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

```
optiq-layer -m models/model-bf16.gguf -f pansophia.txt -c 512 -ngl 99 \
    --ol-model models/model-bf16.gguf --ol-recipe recipe.yaml
```

All layers of the model are searched and the result goes to the directory `rows/` (`--ol-from`, `--ol-to` and `--ol-out`
change that, you do not need them). A model in several files gets every file as `-m` (the first) and as a separate
`--ol-model`. `CUDA_VISIBLE_DEVICES=0` keeps it on one card (otherwise all cards are used). You see one line per tensor
(`blk.3.ffn_up.weight rows ... mean kappa2 ...`) and `layer N done in ... s` per layer. The result is in `rows/`: one
`<tensor>.q` per searched tensor and `rows/optiq.yaml`, the recipe of what was actually searched. A model can be searched in parts:
the runs into the same `rows/` (`--ol-from 0 --ol-to 19`, then `--ol-from 20 --ol-to 39`) are merged in `rows/optiq.yaml`.

**Step 5. The GGUF.** The same `llama-quantize` as in step 3a, with the recipe and the rows:

```
llama-quantize --recipe recipe.yaml --optiq-dir rows models/model-bf16.gguf model-optiq Q4_K_M
#  -> model-optiq-Q4_K_M.gguf   (the format is added to the name; with --keep-split: model-optiq-Q4_K_M-00001-of-0000N.gguf)
```

It prints `OptiQ rows (q4_K)` on every tensor that took the rows from step 4, the others are quantized by ggml. Every
option of `llama-quantize` works (`--imatrix`, `--tensor-type`, `--keep-split`, `--override-kv`, ...).

**Step 6. Measure it** against the bf16 model, the stock file next to it:

```
W=pansophia-heldout.txt
llama-perplexity -m models/model-bf16.gguf -f $W -c 512 -ngl 99 --chunks 20 --kl-divergence-base base.kld
llama-perplexity -m model-optiq-Q4_K_M.gguf -f $W -c 512 -ngl 99 --chunks 20 --kl-divergence-base base.kld --kl-divergence
llama-perplexity -m stock-Q4_K_M.gguf       -f $W -c 512 -ngl 99 --chunks 20 --kl-divergence-base base.kld --kl-divergence
```

Look at `Mean KLD`, `99.9% KLD`, `RMS Δp` and `Same top p` at the end of the last two runs (lower KLD is closer to bf16).
A quantized layer range can also be measured without a GGUF, see *Evaluating the result* below.

The sections below describe every option and the details of each step.

**Whole model, layer by layer**

```
optiq-layer -m model-bf16-00001-of-00003.gguf -f pansophia.txt -c 512 -ngl 99 \
    --ol-model model-bf16-00001-of-00003.gguf --ol-model model-bf16-00002-of-00003.gguf --ol-model model-bf16-00003-of-00003.gguf \
    --ol-chunks 100 --ol-type q4_K
```

`-m` loads the model for the forward passes; `--ol-model` lists every shard again for the weight reader of the engine.
`--ol-from` and `--ol-to` are the first and the last layer (default: the whole model), `--ol-out` the directory of the
results (default `rows`). `--ol-type` is the type of the run (q2_K ... q6_K and q4_0, q4_1, q5_0, q5_1, q8_0; default q4_K); `--ol-recipe` gives a
type per tensor instead (below). `--ol-par N` decodes N sequences per batch (default 4), `--ol-seed` the random sample
set, `--ol-device` one GPU (default all; `CUDA_VISIBLE_DEVICES=0` keeps a small model on one card). `--ol-no-quant --ol-dir dir` only captures the stage inputs to `dir/L<layer>.s<stage>/` for analysis.

**One stage from dumped inputs**

```
optiq-stage --model shard1.gguf --model shard2.gguf --layer 0 --dump /dev/shm/ol/L0.s7/ad. --out out --stage 7 --qtype q4_K
optiq-stage --model ... --layer 0 --out out --baseline plain|imat [--imatrix imatrix.gguf]    # ggml's own quantization
```

**Environment**

| variable | effect |
|---|---|
| `OPTIQ_DEVICES` | use at most this many GPUs |
| `OPTIQ_WORKERS` | worker threads per device for experts (default 4) |
| `OPTIQ_SHARDS` | row shards per device for stage 8 (default 2) |
| `OPTIQ_ROWS` | debug: only the first rows of non-expert tensors |
| `OPTIQ_MAXMOVES` | cap on moves per row in one descent pass |
| `OPTIQ_VERBOSE` | per-slice and per-pass engine log |
| `OPTIQ_CHECK` | verify the output group against the engine's $`\kappa_2`$ |
| `OPTIQ_PROFILE` | host-side phase times (capture, worker phases) |
| `OPTIQ_PROF` | in-kernel `clock64` split of a move: tier 1, 2, 3, apply |
| `OPTIQ_PLAIN_KERNEL` | use the plain descent kernel instead of the register kernel |
| `OPTIQ_SHRINK` | `always` shrinks $`G`$ of every slice, `never` (any other value) never does; default: only when $`T < n`$ |
| `OPTIQ_SWAP_DIR`, `OPTIQ_SWAP_TYPE` | `llama-perplexity` only: replace tensors by `<dir>/<tensor>.q` rows of this type |
| `QS_START`, `QS_STOP` | graph layer range (qwen4exp), set by the tools |

**A quantized GGUF, like the vanilla one.** `llama-quantize` writes the file (also in shards, with `--keep-split`) and
OptiQ supplies the rows of the tensors it searched; everything else goes through the vanilla rules, so every option of
`llama-quantize` (the ftype mixes, `--tensor-type`, `--tensor-type-file`, `--imatrix`, `--target-bpw`, ...) works as before.
The types of the tensors come from a **recipe**, a YAML file. The recipe of a stock file that is already quantized
(unsloth's `UD-*`, for example) is read off the file by `python tools/optiq/recipe/gguf-to-recipe.py <file> > recipe.yaml`,
where the file is a path or `hf://<owner>/<repo>/<file>.gguf` (the header only is fetched, by range requests; `HF_TOKEN` for a
private repository), and OptiQ then quantizes with exactly its types:

```
# 1. the recipe the vanilla rules give (a dry run); edit it if you like
llama-quantize --dry-run --recipe-out recipe.yaml [options] model-bf16.gguf Q4_K_M
# 2. OptiQ searches the tensors of the recipe that are marked method: optiq (K types and q4_0 ... q8_0)
optiq-layer -m model-bf16.gguf -f pansophia.txt -c 512 -ngl 99 --ol-model model-bf16.gguf --ol-recipe recipe.yaml
# 3. the GGUF: the rows of OptiQ where there are any, the vanilla quantization elsewhere (same options as in 1)
llama-quantize --optiq-dir rows [options] model-bf16.gguf model-Q4_K_M.gguf Q4_K_M
```

```
version: 1
default_type: q4_K
tensors:                      # first match is by exact name
  - {name: blk.0.attn_q.weight, type: q5_K, method: optiq}
  - {name: blk.0.ffn_down.weight, type: q6_K, method: optiq, shape: 9216x2560}
  - {name: blk.0.ffn_up.weight, type: iq3_xxs, method: plain}    # ggml quantization (with the imatrix)
  - {name: output_norm.weight, type: f32, method: keep}
```

`method` is `optiq` (the OptiQ search), `plain` (ggml) or `keep`; without it a K type or q4_0 ... q8_0 is `optiq`, any other
type `plain`. `llama-quantize --recipe recipe.yaml` reads the same file as per-tensor type overrides (`--tensor-type` on the
command line wins), and `--recipe-out` writes it, also from a real run. `optiq-layer` writes the recipe of what it
quantized to `rows/optiq.yaml`, which `llama-quantize --optiq-dir` takes as authoritative for those tensors. A tensor that
OptiQ does not search (the embeddings, the output head, the routers, the MTP block) is quantized by the vanilla path.
The size of the file equals that of the vanilla quantization with the same recipe.

**Name and metadata of the export.** The name of the file ends with its format, which is where the Hugging Face parser
looks for it: whatever output name is given gets `-<FTYPE>` (if it does not end with it already, or with a format label of
its own such as `Q4_K_XL`) and `.gguf`, so `model-optiq-mixed` becomes `model-optiq-mixed-Q4_K_M.gguf` and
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

**Evaluating the result.** The `.q` files can be put into the loaded model by `llama-perplexity`, so perplexity and KL
divergence of the quantized layers are measured without assembling a GGUF:

```
OPTIQ_SWAP_DIR=rows OPTIQ_SWAP_TYPE=q4_K llama-perplexity -m model-bf16.gguf -f pansophia-heldout.txt -c 512 -ngl 99 \
    --chunks 200 --kl-divergence-base base.kld --kl-divergence
```

Every tensor with a file `<OPTIQ_SWAP_DIR>/<tensor>.q` is replaced in place (the file size must match the type
`OPTIQ_SWAP_TYPE`, default `q4_K`); all other tensors stay bf16, so a partial run (`--ol-from` / `--ol-to`) can be
evaluated layer range by layer range.

**The usual llama.cpp pipeline** is still here and unchanged:

```
python convert_hf_to_gguf.py /path/to/hf-model --outtype bf16 --outfile model-bf16.gguf
llama-imatrix -m model-bf16.gguf -f calib.txt -c 1024 -ngl 99 --no-ppl -o imatrix.gguf
llama-quantize --dry-run --imatrix imatrix.gguf --tensor-type-file recipe.txt model-bf16.gguf out.gguf IQ3_XXS
llama-perplexity -m model-bf16.gguf -f pansophia-heldout.txt -c 512 -ngl 99 --chunks 200 --kl-divergence-base base.kld
llama-perplexity -m out.gguf        -f pansophia-heldout.txt -c 512 -ngl 99 --chunks 200 --kl-divergence-base base.kld --kl-divergence
```

`--tensor-type` patterns are regexes; the first match wins.

## Repository layout

| path | contents |
|---|---|
| `ggml/`, `src/`, `common/`, `vendor/`, … | trimmed llama.cpp: ggml (core, CPU, CUDA), libllama, common, vendor; `quantize`, `imatrix`, `perplexity`, `gguf-split` |
| `tools/optiq/stage` | `optiq-engine.cu` (the GPU search), `optiq-fmt.h` (K-quant block layouts), `optiq-stage.cpp` (per-stage driver, output groups, prefetch), `optiq-fmt-test` |
| `tools/optiq/layer` | `optiq-layer`: capture, stage order, carried stream, swap into the model |
| `tools/optiq/recipe` | `recipe-yaml.h`: the YAML recipe, read by `llama-quantize` and `optiq-layer`; `gguf-to-recipe.py`: the recipe of an already quantized GGUF |
| `recipes` | sample recipes (the stock `Q4_K_M` of two LFM models, the exact `UD-Q4_K_XL` of LFM2.5-8B-A1B) |
| `tools/optiq/arch` | one folder per architecture (`qwen4exp`, `qwen35`, `nemotron_h`, `lfm`, `gemma4`) with its stage table and graph nodes; `registry.cpp` lists them |
| `tools/optiq/layer-sweep`, `layer-sens`, `err-dump`, `act-stats` | analysis: per-layer type selection with a carried stream, KLD sensitivity of a layer to output noise, element-wise error dumps, activation statistics |

`optiq-layer` cuts the graph with `QS_START` / `QS_STOP` through `src/models/optiq-cut.h`, wired into the graph builders
of the architectures above; `layer-sweep`, `layer-sens` and `err-dump` use the cut of `qwen4exp` only. With the variables
unset every tool runs the full graph.

## Changes against upstream llama.cpp

- `src/models/optiq-cut.h` and the graph builders `qwen35`, `qwen35moe`, `nemotron-h`, `gemma4`: the `QS_START` /
  `QS_STOP` layer cut. `qwen4exp.cpp` has its own cut; its PLE embedding is built only if the PLE layer is in the range.
- `src/llama-quant.cpp`, `tools/quantize`, `include/llama.h`: `--recipe`, `--recipe-out` and `--optiq-dir` of `llama-quantize`
  (recipe in YAML, the recipe of a dry run or a real run, the rows of OptiQ taken as they are; the shards of `--keep-split`
  and everything else are the vanilla code). `ggml/src/gguf.cpp` gets `gguf_set_tensor_ne0` and `llama-model-loader.cpp` accepts rows padded to whole blocks.
- `src/llama-context.cpp`: a graph that an eval callback stopped on purpose (`GGML_STATUS_ABORTED`) is no longer logged as an
  error or a warning.
- `src/llama-model.cpp`, `src/llama-model.h`: the cache slots of a looped model (`layer_of_weights`,
  `n_layers_with_weights`) belong to the device of the layer whose weights they use; without it Flash Attention is
  switched off and the whole model lands on the first device.
- `src/llama-graph.cpp`: `set_input` skips inputs that the cut graph does not allocate; `build_lora_mm` and
  `build_lora_mm_id` pad the activation with zeros when the weight is wider (rows padded to whole quantization blocks).
- `ggml/src/ggml-backend.cpp`: `ggml_backend_tensor_set` on an unallocated tensor is a no-op instead of an assert; an
  eval callback that returns `false` after a node was computed aborts the rest of the graph with
  `GGML_STATUS_ABORTED` (upstream only skips the remaining nodes of the split).

These relax checks for the analysis tools and are not meant for upstream.

## Verification

- Layouts of all five K-types against ggml (`optiq-fmt-test`): byte-exact unpack and repack, rebuilt weights equal to ggml's dequantization.
- Output group against the engine (`OPTIQ_CHECK=1`): relative difference of $`\kappa_2`$ about $`10^{-14}`$.
- Batched decode (`--ol-par 4`) against one sequence per decode: $`\kappa_2`$ of layer 1 equal to about $`10^{-3}`$.
- Stage results unchanged to the digits quoted above after every speed change.
- Every architecture runs through the layer driver end to end on a real model, all stages in graph order, and the rows
  load back into `llama-perplexity` through `OPTIQ_SWAP_DIR`: Qwen3.8 (layer 0), Qwen3.5-4B and 9B (layers 0-3),
  Qwen3.5-35B-A3B (0-3), Nemotron 3 Nano 4B with padded rows (0-5), Nemotron 3.5 Lightning 30B-A3B (0-4), Gemma 4 E2B with
  shared KV (13-17), Gemma 4 26B-A4B (0-2) and Inkling 2 Mini, a looped model (5-8). The LFM models were run whole,
  all layers, with the export.

Upstream llama.cpp is MIT licensed (`LICENSE`); the OptiQ code follows it.
