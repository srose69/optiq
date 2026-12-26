<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# Engine implementation

`tools/optiq/stage/engine/*.cu`, driven by `optiq-stage.cpp`. `engine/common.cuh` lists what each file holds: `run.cu` (one engine
call), `group.cu` (output groups), `memory.cu` (device pool, cuBLAS), the kernels by topic (`descent.cu`, `grid.cu`, `tail.cu`, `objective.cu`,
`pull.cu`, `taps.cu`, `curvature.cu`, `util.cu`) and `kernels.cuh` (the declarations of the kernels that are launched from another file).

<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

- **Block descent (default).** Each sub-block proposes its best sequence of local code and multiplier moves, or the format's codebook and sign moves.
  Super-block scales use their own line search. Both paths share the same forward evaluation and VJP. The curvature is stored only within each
  sub-block and super-block. The proposals for an unchanged row are reused when reducing the share of blocks after a rejection.
- **One block per row in the sequential comparison path.** Non-grid rows of 512, 1024, 2048 and 4096 weights use `k_k2_reg` when its shared-memory request fits:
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
<!-- END mathematical exposition. -->

- **Host.** Every worker thread has its own default stream (`--default-stream per-thread`), cuBLAS handle and cached
  device state; memory comes from the stream-ordered pool (`cudaMallocAsync`, no device-wide synchronisation on
  free). The expert path defaults to four workers per device. The output-group path admits concurrent shards according
  to the available host and device memory.
  Compatible gate and up tensors of one expert share the upload of $`A`$ and the cached curvature blocks.
- **MoE group stages** give every GPU its share of the rows of the group (equal, or in proportion to the memory that fits; when it
  does not fit, more shards run one after another), so the input rows of an expert cross the PCIe bus once per pass: two
  passes build the group (its bf16 output, for the row sizes $`t_r`$, then the error of the starts) and two sweeps search.
  The host side of a member (gather on all cores, imatrix start, its error) runs `OPTIQ_AHEAD` members ahead of the device.
- **Curvature blocks** are built with cuBLAS SGEMM in fp32 with the $`1/T_O`$ normalisation; reductions that feed the
  saddle points use two-float compensated sums.
<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

- **Shrinkage for undersampled slices.** With $`T < n`$ tokens $`G`$ has rank at most $`T`$: $`\kappa_2`$ is blind to
  the directions outside the span of the tokens, and a move along one of them costs nothing (an fp16 scale can run
  away to a value that is exact on the sample and meaningless elsewhere). For such slices $`G`$ is replaced by
  $`G_{\mathrm{eff}} = (1-\rho)\,G + \rho\,\mathrm{diag}(G)`$ with the Ledoit-Wolf intensity $`\rho`$ of the estimator of
  $`S = (c \circ A)^{\top}(c \circ A)/T`$ (the summed sampling variances of its off-diagonal entries over their squared
  size; $`\rho = 1`$ for one token). VJP estimates the same intensity from token-space products or feature panels and keeps only their squared norms.
  The proposal gradient and curvature use the shrinkage; exact acceptance uses the actual output. By default slices with $`T \ge n`$ skip shrinkage.

<!-- END mathematical exposition. -->

## Memory and transfers

- **Budget.** The RAM budget `OPTIQ_RAM_MB` covers stage dumps, carried streams and pinned staging for the lifetime of
  its cached buffers. It defaults to 75% of the memory available at startup, subject to cgroup headroom. Eligible
  buffers that cannot fit use unlinked scratch mappings in `OPTIQ_OFFLOAD_DIR`. File space is reserved up front.
  Large freed blocks can be pooled and their full payload pages discarded with `MADV_DONTNEED`.
- **Layer weights.** By default, layer weights stay on the host until the current graph needs them on a GPU. The cut
  also limits which layers allocate KV and recurrent state. Set `OPTIQ_RESIDENT=0` to use the usual llama placement.
- **Reserve.** When the memory that is really available falls below a
  reserve (`OPTIQ_RAM_RESERVE_MB`, default the larger of 8 GiB and a twelfth of the memory) the kernel evicts the code and the
  libraries of the process and everything stops, and a hypervisor or a container kills what exceeds its limit, so the reserve is
  never handed out, and the process as a whole stays under a ceiling (`OPTIQ_RAM_CEILING_MB`, default 80% of the memory the
  machine reports: a container shows no limit of the hypervisor above it, which can kill the machine at a footprint that the
  system calls available): a buffer that would use the reserve or the ceiling goes to a file, the input rows of an expert and the members of the MoE group are
  taken under a reservation (`OPTIQ_RAM_WAIT_S`, default 120, after which a waiting one goes on and says so; what is only
  prepared ahead is not taken when it does not fit), and a monitor thread gives the pool and the heap back whenever the
  available memory is below the reserve. If it stays below a quarter of the reserve for `OPTIQ_RAM_ABORT_S` seconds (default 30;
  0 turns it off) the run stops itself at the next batch, expert or member and says how to continue (`--ol-from` and
  `--ol-load-rows`): the rows of the finished layers are on disk, and a stop of the run costs one layer, a kill of the machine
  costs the run.
- **Allocator.** glibc keeps what a thread freed in the arena of that thread, and with a thread per member and blocks of
  1-32 MiB the process grew by gigabytes per layer. A block of 1 MiB or more gets its own mapping (the threshold is fixed:
  glibc raises it to 32 MiB by itself), the arenas are few, and the heap is trimmed at the end of every stage
  (`OPTIQ_MALLOC_TUNE=0` leaves glibc as it is). The log has a `memory:` line at the start of every stage and layer: resident
  anonymous memory, the budget and its pooled part, what malloc holds and what it keeps free, what is available.
- **Carried stream.** In the pass that makes the stream of the next layer, a sequence of the stream that enters is freed as soon as
  its batch has been decoded, so the two streams are not both resident.
- **Sizing.** At width 8192, an FP32 carried stream uses 32 KiB per token and a single BF16 activation row uses
  16 KiB. Dense search inputs are normally narrowed after reference pairing and widened on the GPU. Use
  `OPTIQ_A16=0` to keep those inputs in FP32.
- **Capture.** The decoder copies a tensor into one of two pinned buffers and goes on; a writer thread moves it into the
  dump through a pool of copy workers (`OPTIQ_COPY_THREADS`), and the carried stream of the next batch is prepared on another
  thread while the GPU decodes. Only the decoder touches the llama context, and every accepted write is drained before the
  stage is quantized.
- **Transfers.** An activation matrix that does not fit the GPU next to the model is read in tiles through two slots (the
  next tile is copied while the previous one is used). One of 4 GiB or more is registered with the driver once per block and
  read in place by the DMA engine, at the rate of the PCIe link: no staging copy on the CPU, which both GPUs would share the
  memory bandwidth of the host for. The Gram matrix, the gradients and the tail objective still run over
  all tokens, and the error of a row keeps all of them.
- **Device memory.** The stream-ordered pool keeps at most `OPTIQ_POOL_KEEP_MB` of what was freed; the transfer slots of a
  thread live between calls (`cudaHostAlloc` and `cudaFree` synchronise the whole device); every temporary is released on
  the error paths. The engine takes one search workspace per GPU at a time, from what the GPU has free at that moment; a call
  that fails for want of device memory (it can be gone between the measurement and the request) is run again with half of the
  workspace, up to three times, which streams the matrix in tiles and batches the output rows finer. A group member
  can be retried if it has left the group error untouched or if its previous contribution was restored.

## The factor of a row after an activation (`optiq_factor`)

The output of a feed-forward block reads the hidden channel $`h_r = \mathrm{act}(g_r)\,u_r`$ (or $`\mathrm{act}(u_r)`$), so the error of a row of the gate or of
the up reaches it multiplied by $`\kappa_r(t) = \partial h_r / \partial z_r`$, and a row is scored on $`D_r(t) = c_t \kappa_r(t)\,(a_t \cdot e_r)`$. The engine makes
$`\kappa`$ itself from the pre-activations at the vanilla input ($`W(A - A_d)`$, half precision, $`R \times T`$ on the device); `engine/factor.cu`. It is in $`D`$,
in the adjoint (the gradient), in the pull to the vanilla output and in the tail. `OPTIQ_ACT_FACTOR=1` turns it on in the stage (the tables of the architectures
name the activations).

Measured (LFM2.5-350M, layer 0, 116736 tokens, GTX 1080): the output error of the block falls 1.3% (gate and up alone 3.7%), and their two stages take three times
as long, which is why it is off by default. The cost is in the model of the descent. A shared Gram times the mean square of $`\kappa`$ proposes moves that the
exact output refuses (a search that knows the factor got 119% of the error of one that ignores it on a relu$`^2`$ test); the exact sub-block of the row,
$`\sum_t c_t^2 \kappa_r(t)^2 a_t a_t^{\top} / T_O`$ made from the products of the pairs of inputs of a sub-block and one GEMM per sub-block, brings it to 53% (relu$`^2`$)
and 83% (silu), and keeping the super-blocks on the shared Gram loses nothing. Making the pairs with the token as the fast index was 14 times faster than the pair as
the fast index. A folded (exact-Gram) search does not work for rows that have a factor: they have no Gram in common.
