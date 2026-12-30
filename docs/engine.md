<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# Engine implementation

`tools/optiq/stage/engine/*.cu`, driven by `driver/*.cpp` (the stage driver: weights, dumps, prefetch, starts, slices and the plain, group and gated-delta-product stages). `engine/common.cuh` lists what each file holds: `run.cu` (one engine
call), `group.cu` (output groups), `memory.cu` (device pool, cuBLAS), the kernels by topic (`descent.cu`, `grid.cu`, `tail.cu`, `objective.cu`,
`pull.cu`, `taps.cu`, `curvature.cu`, `router.cu` (the router that follows a writer: its fit on the device, with the logits of its input, the Gram matrix of it and its factor, and the offsets of the pull of the writer), `util.cu`) and `kernels.cuh` (the declarations of the kernels that are launched from another file).

<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

- **Block descent (default).** Each sub-block proposes its best sequence of local code and multiplier moves, or the format's codebook and sign moves.
  Super-block scales use their own line search. Both paths share the same forward evaluation and VJP. The curvature is stored only within each
  sub-block and super-block. The proposals for an unchanged row are reused when reducing the share of blocks after a rejection.
<!-- END mathematical exposition. -->

- **Host.** Every worker thread has its own default stream (`--default-stream per-thread`), cuBLAS handle and cached
  device state; memory comes from the stream-ordered pool (`cudaMallocAsync`, no device-wide synchronisation on
  free). The expert path defaults to four workers per device. The output-group path admits concurrent shards according
  to the available host and device memory.
  Compatible gate and up tensors of one expert share the upload of $`A`$ and the cached curvature blocks.
- **MoE group stages** give every GPU its share of the rows of the group (equal, or in proportion to the memory that fits; when it
  does not fit, more shards run one after another), so the input rows of an expert cross the PCIe bus once per pass: two
  passes build the group (its bf16 output, for the row sizes $`t_r`$, then the error of the starts), four with a reference (minus the
  vanilla output, then the pull clipped at $`t_r`$, then the adjoint product of the pull for every member, which leaves each member one
  vector of $`n`$ numbers a row and the buffer free again, then the error of the starts), and two sweeps search. The pull is not kept on the
  device. A row of a member leaves the block descent when its gains over the last two windows of 8 iterations put what it can still gain
  below the standard error of the sample (`run.cu`, the derivation is in the comment there and in the README).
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
  buffers that cannot fit use unlinked scratch mappings in `OPTIQ_OFFLOAD_DIR` (`mkstemp` + `unlink` + `mmap` on Linux;
  `CreateFileW(FILE_FLAG_DELETE_ON_CLOSE)` + `MapViewOfFile` on Windows). File space is reserved up front.
  Large freed blocks can be pooled and their full payload pages discarded (`MADV_DONTNEED` on Linux; `VirtualFree(..., MEM_DECOMMIT)`
  for `>= 64 KiB` `VirtualAlloc` blocks on Windows, where `trim_tail` decommits unused tail pages in place and is a no-op on file-backed and sub-64 KiB blocks).
- **Layer weights.** By default, layer weights stay on the host until the current graph needs them on a GPU. The cut
  also limits which layers allocate KV and recurrent state. Set `OPTIQ_RESIDENT=0` to use the usual llama placement.
- **Reserve.** When the memory that is really available falls below a
  reserve (`OPTIQ_RAM_RESERVE_MB`, default the larger of 8 GiB and a twelfth of the memory) the kernel evicts the code and the
  libraries of the process and everything stops, and a hypervisor or a container kills what exceeds its limit, so the reserve is
  never handed out, and the process as a whole stays under a ceiling (`OPTIQ_RAM_CEILING_MB`, default 80% of the memory the
  machine reports: a container shows no limit of the hypervisor above it, which can kill the machine at a footprint that the
  system calls available; on Windows, RSS uses `WorkingSetSize` and page residency uses `QueryWorkingSetEx.Valid`, both conservative
  relative to Linux `RssAnon + RssShmem` and `mincore`): a buffer that would use the reserve or the ceiling goes to a file, the input rows of an expert and the members of the MoE group are
  taken under a reservation (`OPTIQ_RAM_WAIT_S`, default 120, after which a waiting one goes on and says so; what is only
  prepared ahead is not taken when it does not fit), and a monitor thread gives the pool and the heap back whenever the
  available memory is below the reserve. If it stays below a quarter of the reserve for `OPTIQ_RAM_ABORT_S` seconds (default 30;
  0 turns it off) the run stops itself at the next batch, expert or member and says how to continue (`--ol-from` and
  `--ol-load-rows`): the rows of the finished layers are on disk, and a stop of the run costs one layer, a kill of the machine
  costs the run.
- **Allocator (Linux / glibc).** glibc keeps what a thread freed in the arena of that thread, and with a thread per member and blocks of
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

The two stages cost a multiple of the time, which is why it is off by default. The cost is in the model of the descent. A shared Gram times the mean square of $`\kappa`$ proposes moves that the
exact output refuses; the exact sub-block of the row, $`\sum_t c_t^2 \kappa_r(t)^2 a_t a_t^{\top} / T_O`$ made from the products of the pairs of inputs of a sub-block and one GEMM per sub-block,
does not, and keeping the super-blocks on the shared Gram loses nothing. The pairs are made with the token as the fast index. A folded (exact-Gram) search does not work for rows that have a factor: they have no Gram in common.
