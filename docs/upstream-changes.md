<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# Changes against upstream llama.cpp

- `src/models/optiq-cut.h` and the graph builders represented in the architecture registry: the `QS_START` /
  `QS_STOP` layer cut. `qwen4exp.cpp` has its own cut; its PLE embedding is built only if the PLE layer is in the range.
- `src/llama-kv-cache.cpp` and `src/llama-memory-recurrent.cpp` allocate state for the physical layers in the active cut.
- `src/llama-quant.cpp`, `tools/quantize`, `include/llama.h`: `--recipe`, `--recipe-out` and `--optiq-dir` of `llama-quantize`
  (recipes in YAML and raw OptiQ rows). OptiQ export applies same-type replacement rows and preserves already quantized
  tensors absent from the OptiQ manifest. `ggml/src/gguf.cpp` gets `gguf_set_tensor_ne0` and `llama-model-loader.cpp`
  accepts rows padded to whole blocks.
- `tools/imatrix/imatrix.cpp`: the sums of $`x^2`$ and $`x`$ per expert and channel are taken on the device that holds the input of the matmul (`IMATRIX_CPU=1`: the host path).
- `tools/perplexity`: `OPTIQ_SWAP_DIR` and `OPTIQ_SWAP_TYPE` put rows of OptiQ into the loaded model (see *Evaluating the result* in [Build and usage](../README.md#build-and-usage)).
- `ggml/src/ggml-cuda/common.cuh`, `gated-delta-net-mma.cu`: the bf16 hi/lo split of an fp32 value (`ggml_cuda_bf16_split`, `ggml_cuda_bf16_split2`, `ggml_cuda_bf16_join`) is shared; the gated delta net kernel uses it in place of its own copies.
- `src/llama-context.cpp`: a graph that an eval callback stopped on purpose (`GGML_STATUS_ABORTED`) is no longer logged as an
  error or a warning.
- `src/llama-model.cpp`, `src/llama-model.h`: the cache slots of a looped model (`layer_of_weights`,
  `n_layers_with_weights`) belong to the device of the layer whose weights they use; without it Flash Attention is
  switched off and the whole model lands on the first device.
- `src/llama-hparams.h`, `src/llama-model.h`: `LLAMA_API` on the internal `llama_hparams` / `llama_model` accessors
  called by `optiq-layer` and `llama-layer-sweep`, so those tools link against shared `llama.dll` on Windows (`BUILD_SHARED_LIBS=ON`).
- `src/llama-graph.cpp`: `set_input` skips inputs that the cut graph does not allocate; `build_lora_mm` and
  `build_lora_mm_id` pad the activation with zeros when the weight is wider (rows padded to whole quantization blocks).
- `ggml/src/ggml-backend.cpp`: `ggml_backend_tensor_set` on an unallocated tensor is a no-op instead of an assert; an
  eval callback that returns `false` after a node was computed aborts the rest of the graph with
  `GGML_STATUS_ABORTED` (upstream only skips the remaining nodes of the split).

These relax checks for the analysis tools and are not meant for upstream.
