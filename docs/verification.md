<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# Verification

- Layouts of all supported K, legacy, IQ, MXFP4 and ternary (TQ1_0, TQ2_0: random trits packed and unpacked) types against ggml (`optiq-fmt-test`): byte-exact unpack and repack, rebuilt weights equal to ggml's dequantization.
- Output group against the engine (`OPTIQ_CHECK=1`): $`\kappa_2`$ recomputed from the group buffer after every member.
- Batched decode (`--ol-par 4`) against one sequence per decode: the same $`\kappa_2`$ of a layer.
- Real-model checks: the following models and layer ranges. Rows were loaded back into `llama-perplexity` through `OPTIQ_SWAP_DIR`: Qwen3 0.6B (layer 0), Qwen3.8 (layer 0), Qwen3.5-4B and 9B (layers 0-3),
  Qwen3.5-35B-A3B (0-3), Nemotron 3 Nano 4B with padded rows (0-5), Nemotron 3.5 Lightning 30B-A3B (0-4), Gemma 4 E2B with
  shared KV (13-17), Gemma 4 26B-A4B (0-2) and Inkling 2 Mini, a looped model (5-8). The LFM models were run whole,
  all layers, with the export.
- `optiq-quality`: bf16 against its own reference is the floor of the measurement; no token changes at a position with LDD below 1; the reference made of the states and the output matrix gives the same TV as the logits it replaces; the answer of the reference ends at its end token, and every prompt weighs one.
- Native Windows (VS 2022 MSVC + CUDA 13.3, RTX PRO 4500 `sm_120a`): all 18 `ctest` targets and all 6 extra `optiq-storage-test` modes (`disk`, `pool`, `pressure`, `stress`, `ceiling`, `evict`) pass; `optiq-stage` on the same captured Layer 0 activation dumps of Qwen4-35B-A3B (`q3_K`) produced byte-identical SHA-256 `.q` outputs vs Linux across all 10 tensors (including both 115 MiB MoE expert banks `ffn_gate_exps` and `ffn_up_exps`). Full `optiq-layer` runs with random sequences use each platform's `std::shuffle` and therefore sample different permutations for the same `--seed`.
