# SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
# Recipe regression checks added 2026-12-20. See the repository LICENSING.md.

"""Exercise OptiQ's two recipe generators on local GGUF fixtures, without a GPU.

Run from the OptiQ checkout with gguf-py dependencies installed. Supply
--quantize /path/to/llama-quantize to include the C++ dry run.
"""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import yaml


FORMATS = (
    "Q2_K Q3_K Q4_K Q5_K Q6_K Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 "
    "IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS MXFP4"
).split()


def finish(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def python_case(gguf, repo, tmp):
    # This file only exercises the tensor table. It is not an inference model.
    path = tmp / "formats.gguf"
    writer = gguf.GGUFWriter(path, "qwen3moe")
    expected = {
        f"blk.{i}.ffn_up_exps.weight": (name, "optiq")
        for i, name in enumerate(FORMATS)
    }
    expected.update({
        "output.weight": ("IQ4_XS", "plain"),
        "blk.0.attn_q.weight": ("IQ1_S", "plain"),
        "blk.0.attn_k.weight": ("BF16", "keep"),
    })
    for name, (kind, _) in expected.items():
        dtype = gguf.GGMLQuantizationType[kind]
        shape = (2, 4, 256) if "_exps" in name else (4, 256)
        raw = np.zeros(gguf.quant_shape_to_byte_shape(shape, dtype), dtype=np.uint8)
        writer.add_tensor(name, raw, raw_dtype=dtype)
    finish(writer)
    tool = repo / "tools/optiq/recipe/gguf-to-recipe.py"
    stdout = subprocess.check_output([sys.executable, str(tool), str(path)], text=True)
    return check("Python", yaml.safe_load(stdout), expected)


def cpp_case(gguf, quantize, tmp):
    # One small MoE block. Only metadata and target types matter in --dry-run.
    path = tmp / "moe-bf16.gguf"
    recipe = tmp / "moe.yaml"
    writer = gguf.GGUFWriter(path, "qwen3moe")
    writer.add_name("recipe-check")
    writer.add_context_length(512)
    writer.add_embedding_length(256)
    writer.add_block_count(1)
    writer.add_feed_forward_length(256)
    writer.add_expert_feed_forward_length(256)
    writer.add_head_count(4)
    writer.add_head_count_kv(4)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_expert_count(2)
    writer.add_expert_used_count(1)
    writer.add_tokenizer_model("none")
    writer.add_vocab_size(128)
    for name, shape in [
        ("token_embd", (128, 256)), ("output_norm", (256,)),
        ("output", (128, 256)), ("blk.0.attn_norm", (256,)),
        ("blk.0.attn_q_norm", (64,)), ("blk.0.attn_k_norm", (64,)),
        ("blk.0.ffn_norm", (256,)), ("blk.0.ffn_gate_inp", (2, 256)),
    ]:
        writer.add_tensor(name + ".weight", np.zeros(shape, dtype=np.float32))
    expected = {}
    for part in ("attn_q", "attn_k", "attn_v", "attn_output",
                 "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        expert = part.endswith("_exps")
        name = f"blk.0.{part}.weight"
        shape = (2, 256, 256) if expert else (256, 256)
        raw = np.zeros(gguf.quant_shape_to_byte_shape(shape, gguf.GGMLQuantizationType.BF16),
                       dtype=np.uint8)
        writer.add_tensor(name, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
        expected[name] = ("MXFP4" if expert else "Q8_0", "optiq")
    finish(writer)
    cmd = [str(quantize), "--dry-run", "--recipe-out", str(recipe), str(path), "MXFP4_MOE"]
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode:
        sys.stderr.write(run.stdout + run.stderr)
        run.check_returncode()
    return check("C++", yaml.safe_load(recipe.read_text(encoding="utf-8")), expected)


def check(label, recipe, expected):
    actual = {t["name"]: (t["type"], t["method"]) for t in recipe["tensors"]}
    errors = 0
    for name, (kind, method) in expected.items():
        target = (kind.lower().replace("_k", "_K"), method)
        if actual.get(name) != target:
            print(f"{label:6} {name:28} expected {target}, got {actual.get(name)}")
            errors += 1
    print(f"{label}: {len(expected) - errors}/{len(expected)} checks passed", flush=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--quantize", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "gguf-py"))
    import gguf
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        errors = python_case(gguf, repo, tmp)
        if args.quantize:
            errors += cpp_case(gguf, args.quantize.resolve(), tmp)
        else:
            print("C++ skipped. Supply --quantize to exercise llama-quantize.")
    return int(errors != 0)


if __name__ == "__main__":
    sys.exit(main())
