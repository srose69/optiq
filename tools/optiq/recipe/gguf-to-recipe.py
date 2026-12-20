#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ivan K
# SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
# See the repository LICENSING.md for mathematical and third-party material.

"""The recipe of an existing quantized GGUF: the type of every tensor of the file, as the YAML that llama-quantize --recipe and
optiq-layer --ol-recipe read. Layer matrices (blk.*) in a supported search format use method optiq. Other quantized
tensors use plain, and f32, f16 and bf16 tensors use keep.

The file is a path, an URL, or a file of a Hugging Face repository as hf://<owner>/<repo>/<file>[@<revision>]. Only the
header of the file is read (the metadata and the tensor table, a few MB, by HTTP range requests), the weights are not
downloaded. A private repository takes the token from HF_TOKEN.

    python tools/optiq/recipe/gguf-to-recipe.py model-UD-Q4_K_XL.gguf > recipe.yaml
    python tools/optiq/recipe/gguf-to-recipe.py hf://unsloth/LFM2.5-8B-A1B-GGUF/LFM2.5-8B-A1B-UD-Q4_K_XL.gguf > recipe.yaml
"""
import os
import struct
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gguf-py"))
from gguf import GGMLQuantizationType  # noqa: E402

SEARCHED = {
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "MXFP4",
}
KEPT = {"F32", "F16", "BF16"}
CHUNK = 4 << 20

# metadata value types: size of a fixed-size one, 0 for string and array
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9


class Source:
    """sequential reader over a local file or an URL; an URL is fetched in chunks by range requests"""

    def __init__(self, where: str):
        self.url = None
        self.f = None
        self.pos = 0
        self.fetched = 0
        if where.startswith("hf://"):
            repo_file, _, rev = where[5:].partition("@")
            owner, repo, name = repo_file.split("/", 2)
            self.url = f"https://huggingface.co/{owner}/{repo}/resolve/{rev or 'main'}/{name}"
        elif where.startswith(("http://", "https://")):
            self.url = where
        else:
            self.f = open(where, "rb")
        self.base = 0
        self.buf = b""

    def _fetch(self, start: int, n: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + n - 1}"})
        token = os.environ.get("HF_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.fetched += len(data)
        return data

    def read(self, n: int) -> bytes:
        if self.f:
            self.pos += n
            return self.f.read(n)
        lo, hi = self.base, self.base + len(self.buf)
        if not (lo <= self.pos and self.pos + n <= hi):
            if lo <= self.pos <= hi:                  # the buffer goes on
                start = hi
            else:                                     # after a skip: a new buffer
                self.base, self.buf, start = self.pos, b"", self.pos
            need = self.pos + n - start
            data = self._fetch(start, max(need, CHUNK))
            if len(data) < need:
                raise EOFError("the file ends inside its header")
            self.buf += data
        out = self.buf[self.pos - self.base:self.pos - self.base + n]
        self.pos += n
        return out

    def skip(self, n: int) -> None:
        if self.f:
            self.f.seek(n, 1)
        self.pos += n

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        return self.read(self.u64()).decode("utf-8", "replace")


def skip_value(s: Source, vtype: int) -> None:
    if vtype in SCALAR:
        s.skip(SCALAR[vtype])
    elif vtype == STRING:
        s.skip(s.u64())
    elif vtype == ARRAY:
        etype, count = s.u32(), s.u64()
        if etype in SCALAR:
            s.skip(SCALAR[etype] * count)
        else:
            for _ in range(count):
                skip_value(s, etype)
    else:
        raise ValueError(f"unknown metadata value type {vtype}")


def read_tensors(where: str):
    """(name, type name, shape) of every tensor of a GGUF (version 2 or 3), read from its header only"""
    s = Source(where)
    if s.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = s.u32()
    if version < 2:
        raise ValueError(f"GGUF version {version} is not supported")
    n_tensors, n_kv = s.u64(), s.u64()
    for _ in range(n_kv):
        s.string()
        skip_value(s, s.u32())
    tensors = []
    for _ in range(n_tensors):
        name = s.string()
        shape = [s.u64() for _ in range(s.u32())]
        ty = GGMLQuantizationType(s.u32()).name
        s.u64()                                           # offset
        tensors.append((name, ty, shape))
    return tensors, s.fetched


def ggml_name(ty: str) -> str:
    """the name ggml gives a type (q4_K, q8_0, iq3_xxs, f32): lower case, the K of a K type upper case"""
    n = ty.lower()
    return n[:-2] + "_K" if n.endswith("_k") else n


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 1
    where = sys.argv[1]
    tensors, fetched = read_tensors(where)
    if fetched:
        print(f"read the header: {fetched / 1e6:.1f} MB fetched, {len(tensors)} tensors", file=sys.stderr)
    print("# OptiQ recipe: the type of every tensor of", where.rsplit("/", 1)[-1])
    print("version: 1")
    print("default_type: q4_K")
    print("tensors:")
    for name, ty, shape in tensors:
        if ty in KEPT:
            method = "keep"
        elif ty in SEARCHED and name.startswith("blk."):
            method = "optiq"
        else:
            method = "plain"
        print(f"  - {{name: {name}, type: {ggml_name(ty)}, method: {method}, shape: {'x'.join(str(d) for d in shape)}}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
