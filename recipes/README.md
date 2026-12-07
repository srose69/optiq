# Sample recipes

A recipe is the type and the method of every tensor, as YAML (format and use: *A quantized GGUF, like the vanilla one* in
the main README). Samples:

| file | what it is | how it was made |
|---|---|---|
| `LFM2.5-350M-Base-Q4_K_M.yaml` | the stock `Q4_K_M` recipe of LFM2.5-350M-Base | `llama-quantize --dry-run --recipe-out` |
| `LFM3-1.7B-Q4_K_M.yaml` | the stock `Q4_K_M` recipe of LFM3-1.7B | `llama-quantize --dry-run --recipe-out` |
| `LFM2.5-8B-A1B-UD-Q4_K_XL.yaml` | the exact recipe of the unsloth `UD-Q4_K_XL` file of LFM2.5-8B-A1B | `tools/optiq/recipe/gguf-to-recipe.py hf://unsloth/LFM2.5-8B-A1B-GGUF/LFM2.5-8B-A1B-UD-Q4_K_XL.gguf` (the header only, 8 MB) |

```
# search the tensors marked `method: optiq` and export a GGUF with this recipe
optiq-layer -m model-bf16.gguf -f pansophia.txt -c 512 -ngl 99 --ol-model model-bf16.gguf \
    --ol-recipe recipes/LFM2.5-8B-A1B-UD-Q4_K_XL.yaml
llama-quantize --recipe recipes/LFM2.5-8B-A1B-UD-Q4_K_XL.yaml --optiq-dir rows model-bf16.gguf model-optiq Q4_K_M
```

A recipe is read by tensor name, so it fits the model it was made from (the number of layers and the widths must match). `shape` is for the reader, the tools ignore it.
