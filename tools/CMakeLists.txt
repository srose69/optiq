# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# tools: quantization, imatrix, perplexity and KL divergence, gguf split/merge, and the OptiQ analysis tools

add_subdirectory(gguf-split)
add_subdirectory(imatrix)
add_subdirectory(perplexity)
add_subdirectory(quantize)
add_subdirectory(optiq)
