# OptiQ tools; layer-sweep, layer-sens, err-dump and optiq-layer need the QS_START / QS_STOP graph cut in
# src/models/qwen4exp.cpp and the unallocated-input guards in src/llama-graph.cpp and ggml/src/ggml-backend.cpp

add_subdirectory(act-stats)
add_subdirectory(err-dump)
add_subdirectory(layer-sens)
add_subdirectory(layer-sweep)
add_subdirectory(stage)
