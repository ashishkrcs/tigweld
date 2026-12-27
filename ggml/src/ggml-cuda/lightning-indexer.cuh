#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// the lists need memory for scores behind them
size_t ggml_cuda_lightning_indexer_get_alloc_size(const ggml_tensor * dst);
