#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CbCudaEngine CbCudaEngine;

/* Create engine from a CBW1 binary weights file.
 * max_batch: maximum batch size supported by pre-allocated scratch buffers.
 * use_cuda_graphs: if non-zero, capture and replay per-batch CUDA Graphs. */
CbCudaEngine* cb_cuda_create(const char* weights_path, int max_batch, int use_cuda_graphs);

/* Release all GPU and host resources. */
void cb_cuda_destroy(CbCudaEngine* eng);

/* Synchronous host-memory inference.
 * h_boards_nchw: (batch, 139, 8, 10) float32.
 * h_policy:      (batch, 7000) float32 raw logits (may be NULL).
 * h_wdl:         (batch, 3) float32 raw WDL logits (may be NULL).
 * h_mlh:         (batch,) float32 raw MLH logits (may be NULL).
 * h_value_err:   (batch,) float32 raw value_err logits (may be NULL).
 * Returns 0 on success, non-zero on error (check cb_cuda_last_error). */
int cb_cuda_infer_f32(
    CbCudaEngine* eng,
    int batch,
    const float* h_boards_nchw,
    float* h_policy,
    float* h_wdl,
    float* h_mlh,
    float* h_value_err
);

/* Device-memory inference (zero host copies).
 * d_boards_f16: (batch, 139, 8, 10) FP16 device pointer.
 * Output pointers are FP32 device pointers (may be NULL except needed outputs).
 * cuda_stream: cudaStream_t cast to void* (NULL runs on default stream 0). */
int cb_cuda_infer_device_f16(
    CbCudaEngine* eng,
    int batch,
    const void* d_boards_f16,
    float* d_policy,
    float* d_wdl,
    float* d_mlh,
    float* d_value_err,
    void* cuda_stream
);

/* Same as cb_cuda_infer_device_f16 with optional d_q_move (batch, 7000) output. */
int cb_cuda_infer_device_f16_q(
    CbCudaEngine* eng,
    int batch,
    const void* d_boards_f16,
    float* d_policy,
    float* d_wdl,
    float* d_mlh,
    float* d_value_err,
    float* d_q_move,
    void* cuda_stream
);

/* Query last error message (never NULL). */
const char* cb_cuda_last_error(const CbCudaEngine* eng);

/* Reload CBW1 weights in-place into existing device buffers (preserves CUDA graphs & plans).
 * Returns 0 on success, non-zero on error (check cb_cuda_last_error). */
int cb_cuda_reload_weights(CbCudaEngine* eng, const char* weights_path);

#ifdef __cplusplus
}
#endif
