#include "capablanca_cuda.h"
#include "kernels.cuh"

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct TensorEntry {
    uint32_t dtype = 0; // 0=fp32, 1=fp16, 2=int32
    std::vector<uint32_t> shape;
    void* d_ptr = nullptr;
    size_t nbytes = 0;
};

struct CbwHeader {
    uint32_t version;
    uint32_t channels;
    uint32_t num_res_blocks;
    uint32_t num_transformer_blocks;
    uint32_t heads;
    uint32_t ffn_hidden;
    uint32_t smolgen_dim;
    uint32_t has_ray_scan;
    uint32_t has_mlh;
    uint32_t has_value_err;
    uint32_t num_tensors;
    uint32_t reserved;
};

struct GraphSlot {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool valid = false;
};

struct GemmPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;

    void destroy() {
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
        c_desc = b_desc = a_desc = nullptr;
        op_desc = nullptr;
        valid = false;
    }
};

struct ConvPlan {
    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnFilterDescriptor_t w_desc = nullptr;
    cudnnConvolutionDescriptor_t c_desc = nullptr;
    cudnnTensorDescriptor_t y_desc = nullptr;
    cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    size_t ws_bytes = 0;

    void destroy() {
        if (y_desc) cudnnDestroyTensorDescriptor(y_desc);
        if (c_desc) cudnnDestroyConvolutionDescriptor(c_desc);
        if (w_desc) cudnnDestroyFilterDescriptor(w_desc);
        if (x_desc) cudnnDestroyTensorDescriptor(x_desc);
        y_desc = x_desc = nullptr;
        w_desc = nullptr;
        c_desc = nullptr;
    }
};

struct GemmKey {
    int M, N, K;
    int batch;
    int64_t stride_a, stride_b, stride_c;
    int ldc;
    uintptr_t bias_ptr;
    uint8_t flags; // bit0: trans_a, bit1: trans_b, bit2: c_is_f32

    bool operator==(const GemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && batch == o.batch &&
               stride_a == o.stride_a && stride_b == o.stride_b && stride_c == o.stride_c &&
               ldc == o.ldc && bias_ptr == o.bias_ptr && flags == o.flags;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        size_t h = (size_t)k.M * 1315423911u;
        h ^= (size_t)k.N + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.K + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.batch + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.stride_c + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.bias_ptr + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)(k.flags | (k.ldc << 4)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

inline uint64_t conv_key(int B, int in_ch, int out_ch) {
    return ((uint64_t)B << 32) | ((uint64_t)in_ch << 16) | (uint64_t)out_ch;
}

} // namespace

struct CbCudaEngine {
    CbwHeader cfg{};
    int max_batch = 0;
    int v_ch = 32;
    int v_hid = 512;
    int n_rays = 0;
    int n_ray_blocks = 0;
    int ray_max_len = 10;
    int c_dir = 0;
    int c_kn = 0;
    bool use_cuda_graphs = false;
    bool force_safe_conv = false;
    bool has_opt_policy = false;
    bool has_q_head = false;
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    std::string last_error;

    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    cudnnHandle_t cudnn = nullptr;
    void* d_lt_ws = nullptr;
    size_t lt_ws_bytes = 32 * 1024 * 1024;

    std::unordered_map<std::string, TensorEntry> weights;
    std::unordered_map<GemmKey, GemmPlan, GemmKeyHash> gemm_plans;
    std::unordered_map<GemmKey, cublasLtMatmulAlgo_t, GemmKeyHash> best_algo_cache;
    std::unordered_map<uint64_t, ConvPlan> conv_plans;

    // Pre-allocated activation scratch buffers sized for max_batch
    __half* d_in_nhwc = nullptr;
    __half* d_x = nullptr;
    __half* d_tmp1 = nullptr;
    __half* d_tmp2 = nullptr;
    __half* d_se_pool = nullptr;
    __half* d_se_hid = nullptr;
    __half* d_se_out = nullptr;
    __half* d_ray_proj = nullptr;
    __half* d_ray_mix = nullptr;
    __half* d_norm = nullptr;
    __half* d_qkv = nullptr;
    __half* d_q_bh = nullptr;
    __half* d_k_bh = nullptr;
    __half* d_v_bh = nullptr;
    __half* d_attn_scores = nullptr;
    __half* d_attn_bh = nullptr;
    __half* d_sg_c = nullptr;
    __half* d_sg_d1 = nullptr;
    __half* d_sg_d2 = nullptr;
    __half* d_sg_out = nullptr;
    __half* d_attn_out = nullptr;
    __half* d_ffn_in = nullptr;
    __half* d_ffn_mid = nullptr;
    __half* d_pol_q = nullptr;
    __half* d_pol_k = nullptr;
    __half* d_pol_pq = nullptr;
    __half* d_pol_pk = nullptr;
    __half* d_val_c = nullptr;
    __half* d_val_nchw = nullptr;
    __half* d_val_h = nullptr;
    __half* d_val_out = nullptr;
    __half* d_mlh_c = nullptr;
    __half* d_mlh_nchw = nullptr;
    __half* d_mlh_h = nullptr;
    __half* d_mlh_out = nullptr;
    __half* d_verr_pool = nullptr;
    __half* d_verr_h = nullptr;
    __half* d_verr_out = nullptr;

    // Fixed device I/O buffers for host infer & CUDA Graph capture
    float* d_host_in = nullptr;
    float* d_policy = nullptr;
    float* d_wdl = nullptr;
    float* d_mlh = nullptr;
    float* d_value_err = nullptr;
    float* d_q_move = nullptr;

    std::unordered_map<int, GraphSlot> graphs;

    void set_err(const std::string& msg) { last_error = msg; }

    template <typename T>
    T* get_w(const std::string& name) const {
        auto it = weights.find(name);
        if (it == weights.end()) return nullptr;
        return reinterpret_cast<T*>(it->second.d_ptr);
    }

    bool alloc_buf(void** ptr, size_t bytes) {
        cudaError_t st = cudaMalloc(ptr, bytes);
        if (st != cudaSuccess) {
            set_err(std::string("cudaMalloc failed: ") + cudaGetErrorString(st));
            return false;
        }
        return true;
    }

    bool get_or_create_gemm_plan(
        int M, int N, int K,
        int batch, int64_t stride_a, int64_t stride_b, int64_t stride_c,
        int lda, int ldb, int ldc,
        int rows_a, int cols_a, int rows_b, int cols_b,
        cublasOperation_t trans_a, cublasOperation_t trans_b,
        const __half* bias, bool c_is_f32,
        const void* tune_a, const void* tune_b, void* tune_c, cudaStream_t s,
        GemmPlan** out_plan) {
        uint8_t flags = (trans_a == CUBLAS_OP_T ? 1 : 0) |
                        (trans_b == CUBLAS_OP_T ? 2 : 0) |
                        (c_is_f32 ? 4 : 0);
        GemmKey key{M, N, K, batch, stride_a, stride_b, stride_c, ldc,
                    reinterpret_cast<uintptr_t>(bias), flags};
        auto it = gemm_plans.find(key);
        if (it != gemm_plans.end()) {
            *out_plan = &it->second;
            return true;
        }

        GemmPlan plan;
        cublasLtMatmulPreference_t pref = nullptr;

        auto fail = [&](const char* msg) -> bool {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            plan.destroy();
            set_err(msg);
            return false;
        };

        cudaDataType_t scale_type = (compute_type == CUBLAS_COMPUTE_16F && !c_is_f32)
            ? CUDA_R_16F : CUDA_R_32F;
        cublasComputeType_t ct = c_is_f32 ? CUBLAS_COMPUTE_32F : compute_type;

        if (cublasLtMatmulDescCreate(&plan.op_desc, ct, scale_type) != CUBLAS_STATUS_SUCCESS) {
            return fail("cublasLtMatmulDescCreate failed");
        }
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        if (bias != nullptr) {
            cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        }

        cudaDataType_t c_type = c_is_f32 ? CUDA_R_32F : CUDA_R_16F;
        if (cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16F, rows_a, cols_a, lda) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16F, rows_b, cols_b, ldb) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.c_desc, c_type, M, N, ldc) != CUBLAS_STATUS_SUCCESS) {
            return fail("cublasLtMatrixLayoutCreate failed");
        }
        if (batch > 1) {
            cublasLtMatrixLayoutSetAttribute(plan.a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(plan.b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(plan.c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(plan.a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
            cublasLtMatrixLayoutSetAttribute(plan.b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
            cublasLtMatrixLayoutSetAttribute(plan.c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c));
        }

        GemmKey shape_key{M, N, K, batch, stride_a, stride_b, stride_c, ldc,
                          bias ? 1ULL : 0ULL, flags};
        auto it_best = best_algo_cache.find(shape_key);
        if (it_best != best_algo_cache.end()) {
            plan.algo = it_best->second;
            plan.valid = true;
            auto [ins_it, _] = gemm_plans.emplace(key, plan);
            *out_plan = &ins_it->second;
            return true;
        }

        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            return fail("cublasLtMatmulPreferenceCreate failed");
        }
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));

        const int kMaxHeur = 8;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur];
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(
                lt, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                pref, kMaxHeur, heurs, &returned) != CUBLAS_STATUS_SUCCESS || returned == 0) {
            return fail("cublasLtMatmulAlgoGetHeuristic found no algo");
        }
        cublasLtMatmulPreferenceDestroy(pref);
        pref = nullptr;

        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        bool can_tune = (returned > 1 && tune_a != nullptr && tune_b != nullptr && tune_c != nullptr &&
                         cudaStreamIsCapturing(s, &cap_st) == cudaSuccess &&
                         cap_st == cudaStreamCaptureStatusNone);

        cublasLtMatmulAlgo_t chosen = heurs[0].algo;
        if (can_tune) {
            float alpha_f = 1.0f, beta_f = 0.0f;
            __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
            bool use_h = (!c_is_f32 && compute_type == CUBLAS_COMPUTE_16F);
            const void* pa = use_h ? (const void*)&alpha_h : (const void*)&alpha_f;
            const void* pb = use_h ? (const void*)&beta_h : (const void*)&beta_f;

            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            float best_ms = 1e30f;
            for (int i = 0; i < returned; ++i) {
                if (heurs[i].state != CUBLAS_STATUS_SUCCESS || heurs[i].workspaceSize > lt_ws_bytes) {
                    continue;
                }
                cublasStatus_t st = cublasLtMatmul(
                    lt, plan.op_desc, pa, tune_a, plan.a_desc, tune_b, plan.b_desc, pb,
                    tune_c, plan.c_desc, tune_c, plan.c_desc,
                    &heurs[i].algo, d_lt_ws, lt_ws_bytes, s);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(ev0, s);
                bool ok = true;
                for (int r = 0; r < 3; ++r) {
                    st = cublasLtMatmul(
                        lt, plan.op_desc, pa, tune_a, plan.a_desc, tune_b, plan.b_desc, pb,
                        tune_c, plan.c_desc, tune_c, plan.c_desc,
                        &heurs[i].algo, d_lt_ws, lt_ws_bytes, s);
                    if (st != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
                }
                cudaEventRecord(ev1, s);
                cudaEventSynchronize(ev1);
                if (!ok) continue;
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    chosen = heurs[i].algo;
                }
            }
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
        }
        best_algo_cache.emplace(shape_key, chosen);
        plan.algo = chosen;
        plan.valid = true;

        auto [ins_it, _] = gemm_plans.emplace(key, plan);
        *out_plan = &ins_it->second;
        return true;
    }

    bool matmul_f16(
        int M, int N, int K,
        const __half* X, const __half* W, const __half* bias, __half* Y,
        cudaStream_t s) {
        GemmPlan* plan = nullptr;
        if (!get_or_create_gemm_plan(
                N, M, K, 1, 0, 0, 0,
                K, K, N,
                K, N, K, M,
                CUBLAS_OP_T, CUBLAS_OP_N, bias, false,
                W, X, Y, s, &plan)) {
            return false;
        }
        float alpha_f = 1.0f, beta_f = 0.0f;
        __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
        const void* pa = (compute_type == CUBLAS_COMPUTE_16F) ? (const void*)&alpha_h : (const void*)&alpha_f;
        const void* pb = (compute_type == CUBLAS_COMPUTE_16F) ? (const void*)&beta_h : (const void*)&beta_f;
        cublasStatus_t st = cublasLtMatmul(
            lt, plan->op_desc, pa,
            W, plan->a_desc, X, plan->b_desc, pb,
            Y, plan->c_desc, Y, plan->c_desc,
            &plan->algo, d_lt_ws, lt_ws_bytes, s);
        if (st != CUBLAS_STATUS_SUCCESS) {
            set_err("cublasLtMatmul failed");
            return false;
        }
        return true;
    }

    bool matmul_strided_batched(
        int m_cm, int n_cm, int k_cm,
        int batch,
        const __half* A, int rows_a, int cols_a, int lda, int64_t stride_a, cublasOperation_t trans_a,
        const __half* B, int rows_b, int cols_b, int ldb, int64_t stride_b, cublasOperation_t trans_b,
        void* C, int ldc, int64_t stride_c, bool c_is_f32,
        float alpha_f, cudaStream_t s, float beta_f = 0.0f) {
        GemmPlan* plan = nullptr;
        if (!get_or_create_gemm_plan(
                m_cm, n_cm, k_cm, batch, stride_a, stride_b, stride_c,
                lda, ldb, ldc,
                rows_a, cols_a, rows_b, cols_b,
                trans_a, trans_b, nullptr, c_is_f32,
                A, B, C, s, &plan)) {
            return false;
        }
        bool use_h = (!c_is_f32 && compute_type == CUBLAS_COMPUTE_16F);
        __half alpha_h = __float2half(alpha_f), beta_h = __float2half(beta_f);
        const void* pa = use_h ? (const void*)&alpha_h : (const void*)&alpha_f;
        const void* pb = use_h ? (const void*)&beta_h : (const void*)&beta_f;
        cublasStatus_t st = cublasLtMatmul(
            lt, plan->op_desc, pa,
            A, plan->a_desc, B, plan->b_desc, pb,
            C, plan->c_desc, C, plan->c_desc,
            &plan->algo, d_lt_ws, lt_ws_bytes, s);
        if (st != CUBLAS_STATUS_SUCCESS) {
            set_err("cublasLtMatmul strided batched failed");
            return false;
        }
        return true;
    }

    bool conv3x3_nhwc_f16(
        const __half* x, const __half* w, __half* y,
        int B, int in_ch, int out_ch, cudaStream_t s) {
        if (cudnnSetStream(cudnn, s) != CUDNN_STATUS_SUCCESS) {
            set_err("cudnnSetStream failed");
            return false;
        }
        uint64_t key = conv_key(B, in_ch, out_ch);
        auto it = conv_plans.find(key);
        if (it == conv_plans.end()) {
            ConvPlan cp;
            auto fail = [&](const char* msg) -> bool {
                cp.destroy();
                set_err(msg);
                return false;
            };
            if (cudnnCreateTensorDescriptor(&cp.x_desc) != CUDNN_STATUS_SUCCESS ||
                cudnnCreateFilterDescriptor(&cp.w_desc) != CUDNN_STATUS_SUCCESS ||
                cudnnCreateConvolutionDescriptor(&cp.c_desc) != CUDNN_STATUS_SUCCESS ||
                cudnnCreateTensorDescriptor(&cp.y_desc) != CUDNN_STATUS_SUCCESS) {
                return fail("cudnnCreate*Descriptor failed");
            }
            if (cudnnSetTensor4dDescriptor(cp.x_desc, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF,
                                           B, in_ch, cb::BOARD_H, cb::BOARD_W) != CUDNN_STATUS_SUCCESS ||
                cudnnSetFilter4dDescriptor(cp.w_desc, CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC,
                                           out_ch, in_ch, 3, 3) != CUDNN_STATUS_SUCCESS ||
                cudnnSetTensor4dDescriptor(cp.y_desc, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF,
                                           B, out_ch, cb::BOARD_H, cb::BOARD_W) != CUDNN_STATUS_SUCCESS) {
                return fail("cudnnSet*Descriptor failed");
            }
            cudnnDataType_t conv_dt = (compute_type == CUBLAS_COMPUTE_16F)
                ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT;
            if (cudnnSetConvolution2dDescriptor(cp.c_desc, 1, 1, 1, 1, 1, 1,
                                                CUDNN_CROSS_CORRELATION, conv_dt) != CUDNN_STATUS_SUCCESS) {
                conv_dt = CUDNN_DATA_FLOAT;
                if (cudnnSetConvolution2dDescriptor(cp.c_desc, 1, 1, 1, 1, 1, 1,
                                                    CUDNN_CROSS_CORRELATION, conv_dt) != CUDNN_STATUS_SUCCESS) {
                    return fail("cudnnSetConvolution2dDescriptor failed");
                }
            }
            cudnnSetConvolutionMathType(cp.c_desc, CUDNN_TENSOR_OP_MATH);

            auto find_algo = [&]() -> bool {
                if (force_safe_conv) {
                    cp.algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
                    return cudnnGetConvolutionForwardWorkspaceSize(
                        cudnn, cp.x_desc, cp.w_desc, cp.c_desc, cp.y_desc, cp.algo, &cp.ws_bytes) == CUDNN_STATUS_SUCCESS;
                }
                const int req = 8;
                int returned = 0;
                cudnnConvolutionFwdAlgoPerf_t perfs[req];
                cudnnStatus_t fst = cudnnFindConvolutionForwardAlgorithmEx(
                    cudnn, cp.x_desc, x, cp.w_desc, w, cp.c_desc, cp.y_desc, y,
                    req, &returned, perfs, d_lt_ws, lt_ws_bytes);
                if (fst == CUDNN_STATUS_SUCCESS) {
                    for (int i = 0; i < returned; ++i) {
                        if (perfs[i].status == CUDNN_STATUS_SUCCESS && perfs[i].memory <= lt_ws_bytes) {
                            cp.algo = perfs[i].algo;
                            cp.ws_bytes = perfs[i].memory;
                            return true;
                        }
                    }
                }
                cp.algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
                return cudnnGetConvolutionForwardWorkspaceSize(
                    cudnn, cp.x_desc, cp.w_desc, cp.c_desc, cp.y_desc, cp.algo, &cp.ws_bytes) == CUDNN_STATUS_SUCCESS;
            };

            if (!find_algo() && conv_dt == CUDNN_DATA_HALF) {
                conv_dt = CUDNN_DATA_FLOAT;
                cudnnSetConvolution2dDescriptor(cp.c_desc, 1, 1, 1, 1, 1, 1,
                                                CUDNN_CROSS_CORRELATION, conv_dt);
                cudnnSetConvolutionMathType(cp.c_desc, CUDNN_TENSOR_OP_MATH);
                find_algo();
            }
            auto [ins_it, _] = conv_plans.emplace(key, cp);
            it = ins_it;
        }
        const ConvPlan& cp = it->second;
        float alpha = 1.0f, beta = 0.0f;
        cudnnStatus_t st = cudnnConvolutionForward(
            cudnn, &alpha, cp.x_desc, x, cp.w_desc, w, cp.c_desc,
            cp.algo, d_lt_ws, lt_ws_bytes, &beta, cp.y_desc, y);
        if (st != CUDNN_STATUS_SUCCESS) {
            set_err("cudnnConvolutionForward failed");
            return false;
        }
        return true;
    }

    bool run_forward_f16_nhwc(int B, cudaStream_t s) {
        const int C = (int)cfg.channels;
        const int n_res = (int)cfg.num_res_blocks;
        const int n_tb = (int)cfg.num_transformer_blocks;
        const int H = (int)cfg.heads;
        const int hd = C / H;
        const int ffn_h = (int)cfg.ffn_hidden;
        const int sg_dim = (int)cfg.smolgen_dim;
        const int rows = B * cb::N_SQ;
        const int gn_groups = (C / 8 > 0) ? (C / 8) : 1;

        // input_conv: cuDNN NHWC Conv3x3(139->C) -> GN -> Mish
        if (!conv3x3_nhwc_f16(d_in_nhwc, get_w<__half>("input_conv.weight"), d_x, B, cb::INPUT_PLANES, C, s))
            return false;
        cb::launch_groupnorm_mish_nhwc_f16(
            d_x, get_w<float>("input_conv.gn_weight"), get_w<float>("input_conv.gn_bias"),
            B, C, gn_groups, true, nullptr, s);

        auto run_ray = [&](int r_idx) -> bool {
            std::string p = "ray." + std::to_string(r_idx);
            cb::launch_rmsnorm_f16(d_x, d_norm, get_w<float>(p + ".norm.weight"), rows, C, 1e-6f, false, s);
            int p_dim = 8 * c_dir + 8 + c_kn;
            int m_dim = 8 * c_dir + c_kn;
            if (!matmul_f16(rows, p_dim, C, d_norm, get_w<__half>(p + ".proj.weight"), nullptr, d_ray_proj, s))
                return false;
            cb::launch_ray_scan_mix_f16(
                d_ray_proj, get_w<float>(p + ".gate.bias"), d_ray_mix,
                get_w<int32_t>("geom.ray_dir"), get_w<int32_t>("geom.ray_sq_rev"),
                get_w<int32_t>("geom.ray_block_lens"), get_w<int32_t>("geom.kn_nbrs"),
                get_w<float>("geom.kn_inv_deg"),
                B, n_rays, n_ray_blocks, c_dir, c_kn, ray_max_len, s);
            if (!matmul_f16(rows, C, m_dim, d_ray_mix, get_w<__half>(p + ".out.weight"), get_w<__half>(p + ".out.bias"), d_tmp1, s))
                return false;
            cb::launch_add_residual_f16(d_x, d_tmp1, rows * C, s);
            return true;
        };

        if (cfg.has_ray_scan && n_res < 2) {
            if (!run_ray(0)) return false;
        }

        // res_blocks (zero residual memcpy: conv2 writes to d_tmp2, SE adds into d_x)
        int se_ch = (C / 8 > 0) ? (C / 8) : 1;
        for (int i = 0; i < n_res; ++i) {
            std::string p = "res." + std::to_string(i);
            if (!conv3x3_nhwc_f16(d_x, get_w<__half>(p + ".conv1.weight"), d_tmp1, B, C, C, s))
                return false;
            cb::launch_groupnorm_mish_nhwc_f16(
                d_tmp1, get_w<float>(p + ".bn1.weight"), get_w<float>(p + ".bn1.bias"),
                B, C, gn_groups, true, nullptr, s);
            if (!conv3x3_nhwc_f16(d_tmp1, get_w<__half>(p + ".conv2.weight"), d_tmp2, B, C, C, s))
                return false;
            cb::launch_groupnorm_mish_nhwc_f16(
                d_tmp2, get_w<float>(p + ".bn2.weight"), get_w<float>(p + ".bn2.bias"),
                B, C, gn_groups, false, d_se_pool, s);
            if ((C / gn_groups) > 16) {
                cb::launch_se_pool_f16(d_tmp2, d_se_pool, B, C, s);
            }
            if (!matmul_f16(B, se_ch, C, d_se_pool, get_w<__half>(p + ".se1.weight"), get_w<__half>(p + ".se1.bias"), d_se_hid, s))
                return false;
            cb::launch_mish_inplace_f16(d_se_hid, B * se_ch, s);
            if (!matmul_f16(B, 2 * C, se_ch, d_se_hid, get_w<__half>(p + ".se2.weight"), get_w<__half>(p + ".se2.bias"), d_se_out, s))
                return false;
            if ((C & 1) == 0) {
                cb::launch_se_scale_bias_add_to_res_mish_f16(d_x, d_tmp2, d_se_out, B, C, s);
            } else {
                cb::launch_se_scale_bias_res_mish_f16(d_tmp2, d_x, d_se_out, B, C, s);
                cudaMemcpyAsync(d_x, d_tmp2, (size_t)rows * C * sizeof(__half), cudaMemcpyDeviceToDevice, s);
            }

            if (cfg.has_ray_scan && n_res >= 2 && i == (n_res / 2 - 1)) {
                if (!run_ray(0)) return false;
            }
        }

        if (cfg.has_ray_scan) {
            if (!run_ray(1)) return false;
        }

        // transformer_blocks (Tensor Core batched attention + fused residual/RMSNorm)
        const float attn_scale = 1.0f / sqrtf((float)hd);
        if (n_tb == 0) {
            cb::launch_add_pos_embed_f16(d_x, get_w<__half>("pos_embed"), B, C, s);
        } else {
            for (int i = 0; i < n_tb; ++i) {
                std::string p = "tb." + std::to_string(i);
                if (i == 0) {
                    cb::launch_add_pos_embed_rmsnorm_f16(
                        d_x, get_w<__half>("pos_embed"), d_norm, get_w<float>(p + ".ln1.weight"),
                        B, C, 1e-6f, s);
                } else {
                    cb::launch_add_residual_rmsnorm_f16(
                        d_x, d_tmp1, d_norm, get_w<float>(p + ".ln1.weight"),
                        rows, C, 1e-6f, s);
                }
                if (!matmul_f16(rows, 3 * C, C, d_norm, get_w<__half>(p + ".qkv.weight"), nullptr, d_qkv, s))
                    return false;

                if (sg_dim > 0) {
                    if (!matmul_f16(rows, 16, C, d_norm, get_w<__half>(p + ".sg.compress.weight"), nullptr, d_sg_c, s))
                        return false;
                    if (!matmul_f16(B, sg_dim * 2, cb::N_SQ * 16, d_sg_c, get_w<__half>(p + ".sg.dense1.weight"), nullptr, d_sg_d1, s))
                        return false;
                    cb::launch_rmsnorm_f16(d_sg_d1, d_sg_d1, get_w<float>(p + ".sg.ln1.weight"), B, sg_dim * 2, 1e-6f, true, s);
                    if (!matmul_f16(B, H * sg_dim, sg_dim * 2, d_sg_d1, get_w<__half>(p + ".sg.dense2.weight"), nullptr, d_sg_d2, s))
                        return false;
                    cb::launch_rmsnorm_f16(d_sg_d2, d_sg_d2, get_w<float>(p + ".sg.ln2.weight"), B, H * sg_dim, 1e-6f, true, s);
                    if (!matmul_f16(B * H, cb::N_SQ * cb::N_SQ, sg_dim, d_sg_d2, get_w<__half>("smolgen_shared.weight"), nullptr, d_sg_out, s))
                        return false;
                }

                // 1) Split QKV + QK RMSNorm -> [B*H, 80, hd]
                cb::launch_qkv_qknorm_split_f16(
                    d_qkv, get_w<float>(p + ".q_norm.weight"), get_w<float>(p + ".k_norm.weight"),
                    d_q_bh, d_k_bh, d_v_bh, B, H, hd, s);

                // 2) S[B*H, 80, 80] = scale * Q @ K^T  (col-major: S^T = K^T^T @ Q^T)
                if (!matmul_strided_batched(
                        cb::N_SQ, cb::N_SQ, hd, B * H,
                        d_k_bh, hd, cb::N_SQ, hd, (int64_t)cb::N_SQ * hd, CUBLAS_OP_T,
                        d_q_bh, hd, cb::N_SQ, hd, (int64_t)cb::N_SQ * hd, CUBLAS_OP_N,
                        d_attn_scores, cb::N_SQ, (int64_t)cb::N_SQ * cb::N_SQ, false,
                        attn_scale, s)) {
                    return false;
                }

                // 3) Add RPB (+ Smolgen) + Softmax in-place
                cb::launch_attn_bias_softmax_f16(
                    d_attn_scores, get_w<__half>(p + ".rpb"), d_sg_out,
                    B, H, sg_dim > 0, s);

                // 4) O[B*H, 80, hd] = P @ V  (col-major: O^T = V^T @ P^T)
                if (!matmul_strided_batched(
                        hd, cb::N_SQ, cb::N_SQ, B * H,
                        d_v_bh, hd, cb::N_SQ, hd, (int64_t)cb::N_SQ * hd, CUBLAS_OP_N,
                        d_attn_scores, cb::N_SQ, cb::N_SQ, cb::N_SQ, (int64_t)cb::N_SQ * cb::N_SQ, CUBLAS_OP_N,
                        d_attn_bh, hd, (int64_t)cb::N_SQ * hd, false,
                        1.0f, s)) {
                    return false;
                }

                // 5) Merge heads [B*H, 80, hd] -> [B, 80, C]
                cb::launch_attn_merge_heads_f16(d_attn_bh, d_attn_out, B, H, hd, s);

                if (!matmul_f16(rows, C, C, d_attn_out, get_w<__half>(p + ".out.weight"), get_w<__half>(p + ".out.bias"), d_tmp1, s))
                    return false;
                cb::launch_add_residual_rmsnorm_f16(
                    d_x, d_tmp1, d_norm, get_w<float>(p + ".ln2.weight"),
                    rows, C, 1e-6f, s);

                if (!matmul_f16(rows, 2 * ffn_h, C, d_norm, get_w<__half>(p + ".ffn.w_in.weight"), get_w<__half>(p + ".ffn.w_in.bias"), d_ffn_in, s))
                    return false;
                cb::launch_swiglu_f16(d_ffn_in, d_ffn_mid, rows, ffn_h, s);
                if (!matmul_f16(rows, C, ffn_h, d_ffn_mid, get_w<__half>(p + ".ffn.w_out.weight"), get_w<__half>(p + ".ffn.w_out.bias"), d_tmp1, s))
                    return false;
            }
            cb::launch_add_residual_f16(d_x, d_tmp1, rows * C, s);
        }

        // policy_head (Tensor Core batched GEMM directly to FP32 d_policy)
        if (!matmul_f16(rows, cb::POLICY_D_HEAD, C, d_x, get_w<__half>("policy.q.weight"), get_w<__half>("policy.q.bias"), d_pol_q, s))
            return false;
        if (!matmul_f16(rows, cb::POLICY_D_HEAD, C, d_x, get_w<__half>("policy.k.weight"), get_w<__half>("policy.k.bias"), d_pol_k, s))
            return false;
        const float pol_scale = 1.0f / sqrtf((float)cb::POLICY_D_HEAD);
        if (!matmul_strided_batched(
                cb::N_SQ, cb::N_SQ, cb::POLICY_D_HEAD, B,
                d_pol_k, cb::POLICY_D_HEAD, cb::N_SQ, cb::POLICY_D_HEAD, (int64_t)cb::N_SQ * cb::POLICY_D_HEAD, CUBLAS_OP_T,
                d_pol_q, cb::POLICY_D_HEAD, cb::N_SQ, cb::POLICY_D_HEAD, (int64_t)cb::N_SQ * cb::POLICY_D_HEAD, CUBLAS_OP_N,
                d_policy, cb::N_SQ, (int64_t)cb::POLICY_SIZE, true,
                pol_scale, s)) {
            return false;
        }
        cb::launch_extract_ranks_6_7_f16(d_x, d_tmp1, d_tmp2, B, C, s);
        if (!matmul_f16(B * cb::BOARD_W, cb::N_PROMO * cb::POLICY_D_PROMO, C, d_tmp1, get_w<__half>("policy.pq.weight"), get_w<__half>("policy.pq.bias"), d_pol_pq, s))
            return false;
        if (!matmul_f16(B * cb::BOARD_W, cb::POLICY_D_PROMO, C, d_tmp2, get_w<__half>("policy.pk.weight"), get_w<__half>("policy.pk.bias"), d_pol_pk, s))
            return false;
        cb::launch_attn_policy_promo_f16(d_pol_pq, d_pol_pk, d_policy, B, cb::POLICY_D_PROMO, s);

        if (has_opt_policy) {
            if (!matmul_f16(rows, cb::POLICY_D_HEAD, C, d_x, get_w<__half>("opt_policy.q.weight"), get_w<__half>("opt_policy.q.bias"), d_pol_q, s))
                return false;
            if (!matmul_f16(rows, cb::POLICY_D_HEAD, C, d_x, get_w<__half>("opt_policy.k.weight"), get_w<__half>("opt_policy.k.bias"), d_pol_k, s))
                return false;
            if (!matmul_strided_batched(
                    cb::N_SQ, cb::N_SQ, cb::POLICY_D_HEAD, B,
                    d_pol_k, cb::POLICY_D_HEAD, cb::N_SQ, cb::POLICY_D_HEAD, (int64_t)cb::N_SQ * cb::POLICY_D_HEAD, CUBLAS_OP_T,
                    d_pol_q, cb::POLICY_D_HEAD, cb::N_SQ, cb::POLICY_D_HEAD, (int64_t)cb::N_SQ * cb::POLICY_D_HEAD, CUBLAS_OP_N,
                    d_policy, cb::N_SQ, (int64_t)cb::POLICY_SIZE, true,
                    pol_scale, s, 1.0f)) {
                return false;
            }
            if (!matmul_f16(B * cb::BOARD_W, cb::N_PROMO * cb::POLICY_D_PROMO, C, d_tmp1, get_w<__half>("opt_policy.pq.weight"), get_w<__half>("opt_policy.pq.bias"), d_pol_pq, s))
                return false;
            if (!matmul_f16(B * cb::BOARD_W, cb::POLICY_D_PROMO, C, d_tmp2, get_w<__half>("opt_policy.pk.weight"), get_w<__half>("opt_policy.pk.bias"), d_pol_pk, s))
                return false;
            cb::launch_attn_policy_promo_f16(d_pol_pq, d_pol_pk, d_policy, B, cb::POLICY_D_PROMO, s, true);
        }

        if (has_q_head) {
            constexpr int Q_D_HEAD = 64;
            constexpr int Q_D_PROMO = 32;
            const float q_scale = 1.0f / sqrtf((float)Q_D_HEAD);
            if (!matmul_f16(rows, Q_D_HEAD, C, d_x, get_w<__half>("q_head.q.weight"), get_w<__half>("q_head.q.bias"), d_pol_q, s))
                return false;
            if (!matmul_f16(rows, Q_D_HEAD, C, d_x, get_w<__half>("q_head.k.weight"), get_w<__half>("q_head.k.bias"), d_pol_k, s))
                return false;
            if (!matmul_strided_batched(
                    cb::N_SQ, cb::N_SQ, Q_D_HEAD, B,
                    d_pol_k, Q_D_HEAD, cb::N_SQ, Q_D_HEAD, (int64_t)cb::N_SQ * Q_D_HEAD, CUBLAS_OP_T,
                    d_pol_q, Q_D_HEAD, cb::N_SQ, Q_D_HEAD, (int64_t)cb::N_SQ * Q_D_HEAD, CUBLAS_OP_N,
                    d_q_move, cb::N_SQ, (int64_t)cb::POLICY_SIZE, true,
                    q_scale, s, 0.0f)) {
                return false;
            }
            if (!matmul_f16(B * cb::BOARD_W, cb::N_PROMO * Q_D_PROMO, C, d_tmp1, get_w<__half>("q_head.pq.weight"), get_w<__half>("q_head.pq.bias"), d_pol_pq, s))
                return false;
            if (!matmul_f16(B * cb::BOARD_W, Q_D_PROMO, C, d_tmp2, get_w<__half>("q_head.pk.weight"), get_w<__half>("q_head.pk.bias"), d_pol_pk, s))
                return false;
            cb::launch_attn_policy_promo_f16(d_pol_pq, d_pol_pk, d_q_move, B, Q_D_PROMO, s, false);
        }

        // value_head
        int v_groups = (v_ch / 8 > 0) ? (v_ch / 8) : 1;
        if (!matmul_f16(rows, v_ch, C, d_x, get_w<__half>("value.conv.weight"), nullptr, d_val_c, s))
            return false;
        cb::launch_groupnorm_nchw_mish_f16(
            d_val_c, d_val_nchw, get_w<float>("value.gn.weight"), get_w<float>("value.gn.bias"),
            B, v_ch, v_groups, s);
        if (!matmul_f16(B, v_hid, v_ch * cb::N_SQ, d_val_nchw, get_w<__half>("value.fc1.weight"), get_w<__half>("value.fc1.bias"), d_val_h, s))
            return false;
        cb::launch_mish_inplace_f16(d_val_h, B * v_hid, s);
        if (!matmul_f16(B, 3, v_hid, d_val_h, get_w<__half>("value.fc2.weight"), get_w<__half>("value.fc2.bias"), d_val_out, s))
            return false;
        cb::launch_f16_to_f32(d_val_out, d_wdl, B * 3, s);

        // mlh_head
        if (cfg.has_mlh) {
            if (!matmul_f16(rows, 4, C, d_x, get_w<__half>("mlh.conv.weight"), nullptr, d_mlh_c, s))
                return false;
            cb::launch_groupnorm_nchw_mish_f16(
                d_mlh_c, d_mlh_nchw, get_w<float>("mlh.gn.weight"), get_w<float>("mlh.gn.bias"),
                B, 4, 1, s);
            if (!matmul_f16(B, 64, 4 * cb::N_SQ, d_mlh_nchw, get_w<__half>("mlh.fc1.weight"), get_w<__half>("mlh.fc1.bias"), d_mlh_h, s))
                return false;
            cb::launch_mish_inplace_f16(d_mlh_h, B * 64, s);
            if (!matmul_f16(B, 1, 64, d_mlh_h, get_w<__half>("mlh.fc2.weight"), get_w<__half>("mlh.fc2.bias"), d_mlh_out, s))
                return false;
            cb::launch_f16_to_f32(d_mlh_out, d_mlh, B, s);
        }

        // value_error_head
        if (cfg.has_value_err) {
            cb::launch_mean_pool_tokens_f16(d_x, d_verr_pool, B, C, s);
            if (!matmul_f16(B, 64, C, d_verr_pool, get_w<__half>("verr.fc1.weight"), get_w<__half>("verr.fc1.bias"), d_verr_h, s))
                return false;
            cb::launch_silu_inplace_f16(d_verr_h, B * 64, s);
            if (!matmul_f16(B, 1, 64, d_verr_h, get_w<__half>("verr.fc2.weight"), get_w<__half>("verr.fc2.bias"), d_verr_out, s))
                return false;
            cb::launch_f16_to_f32(d_verr_out, d_value_err, B, s);
        }
        return true;
    }

    bool run_with_graph(int batch, cudaStream_t s) {
        if (!use_cuda_graphs) {
            return run_forward_f16_nhwc(batch, s);
        }
        GraphSlot& gs = graphs[batch];
        if (!gs.valid) {
            if (s != stream) {
                cudaStreamSynchronize(s);
            }
            // Warm up once outside capture so cuBLASLt/cuDNN build & cache plans.
            if (!run_forward_f16_nhwc(batch, stream)) return false;
            cudaStreamSynchronize(stream);

            auto try_capture = [&]() -> bool {
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    return false;
                }
                bool ok = run_forward_f16_nhwc(batch, stream);
                cudaError_t end_st = cudaStreamEndCapture(stream, &gs.graph);
                if (ok && end_st == cudaSuccess &&
                    cudaGraphInstantiate(&gs.exec, gs.graph, nullptr, nullptr, 0) == cudaSuccess) {
                    gs.valid = true;
                    return true;
                }
                if (gs.graph) {
                    cudaGraphDestroy(gs.graph);
                    gs.graph = nullptr;
                }
                return false;
            };

            if (!try_capture()) {
                // Clear error and retry once with guaranteed graph-safe cuDNN algo.
                last_error.clear();
                for (auto& kv : conv_plans) kv.second.destroy();
                conv_plans.clear();
                force_safe_conv = true;
                if (!run_forward_f16_nhwc(batch, stream)) return false;
                cudaStreamSynchronize(stream);
                try_capture();
            }
            cudaStreamSynchronize(stream);
        }
        if (gs.valid) {
            return cudaGraphLaunch(gs.exec, s) == cudaSuccess;
        }
        return run_forward_f16_nhwc(batch, s);
    }

    void free_all() {
        for (auto& kv : graphs) {
            if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
        }
        graphs.clear();
        for (auto& kv : gemm_plans) kv.second.destroy();
        gemm_plans.clear();
        best_algo_cache.clear();
        for (auto& kv : conv_plans) kv.second.destroy();
        conv_plans.clear();
        for (auto& kv : weights) {
            if (kv.second.d_ptr) cudaFree(kv.second.d_ptr);
        }
        weights.clear();
        auto cf = [](void* p) { if (p) cudaFree(p); };
        cf(d_lt_ws);
        cf(d_in_nhwc); cf(d_x); cf(d_tmp1); cf(d_tmp2);
        cf(d_se_pool); cf(d_se_hid); cf(d_se_out);
        cf(d_ray_proj); cf(d_ray_mix); cf(d_norm); cf(d_qkv);
        cf(d_q_bh); cf(d_k_bh); cf(d_v_bh); cf(d_attn_scores); cf(d_attn_bh);
        cf(d_sg_c); cf(d_sg_d1); cf(d_sg_d2); cf(d_sg_out);
        cf(d_attn_out); cf(d_ffn_in); cf(d_ffn_mid);
        cf(d_pol_q); cf(d_pol_k); cf(d_pol_pq); cf(d_pol_pk);
        cf(d_val_c); cf(d_val_nchw); cf(d_val_h); cf(d_val_out);
        cf(d_mlh_c); cf(d_mlh_nchw); cf(d_mlh_h); cf(d_mlh_out);
        cf(d_verr_pool); cf(d_verr_h); cf(d_verr_out);
        cf(d_host_in);
        cf(d_policy); cf(d_wdl); cf(d_mlh); cf(d_value_err); cf(d_q_move);
        if (stream) cudaStreamSynchronize(stream);
        if (cudnn) cudnnDestroy(cudnn);
        if (lt) cublasLtDestroy(lt);
        if (stream) cudaStreamDestroy(stream);
    }
};

extern "C" {

CbCudaEngine* cb_cuda_create(const char* weights_path, int max_batch, int use_cuda_graphs) {
    auto* eng = new CbCudaEngine();
    eng->max_batch = max_batch;
    eng->use_cuda_graphs = (use_cuda_graphs != 0);

    const char* ct_env = std::getenv("CB_CUDA_COMPUTE");
    if (ct_env != nullptr) {
        if (std::strcmp(ct_env, "fp32") == 0) {
            eng->compute_type = CUBLAS_COMPUTE_32F;
        } else if (std::strcmp(ct_env, "fast16f") == 0) {
            eng->compute_type = CUBLAS_COMPUTE_32F_FAST_16F;
        } else {
            eng->compute_type = CUBLAS_COMPUTE_16F;
        }
    }

    FILE* fp = std::fopen(weights_path, "rb");
    if (!fp) {
        eng->set_err(std::string("Cannot open weights file: ") + weights_path);
        return eng;
    }

    char magic[4];
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "CBW1", 4) != 0) {
        std::fclose(fp);
        eng->set_err("Invalid CBW1 magic");
        return eng;
    }
    if (std::fread(&eng->cfg, sizeof(CbwHeader), 1, fp) != 1 || eng->cfg.version != 1) {
        std::fclose(fp);
        eng->set_err("Invalid CBW1 header/version");
        return eng;
    }
    eng->v_ch = (int)((eng->cfg.reserved >> 16) & 0xffff);
    eng->v_hid = (int)(eng->cfg.reserved & 0xffff);
    if (eng->v_ch == 0) eng->v_ch = 32;
    if (eng->v_hid == 0) eng->v_hid = 512;

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasLtCreate(&eng->lt) != CUBLAS_STATUS_SUCCESS ||
        cudnnCreate(&eng->cudnn) != CUDNN_STATUS_SUCCESS) {
        std::fclose(fp);
        eng->set_err("Failed to initialize CUDA stream, cuBLASLt, or cuDNN");
        return eng;
    }
    cudnnSetStream(eng->cudnn, eng->stream);

    std::vector<uint8_t> host_buf;
    for (uint32_t i = 0; i < eng->cfg.num_tensors; ++i) {
        uint32_t hdr[3];
        if (std::fread(hdr, sizeof(uint32_t), 3, fp) != 3) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor header");
            return eng;
        }
        std::string name(hdr[0], '\0');
        if (std::fread(&name[0], 1, hdr[0], fp) != hdr[0]) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor name");
            return eng;
        }
        TensorEntry e;
        e.dtype = hdr[1];
        e.shape.resize(hdr[2]);
        if (hdr[2] > 0 && std::fread(e.shape.data(), sizeof(uint32_t), hdr[2], fp) != hdr[2]) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor shape");
            return eng;
        }
        uint64_t nbytes = 0;
        if (std::fread(&nbytes, sizeof(uint64_t), 1, fp) != 1) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor nbytes");
            return eng;
        }
        e.nbytes = (size_t)nbytes;
        host_buf.resize(e.nbytes);
        if (e.nbytes > 0 && std::fread(host_buf.data(), 1, e.nbytes, fp) != e.nbytes) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor payload: " + name);
            return eng;
        }
        if (!eng->alloc_buf(&e.d_ptr, e.nbytes)) {
            std::fclose(fp);
            return eng;
        }
        if (cudaMemcpy(e.d_ptr, host_buf.data(), e.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fclose(fp);
            eng->set_err("cudaMemcpy failed for tensor: " + name);
            return eng;
        }
        eng->weights.emplace(std::move(name), std::move(e));
    }
    std::fclose(fp);

    const int C = (int)eng->cfg.channels;
    const int H = (int)eng->cfg.heads;
    const int hd = C / H;
    const int ffn_h = (int)eng->cfg.ffn_hidden;
    const int sg_dim = (int)eng->cfg.smolgen_dim;
    const int max_rows = max_batch * cb::N_SQ;
    eng->has_opt_policy = (eng->weights.find("opt_policy.q.weight") != eng->weights.end());
    eng->has_q_head = (eng->weights.find("q_head.q.weight") != eng->weights.end());

    if (eng->cfg.has_ray_scan) {
        eng->c_dir = (C / 16 > 16) ? (C / 16) : 16;
        eng->c_kn = (C / 4 > 32) ? (C / 4) : 32;
        auto it_d = eng->weights.find("geom.ray_dir");
        auto it_l = eng->weights.find("geom.ray_block_lens");
        auto it_sq = eng->weights.find("geom.ray_sq_rev");
        if (it_d == eng->weights.end() || it_l == eng->weights.end() || it_sq == eng->weights.end()) {
            eng->set_err("Missing ray geometry tables in CBW1");
            return eng;
        }
        eng->n_rays = (int)it_d->second.shape[0];
        eng->n_ray_blocks = (int)it_l->second.shape[0];
        eng->ray_max_len = (int)it_sq->second.shape[1];
    }

    auto alloc_h = [&](__half** p, size_t count) -> bool {
        return eng->alloc_buf(reinterpret_cast<void**>(p), count * sizeof(__half));
    };
    auto alloc_f = [&](float** p, size_t count) -> bool {
        return eng->alloc_buf(reinterpret_cast<void**>(p), count * sizeof(float));
    };

    bool ok = eng->alloc_buf(&eng->d_lt_ws, eng->lt_ws_bytes)
        && alloc_h(&eng->d_in_nhwc, (size_t)max_rows * cb::INPUT_PLANES)
        && alloc_h(&eng->d_x, (size_t)max_rows * C)
        && alloc_h(&eng->d_tmp1, (size_t)max_rows * C)
        && alloc_h(&eng->d_tmp2, (size_t)max_rows * C)
        && alloc_h(&eng->d_se_pool, (size_t)max_batch * C)
        && alloc_h(&eng->d_se_hid, (size_t)max_batch * ((C / 8 > 0) ? (C / 8) : 1))
        && alloc_h(&eng->d_se_out, (size_t)max_batch * 2 * C)
        && alloc_h(&eng->d_norm, (size_t)max_rows * C)
        && alloc_h(&eng->d_qkv, (size_t)max_rows * 3 * C)
        && alloc_h(&eng->d_q_bh, (size_t)max_batch * H * cb::N_SQ * hd)
        && alloc_h(&eng->d_k_bh, (size_t)max_batch * H * cb::N_SQ * hd)
        && alloc_h(&eng->d_v_bh, (size_t)max_batch * H * cb::N_SQ * hd)
        && alloc_h(&eng->d_attn_scores, (size_t)max_batch * H * cb::N_SQ * cb::N_SQ)
        && alloc_h(&eng->d_attn_bh, (size_t)max_batch * H * cb::N_SQ * hd)
        && alloc_h(&eng->d_attn_out, (size_t)max_rows * C)
        && alloc_h(&eng->d_ffn_in, (size_t)max_rows * 2 * (ffn_h > 0 ? ffn_h : 1))
        && alloc_h(&eng->d_ffn_mid, (size_t)max_rows * (ffn_h > 0 ? ffn_h : 1))
        && alloc_h(&eng->d_pol_q, (size_t)max_rows * cb::POLICY_D_HEAD)
        && alloc_h(&eng->d_pol_k, (size_t)max_rows * cb::POLICY_D_HEAD)
        && alloc_h(&eng->d_pol_pq, (size_t)max_batch * cb::BOARD_W * cb::N_PROMO * cb::POLICY_D_PROMO)
        && alloc_h(&eng->d_pol_pk, (size_t)max_batch * cb::BOARD_W * cb::POLICY_D_PROMO)
        && alloc_h(&eng->d_val_c, (size_t)max_rows * eng->v_ch)
        && alloc_h(&eng->d_val_nchw, (size_t)max_rows * eng->v_ch)
        && alloc_h(&eng->d_val_h, (size_t)max_batch * eng->v_hid)
        && alloc_h(&eng->d_val_out, (size_t)max_batch * 3)
        && alloc_f(&eng->d_host_in, (size_t)max_batch * cb::INPUT_PLANES * cb::N_SQ)
        && alloc_f(&eng->d_policy, (size_t)max_batch * cb::POLICY_SIZE)
        && alloc_f(&eng->d_wdl, (size_t)max_batch * 3);

    if (ok && eng->cfg.has_ray_scan) {
        ok = alloc_h(&eng->d_ray_proj, (size_t)max_rows * (8 * eng->c_dir + 8 + eng->c_kn))
          && alloc_h(&eng->d_ray_mix, (size_t)max_rows * (8 * eng->c_dir + eng->c_kn));
    }
    if (ok && sg_dim > 0) {
        ok = alloc_h(&eng->d_sg_c, (size_t)max_rows * 16)
          && alloc_h(&eng->d_sg_d1, (size_t)max_batch * sg_dim * 2)
          && alloc_h(&eng->d_sg_d2, (size_t)max_batch * H * sg_dim)
          && alloc_h(&eng->d_sg_out, (size_t)max_batch * H * cb::N_SQ * cb::N_SQ);
    }
    if (ok && eng->cfg.has_mlh) {
        ok = alloc_h(&eng->d_mlh_c, (size_t)max_rows * 4)
          && alloc_h(&eng->d_mlh_nchw, (size_t)max_rows * 4)
          && alloc_h(&eng->d_mlh_h, (size_t)max_batch * 64)
          && alloc_h(&eng->d_mlh_out, (size_t)max_batch)
          && alloc_f(&eng->d_mlh, (size_t)max_batch);
    }
    if (ok && eng->cfg.has_value_err) {
        ok = alloc_h(&eng->d_verr_pool, (size_t)max_batch * C)
          && alloc_h(&eng->d_verr_h, (size_t)max_batch * 64)
          && alloc_h(&eng->d_verr_out, (size_t)max_batch)
          && alloc_f(&eng->d_value_err, (size_t)max_batch);
    }
    if (ok && eng->has_q_head) {
        ok = alloc_f(&eng->d_q_move, (size_t)max_batch * cb::POLICY_SIZE);
    }
    (void)ok;
    return eng;
}

void cb_cuda_destroy(CbCudaEngine* eng) {
    if (!eng) return;
    eng->free_all();
    delete eng;
}

int cb_cuda_infer_f32(
    CbCudaEngine* eng,
    int batch,
    const float* h_boards_nchw,
    float* h_policy,
    float* h_wdl,
    float* h_mlh,
    float* h_value_err) {
    if (!eng || !eng->last_error.empty()) return -1;
    if (batch <= 0 || batch > eng->max_batch) {
        eng->set_err("batch out of range");
        return -2;
    }
    size_t in_bytes = (size_t)batch * cb::INPUT_PLANES * cb::N_SQ * sizeof(float);
    if (cudaMemcpyAsync(eng->d_host_in, h_boards_nchw, in_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        eng->set_err("H2D memcpy failed");
        return -3;
    }
    cb::launch_f32_nchw_to_f16_nhwc(eng->d_host_in, eng->d_in_nhwc, batch, cb::INPUT_PLANES, eng->stream);

    if (!eng->run_with_graph(batch, eng->stream)) return -4;

    if (h_policy) cudaMemcpyAsync(h_policy, eng->d_policy, (size_t)batch * cb::POLICY_SIZE * sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
    if (h_wdl) cudaMemcpyAsync(h_wdl, eng->d_wdl, (size_t)batch * 3 * sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
    if (h_mlh && eng->cfg.has_mlh) cudaMemcpyAsync(h_mlh, eng->d_mlh, (size_t)batch * sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
    if (h_value_err && eng->cfg.has_value_err) cudaMemcpyAsync(h_value_err, eng->d_value_err, (size_t)batch * sizeof(float), cudaMemcpyDeviceToHost, eng->stream);

    cudaError_t sync_st = cudaStreamSynchronize(eng->stream);
    if (sync_st != cudaSuccess) {
        eng->set_err(std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(sync_st));
        return -5;
    }
    return 0;
}

int cb_cuda_infer_device_f16_q(
    CbCudaEngine* eng,
    int batch,
    const void* d_boards_f16,
    float* d_policy,
    float* d_wdl,
    float* d_mlh,
    float* d_value_err,
    float* d_q_move,
    void* cuda_stream) {
    if (!eng || !eng->last_error.empty()) return -1;
    if (batch <= 0 || batch > eng->max_batch) {
        eng->set_err("batch out of range");
        return -2;
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(cuda_stream);
    cb::launch_f16_nchw_to_f16_nhwc(
        reinterpret_cast<const __half*>(d_boards_f16), eng->d_in_nhwc, batch, cb::INPUT_PLANES, s);
    if (!eng->run_with_graph(batch, s)) return -4;
    if (d_policy) cudaMemcpyAsync(d_policy, eng->d_policy, (size_t)batch * cb::POLICY_SIZE * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (d_wdl) cudaMemcpyAsync(d_wdl, eng->d_wdl, (size_t)batch * 3 * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (d_mlh && eng->cfg.has_mlh) cudaMemcpyAsync(d_mlh, eng->d_mlh, (size_t)batch * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (d_value_err && eng->cfg.has_value_err) cudaMemcpyAsync(d_value_err, eng->d_value_err, (size_t)batch * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (d_q_move && eng->has_q_head) cudaMemcpyAsync(d_q_move, eng->d_q_move, (size_t)batch * cb::POLICY_SIZE * sizeof(float), cudaMemcpyDeviceToDevice, s);
    return 0;
}

int cb_cuda_infer_device_f16(
    CbCudaEngine* eng,
    int batch,
    const void* d_boards_f16,
    float* d_policy,
    float* d_wdl,
    float* d_mlh,
    float* d_value_err,
    void* cuda_stream) {
    return cb_cuda_infer_device_f16_q(
        eng, batch, d_boards_f16, d_policy, d_wdl, d_mlh, d_value_err, nullptr, cuda_stream);
}

const char* cb_cuda_last_error(const CbCudaEngine* eng) {
    if (!eng) return "NULL engine";
    return eng->last_error.c_str();
}

int cb_cuda_reload_weights(CbCudaEngine* eng, const char* weights_path) {
    if (!eng) return -1;
    cudaDeviceSynchronize();
    eng->last_error.clear();

    FILE* fp = std::fopen(weights_path, "rb");
    if (!fp) {
        eng->set_err(std::string("Cannot open weights file: ") + weights_path);
        return -2;
    }

    char magic[4];
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "CBW1", 4) != 0) {
        std::fclose(fp);
        eng->set_err("Invalid CBW1 magic on reload");
        return -3;
    }
    CbwHeader hdr{};
    if (std::fread(&hdr, sizeof(CbwHeader), 1, fp) != 1 || std::memcmp(&hdr, &eng->cfg, sizeof(CbwHeader)) != 0) {
        std::fclose(fp);
        eng->set_err("CBW1 header mismatch on reload");
        return -4;
    }

    std::vector<uint8_t> host_buf;
    for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
        uint32_t thdr[3];
        if (std::fread(thdr, sizeof(uint32_t), 3, fp) != 3) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor header on reload");
            return -5;
        }
        std::string name(thdr[0], '\0');
        if (std::fread(&name[0], 1, thdr[0], fp) != thdr[0]) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor name on reload");
            return -6;
        }
        if (thdr[2] > 0 && std::fseek(fp, (long)(thdr[2] * sizeof(uint32_t)), SEEK_CUR) != 0) {
            std::fclose(fp);
            eng->set_err("Failed to skip CBW1 tensor shape on reload");
            return -7;
        }
        uint64_t nbytes = 0;
        if (std::fread(&nbytes, sizeof(uint64_t), 1, fp) != 1) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor nbytes on reload");
            return -8;
        }
        auto it = eng->weights.find(name);
        if (it == eng->weights.end() || it->second.nbytes != (size_t)nbytes) {
            std::fclose(fp);
            eng->set_err("CBW1 tensor mismatch on reload: " + name);
            return -9;
        }
        host_buf.resize((size_t)nbytes);
        if (nbytes > 0 && std::fread(host_buf.data(), 1, (size_t)nbytes, fp) != (size_t)nbytes) {
            std::fclose(fp);
            eng->set_err("Truncated CBW1 tensor payload on reload: " + name);
            return -10;
        }
        if (nbytes > 0 && cudaMemcpy(it->second.d_ptr, host_buf.data(), (size_t)nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fclose(fp);
            eng->set_err("cudaMemcpy failed on reload for tensor: " + name);
            return -11;
        }
    }
    std::fclose(fp);
    return 0;
}

} // extern "C"
