#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace cb {

static constexpr int BOARD_H = 8;
static constexpr int BOARD_W = 10;
static constexpr int N_SQ = BOARD_H * BOARD_W; // 80
static constexpr int INPUT_PLANES = 139;
static constexpr int POLICY_SIZE = 7000;
static constexpr int N_PROMO = 6;
static constexpr int POLICY_D_HEAD = 128;
static constexpr int POLICY_D_PROMO = 64;

void launch_f32_nchw_to_f16_nhwc(
    const float* src, __half* dst, int batch, int channels, cudaStream_t stream);

void launch_f16_nchw_to_f16_nhwc(
    const __half* src, __half* dst, int batch, int channels, cudaStream_t stream);

void launch_im2col_3x3_nhwc_f16(
    const __half* src, __half* dst, int batch, int in_ch, cudaStream_t stream);

void launch_groupnorm_mish_nhwc_f16(
    __half* x, const float* gn_w, const float* gn_b,
    int batch, int channels, int groups, bool apply_mish,
    __half* se_pool_out, cudaStream_t stream);

void launch_groupnorm_nchw_mish_f16(
    const __half* src_nhwc, __half* dst_nchw,
    const float* gn_w, const float* gn_b,
    int batch, int channels, int groups, cudaStream_t stream);

void launch_se_pool_f16(
    const __half* src_nhwc, __half* pooled, int batch, int channels, cudaStream_t stream);

void launch_mish_inplace_f16(__half* x, int n, cudaStream_t stream);

void launch_silu_inplace_f16(__half* x, int n, cudaStream_t stream);

void launch_se_scale_bias_res_mish_f16(
    __half* out_nhwc, const __half* residual_nhwc, const __half* se_out,
    int batch, int channels, cudaStream_t stream);

void launch_se_scale_bias_add_to_res_mish_f16(
    __half* res_nhwc, const __half* branch_nhwc, const __half* se_out,
    int batch, int channels, cudaStream_t stream);

void launch_ray_scan_mix_f16(
    const __half* proj, const float* gate_bias, __half* mix_out,
    const int32_t* ray_dir, const int32_t* ray_sq_rev, const int32_t* ray_block_lens,
    const int32_t* kn_nbrs, const float* kn_inv_deg,
    int batch, int n_rays, int n_ray_blocks, int c_dir, int c_kn, int max_len,
    cudaStream_t stream);

void launch_add_residual_f16(
    __half* dst, const __half* addend, int n, cudaStream_t stream);

void launch_add_pos_embed_f16(
    __half* tokens, const __half* pos_embed, int batch, int channels, cudaStream_t stream);

void launch_rmsnorm_f16(
    const __half* src, __half* dst, const float* weight,
    int rows, int dim, float eps, bool apply_silu, cudaStream_t stream);

void launch_add_residual_rmsnorm_f16(
    __half* x, const __half* addend, __half* norm_out, const float* weight,
    int rows, int dim, float eps, cudaStream_t stream);

void launch_add_pos_embed_rmsnorm_f16(
    __half* x, const __half* pos_embed, __half* norm_out, const float* weight,
    int batch, int dim, float eps, cudaStream_t stream);

void launch_qkv_qknorm_split_f16(
    const __half* qkv,
    const float* q_norm_w, const float* k_norm_w,
    __half* q_bh, __half* k_bh, __half* v_bh,
    int batch, int heads, int head_dim, cudaStream_t stream);

void launch_attn_bias_softmax_f16(
    __half* scores,
    const __half* rpb,
    const __half* smolgen,
    int batch, int heads, bool has_smolgen, cudaStream_t stream);

void launch_attn_merge_heads_f16(
    const __half* attn_bh, __half* attn_out,
    int batch, int heads, int head_dim, cudaStream_t stream);

void launch_swiglu_f16(
    const __half* win_out, __half* swiglu_out,
    int rows, int hidden, cudaStream_t stream);

void launch_extract_ranks_6_7_f16(
    const __half* x, __half* r6_out, __half* r7_out,
    int batch, int channels, cudaStream_t stream);

void launch_attn_policy_promo_f16(
    const __half* pq, const __half* pk,
    float* policy_out,
    int batch, int d_promo, cudaStream_t stream, bool accumulate = false);

void launch_mean_pool_tokens_f16(
    const __half* tokens, __half* pooled,
    int batch, int channels, cudaStream_t stream);

void launch_f16_to_f32(
    const __half* src, float* dst, int n, cudaStream_t stream);

} // namespace cb
