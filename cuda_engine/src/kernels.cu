#include "kernels.cuh"

#include <math.h>

namespace cb {

__device__ __forceinline__ float mish_f(float x) {
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    return x * tanhf(sp);
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ── Layout conversions ────────────────────────────────────────────────────────

__global__ void k_f32_nchw_to_f16_nhwc(
    const float* __restrict__ src, __half* __restrict__ dst, int batch, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * N_SQ * channels;
    if (idx >= total) return;
    int c = idx % channels;
    int tmp = idx / channels;
    int sq = tmp % N_SQ;
    int b = tmp / N_SQ;
    dst[idx] = __float2half(src[(b * channels + c) * N_SQ + sq]);
}

void launch_f32_nchw_to_f16_nhwc(
    const float* src, __half* dst, int batch, int channels, cudaStream_t stream) {
    int total = batch * N_SQ * channels;
    int threads = 256;
    k_f32_nchw_to_f16_nhwc<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        src, dst, batch, channels);
}

__global__ void k_f16_nchw_to_f16_nhwc(
    const __half* __restrict__ src, __half* __restrict__ dst, int batch, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * N_SQ * channels;
    if (idx >= total) return;
    int c = idx % channels;
    int tmp = idx / channels;
    int sq = tmp % N_SQ;
    int b = tmp / N_SQ;
    dst[idx] = src[(b * channels + c) * N_SQ + sq];
}

void launch_f16_nchw_to_f16_nhwc(
    const __half* src, __half* dst, int batch, int channels, cudaStream_t stream) {
    int total = batch * N_SQ * channels;
    int threads = 256;
    k_f16_nchw_to_f16_nhwc<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        src, dst, batch, channels);
}

// ── NHWC im2col 3x3 (kept as fallback) ────────────────────────────────────────

__global__ void k_im2col_3x3_nhwc_f16(
    const __half* __restrict__ src, __half* __restrict__ dst, int batch, int in_ch) {
    int row = blockIdx.x;
    int b = row / N_SQ;
    int sq = row % N_SQ;
    int r = sq / BOARD_W;
    int c = sq % BOARD_W;
    int k_total = 9 * in_ch;
    __half* out_row = dst + (size_t)row * k_total;
    const __half* src_b = src + (size_t)b * N_SQ * in_ch;

    for (int tap = 0; tap < 9; ++tap) {
        int kh = tap / 3;
        int kw = tap % 3;
        int ir = r + kh - 1;
        int ic = c + kw - 1;
        __half* out_tap = out_row + tap * in_ch;
        if (ir >= 0 && ir < BOARD_H && ic >= 0 && ic < BOARD_W) {
            const __half* src_px = src_b + (ir * BOARD_W + ic) * in_ch;
            for (int ch = threadIdx.x; ch < in_ch; ch += blockDim.x) {
                out_tap[ch] = src_px[ch];
            }
        } else {
            __half zero = __float2half(0.0f);
            for (int ch = threadIdx.x; ch < in_ch; ch += blockDim.x) {
                out_tap[ch] = zero;
            }
        }
    }
}

void launch_im2col_3x3_nhwc_f16(
    const __half* src, __half* dst, int batch, int in_ch, cudaStream_t stream) {
    int rows = batch * N_SQ;
    int threads = (in_ch >= 256) ? 256 : 128;
    k_im2col_3x3_nhwc_f16<<<rows, threads, 0, stream>>>(src, dst, batch, in_ch);
}

// ── GroupNorm (+ optional Mish) on NHWC (B, 80, C) ───────────────────────────

__global__ void k_groupnorm_mish_nhwc_f16(
    __half* __restrict__ x,
    const float* __restrict__ gn_w,
    const float* __restrict__ gn_b,
    int channels, int groups, int cpg, bool apply_mish,
    __half* __restrict__ se_pool_out) {
    int bg = blockIdx.x;
    int b = bg / groups;
    int g = bg % groups;
    int c_start = g * cpg;
    int n_elem = N_SQ * cpg;
    __half* base = x + (size_t)b * N_SQ * channels;

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    __shared__ float s_ch_sum[16];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = blockDim.x >> 5;

    bool do_pool = (se_pool_out != nullptr && cpg <= 16);
    if (do_pool && tid < cpg) s_ch_sum[tid] = 0.0f;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    const bool use_h2 = ((cpg & 1) == 0 && (channels & 1) == 0);
    const int cpg2 = cpg >> 1;
    const int n2 = N_SQ * cpg2;
    const bool cache_reg = (use_h2 && n2 <= blockDim.x * 3); // e.g., cpg=8 -> n2=320 <= 128*3=384
    float2 reg[3];

    if (cache_reg) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int idx = tid + k * blockDim.x;
            if (idx < n2) {
                int sq = idx / cpg2;
                int lc2 = idx % cpg2;
                const __half2* p = reinterpret_cast<const __half2*>(
                    base + sq * channels + c_start + (lc2 << 1));
                float2 vf = __half22float2(*p);
                reg[k] = vf;
                sum += vf.x + vf.y;
                sq_sum += vf.x * vf.x + vf.y * vf.y;
            }
        }
    } else if (use_h2) {
        for (int idx = tid; idx < n2; idx += blockDim.x) {
            int sq = idx / cpg2;
            int lc2 = idx % cpg2;
            const __half2* p = reinterpret_cast<const __half2*>(
                base + sq * channels + c_start + (lc2 << 1));
            float2 vf = __half22float2(*p);
            sum += vf.x + vf.y;
            sq_sum += vf.x * vf.x + vf.y * vf.y;
        }
    } else {
        for (int idx = tid; idx < n_elem; idx += blockDim.x) {
            int sq = idx / cpg;
            int lc = idx % cpg;
            float v = __half2float(base[sq * channels + c_start + lc]);
            sum += v;
            sq_sum += v * v;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, off);
        sq_sum += __shfl_down_sync(0xffffffff, sq_sum, off);
    }
    if (lane == 0) {
        s_sum[wid] = sum;
        s_sq[wid] = sq_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float ts = 0.0f, tq = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            ts += s_sum[w];
            tq += s_sq[w];
        }
        float mean = ts / (float)n_elem;
        float var = tq / (float)n_elem - mean * mean;
        if (var < 0.0f) var = 0.0f;
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + 1e-5f);
    }
    __syncthreads();

    float mean = s_sum[0];
    float inv_std = s_sq[0];
    if (cache_reg) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int idx = tid + k * blockDim.x;
            if (idx < n2) {
                int sq = idx / cpg2;
                int lc = (idx % cpg2) << 1;
                int c = c_start + lc;
                float2 vf = reg[k];
                float y0 = (vf.x - mean) * inv_std * __ldg(&gn_w[c]) + __ldg(&gn_b[c]);
                float y1 = (vf.y - mean) * inv_std * __ldg(&gn_w[c + 1]) + __ldg(&gn_b[c + 1]);
                if (apply_mish) {
                    y0 = mish_f(y0);
                    y1 = mish_f(y1);
                }
                if (do_pool) {
                    atomicAdd(&s_ch_sum[lc], y0);
                    atomicAdd(&s_ch_sum[lc + 1], y1);
                }
                __half2* p = reinterpret_cast<__half2*>(base + sq * channels + c);
                *p = __floats2half2_rn(y0, y1);
            }
        }
    } else if (use_h2) {
        for (int idx = tid; idx < n2; idx += blockDim.x) {
            int sq = idx / cpg2;
            int lc = (idx % cpg2) << 1;
            int c = c_start + lc;
            __half2* p = reinterpret_cast<__half2*>(base + sq * channels + c);
            float2 vf = __half22float2(*p);
            float y0 = (vf.x - mean) * inv_std * __ldg(&gn_w[c]) + __ldg(&gn_b[c]);
            float y1 = (vf.y - mean) * inv_std * __ldg(&gn_w[c + 1]) + __ldg(&gn_b[c + 1]);
            if (apply_mish) {
                y0 = mish_f(y0);
                y1 = mish_f(y1);
            }
            if (do_pool) {
                atomicAdd(&s_ch_sum[lc], y0);
                atomicAdd(&s_ch_sum[lc + 1], y1);
            }
            *p = __floats2half2_rn(y0, y1);
        }
    } else {
        for (int idx = tid; idx < n_elem; idx += blockDim.x) {
            int sq = idx / cpg;
            int lc = idx % cpg;
            int c = c_start + lc;
            float v = __half2float(base[sq * channels + c]);
            float y = (v - mean) * inv_std * __ldg(&gn_w[c]) + __ldg(&gn_b[c]);
            if (apply_mish) y = mish_f(y);
            if (do_pool) atomicAdd(&s_ch_sum[lc], y);
            base[sq * channels + c] = __float2half(y);
        }
    }

    if (do_pool) {
        __syncthreads();
        if (tid < cpg) {
            se_pool_out[(size_t)b * channels + c_start + tid] =
                __float2half(s_ch_sum[tid] * (1.0f / (float)N_SQ));
        }
    }
}

void launch_groupnorm_mish_nhwc_f16(
    __half* x, const float* gn_w, const float* gn_b,
    int batch, int channels, int groups, bool apply_mish,
    __half* se_pool_out, cudaStream_t stream) {
    int cpg = channels / groups;
    k_groupnorm_mish_nhwc_f16<<<batch * groups, 128, 0, stream>>>(
        x, gn_w, gn_b, channels, groups, cpg, apply_mish, se_pool_out);
}

// GroupNorm + Mish + transpose (B, 80, C_head) -> (B, C_head, 80) for Flatten()
__global__ void k_groupnorm_nchw_mish_f16(
    const __half* __restrict__ src_nhwc,
    __half* __restrict__ dst_nchw,
    const float* __restrict__ gn_w,
    const float* __restrict__ gn_b,
    int channels, int groups, int cpg) {
    int bg = blockIdx.x;
    int b = bg / groups;
    int g = bg % groups;
    int c_start = g * cpg;
    int n_elem = N_SQ * cpg;
    const __half* src_b = src_nhwc + (size_t)b * N_SQ * channels;
    __half* dst_b = dst_nchw + (size_t)b * channels * N_SQ;

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = blockDim.x >> 5;

    float sum = 0.0f, sq_sum = 0.0f;
    for (int idx = tid; idx < n_elem; idx += blockDim.x) {
        int sq = idx / cpg;
        int lc = idx % cpg;
        float v = __half2float(src_b[sq * channels + c_start + lc]);
        sum += v;
        sq_sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, off);
        sq_sum += __shfl_down_sync(0xffffffff, sq_sum, off);
    }
    if (lane == 0) {
        s_sum[wid] = sum;
        s_sq[wid] = sq_sum;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, tq = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            ts += s_sum[w];
            tq += s_sq[w];
        }
        float mean = ts / (float)n_elem;
        float var = tq / (float)n_elem - mean * mean;
        if (var < 0.0f) var = 0.0f;
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + 1e-5f);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    for (int idx = tid; idx < n_elem; idx += blockDim.x) {
        int sq = idx / cpg;
        int lc = idx % cpg;
        int c = c_start + lc;
        float v = __half2float(src_b[sq * channels + c]);
        float y = mish_f((v - mean) * inv_std * __ldg(&gn_w[c]) + __ldg(&gn_b[c]));
        dst_b[c * N_SQ + sq] = __float2half(y);
    }
}

void launch_groupnorm_nchw_mish_f16(
    const __half* src_nhwc, __half* dst_nchw,
    const float* gn_w, const float* gn_b,
    int batch, int channels, int groups, cudaStream_t stream) {
    int cpg = channels / groups;
    k_groupnorm_nchw_mish_f16<<<batch * groups, 128, 0, stream>>>(
        src_nhwc, dst_nchw, gn_w, gn_b, channels, groups, cpg);
}

// ── SE pooling & gating ───────────────────────────────────────────────────────

__global__ void k_se_pool_f16(
    const __half* __restrict__ src_nhwc, __half* __restrict__ pooled,
    int batch, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * channels) return;
    int b = idx / channels;
    int c = idx % channels;
    const __half* base = src_nhwc + (size_t)b * N_SQ * channels + c;
    float sum = 0.0f;
    #pragma unroll 8
    for (int sq = 0; sq < N_SQ; ++sq) {
        sum += __half2float(base[sq * channels]);
    }
    pooled[idx] = __float2half(sum * (1.0f / (float)N_SQ));
}

void launch_se_pool_f16(
    const __half* src_nhwc, __half* pooled, int batch, int channels, cudaStream_t stream) {
    int total = batch * channels;
    int threads = 256;
    k_se_pool_f16<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        src_nhwc, pooled, batch, channels);
}

void launch_mean_pool_tokens_f16(
    const __half* tokens, __half* pooled, int batch, int channels, cudaStream_t stream) {
    launch_se_pool_f16(tokens, pooled, batch, channels, stream);
}

__global__ void k_mish_inplace_f16(__half* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] = __float2half(mish_f(__half2float(x[idx])));
}

void launch_mish_inplace_f16(__half* x, int n, cudaStream_t stream) {
    int threads = 256;
    k_mish_inplace_f16<<<(n + threads - 1) / threads, threads, 0, stream>>>(x, n);
}

__global__ void k_silu_inplace_f16(__half* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] = __float2half(silu_f(__half2float(x[idx])));
}

void launch_silu_inplace_f16(__half* x, int n, cudaStream_t stream) {
    int threads = 256;
    k_silu_inplace_f16<<<(n + threads - 1) / threads, threads, 0, stream>>>(x, n);
}

__global__ void k_se_scale_bias_res_mish_f16_h2(
    __half2* __restrict__ out_nhwc,
    const __half2* __restrict__ residual_nhwc,
    const __half2* __restrict__ se_out,
    int total2, int ch2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total2) return;
    int c2 = idx % ch2;
    int b = idx / (N_SQ * ch2);
    const __half2* se_b = se_out + (size_t)b * 2 * ch2;
    float2 sc = __half22float2(se_b[c2]);
    float2 bi = __half22float2(se_b[ch2 + c2]);
    float2 ov = __half22float2(out_nhwc[idx]);
    float2 rv = __half22float2(residual_nhwc[idx]);
    float y0 = mish_f(ov.x * sigmoid_f(sc.x) + bi.x + rv.x);
    float y1 = mish_f(ov.y * sigmoid_f(sc.y) + bi.y + rv.y);
    out_nhwc[idx] = __floats2half2_rn(y0, y1);
}

__global__ void k_se_scale_bias_res_mish_f16(
    __half* __restrict__ out_nhwc,
    const __half* __restrict__ residual_nhwc,
    const __half* __restrict__ se_out,
    int total, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % channels;
    int b = idx / (N_SQ * channels);
    const __half* se_b = se_out + (size_t)b * 2 * channels;
    float scale = sigmoid_f(__half2float(se_b[c]));
    float bias = __half2float(se_b[channels + c]);
    float v = __half2float(out_nhwc[idx]) * scale + bias + __half2float(residual_nhwc[idx]);
    out_nhwc[idx] = __float2half(mish_f(v));
}

void launch_se_scale_bias_res_mish_f16(
    __half* out_nhwc, const __half* residual_nhwc, const __half* se_out,
    int batch, int channels, cudaStream_t stream) {
    int total = batch * N_SQ * channels;
    int threads = 256;
    if ((channels & 1) == 0) {
        int total2 = total >> 1;
        k_se_scale_bias_res_mish_f16_h2<<<(total2 + threads - 1) / threads, threads, 0, stream>>>(
            reinterpret_cast<__half2*>(out_nhwc),
            reinterpret_cast<const __half2*>(residual_nhwc),
            reinterpret_cast<const __half2*>(se_out),
            total2, channels >> 1);
    } else {
        k_se_scale_bias_res_mish_f16<<<(total + threads - 1) / threads, threads, 0, stream>>>(
            out_nhwc, residual_nhwc, se_out, total, channels);
    }
}

__global__ void k_se_scale_bias_add_to_res_mish_f16_h2(
    __half2* __restrict__ res_nhwc,
    const __half2* __restrict__ branch_nhwc,
    const __half2* __restrict__ se_out,
    int total2, int ch2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total2) return;
    int c2 = idx % ch2;
    int b = idx / (N_SQ * ch2);
    const __half2* se_b = se_out + (size_t)b * 2 * ch2;
    float2 sc = __half22float2(se_b[c2]);
    float2 bi = __half22float2(se_b[ch2 + c2]);
    float2 bv = __half22float2(branch_nhwc[idx]);
    float2 rv = __half22float2(res_nhwc[idx]);
    float y0 = mish_f(bv.x * sigmoid_f(sc.x) + bi.x + rv.x);
    float y1 = mish_f(bv.y * sigmoid_f(sc.y) + bi.y + rv.y);
    res_nhwc[idx] = __floats2half2_rn(y0, y1);
}

void launch_se_scale_bias_add_to_res_mish_f16(
    __half* res_nhwc, const __half* branch_nhwc, const __half* se_out,
    int batch, int channels, cudaStream_t stream) {
    int total = batch * N_SQ * channels;
    int threads = 256;
    if ((channels & 1) == 0) {
        int total2 = total >> 1;
        k_se_scale_bias_add_to_res_mish_f16_h2<<<(total2 + threads - 1) / threads, threads, 0, stream>>>(
            reinterpret_cast<__half2*>(res_nhwc),
            reinterpret_cast<const __half2*>(branch_nhwc),
            reinterpret_cast<const __half2*>(se_out),
            total2, channels >> 1);
    } else {
        // Fallback: compute into branch and copy is avoided by calling scalar swap in caller if odd C.
        k_se_scale_bias_res_mish_f16<<<(total + threads - 1) / threads, threads, 0, stream>>>(
            res_nhwc, branch_nhwc, se_out, total, channels);
    }
}

// ── ChessRayMix (exact port of ray_scan_triton.py forward) ────────────────────

__global__ void k_ray_scan_mix_f16(
    const __half* __restrict__ proj,
    const float* __restrict__ gate_bias,
    __half* __restrict__ mix_out,
    const int32_t* __restrict__ ray_dir,
    const int32_t* __restrict__ ray_sq_rev,
    const int32_t* __restrict__ ray_block_lens,
    const int32_t* __restrict__ kn_nbrs,
    const float* __restrict__ kn_inv_deg,
    int n_rays, int n_ray_blocks, int c_dir, int c_kn, int max_len) {
    int b = blockIdx.x;
    int stride_p = 8 * c_dir + 8 + c_kn;
    int stride_o = 8 * c_dir + c_kn;
    const __half* proj_b = proj + (size_t)b * N_SQ * stride_p;
    __half* out_b = mix_out + (size_t)b * N_SQ * stride_o;

    if ((int)blockIdx.y < n_rays) {
        int r = blockIdx.y;
        int d = __ldg(&ray_dir[r]);
        int r_blk = r / 16;
        int blen = (r_blk < n_ray_blocks) ? __ldg(&ray_block_lens[r_blk]) : max_len;
        int d_c = d * c_dir;
        float g_b = __ldg(&gate_bias[d]);
        for (int c = threadIdx.x; c < c_dir; c += blockDim.x) {
            float state = 0.0f;
            for (int t = 0; t < blen; ++t) {
                int sq = __ldg(&ray_sq_rev[r * max_len + t]);
                if (sq < 0) continue;
                out_b[sq * stride_o + d_c + c] = __float2half(state);
                float v_val = __half2float(proj_b[sq * stride_p + d_c + c]);
                float g_val = sigmoid_f(__half2float(proj_b[sq * stride_p + 8 * c_dir + d]) + g_b);
                state = v_val + g_val * state;
            }
        }
    } else {
        int sq = blockIdx.y - n_rays;
        if (sq >= N_SQ) return;
        float inv_deg = __ldg(&kn_inv_deg[sq]);
        for (int k = threadIdx.x; k < c_kn; k += blockDim.x) {
            float acc = 0.0f;
            #pragma unroll
            for (int n_i = 0; n_i < 8; ++n_i) {
                int nsq = __ldg(&kn_nbrs[sq * 8 + n_i]);
                if (nsq >= 0) {
                    acc += __half2float(proj_b[nsq * stride_p + 8 * c_dir + 8 + k]);
                }
            }
            out_b[sq * stride_o + 8 * c_dir + k] = __float2half(acc * inv_deg);
        }
    }
}

void launch_ray_scan_mix_f16(
    const __half* proj, const float* gate_bias, __half* mix_out,
    const int32_t* ray_dir, const int32_t* ray_sq_rev, const int32_t* ray_block_lens,
    const int32_t* kn_nbrs, const float* kn_inv_deg,
    int batch, int n_rays, int n_ray_blocks, int c_dir, int c_kn, int max_len,
    cudaStream_t stream) {
    dim3 grid(batch, n_rays + N_SQ);
    int threads = 96;
    k_ray_scan_mix_f16<<<grid, threads, 0, stream>>>(
        proj, gate_bias, mix_out, ray_dir, ray_sq_rev, ray_block_lens,
        kn_nbrs, kn_inv_deg, n_rays, n_ray_blocks, c_dir, c_kn, max_len);
}

// ── Vectorized Elementwise / Norm ops ─────────────────────────────────────────

__global__ void k_add_residual_f16_h2(__half2* __restrict__ dst, const __half2* __restrict__ addend, int n2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) dst[idx] = __hadd2(dst[idx], addend[idx]);
}

__global__ void k_add_residual_f16(__half* __restrict__ dst, const __half* __restrict__ addend, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __hadd(dst[idx], addend[idx]);
}

void launch_add_residual_f16(__half* dst, const __half* addend, int n, cudaStream_t stream) {
    int threads = 256;
    if ((n & 1) == 0) {
        int n2 = n >> 1;
        k_add_residual_f16_h2<<<(n2 + threads - 1) / threads, threads, 0, stream>>>(
            reinterpret_cast<__half2*>(dst), reinterpret_cast<const __half2*>(addend), n2);
    } else {
        k_add_residual_f16<<<(n + threads - 1) / threads, threads, 0, stream>>>(dst, addend, n);
    }
}

__global__ void k_add_pos_embed_f16_h2(
    __half2* __restrict__ tokens, const __half2* __restrict__ pos_embed, int total2, int span2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total2) return;
    tokens[idx] = __hadd2(tokens[idx], pos_embed[idx % span2]);
}

void launch_add_pos_embed_f16(
    __half* tokens, const __half* pos_embed, int batch, int channels, cudaStream_t stream) {
    int total2 = (batch * N_SQ * channels) >> 1;
    int span2 = (N_SQ * channels) >> 1;
    int threads = 256;
    k_add_pos_embed_f16_h2<<<(total2 + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<__half2*>(tokens), reinterpret_cast<const __half2*>(pos_embed), total2, span2);
}

__global__ void k_rmsnorm_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    const float* __restrict__ weight,
    int dim, float eps, bool apply_silu) {
    int row = blockIdx.x;
    const __half* s = src + (size_t)row * dim;
    __half* d = dst + (size_t)row * dim;

    __shared__ float s_sum[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = blockDim.x >> 5;

    float sq = 0.0f;
    const bool use_h2 = ((dim & 1) == 0);
    const int dim2 = dim >> 1;
    const bool cache_reg = (use_h2 && dim2 <= blockDim.x * 4);
    float2 reg[4];
    if (cache_reg) {
        const __half2* s2 = reinterpret_cast<const __half2*>(s);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * blockDim.x;
            if (i < dim2) {
                float2 vf = __half22float2(s2[i]);
                reg[k] = vf;
                sq += vf.x * vf.x + vf.y * vf.y;
            }
        }
    } else if (use_h2) {
        const __half2* s2 = reinterpret_cast<const __half2*>(s);
        for (int i = tid; i < dim2; i += blockDim.x) {
            float2 vf = __half22float2(s2[i]);
            sq += vf.x * vf.x + vf.y * vf.y;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float v = __half2float(s[i]);
            sq += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffff, sq, off);
    }
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < n_warps; ++w) total += s_sum[w];
        s_sum[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = s_sum[0];
    if (cache_reg) {
        __half2* d2 = reinterpret_cast<__half2*>(d);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * blockDim.x;
            if (i < dim2) {
                float2 vf = reg[k];
                int c = i << 1;
                float y0 = vf.x * inv_rms * __ldg(&weight[c]);
                float y1 = vf.y * inv_rms * __ldg(&weight[c + 1]);
                if (apply_silu) {
                    y0 = silu_f(y0);
                    y1 = silu_f(y1);
                }
                d2[i] = __floats2half2_rn(y0, y1);
            }
        }
    } else if (use_h2) {
        const __half2* s2 = reinterpret_cast<const __half2*>(s);
        __half2* d2 = reinterpret_cast<__half2*>(d);
        for (int i = tid; i < dim2; i += blockDim.x) {
            float2 vf = __half22float2(s2[i]);
            int c = i << 1;
            float y0 = vf.x * inv_rms * __ldg(&weight[c]);
            float y1 = vf.y * inv_rms * __ldg(&weight[c + 1]);
            if (apply_silu) {
                y0 = silu_f(y0);
                y1 = silu_f(y1);
            }
            d2[i] = __floats2half2_rn(y0, y1);
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float y = __half2float(s[i]) * inv_rms * __ldg(&weight[i]);
            if (apply_silu) y = silu_f(y);
            d[i] = __float2half(y);
        }
    }
}

void launch_rmsnorm_f16(
    const __half* src, __half* dst, const float* weight,
    int rows, int dim, float eps, bool apply_silu, cudaStream_t stream) {
    int threads = (dim >= 512) ? 256 : 128;
    k_rmsnorm_f16<<<rows, threads, 0, stream>>>(src, dst, weight, dim, eps, apply_silu);
}

// Fused x += addend; norm_out = rmsnorm(x) * weight (1 block per row)
__global__ void k_add_residual_rmsnorm_f16(
    __half* __restrict__ x,
    const __half* __restrict__ addend,
    __half* __restrict__ norm_out,
    const float* __restrict__ weight,
    int dim, float eps) {
    int row = blockIdx.x;
    __half* xr = x + (size_t)row * dim;
    const __half* ar = addend + (size_t)row * dim;
    __half* nr = norm_out + (size_t)row * dim;

    __shared__ float s_sum[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = blockDim.x >> 5;

    float sq = 0.0f;
    const bool use_h2 = ((dim & 1) == 0);
    const int dim2 = dim >> 1;
    const bool cache_reg = (use_h2 && dim2 <= blockDim.x * 4);
    float2 reg[4];
    if (cache_reg) {
        __half2* xr2 = reinterpret_cast<__half2*>(xr);
        const __half2* ar2 = reinterpret_cast<const __half2*>(ar);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * blockDim.x;
            if (i < dim2) {
                __half2 v2 = __hadd2(xr2[i], ar2[i]);
                xr2[i] = v2;
                float2 vf = __half22float2(v2);
                reg[k] = vf;
                sq += vf.x * vf.x + vf.y * vf.y;
            }
        }
    } else if (use_h2) {
        __half2* xr2 = reinterpret_cast<__half2*>(xr);
        const __half2* ar2 = reinterpret_cast<const __half2*>(ar);
        for (int i = tid; i < dim2; i += blockDim.x) {
            __half2 v2 = __hadd2(xr2[i], ar2[i]);
            xr2[i] = v2;
            float2 vf = __half22float2(v2);
            sq += vf.x * vf.x + vf.y * vf.y;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float v = __half2float(xr[i]) + __half2float(ar[i]);
            xr[i] = __float2half(v);
            sq += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffff, sq, off);
    }
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < n_warps; ++w) total += s_sum[w];
        s_sum[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = s_sum[0];
    if (cache_reg) {
        __half2* nr2 = reinterpret_cast<__half2*>(nr);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * blockDim.x;
            if (i < dim2) {
                float2 vf = reg[k];
                int c = i << 1;
                nr2[i] = __floats2half2_rn(
                    vf.x * inv_rms * __ldg(&weight[c]),
                    vf.y * inv_rms * __ldg(&weight[c + 1]));
            }
        }
    } else if (use_h2) {
        const __half2* xr2 = reinterpret_cast<const __half2*>(xr);
        __half2* nr2 = reinterpret_cast<__half2*>(nr);
        for (int i = tid; i < dim2; i += blockDim.x) {
            float2 vf = __half22float2(xr2[i]);
            int c = i << 1;
            nr2[i] = __floats2half2_rn(
                vf.x * inv_rms * __ldg(&weight[c]),
                vf.y * inv_rms * __ldg(&weight[c + 1]));
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            nr[i] = __float2half(__half2float(xr[i]) * inv_rms * __ldg(&weight[i]));
        }
    }
}

void launch_add_residual_rmsnorm_f16(
    __half* x, const __half* addend, __half* norm_out, const float* weight,
    int rows, int dim, float eps, cudaStream_t stream) {
    int threads = (dim >= 512) ? 256 : 128;
    k_add_residual_rmsnorm_f16<<<rows, threads, 0, stream>>>(
        x, addend, norm_out, weight, dim, eps);
}

// Fused x += pos_embed[sq]; norm_out = rmsnorm(x) * weight (1 block per row)
__global__ void k_add_pos_embed_rmsnorm_f16(
    __half* __restrict__ x,
    const __half* __restrict__ pos_embed,
    __half* __restrict__ norm_out,
    const float* __restrict__ weight,
    int dim, float eps) {
    int row = blockIdx.x;
    int sq_idx = row % N_SQ;
    __half* xr = x + (size_t)row * dim;
    const __half* pr = pos_embed + (size_t)sq_idx * dim;
    __half* nr = norm_out + (size_t)row * dim;

    __shared__ float s_sum[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = blockDim.x >> 5;

    float sq = 0.0f;
    const bool use_h2 = ((dim & 1) == 0);
    const int dim2 = dim >> 1;
    const bool cache_reg = (use_h2 && dim2 <= blockDim.x * 4);
    float2 reg[4];
    if (cache_reg) {
        __half2* xr2 = reinterpret_cast<__half2*>(xr);
        const __half2* pr2 = reinterpret_cast<const __half2*>(pr);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * blockDim.x;
            if (i < dim2) {
                __half2 v2 = __hadd2(xr2[i], pr2[i]);
                xr2[i] = v2;
                float2 vf = __half22float2(v2);
                reg[k] = vf;
                sq += vf.x * vf.x + vf.y * vf.y;
            }
        }
    } else if (use_h2) {
        __half2* xr2 = reinterpret_cast<__half2*>(xr);
        const __half2* pr2 = reinterpret_cast<const __half2*>(pr);
        for (int i = tid; i < dim2; i += blockDim.x) {
            __half2 v2 = __hadd2(xr2[i], pr2[i]);
            xr2[i] = v2;
            float2 vf = __half22float2(v2);
            sq += vf.x * vf.x + vf.y * vf.y;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float v = __half2float(xr[i]) + __half2float(pr[i]);
            xr[i] = __float2half(v);
            sq += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffff, sq, off);
    }
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < n_warps; ++w) total += s_sum[w];
        s_sum[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = s_sum[0];
    if (cache_reg) {
        __half2* nr2 = reinterpret_cast<__half2*>(nr);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * blockDim.x;
            if (i < dim2) {
                float2 vf = reg[k];
                int c = i << 1;
                nr2[i] = __floats2half2_rn(
                    vf.x * inv_rms * __ldg(&weight[c]),
                    vf.y * inv_rms * __ldg(&weight[c + 1]));
            }
        }
    } else if (use_h2) {
        const __half2* xr2 = reinterpret_cast<const __half2*>(xr);
        __half2* nr2 = reinterpret_cast<__half2*>(nr);
        for (int i = tid; i < dim2; i += blockDim.x) {
            float2 vf = __half22float2(xr2[i]);
            int c = i << 1;
            nr2[i] = __floats2half2_rn(
                vf.x * inv_rms * __ldg(&weight[c]),
                vf.y * inv_rms * __ldg(&weight[c + 1]));
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            nr[i] = __float2half(__half2float(xr[i]) * inv_rms * __ldg(&weight[i]));
        }
    }
}

void launch_add_pos_embed_rmsnorm_f16(
    __half* x, const __half* pos_embed, __half* norm_out, const float* weight,
    int batch, int dim, float eps, cudaStream_t stream) {
    int threads = (dim >= 512) ? 256 : 128;
    k_add_pos_embed_rmsnorm_f16<<<batch * N_SQ, threads, 0, stream>>>(
        x, pos_embed, norm_out, weight, dim, eps);
}

// ── Tensor Core Attention helpers ─────────────────────────────────────────────

// Splits QKV [B, 80, 3*C] -> Q, K, V [B*H, 80, hd] with fused Q/K RMSNorm.
// 1 warp (32 threads) per (b, h, sq). Works for any head_dim <= 128.
__global__ void k_qkv_qknorm_split_f16(
    const __half* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    __half* __restrict__ q_bh,
    __half* __restrict__ k_bh,
    __half* __restrict__ v_bh,
    int heads, int head_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sq = blockIdx.y * (blockDim.x >> 5) + warp_id;
    if (sq >= N_SQ) return;

    int bh = blockIdx.x;
    int b = bh / heads;
    int h = bh % heads;
    int d_model = heads * head_dim;
    int qkv_stride = 3 * d_model;
    const __half* q_in = qkv + ((size_t)b * N_SQ + sq) * qkv_stride + h * head_dim;
    const __half* k_in = q_in + d_model;
    const __half* v_in = k_in + d_model;
    size_t out_base = ((size_t)bh * N_SQ + sq) * head_dim;

    float qv[4], kv[4];
    float q_sq = 0.0f, k_sq = 0.0f;
    int n_it = 0;
    for (int d = lane; d < head_dim; d += 32) {
        float qx = __half2float(q_in[d]);
        float kx = __half2float(k_in[d]);
        qv[n_it] = qx;
        kv[n_it] = kx;
        q_sq += qx * qx;
        k_sq += kx * kx;
        v_bh[out_base + d] = v_in[d];
        ++n_it;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_sq += __shfl_xor_sync(0xffffffff, q_sq, off);
        k_sq += __shfl_xor_sync(0xffffffff, k_sq, off);
    }
    float inv_hd = 1.0f / (float)head_dim;
    float q_inv = rsqrtf(q_sq * inv_hd + 1e-6f);
    float k_inv = rsqrtf(k_sq * inv_hd + 1e-6f);
    int j = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_bh[out_base + d] = __float2half(qv[j] * q_inv * __ldg(&q_norm_w[d]));
        k_bh[out_base + d] = __float2half(kv[j] * k_inv * __ldg(&k_norm_w[d]));
        ++j;
    }
}

void launch_qkv_qknorm_split_f16(
    const __half* qkv,
    const float* q_norm_w, const float* k_norm_w,
    __half* q_bh, __half* k_bh, __half* v_bh,
    int batch, int heads, int head_dim, cudaStream_t stream) {
    // 4 warps/block -> 20 blocks cover 80 squares
    dim3 grid(batch * heads, 20);
    k_qkv_qknorm_split_f16<<<grid, 128, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, q_bh, k_bh, v_bh, heads, head_dim);
}

// Fused RPB + Smolgen + Softmax in-place on scores [B*H, 80, 80].
// 1 warp (32 threads) per (bh, row_i); 4 warps/block -> 20 blocks cover 80 rows.
__global__ void k_attn_bias_softmax_f16(
    __half* __restrict__ scores,
    const __half* __restrict__ rpb,
    const __half* __restrict__ smolgen,
    int heads, bool has_smolgen) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.y * (blockDim.x >> 5) + warp_id;
    if (i >= N_SQ) return;

    int bh = blockIdx.x;
    int h = bh % heads;
    size_t row_off = ((size_t)bh * N_SQ + i) * N_SQ;
    size_t rpb_off = ((size_t)h * N_SQ + i) * N_SQ;

    __half* sc_row = scores + row_off;
    const __half* rpb_row = rpb + rpb_off;
    const __half* sm_row = has_smolgen ? (smolgen + row_off) : nullptr;

    // 80 <= 3 * 32 = 96
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
    int j0 = lane;
    int j1 = lane + 32;
    int j2 = lane + 64;
    v0 = __half2float(sc_row[j0]) + __half2float(__ldg(&rpb_row[j0]));
    if (has_smolgen) v0 += __half2float(sm_row[j0]);
    v1 = __half2float(sc_row[j1]) + __half2float(__ldg(&rpb_row[j1]));
    if (has_smolgen) v1 += __half2float(sm_row[j1]);
    float m_max = fmaxf(v0, v1);
    if (j2 < N_SQ) {
        v2 = __half2float(sc_row[j2]) + __half2float(__ldg(&rpb_row[j2]));
        if (has_smolgen) v2 += __half2float(sm_row[j2]);
        m_max = fmaxf(m_max, v2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, off));
    }

    float e0 = expf(v0 - m_max);
    float e1 = expf(v1 - m_max);
    float e2 = (j2 < N_SQ) ? expf(v2 - m_max) : 0.0f;
    float denom = e0 + e1 + e2;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        denom += __shfl_xor_sync(0xffffffff, denom, off);
    }
    float inv_denom = 1.0f / denom;

    sc_row[j0] = __float2half(e0 * inv_denom);
    sc_row[j1] = __float2half(e1 * inv_denom);
    if (j2 < N_SQ) {
        sc_row[j2] = __float2half(e2 * inv_denom);
    }
}

void launch_attn_bias_softmax_f16(
    __half* scores,
    const __half* rpb,
    const __half* smolgen,
    int batch, int heads, bool has_smolgen, cudaStream_t stream) {
    dim3 grid(batch * heads, 20);
    k_attn_bias_softmax_f16<<<grid, 128, 0, stream>>>(
        scores, rpb, smolgen, heads, has_smolgen);
}

// Merges heads [B*H, 80, hd] -> [B, 80, C]
__global__ void k_attn_merge_heads_f16_h2(
    const __half2* __restrict__ attn_bh, __half2* __restrict__ attn_out,
    int total2, int heads, int hd2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total2) return;
    int d_model2 = heads * hd2;
    int c2 = idx % d_model2;
    int tmp = idx / d_model2;
    int sq = tmp % N_SQ;
    int b = tmp / N_SQ;
    int h = c2 / hd2;
    int d2 = c2 % hd2;
    attn_out[idx] = attn_bh[((size_t)(b * heads + h) * N_SQ + sq) * hd2 + d2];
}

__global__ void k_attn_merge_heads_f16(
    const __half* __restrict__ attn_bh, __half* __restrict__ attn_out,
    int total, int heads, int hd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d_model = heads * hd;
    int c = idx % d_model;
    int tmp = idx / d_model;
    int sq = tmp % N_SQ;
    int b = tmp / N_SQ;
    int h = c / hd;
    int d = c % hd;
    attn_out[idx] = attn_bh[((size_t)(b * heads + h) * N_SQ + sq) * hd + d];
}

void launch_attn_merge_heads_f16(
    const __half* attn_bh, __half* attn_out,
    int batch, int heads, int head_dim, cudaStream_t stream) {
    int total = batch * N_SQ * heads * head_dim;
    int threads = 256;
    if ((head_dim & 1) == 0) {
        int total2 = total >> 1;
        k_attn_merge_heads_f16_h2<<<(total2 + threads - 1) / threads, threads, 0, stream>>>(
            reinterpret_cast<const __half2*>(attn_bh),
            reinterpret_cast<__half2*>(attn_out),
            total2, heads, head_dim >> 1);
    } else {
        k_attn_merge_heads_f16<<<(total + threads - 1) / threads, threads, 0, stream>>>(
            attn_bh, attn_out, total, heads, head_dim);
    }
}

// ── SwiGLU (vectorized half2) ─────────────────────────────────────────────────

__global__ void k_swiglu_f16_h2(
    const __half2* __restrict__ win_out, __half2* __restrict__ swiglu_out, int total2, int hidden2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total2) return;
    int r = idx / hidden2;
    int c2 = idx % hidden2;
    const __half2* src = win_out + (size_t)r * 2 * hidden2;
    float2 g = __half22float2(src[c2]);
    float2 v = __half22float2(src[hidden2 + c2]);
    swiglu_out[idx] = __floats2half2_rn(silu_f(g.x) * v.x, silu_f(g.y) * v.y);
}

__global__ void k_swiglu_f16(
    const __half* __restrict__ win_out, __half* __restrict__ swiglu_out, int total, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / hidden;
    int c = idx % hidden;
    const __half* src = win_out + (size_t)r * 2 * hidden;
    float g = __half2float(src[c]);
    float v = __half2float(src[hidden + c]);
    swiglu_out[idx] = __float2half(silu_f(g) * v);
}

void launch_swiglu_f16(
    const __half* win_out, __half* swiglu_out, int rows, int hidden, cudaStream_t stream) {
    int total = rows * hidden;
    int threads = 256;
    if ((hidden & 1) == 0) {
        int total2 = total >> 1;
        k_swiglu_f16_h2<<<(total2 + threads - 1) / threads, threads, 0, stream>>>(
            reinterpret_cast<const __half2*>(win_out),
            reinterpret_cast<__half2*>(swiglu_out),
            total2, hidden >> 1);
    } else {
        k_swiglu_f16<<<(total + threads - 1) / threads, threads, 0, stream>>>(
            win_out, swiglu_out, total, hidden);
    }
}

// ── AttentionPolicyHead helpers ───────────────────────────────────────────────

__global__ void k_extract_ranks_6_7_f16_h2(
    const __half2* __restrict__ x,
    __half2* __restrict__ r6_out,
    __half2* __restrict__ r7_out,
    int total2, int ch2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total2) return;
    int span2 = BOARD_W * ch2;
    int b = idx / span2;
    int off = idx % span2;
    size_t x_base = (size_t)b * N_SQ * ch2 + off;
    r6_out[idx] = x[x_base + 60 * ch2];
    r7_out[idx] = x[x_base + 70 * ch2];
}

void launch_extract_ranks_6_7_f16(
    const __half* x, __half* r6_out, __half* r7_out,
    int batch, int channels, cudaStream_t stream) {
    int total2 = (batch * BOARD_W * channels) >> 1;
    int threads = 256;
    k_extract_ranks_6_7_f16_h2<<<(total2 + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<const __half2*>(x),
        reinterpret_cast<__half2*>(r6_out),
        reinterpret_cast<__half2*>(r7_out),
        total2, channels >> 1);
}

__global__ void k_attn_policy_promo_f16(
    const __half* __restrict__ pq, const __half* __restrict__ pk,
    float* __restrict__ policy_out, int d_promo, float scale, bool accumulate) {
    int b = blockIdx.x;
    int idx = threadIdx.x; // 0..599 (10*10*6)
    if (idx >= 600) return;
    int p = idx % N_PROMO;
    int tmp = idx / N_PROMO;
    int tf = tmp % BOARD_W;
    int ff = tmp / BOARD_W;
    const __half2* pq2 = reinterpret_cast<const __half2*>(
        pq + (((size_t)b * BOARD_W + ff) * N_PROMO + p) * d_promo);
    const __half2* pk2 = reinterpret_cast<const __half2*>(
        pk + ((size_t)b * BOARD_W + tf) * d_promo);
    int d2 = d_promo >> 1;
    float dot = 0.0f;
    for (int d = 0; d < d2; ++d) {
        float2 a = __half22float2(pq2[d]);
        float2 c = __half22float2(pk2[d]);
        dot += a.x * c.x + a.y * c.y;
    }
    size_t out_idx = (size_t)b * POLICY_SIZE + 6400 + idx;
    if (accumulate) {
        policy_out[out_idx] += dot * scale;
    } else {
        policy_out[out_idx] = dot * scale;
    }
}

void launch_attn_policy_promo_f16(
    const __half* pq, const __half* pk,
    float* policy_out,
    int batch, int d_promo, cudaStream_t stream, bool accumulate) {
    k_attn_policy_promo_f16<<<batch, 608, 0, stream>>>(
        pq, pk, policy_out, d_promo, rsqrtf((float)d_promo), accumulate);
}

// ── Cast FP16 -> FP32 ─────────────────────────────────────────────────────────

__global__ void k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __half2float(src[idx]);
}

void launch_f16_to_f32(const __half* src, float* dst, int n, cudaStream_t stream) {
    int threads = 256;
    k_f16_to_f32<<<(n + threads - 1) / threads, threads, 0, stream>>>(src, dst, n);
}

} // namespace cb
