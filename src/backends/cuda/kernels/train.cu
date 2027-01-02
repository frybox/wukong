// train.cu -- 训练用设备内核（CPU 参考实现 src/backends/cpu/x86/host_ops.c 的 CUDA 对等）。
//
// 提供：
//   * cuBLAS 列主序 f32 GEMM 的薄封装（Zig 侧按行主序布局组合前向/反向/LoRA GEMM）；
//   * 分块 softmax 交叉熵（前向 loss 与 dlogits 一次算完，语义同
//     `wk_host_softmax_ce_chunk_f32`）；
//   * AdamW（语义同 `wk_host_adamw_f32`）；
//   * RMSNorm / L2Norm / SwiGLU / NEOX RoPE 的反向，embedding 查表与梯度散射。
//
// 前向的 RMSNorm / L2Norm / SwiGLU / RoPE 复用已有推理内核（`wk_launch_rmsnorm`、
// `wk_launch_l2norm`、`wk_launch_swiglu`、`wk_launch_rope_rows_dim`），不在此重复实现。
// 归约顺序与 glibc 的超越函数和 CPU 参考不同，数值在 f32 容差内一致（对拍测试见
// src/backends/cuda/train.zig）。

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include "api.h"

static constexpr int kTrainThreads = 256;

// ---------------------------------------------------------------------------
// cuBLAS
// ---------------------------------------------------------------------------

extern "C" int wk_train_blas_create(void **handle, void *stream) {
    if (!handle) return (int)cudaErrorInvalidValue;
    cublasHandle_t h;
    cublasStatus_t rc = cublasCreate(&h);
    if (rc == CUBLAS_STATUS_SUCCESS && stream) rc = cublasSetStream(h, (cudaStream_t)stream);
    if (rc != CUBLAS_STATUS_SUCCESS) return (int)rc;
    *handle = h;
    return (int)cudaSuccess;
}

extern "C" void wk_train_blas_destroy(void *handle) {
    if (handle) cublasDestroy((cublasHandle_t)handle);
}

// 列主序 f32 GEMM：C(m×n) = alpha·op(A)·op(B) + beta·C。
// `trans_a`/`trans_b` 非零表示转置；所有矩阵按列主序解释，与 cublasGemmEx 一致。
extern "C" int wk_train_gemm_f32(void *handle, int trans_a, int trans_b, int m, int n, int k,
                                 float alpha, const float *a, int lda, const float *b, int ldb,
                                 float beta, float *c, int ldc, void *stream) {
    if (m <= 0 || n <= 0 || k <= 0) return (int)cudaSuccess;
    cublasHandle_t h = (cublasHandle_t)handle;
    if (!h) return (int)CUBLAS_STATUS_INVALID_VALUE;
    if (stream) {
        cublasStatus_t sr = cublasSetStream(h, (cudaStream_t)stream);
        if (sr != CUBLAS_STATUS_SUCCESS) return (int)sr;
    }
    return (int)cublasGemmEx(h, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                             trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha,
                             (const void *)a, CUDA_R_32F, lda, (const void *)b, CUDA_R_32F, ldb,
                             &beta, (void *)c, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT);
}

// ---------------------------------------------------------------------------
// 块内归约（调用方保证 blockDim.x 是 32 的倍数且所有线程一起到达）
// ---------------------------------------------------------------------------

__device__ __forceinline__ float train_block_reduce_sum(float v, float *shared) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    float total = 0.f;
    if (warp == 0) {
        total = lane < warps ? shared[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
        if (lane == 0) shared[0] = total;
    }
    __syncthreads();
    total = shared[0];
    __syncthreads(); // shared 可被下一次归约复用
    return total;
}

__device__ __forceinline__ float train_block_reduce_max(float v, float *shared) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    float total = -3.4e38f;
    if (warp == 0) {
        total = lane < warps ? shared[lane] : -3.4e38f;
        for (int off = 16; off > 0; off >>= 1)
            total = fmaxf(total, __shfl_down_sync(0xffffffffu, total, off));
        if (lane == 0) shared[0] = total;
    }
    __syncthreads();
    total = shared[0];
    __syncthreads();
    return total;
}

// ---------------------------------------------------------------------------
// 逐元素
// ---------------------------------------------------------------------------

static __global__ void k_train_axpy(float *__restrict__ dst, const float *__restrict__ src, int n,
                                    float scale) {
    const int i = (int)((size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x);
    if (i < n) dst[i] += scale * src[i];
}

extern "C" int wk_train_axpy_f32(float *dst, const float *src, int n, float scale, void *stream) {
    if (n <= 0) return (int)cudaSuccess;
    const int blocks = (n + kTrainThreads - 1) / kTrainThreads;
    k_train_axpy<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(dst, src, n, scale);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// AdamW（解耦权重衰减）：与 wk_host_adamw_f32 同式，bc1/bc2 在主机侧算好传入。
// ---------------------------------------------------------------------------

static __global__ void k_train_adamw(float *w, const float *g, float *m, float *v, int n,
                                     float lr, float beta1, float beta2, float eps, float wd,
                                     float bc1, float bc2) {
    const int i = (int)((size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float gi = g[i];
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float mi = beta1 * m[i] + one_m_b1 * gi;
    const float vi = beta2 * v[i] + one_m_b2 * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const float m_hat = mi / bc1;
    const float v_hat = vi / bc2;
    w[i] = w[i] - lr * wd * w[i] - lr * m_hat / (sqrtf(v_hat) + eps);
}

extern "C" int wk_train_adamw_f32(float *w, const float *g, float *m, float *v, int n,
                                  float lr, float beta1, float beta2, float eps, float wd,
                                  int step, void *stream) {
    if (n <= 0 || step <= 0) return (int)cudaSuccess;
    const float bc1 = 1.0f - powf(beta1, (float)step);
    const float bc2 = 1.0f - powf(beta2, (float)step);
    const int blocks = (n + kTrainThreads - 1) / kTrainThreads;
    k_train_adamw<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(w, g, m, v, n, lr, beta1, beta2,
                                                                     eps, wd, bc1, bc2);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 分块 softmax 交叉熵（每个 row 一个 block）
// ---------------------------------------------------------------------------

static __global__ void k_train_ce_chunk(float *__restrict__ dlogits, float *__restrict__ row_losses,
                                        const float *__restrict__ logits,
                                        const int *__restrict__ targets, const float *__restrict__ mask,
                                        int vocab) {
    const int r = blockIdx.x;
    __shared__ float shared[32];
    const float *lr = logits + (size_t)r * (size_t)vocab;
    float *dr = dlogits + (size_t)r * (size_t)vocab;
    if (mask && mask[r] == 0.0f) {
        for (int v = threadIdx.x; v < vocab; v += blockDim.x) dr[v] = 0.0f;
        if (row_losses && threadIdx.x == 0) row_losses[r] = 0.0f;
        return;
    }
    const int target = targets[r];

    float mx = -3.4e38f;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    mx = train_block_reduce_max(mx, shared);

    float sum = 0.0f;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) sum += expf(lr[v] - mx);
    sum = train_block_reduce_sum(sum, shared);

    const float inv = 1.0f / sum;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
        float p = expf(lr[v] - mx) * inv;
        if (v == target) p -= 1.0f;
        dr[v] = p;
    }
    if (row_losses && threadIdx.x == 0) {
        const float tgt = (target >= 0 && target < vocab) ? lr[target] : mx;
        row_losses[r] = (mx + logf(sum)) - tgt;
    }
}

extern "C" int wk_train_ce_chunk_f32(float *dlogits, float *row_losses, const float *logits,
                                     const int *targets, int rows, int vocab, void *stream) {
    if (rows <= 0 || vocab <= 0) return (int)cudaSuccess;
    k_train_ce_chunk<<<rows, kTrainThreads, 0, (cudaStream_t)stream>>>(dlogits, row_losses, logits,
                                                                       targets, nullptr, vocab);
    return (int)cudaGetLastError();
}

extern "C" int wk_train_ce_chunk_masked_f32(float *dlogits, float *row_losses, const float *logits,
                                            const int *targets, const float *mask, int rows, int vocab,
                                            void *stream) {
    if (rows <= 0 || vocab <= 0) return (int)cudaSuccess;
    k_train_ce_chunk<<<rows, kTrainThreads, 0, (cudaStream_t)stream>>>(dlogits, row_losses, logits,
                                                                       targets, mask, vocab);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 归一化 / 激活 / 旋转反向
// ---------------------------------------------------------------------------

// RMSNorm 反向（权重冻结，只回传 dx）：
//   dx_i = inv*w_i*dy_i - (inv^3/n) * x_i * Σ_j(dy_j*w_j*x_j)
static __global__ void k_train_rmsnorm_bwd(float *__restrict__ dx, const float *__restrict__ x,
                                           const float *__restrict__ w,
                                           const float *__restrict__ dy, int n, float eps) {
    const int r = blockIdx.x;
    __shared__ float shared[32];
    const float *xr = x + (size_t)r * (size_t)n;
    const float *dyr = dy + (size_t)r * (size_t)n;
    float *dxr = dx + (size_t)r * (size_t)n;

    float ss = 0.0f;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = xr[i];
        ss += xi * xi;
        dot += dyr[i] * (w ? w[i] : 1.0f) * xi;
    }
    ss = train_block_reduce_sum(ss, shared);
    dot = train_block_reduce_sum(dot, shared);
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    const float coef = inv * inv * inv / (float)n * dot;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float wi = w ? w[i] : 1.0f;
        dxr[i] = inv * wi * dyr[i] - coef * xr[i];
    }
}

extern "C" int wk_train_rmsnorm_bwd_f32(float *dx, const float *x, const float *w, const float *dy,
                                        int rows, int n, float eps, void *stream) {
    if (rows <= 0 || n <= 0) return (int)cudaSuccess;
    k_train_rmsnorm_bwd<<<rows, kTrainThreads, 0, (cudaStream_t)stream>>>(dx, x, w, dy, n, eps);
    return (int)cudaGetLastError();
}

// L2Norm 反向（eps 在平方和内部）：
//   dx_i = inv*dy_i - inv^3 * x_i * Σ_j(x_j*dy_j)
static __global__ void k_train_l2norm_bwd(float *__restrict__ dx, const float *__restrict__ x,
                                          const float *__restrict__ dy, int n, float eps) {
    const int r = blockIdx.x;
    __shared__ float shared[32];
    const float *xr = x + (size_t)r * (size_t)n;
    const float *dyr = dy + (size_t)r * (size_t)n;
    float *dxr = dx + (size_t)r * (size_t)n;

    float ss = 0.0f;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = xr[i];
        ss += xi * xi;
        dot += xi * dyr[i];
    }
    ss = train_block_reduce_sum(ss, shared);
    dot = train_block_reduce_sum(dot, shared);
    const float inv = 1.0f / sqrtf(ss + eps);
    const float coef = inv * inv * inv * dot;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dxr[i] = inv * dyr[i] - coef * xr[i];
}

extern "C" int wk_train_l2norm_bwd_f32(float *dx, const float *x, const float *dy, int rows, int n,
                                       float eps, void *stream) {
    if (rows <= 0 || n <= 0) return (int)cudaSuccess;
    k_train_l2norm_bwd<<<rows, kTrainThreads, 0, (cudaStream_t)stream>>>(dx, x, dy, n, eps);
    return (int)cudaGetLastError();
}

// SwiGLU 反向（覆写 dgate/dup）：
//   forward: out = silu(gate) * up
//   dgate = dy * up * s * (1 + gate*(1-s)), dup = dy * silu(gate)
static __global__ void k_train_swiglu_bwd(float *__restrict__ dgate, float *__restrict__ dup,
                                          const float *__restrict__ gate,
                                          const float *__restrict__ up,
                                          const float *__restrict__ dy, int n) {
    const int i = (int)((size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float g = gate[i];
    const float s = 1.0f / (1.0f + expf(-g));
    if (dgate) dgate[i] = dy[i] * up[i] * s * (1.0f + g * (1.0f - s));
    if (dup) dup[i] = dy[i] * (g * s);
}

extern "C" int wk_train_swiglu_bwd_f32(float *dgate, float *dup, const float *gate, const float *up,
                                       const float *dy, int n, void *stream) {
    if (n <= 0) return (int)cudaSuccess;
    const int blocks = (n + kTrainThreads - 1) / kTrainThreads;
    k_train_swiglu_bwd<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(dgate, dup, gate, up, dy,
                                                                          n);
    return (int)cudaGetLastError();
}

// NEOX RoPE 反向：对梯度左乘旋转矩阵的转置（等价于 -theta 旋转）。
// `grad` 布局 [rows][heads][hd]，每头只旋转前 `rotary_dim` 维，按 (j, j+half) 配对。
static constexpr int kTrainHeadsPerBlock = 8;

static __global__ void k_train_rope_neox_bwd(float *__restrict__ grad, int rows, int heads, int hd,
                                             int rotary_dim, int pos0, float base) {
    const int lane = threadIdx.x & 31;
    const int local = threadIdx.x >> 5;
    const int rh = blockIdx.x * kTrainHeadsPerBlock + local;
    if (rh >= rows * heads) return;
    const int pos = pos0 + rh / heads;
    float *hp = grad + (size_t)rh * (size_t)hd;
    const int half = rotary_dim >> 1;
    for (int j = lane; j < half; j += 32) {
        const float theta = (float)pos * powf(base, -2.0f * (float)j / (float)rotary_dim);
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float a = hp[j];
        const float b = hp[j + half];
        hp[j] = a * c + b * s;
        hp[j + half] = -a * s + b * c;
    }
}

extern "C" int wk_train_rope_neox_bwd_f32(float *grad, int rows, int heads, int hd, int rotary_dim,
                                          int pos0, float base, void *stream) {
    if (rows <= 0 || heads <= 0 || hd <= 0 || rotary_dim < 2 || rotary_dim > hd)
        return (int)cudaSuccess;
    const int total = rows * heads;
    const int blocks = (total + kTrainHeadsPerBlock - 1) / kTrainHeadsPerBlock;
    k_train_rope_neox_bwd<<<blocks, 32 * kTrainHeadsPerBlock, 0, (cudaStream_t)stream>>>(
        grad, rows, heads, hd, rotary_dim, pos0, base);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Embedding：查表与梯度散射（d_emb 由调用方预先清零）
// ---------------------------------------------------------------------------

static __global__ void k_train_embed_gather(float *__restrict__ out, const float *__restrict__ emb,
                                            const int *__restrict__ ids, int tokens, int hidden) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)tokens * (size_t)hidden) return;
    const int t = (int)(idx / (size_t)hidden);
    const int j = (int)(idx % (size_t)hidden);
    out[idx] = emb[(size_t)ids[t] * (size_t)hidden + (size_t)j];
}

extern "C" int wk_train_embed_gather_f32(float *out, const float *emb, const int *ids, int tokens,
                                         int hidden, void *stream) {
    if (tokens <= 0 || hidden <= 0) return (int)cudaSuccess;
    const size_t total = (size_t)tokens * (size_t)hidden;
    const int blocks = (int)((total + kTrainThreads - 1) / kTrainThreads);
    k_train_embed_gather<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(out, emb, ids, tokens,
                                                                            hidden);
    return (int)cudaGetLastError();
}

static __global__ void k_train_embed_scatter_add(float *__restrict__ d_emb,
                                                 const float *__restrict__ dx,
                                                 const int *__restrict__ ids, int tokens,
                                                 int hidden) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)tokens * (size_t)hidden) return;
    const int t = (int)(idx / (size_t)hidden);
    const int j = (int)(idx % (size_t)hidden);
    atomicAdd(&d_emb[(size_t)ids[t] * (size_t)hidden + (size_t)j], dx[idx]);
}

extern "C" int wk_train_embed_scatter_add_f32(float *d_emb, const float *dx, const int *ids,
                                              int tokens, int hidden, void *stream) {
    if (tokens <= 0 || hidden <= 0) return (int)cudaSuccess;
    const size_t total = (size_t)tokens * (size_t)hidden;
    const int blocks = (int)((total + kTrainThreads - 1) / kTrainThreads);
    k_train_embed_scatter_add<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(d_emb, dx, ids,
                                                                                 tokens, hidden);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 因果 GQA 注意力（含输出 sigmoid 门控）前向/反向
//
// 语义与 `wk_host_attn_backward_f32` 及 `engines/tune/qwen35/attn.zig` 的注意力段一致：
//   gout[r,h,j] = sigmoid(gate[r,h,j]) * Σ_{t<=pos0+r} softmax(q[r,h]·k[t,kvh]*scale) v[t,kvh,j]
// q/gate/gout/dq/dgate 布局 [rows][heads*hd]；k/v 布局 [total_keys][kv_heads*hd]；
// kvh = h / (heads / kv_heads)。反向：dq/dk/dv 累加（调用方清零），dgate 覆写。
// 每个 (row, head) 一个 block；动态共享内存放 probs[limit]（反向另加 dpv[hd]），
// 因此对单 block 动态共享内存上限（48 KiB）内的序列长度有效（seq <= 约 1 万）。
// ---------------------------------------------------------------------------

static __global__ void k_train_attn_fwd(float *__restrict__ gout, const float *__restrict__ q,
                                        const float *__restrict__ gate, const float *__restrict__ k,
                                        const float *__restrict__ v, int pos0, int total_keys,
                                        int heads, int kv_heads, int hd, float scale) {
    extern __shared__ float smem[];
    __shared__ float red[32];
    const int bh = blockIdx.x;
    const int r = bh / heads;
    const int h = bh % heads;
    int limit = pos0 + r + 1;
    if (limit > total_keys) limit = total_keys;
    if (limit <= 0) return;
    const int gqa = heads / kv_heads;
    const int kvh = h / gqa;
    const int kvd = kv_heads * hd;
    const float *qh = q + (size_t)bh * hd;
    const float *gh = gate + (size_t)bh * hd;
    float *oh = gout + (size_t)bh * hd;

    for (int t = threadIdx.x; t < limit; t += blockDim.x) {
        const float *kt = k + (size_t)t * kvd + kvh * hd;
        float acc = 0.0f;
        for (int i = 0; i < hd; ++i) acc += qh[i] * kt[i];
        smem[t] = acc * scale;
    }
    __syncthreads();
    float mx = -3.4e38f;
    for (int t = threadIdx.x; t < limit; t += blockDim.x) mx = fmaxf(mx, smem[t]);
    mx = train_block_reduce_max(mx, red);
    float sum = 0.0f;
    for (int t = threadIdx.x; t < limit; t += blockDim.x) {
        const float e = expf(smem[t] - mx);
        smem[t] = e;
        sum += e;
    }
    sum = train_block_reduce_sum(sum, red);
    const float inv = 1.0f / sum;
    for (int t = threadIdx.x; t < limit; t += blockDim.x) smem[t] *= inv;
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float pv = 0.0f;
        for (int t = 0; t < limit; ++t) pv += smem[t] * v[(size_t)t * kvd + kvh * hd + j];
        const float s = 1.0f / (1.0f + expf(-gh[j]));
        oh[j] = pv * s;
    }
}

static __global__ void k_train_attn_bwd(float *__restrict__ dq, float *__restrict__ dk,
                                        float *__restrict__ dv, float *__restrict__ dgate,
                                        const float *__restrict__ q, const float *__restrict__ gate,
                                        const float *__restrict__ k, const float *__restrict__ v,
                                        const float *__restrict__ dy, int pos0, int total_keys,
                                        int heads, int kv_heads, int hd, float scale) {
    extern __shared__ float smem[];
    __shared__ float red[32];
    const int bh = blockIdx.x;
    const int r = bh / heads;
    const int h = bh % heads;
    int limit = pos0 + r + 1;
    if (limit > total_keys) limit = total_keys;
    if (limit <= 0) return;
    const int gqa = heads / kv_heads;
    const int kvh = h / gqa;
    const int kvd = kv_heads * hd;
    float *probs = smem;
    const int dpv_off = (limit + 3) & ~3;
    float *dpv = smem + dpv_off;

    const float *qh = q + (size_t)bh * hd;
    const float *gh = gate + (size_t)bh * hd;
    const float *dyh = dy + (size_t)bh * hd;
    float *dqh = dq + (size_t)bh * hd;
    float *dgh = dgate + (size_t)bh * hd;

    for (int t = threadIdx.x; t < limit; t += blockDim.x) {
        const float *kt = k + (size_t)t * kvd + kvh * hd;
        float acc = 0.0f;
        for (int i = 0; i < hd; ++i) acc += qh[i] * kt[i];
        probs[t] = acc * scale;
    }
    __syncthreads();
    float mx = -3.4e38f;
    for (int t = threadIdx.x; t < limit; t += blockDim.x) mx = fmaxf(mx, probs[t]);
    mx = train_block_reduce_max(mx, red);
    float sum = 0.0f;
    for (int t = threadIdx.x; t < limit; t += blockDim.x) {
        const float e = expf(probs[t] - mx);
        probs[t] = e;
        sum += e;
    }
    sum = train_block_reduce_sum(sum, red);
    const float inv = 1.0f / sum;
    for (int t = threadIdx.x; t < limit; t += blockDim.x) probs[t] *= inv;
    __syncthreads();

    // pv 与门控：dgate = dy·pv·s(1-s)，dpv = dy·s。
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float pv = 0.0f;
        for (int t = 0; t < limit; ++t) pv += probs[t] * v[(size_t)t * kvd + kvh * hd + j];
        const float s = 1.0f / (1.0f + expf(-gh[j]));
        const float d = dyh[j];
        dgh[j] = d * pv * s * (1.0f - s);
        dpv[j] = d * s;
    }
    __syncthreads();

    // dot = Σ_t probs[t] * dprobs[t]，dprobs[t] = dpv · v_t。
    float part = 0.0f;
    for (int t = threadIdx.x; t < limit; t += blockDim.x) {
        const float *vt = v + (size_t)t * kvd + kvh * hd;
        float acc = 0.0f;
        for (int j = 0; j < hd; ++j) acc += dpv[j] * vt[j];
        part += probs[t] * acc;
    }
    const float dot = train_block_reduce_sum(part, red);

    // ds_t 覆写 probs[t]；dk/dv 跨 block 原子累加（dq 切片块独占，无需原子）。
    for (int t = threadIdx.x; t < limit; t += blockDim.x) {
        const float *vt = v + (size_t)t * kvd + kvh * hd;
        float *dkt = dk + (size_t)t * kvd + kvh * hd;
        float *dvt = dv + (size_t)t * kvd + kvh * hd;
        float acc = 0.0f;
        for (int j = 0; j < hd; ++j) acc += dpv[j] * vt[j];
        const float pt = probs[t];
        const float ds = pt * (acc - dot) * scale;
        probs[t] = ds;
        for (int i = 0; i < hd; ++i) {
            atomicAdd(&dkt[i], ds * qh[i]);
            atomicAdd(&dvt[i], pt * dpv[i]);
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < limit; ++t) acc += probs[t] * k[(size_t)t * kvd + kvh * hd + j];
        dqh[j] += acc;
    }
}

static int train_attn_shared_bytes(int rows, int pos0, int total_keys, int hd) {
    int max_limit = pos0 + rows;
    if (max_limit > total_keys) max_limit = total_keys;
    if (max_limit <= 0) return 0;
    return (max_limit + 3) * (int)sizeof(float) + hd * (int)sizeof(float);
}

extern "C" int wk_train_attn_fwd_f32(float *gout, const float *q, const float *gate, const float *k,
                                     const float *v, int rows, int pos0, int total_keys, int heads,
                                     int kv_heads, int hd, float scale, void *stream) {
    if (rows <= 0 || total_keys <= 0 || heads <= 0 || kv_heads <= 0 || hd <= 0)
        return (int)cudaSuccess;
    if (heads % kv_heads != 0) return (int)cudaErrorInvalidValue;
    int max_limit = pos0 + rows;
    if (max_limit > total_keys) max_limit = total_keys;
    if (max_limit <= 0) return (int)cudaSuccess;
    const int smem = ((max_limit + 3) & ~3) * (int)sizeof(float);
    if (smem > 48 * 1024) return (int)cudaErrorInvalidValue;
    k_train_attn_fwd<<<rows * heads, 128, smem, (cudaStream_t)stream>>>(gout, q, gate, k, v, pos0,
                                                                        total_keys, heads, kv_heads,
                                                                        hd, scale);
    return (int)cudaGetLastError();
}

extern "C" int wk_train_attn_bwd_f32(float *dq, float *dk, float *dv, float *dgate,
                                     const float *q, const float *gate, const float *k,
                                     const float *v, const float *dy, int rows, int pos0,
                                     int total_keys, int heads, int kv_heads, int hd, float scale,
                                     void *stream) {
    if (rows <= 0 || total_keys <= 0 || heads <= 0 || kv_heads <= 0 || hd <= 0)
        return (int)cudaSuccess;
    if (heads % kv_heads != 0) return (int)cudaErrorInvalidValue;
    int max_limit = pos0 + rows;
    if (max_limit > total_keys) max_limit = total_keys;
    if (max_limit <= 0) return (int)cudaSuccess;
    const int smem = train_attn_shared_bytes(rows, pos0, total_keys, hd);
    if (smem > 48 * 1024) return (int)cudaErrorInvalidValue;
    k_train_attn_bwd<<<rows * heads, 128, smem, (cudaStream_t)stream>>>(dq, dk, dv, dgate, q, gate,
                                                                        k, v, dy, pos0, total_keys,
                                                                        heads, kv_heads, hd, scale);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// GDN 块训练算子（语义对齐 CPU 参考：backends/cpu/train.zig 的 gdn* 与
// host_ops.c 的 gdn_backward_head / gdn_gamma_backward）
// layout：qkv [tokens][cd]，q/k 段各 nk*kd，v 段 nv*vd（cd 按调用方给的步长）；
// beta/gamma/dbeta/dgamma/a_raw/b_raw [tokens][nv]；gout/dgout [tokens][nv*vd]。
// ---------------------------------------------------------------------------

static __global__ void k_train_gdn_gamma_beta(float *__restrict__ beta, float *__restrict__ gamma,
                                              const float *__restrict__ a_raw,
                                              const float *__restrict__ b_raw,
                                              const float *__restrict__ ssm_a,
                                              const float *__restrict__ dt_bias, int tokens, int nv) {
    const int idx = (int)((size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x);
    if (idx >= tokens * nv) return;
    const int hh = idx % nv;
    const float x = a_raw[idx] + dt_bias[hh];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    beta[idx] = 1.0f / (1.0f + expf(-b_raw[idx]));
    gamma[idx] = expf(ssm_a[hh] * sp);
}

extern "C" int wk_train_gdn_gamma_beta_f32(float *beta, float *gamma, const float *a_raw,
                                           const float *b_raw, const float *ssm_a,
                                           const float *dt_bias, int tokens, int nv, void *stream) {
    if (tokens <= 0 || nv <= 0) return (int)cudaSuccess;
    const int n = tokens * nv;
    const int blocks = (n + kTrainThreads - 1) / kTrainThreads;
    k_train_gdn_gamma_beta<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(beta, gamma, a_raw,
                                                                               b_raw, ssm_a, dt_bias,
                                                                               tokens, nv);
    return (int)cudaGetLastError();
}

static __global__ void k_train_gdn_conv_silu(float *__restrict__ qkv, float *__restrict__ pre,
                                             const float *__restrict__ qkv_raw,
                                             const float *__restrict__ conv_w, int tokens, int cd) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)tokens * (size_t)cd) return;
    const int t = (int)(idx / (size_t)cd);
    const int i = (int)(idx % (size_t)cd);
    float p = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const int t_src = t - 3 + k;
        if (t_src >= 0)
            p += conv_w[i * 4 + k] * qkv_raw[(size_t)t_src * cd + i];
    }
    pre[idx] = p;
    qkv[idx] = p / (1.0f + expf(-p));
}

extern "C" int wk_train_gdn_conv_silu_f32(float *qkv, float *pre, const float *qkv_raw,
                                          const float *conv_w, int tokens, int cd, void *stream) {
    if (tokens <= 0 || cd <= 0) return (int)cudaSuccess;
    const size_t total = (size_t)tokens * (size_t)cd;
    const int blocks = (int)((total + kTrainThreads - 1) / kTrainThreads);
    k_train_gdn_conv_silu<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(qkv, pre, qkv_raw,
                                                                              conv_w, tokens, cd);
    return (int)cudaGetLastError();
}

static __global__ void k_train_gdn_l2norm_qk(float *__restrict__ qkv, float *__restrict__ q_pre,
                                             float *__restrict__ k_pre, int nk, int kd, int cd,
                                             float qscale) {
    __shared__ float red[32];
    const int bh = blockIdx.x; // t * nk + hh
    const int t = bh / nk;
    const int hh = bh % nk;
    const int kqd = nk * kd;
    float *q = qkv + (size_t)t * cd + hh * kd;
    float *k = qkv + (size_t)t * cd + kqd + hh * kd;
    float *qp = q_pre + (size_t)t * kqd + hh * kd;
    float *kp = k_pre + (size_t)t * kqd + hh * kd;
    float ssq = 0.0f, ssk = 0.0f;
    for (int j = threadIdx.x; j < kd; j += blockDim.x) {
        const float qv = q[j], kv = k[j];
        qp[j] = qv;
        kp[j] = kv;
        ssq += qv * qv;
        ssk += kv * kv;
    }
    ssq = train_block_reduce_sum(ssq, red);
    ssk = train_block_reduce_sum(ssk, red);
    const float iq = 1.0f / sqrtf(ssq + 1e-6f) * qscale;
    const float ik = 1.0f / sqrtf(ssk + 1e-6f);
    for (int j = threadIdx.x; j < kd; j += blockDim.x) {
        q[j] *= iq;
        k[j] *= ik;
    }
}

extern "C" int wk_train_gdn_l2norm_qk_f32(float *qkv, float *q_pre, float *k_pre, int tokens,
                                          int nk, int kd, int cd, float qscale, void *stream) {
    if (tokens <= 0 || nk <= 0 || kd <= 0) return (int)cudaSuccess;
    k_train_gdn_l2norm_qk<<<tokens * nk, 128, 0, (cudaStream_t)stream>>>(qkv, q_pre, k_pre, nk, kd,
                                                                          cd, qscale);
    return (int)cudaGetLastError();
}

// 前向递推：每个 v 头一个 block；线程 j 独占状态列 j，无需块内同步。
static __global__ void k_train_gdn_recurrence(float *__restrict__ gout,
                                              const float *__restrict__ qkv,
                                              const float *__restrict__ beta,
                                              const float *__restrict__ gamma, float *__restrict__ state,
                                              int tokens, int nk, int nv, int kd, int vd, int cd) {
    const int hh = blockIdx.x;
    const int kh = hh % nk;
    const int kqd = nk * kd;
    const int vdim = nv * vd;
    float *S = state + (size_t)hh * (size_t)kd * (size_t)vd;
    for (int j = threadIdx.x; j < vd; j += blockDim.x) {
        for (int t = 0; t < tokens; ++t) {
            const float *qrow = qkv + (size_t)t * cd + kh * kd;
            const float *krow = qkv + (size_t)t * cd + kqd + kh * kd;
            const float *vrow = qkv + (size_t)t * cd + 2 * kqd + hh * vd;
            const float gam = gamma[t * nv + hh];
            const float bet = beta[t * nv + hh];
            float km = 0.0f;
            for (int i = 0; i < kd; ++i) {
                S[(size_t)i * vd + j] *= gam;
                km += S[(size_t)i * vd + j] * krow[i];
            }
            const float delta = bet * (vrow[j] - km);
            float out = 0.0f;
            for (int i = 0; i < kd; ++i) {
                float v = S[(size_t)i * vd + j] + krow[i] * delta;
                S[(size_t)i * vd + j] = v;
                out += v * qrow[i];
            }
            gout[(size_t)t * vdim + hh * vd + j] = out;
        }
    }
}

extern "C" int wk_train_gdn_recurrence_f32(float *gout, const float *qkv, const float *beta,
                                           const float *gamma, int tokens, int nk, int nv, int kd,
                                           int vd, int cd, void *stream) {
    if (tokens <= 0 || nk <= 0 || nv <= 0 || kd <= 0 || vd <= 0) return (int)cudaSuccess;
    float *state = nullptr;
    const size_t bytes = (size_t)nv * (size_t)kd * (size_t)vd * sizeof(float);
    cudaError_t rc = cudaMalloc(&state, bytes);
    if (rc != cudaSuccess) return (int)rc;
    rc = cudaMemsetAsync(state, 0, bytes, (cudaStream_t)stream);
    if (rc != cudaSuccess) {
        cudaFree(state);
        return (int)rc;
    }
    k_train_gdn_recurrence<<<nv, 128, 0, (cudaStream_t)stream>>>(gout, qkv, beta, gamma, state,
                                                                 tokens, nk, nv, kd, vd, cd);
    rc = cudaGetLastError();
    if (rc == cudaSuccess) rc = cudaDeviceSynchronize(); // 确保 temp 在释放前用完
    cudaFree(state);
    return (int)rc;
}

// 反向递推（单 v 头，一次调用处理一个头；launcher 按头循环）：
// 先重算 S_0..S_T 存入 scratch，再逆序反传；语义同 wk_host_gdn_backward_head_f32。
static __global__ void k_train_gdn_recurrence_bwd_head(
    float *__restrict__ dq, float *__restrict__ dk, float *__restrict__ dv,
    float *__restrict__ dbeta, float *__restrict__ dgamma, const float *__restrict__ dgout,
    const float *__restrict__ qkv, const float *__restrict__ beta, const float *__restrict__ gamma,
    float *__restrict__ scratch, int hh, int kh, int tokens, int nk, int nv, int kd, int vd, int cd) {
    __shared__ float red[32];
    const int kqd = nk * kd;
    const int vdim = nv * vd;
    const size_t state_elems = (size_t)kd * (size_t)vd;
    const size_t states_len = (size_t)(tokens + 1) * state_elems;
    float *states = scratch;
    float *dS = scratch + states_len;
    float *km_buf = dS + state_elems;
    float *delta_buf = km_buf + vd;
    float *dd_buf = delta_buf + vd;

    // 清零 S0 与 dS（states[0] = S0 = 0）。
    for (size_t e = threadIdx.x; e < state_elems; e += blockDim.x) {
        states[e] = 0.0f;
        dS[e] = 0.0f;
    }
    __syncthreads();
    // 前向重算 S_0..S_T（线程 j 独占列 j）。
    for (int j = threadIdx.x; j < vd; j += blockDim.x) {
        for (int t = 0; t < tokens; ++t) {
            const float *Sp = states + (size_t)t * state_elems;
            float *Sn = states + (size_t)(t + 1) * state_elems;
            const float *kt = qkv + (size_t)t * cd + kqd + kh * kd;
            const float *vt = qkv + (size_t)t * cd + 2 * kqd + hh * vd;
            const float gam = gamma[t * nv + hh];
            const float bet = beta[t * nv + hh];
            float km = 0.0f;
            for (int i = 0; i < kd; ++i) km += gam * Sp[(size_t)i * vd + j] * kt[i];
            const float delta = bet * (vt[j] - km);
            for (int i = 0; i < kd; ++i)
                Sn[(size_t)i * vd + j] = gam * Sp[(size_t)i * vd + j] + kt[i] * delta;
        }
    }
    __syncthreads();

    for (int t = tokens - 1; t >= 0; --t) {
        const float *Sp = states + (size_t)t * state_elems;
        const float *Sn = states + (size_t)(t + 1) * state_elems;
        const float *qt = qkv + (size_t)t * cd + kh * kd;
        const float *kt = qkv + (size_t)t * cd + kqd + kh * kd;
        const float *vt = qkv + (size_t)t * cd + 2 * kqd + hh * vd;
        const float *dot = dgout + (size_t)t * vdim + hh * vd;
        const float gam = gamma[t * nv + hh];
        const float bet = beta[t * nv + hh];

        // A: dq_t[i] += Sn[i,:]·dot；dS[i,j] += q_t[i]*dot[j]
        for (int i = threadIdx.x; i < kd; i += blockDim.x) {
            const float *row = Sn + (size_t)i * vd;
            float acc = 0.0f;
            for (int j = 0; j < vd; ++j) acc += row[j] * dot[j];
            dq[(size_t)t * kqd + kh * kd + i] += acc;
            const float qi = qt[i];
            float *ds = dS + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) ds[j] += qi * dot[j];
        }
        __syncthreads();
        // B: 重算 km/delta。
        for (int j = threadIdx.x; j < vd; j += blockDim.x) {
            float km = 0.0f;
            for (int i = 0; i < kd; ++i) km += gam * Sp[(size_t)i * vd + j] * kt[i];
            km_buf[j] = km;
            delta_buf[j] = bet * (vt[j] - km);
        }
        __syncthreads();
        // C: dd[j] = Σ_i k_t[i]*dS[i,j]；dv/dbeta 更新；dd 改为 dkm = -beta*dd。
        float local_db = 0.0f;
        for (int j = threadIdx.x; j < vd; j += blockDim.x) {
            float dd = 0.0f;
            for (int i = 0; i < kd; ++i) dd += kt[i] * dS[(size_t)i * vd + j];
            local_db += dd * (vt[j] - km_buf[j]);
            dv[(size_t)t * vdim + hh * vd + j] += bet * dd;
            dd_buf[j] = -bet * dd;
        }
        const float db = train_block_reduce_sum(local_db, red);
        if (threadIdx.x == 0) dbeta[t * nv + hh] = db;
        __syncthreads();
        // D/E: dk 与 dS_dec、dgamma。
        float local_dg = 0.0f;
        for (int i = threadIdx.x; i < kd; i += blockDim.x) {
            float acc = 0.0f, acc2 = 0.0f;
            const float ki = kt[i];
            float *ds = dS + (size_t)i * vd;
            const float *sp = Sp + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) {
                acc += ds[j] * delta_buf[j];
                acc2 += dd_buf[j] * (gam * sp[j]);
            }
            dk[(size_t)t * kqd + kh * kd + i] += acc + acc2;
            for (int j = 0; j < vd; ++j) {
                float v = ds[j] + ki * dd_buf[j];
                local_dg += v * sp[j];
                ds[j] = v * gam;
            }
        }
        const float dg = train_block_reduce_sum(local_dg, red);
        if (threadIdx.x == 0) dgamma[t * nv + hh] = dg;
        __syncthreads();
    }
}

extern "C" int wk_train_gdn_recurrence_bwd_f32(float *dq, float *dk, float *dv, float *dbeta,
                                               float *dgamma, const float *dgout, const float *qkv,
                                               const float *beta, const float *gamma, int tokens,
                                               int nk, int nv, int kd, int vd, int cd,
                                               void *stream) {
    if (tokens <= 0 || nk <= 0 || nv <= 0 || kd <= 0 || vd <= 0) return (int)cudaSuccess;
    // 单头直接落盘（共享 dq/dk 需累加，调用方先清零；dbeta/dgamma 每头独立写）。
    const size_t scratch_floats = (size_t)(tokens + 2) * (size_t)kd * (size_t)vd + 3 * (size_t)vd;
    float *scratch = nullptr;
    cudaError_t rc = cudaMalloc(&scratch, scratch_floats * sizeof(float));
    if (rc != cudaSuccess) return (int)rc;
    for (int hh = 0; hh < nv && rc == cudaSuccess; ++hh) {
        const int kh = hh % nk;
        k_train_gdn_recurrence_bwd_head<<<1, 128, 0, (cudaStream_t)stream>>>(
            dq, dk, dv, dbeta, dgamma, dgout, qkv, beta, gamma, scratch, hh, kh, tokens, nk, nv, kd,
            vd, cd);
        rc = cudaGetLastError();
    }
    if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
    cudaFree(scratch);
    return (int)rc;
}

static __global__ void k_train_gdn_gamma_bwd(float *__restrict__ da, float *__restrict__ db,
                                             const float *__restrict__ beta,
                                             const float *__restrict__ a_raw,
                                             const float *__restrict__ ssm_a,
                                             const float *__restrict__ dt_bias,
                                             const float *__restrict__ dbeta,
                                             const float *__restrict__ dgamma, int tokens, int nv) {
    const int idx = (int)((size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x);
    if (idx >= tokens * nv) return;
    const int hh = idx % nv;
    const float bet = beta[idx];
    const float x = a_raw[idx] + dt_bias[hh];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    const float gam = expf(ssm_a[hh] * sp);
    const float sig = 1.0f / (1.0f + expf(-x));
    db[idx] = dbeta[idx] * bet * (1.0f - bet);
    da[idx] = dgamma[idx] * gam * ssm_a[hh] * sig;
}

extern "C" int wk_train_gdn_gamma_bwd_f32(float *da, float *db, const float *beta,
                                          const float *a_raw, const float *ssm_a,
                                          const float *dt_bias, const float *dbeta,
                                          const float *dgamma, int tokens, int nv, void *stream) {
    if (tokens <= 0 || nv <= 0) return (int)cudaSuccess;
    const int n = tokens * nv;
    const int blocks = (n + kTrainThreads - 1) / kTrainThreads;
    k_train_gdn_gamma_bwd<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(
        da, db, beta, a_raw, ssm_a, dt_bias, dbeta, dgamma, tokens, nv);
    return (int)cudaGetLastError();
}

static __global__ void k_train_gdn_conv_silu_bwd(float *__restrict__ out,
                                                 const float *__restrict__ dqkv,
                                                 const float *__restrict__ pre,
                                                 const float *__restrict__ conv_w, int tokens,
                                                 int cd) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)tokens * (size_t)cd) return;
    const int tp = (int)(idx / (size_t)cd);
    const int i = (int)(idx % (size_t)cd);
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const int t = tp + k;
        if (t < tokens) {
            const float p = pre[(size_t)t * cd + i];
            const float s = 1.0f / (1.0f + expf(-p));
            const float dsilu = s * (1.0f + p * (1.0f - s));
            acc += dqkv[(size_t)t * cd + i] * dsilu * conv_w[i * 4 + (3 - k)];
        }
    }
    out[idx] = acc;
}

extern "C" int wk_train_gdn_conv_silu_bwd_f32(float *dqkv, const float *pre, const float *conv_w,
                                              int tokens, int cd, void *stream) {
    if (tokens <= 0 || cd <= 0) return (int)cudaSuccess;
    const size_t total = (size_t)tokens * (size_t)cd;
    float *tmp = nullptr;
    cudaError_t rc = cudaMalloc(&tmp, total * sizeof(float));
    if (rc != cudaSuccess) return (int)rc;
    const int blocks = (int)((total + kTrainThreads - 1) / kTrainThreads);
    k_train_gdn_conv_silu_bwd<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(tmp, dqkv, pre,
                                                                                  conv_w, tokens, cd);
    rc = cudaGetLastError();
    if (rc == cudaSuccess)
        rc = cudaMemcpyAsync(dqkv, tmp, total * sizeof(float), cudaMemcpyDeviceToDevice,
                             (cudaStream_t)stream);
    if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
    cudaFree(tmp);
    return (int)rc;
}

static __global__ void k_train_gdn_build_dqkv(float *__restrict__ dqkv, const float *__restrict__ dq,
                                              const float *__restrict__ dk,
                                              const float *__restrict__ dv, int tokens, int kqd,
                                              int vdim, int cd) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)tokens * (size_t)cd) return;
    const int t = (int)(idx / (size_t)cd);
    const int i = (int)(idx % (size_t)cd);
    float v;
    if (i < kqd)
        v = dq[(size_t)t * kqd + i];
    else if (i < 2 * kqd)
        v = dk[(size_t)t * kqd + (i - kqd)];
    else
        v = dv[(size_t)t * vdim + (i - 2 * kqd)];
    dqkv[idx] = v;
}

extern "C" int wk_train_gdn_build_dqkv_f32(float *dqkv, const float *dq, const float *dk,
                                           const float *dv, int tokens, int kqd, int vdim, int cd,
                                           void *stream) {
    if (tokens <= 0 || cd <= 0) return (int)cudaSuccess;
    const size_t total = (size_t)tokens * (size_t)cd;
    const int blocks = (int)((total + kTrainThreads - 1) / kTrainThreads);
    k_train_gdn_build_dqkv<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(dqkv, dq, dk, dv,
                                                                               tokens, kqd, vdim, cd);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 其余训练小算子：interleave_qg、mulSilu 前向/反向
// ---------------------------------------------------------------------------

static __global__ void k_train_interleave_qg(float *__restrict__ qg, const float *__restrict__ q,
                                             const float *__restrict__ gate, int heads, int hd) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int qd = heads * hd;
    const float *qt = q + (size_t)t * qd + (size_t)h * hd;
    const float *gt = gate + (size_t)t * qd + (size_t)h * hd;
    float *dst = qg + (size_t)t * 2 * qd + (size_t)h * 2 * hd;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        dst[i] = qt[i];
        dst[hd + i] = gt[i];
    }
}

extern "C" int wk_train_interleave_qg_f32(float *qg, const float *q, const float *gate, int tokens,
                                          int heads, int hd, void *stream) {
    if (tokens <= 0 || heads <= 0 || hd <= 0) return (int)cudaSuccess;
    dim3 grid((unsigned)heads, (unsigned)tokens);
    k_train_interleave_qg<<<grid, 128, 0, (cudaStream_t)stream>>>(qg, q, gate, heads, hd);
    return (int)cudaGetLastError();
}

static __global__ void k_train_mul_silu(float *__restrict__ out, const float *__restrict__ x,
                                        const float *__restrict__ gate, int n) {
    const int i = (int)((size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float g = gate[i];
    out[i] = x[i] * (g / (1.0f + expf(-g)));
}

extern "C" int wk_train_mul_silu_f32(float *out, const float *x, const float *gate, int n,
                                     void *stream) {
    if (n <= 0) return (int)cudaSuccess;
    const int blocks = (n + kTrainThreads - 1) / kTrainThreads;
    k_train_mul_silu<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(out, x, gate, n);
    return (int)cudaGetLastError();
}

static __global__ void k_train_mul_silu_bwd(float *__restrict__ dx, float *__restrict__ dgate,
                                            const float *__restrict__ dy, const float *__restrict__ x,
                                            const float *__restrict__ gate, int n) {
    const int i = (int)((size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float g = gate[i];
    const float s = 1.0f / (1.0f + expf(-g));
    dx[i] = dy[i] * (g * s);
    dgate[i] = dy[i] * x[i] * s * (1.0f + g * (1.0f - s));
}

extern "C" int wk_train_mul_silu_bwd_f32(float *dx, float *dgate, const float *dy,
                                         const float *x, const float *gate, int n, void *stream) {
    if (n <= 0) return (int)cudaSuccess;
    const int blocks = (n + kTrainThreads - 1) / kTrainThreads;
    k_train_mul_silu_bwd<<<blocks, kTrainThreads, 0, (cudaStream_t)stream>>>(dx, dgate, dy, x, gate,
                                                                            n);
    return (int)cudaGetLastError();
}
