// Muse-Glimmer 视觉编码器（ViT-50 + adapter）的 CUDA 辅助算子。
// 量化的层内线性投影仍走既有 mmvq/mmq 后端；这里只提供视觉特有的
// patchify、2D RoPE、LayerNorm、GELU、行列重排与无 mask 的分组注意力所需的
// GEMM/softmax 原语。全部以默认流发射，与 CudaBackend 的顺序一致。
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdlib.h>

namespace {

struct VisCublas {
    cublasHandle_t h;
    void* ws;
};

__global__ void k_im2col(const float* __restrict__ img, float* __restrict__ out,
                         int W, int H, int patch) {
    const int npx = W / patch;
    const int npy = H / patch;
    const int n_patch = npx * npy;
    const int K = patch * patch * 3;
    const int total = n_patch * K;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += blockDim.x * gridDim.x) {
        const int k = idx % K;
        const int p = idx / K;
        const int px = p % npx;
        const int py = p / npx;
        const int kx = k % patch;
        const int t = k / patch;
        const int ky = t % patch;
        const int c = t / patch;
        out[idx] = img[((py * patch + ky) * W + (px * patch + kx)) * 3 + c];
    }
}

__global__ void k_add_pos_bilinear(float* __restrict__ x, const float* __restrict__ table,
                                   int gw, int gh, int side, int d) {
    const int n = gw * gh;
    const long total = (long)n * d;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)blockDim.x * gridDim.x) {
        const int p = (int)(idx / d);
        const int c = (int)(idx % d);
        const int ox = p % gw;
        const int oy = p / gw;
        float fx = ((float)ox + 0.5f) * (float)side / (float)gw - 0.5f;
        float fy = ((float)oy + 0.5f) * (float)side / (float)gh - 0.5f;
        int x0 = (int)floorf(fx);
        int y0 = (int)floorf(fy);
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        if (x0 < 0) x0 = 0;
        if (x0 > side - 1) x0 = side - 1;
        if (x1 < 0) x1 = 0;
        if (x1 > side - 1) x1 = side - 1;
        if (y0 < 0) y0 = 0;
        if (y0 > side - 1) y0 = side - 1;
        if (y1 < 0) y1 = 0;
        if (y1 > side - 1) y1 = side - 1;
        float dx = fx - (float)x0;
        float dy = fy - (float)y0;
        if (dx < 0.0f) dx = 0.0f;
        if (dx > 1.0f) dx = 1.0f;
        if (dy < 0.0f) dy = 0.0f;
        if (dy > 1.0f) dy = 1.0f;
        const float a = table[((long)y0 * side + x0) * d + c];
        const float b = table[((long)y0 * side + x1) * d + c];
        const float cc = table[((long)y1 * side + x0) * d + c];
        const float dd = table[((long)y1 * side + x1) * d + c];
        x[idx] += a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + dd * dx * dy;
    }
}

__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w,
                            const float* __restrict__ b, float* __restrict__ out,
                            int rows, int d, float eps) {
    __shared__ float sh[256];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* r = x + (long)row * d;
    float sum = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) sum += r[i];
    sh[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float mean = sh[0] / (float)d;
    float var = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = r[i] - mean;
        var += v * v;
    }
    sh[tid] = var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sh[0] / (float)d + eps);
    float* o = out + (long)row * d;
    for (int i = tid; i < d; i += blockDim.x) o[i] = (r[i] - mean) * inv * w[i] + b[i];
}

__global__ void k_add_bias(float* __restrict__ x, const float* __restrict__ bias,
                           long rows, int n) {
    const long total = rows * n;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)blockDim.x * gridDim.x) {
        x[idx] += bias[idx % n];
    }
}

__device__ __forceinline__ float gelu_erf(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
}

__global__ void k_bias_gelu(float* __restrict__ x, const float* __restrict__ bias,
                            long rows, int n) {
    const long total = rows * n;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)blockDim.x * gridDim.x) {
        const float v = x[idx] + bias[idx % n];
        x[idx] = gelu_erf(v);
    }
}

__global__ void k_bias_resid(float* __restrict__ out, const float* __restrict__ proj,
                             const float* __restrict__ bias, const float* __restrict__ resid,
                             long rows, int n) {
    const long total = rows * n;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)blockDim.x * gridDim.x) {
        out[idx] = proj[idx] + bias[idx % n] + resid[idx];
    }
}

__global__ void k_bias_rope2d(float* __restrict__ x, const float* __restrict__ bias,
                              const float* __restrict__ pw, const float* __restrict__ ph,
                              int rows, int heads, int hd, float base, int do_rope) {
    const int total = rows * heads;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += blockDim.x * gridDim.x) {
        const int r = idx / heads;
        const int h = idx % heads;
        float* p = x + (long)r * heads * hd + h * hd;
        const float* b = bias + h * hd;
        for (int d = 0; d < hd; ++d) p[d] += b[d];
        if (!do_rope) continue;
        const int half = hd / 2;
        const int np = half / 2;
        const float step = powf(base, -2.0f / (float)half);
        float theta = pw[r];
        for (int j = 0; j < np; ++j) {
            const float c = cosf(theta), s = sinf(theta);
            const float u = p[2 * j], v = p[2 * j + 1];
            p[2 * j] = u * c - v * s;
            p[2 * j + 1] = u * s + v * c;
            theta *= step;
        }
        theta = ph[r];
        for (int j = 0; j < np; ++j) {
            const float c = cosf(theta), s = sinf(theta);
            const float u = p[half + 2 * j], v = p[half + 2 * j + 1];
            p[half + 2 * j] = u * c - v * s;
            p[half + 2 * j + 1] = u * s + v * c;
            theta *= step;
        }
    }
}

__global__ void k_gather_rows(float* __restrict__ dst, const float* __restrict__ src,
                              const float* __restrict__ idx, int rows, int d) {
    const long total = (long)rows * d;
    for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < total;
         k += (long)blockDim.x * gridDim.x) {
        const int r = (int)(k / d);
        const int c = (int)(k % d);
        const int s = (int)idx[r];
        dst[k] = src[(long)s * d + c];
    }
}

__global__ void k_pixel_shuffle(float* __restrict__ dst, const float* __restrict__ src,
                                const float* __restrict__ idx, int n_out, int d) {
    const long total = (long)n_out * 4 * d;
    const int stride = 4 * d;
    for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < total;
         k += (long)blockDim.x * gridDim.x) {
        const int o = (int)(k / stride);
        const int rem = (int)(k % stride);
        const int c = rem / 4;
        const int s = rem % 4;
        const int src_row = (int)idx[o * 4 + s];
        dst[k] = src[(long)src_row * d + c];
    }
}

__global__ void k_gelu_inplace(float* __restrict__ x, long n) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long)blockDim.x * gridDim.x) {
        x[i] = gelu_erf(x[i]);
    }
}

__global__ void k_softmax_rows(float* __restrict__ s, int n, float scale) {
    __shared__ float sh[256];
    const int row = blockIdx.x;
    float* r = s + (long)row * n;
    const int tid = threadIdx.x;
    float m = -INFINITY;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = r[i] * scale;
        r[i] = v;
        if (v > m) m = v;
    }
    sh[tid] = m;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) sh[tid] = fmaxf(sh[tid], sh[tid + step]);
        __syncthreads();
    }
    m = sh[0];
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float e = expf(r[i] - m);
        r[i] = e;
        sum += e;
    }
    sh[tid] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) sh[tid] += sh[tid + step];
        __syncthreads();
    }
    const float inv = 1.0f / sh[0];
    for (int i = tid; i < n; i += blockDim.x) r[i] *= inv;
}

} // namespace

extern "C" int wk_vis_cublas_create(void** out, size_t ws_bytes) {
    if (!out) return -1;
    VisCublas* st = (VisCublas*)calloc(1, sizeof(VisCublas));
    if (!st) return -1;
    cublasStatus_t rc = cublasCreate(&st->h);
    if (rc != CUBLAS_STATUS_SUCCESS) {
        free(st);
        return -(int)rc - 1;
    }
    cublasSetStream(st->h, 0);
    if (ws_bytes > 0) {
        if (cudaMalloc(&st->ws, ws_bytes) != cudaSuccess) {
            cublasDestroy(st->h);
            free(st);
            return -2;
        }
        cublasSetWorkspace(st->h, st->ws, ws_bytes);
    }
    *out = st;
    return 0;
}

extern "C" void wk_vis_cublas_destroy(void* handle) {
    if (!handle) return;
    VisCublas* st = (VisCublas*)handle;
    if (st->h) cublasDestroy(st->h);
    if (st->ws) cudaFree(st->ws);
    free(st);
}

extern "C" int wk_vis_sgemm(void* handle, int transA, int transB,
                            int M, int N, int K,
                            const float* A, int ldA, const float* B, int ldB,
                            float* C, int ldC, float alpha, float beta) {
    if (!handle) return -1;
    VisCublas* st = (VisCublas*)handle;
    // Row-major C = op(A)*op(B) is column-major C^T = op(B)^T * op(A)^T.
    const cublasOperation_t ta = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t tb = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t rc = cublasSgemm(st->h, ta, tb, N, M, K, &alpha, B, ldB, A, ldA, &beta, C, ldC);
    return rc == CUBLAS_STATUS_SUCCESS ? 0 : -(int)rc - 1;
}

extern "C" int wk_vis_im2col(const float* img, float* out, int W, int H, int patch) {
    const int npx = W / patch, npy = H / patch;
    const int total = npx * npy * patch * patch * 3;
    const int blocks = (total + 255) / 256;
    k_im2col<<<blocks, 256>>>(img, out, W, H, patch);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_add_pos_bilinear(float* x, const float* table, int gw, int gh, int side, int d) {
    const long total = (long)gw * gh * d;
    const int blocks = (int)((total + 255) / 256);
    k_add_pos_bilinear<<<(blocks > 65535 ? 65535 : blocks), 256>>>(x, table, gw, gh, side, d);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_layernorm(const float* x, const float* w, const float* b, float* out,
                                int rows, int d, float eps) {
    k_layernorm<<<rows, 256>>>(x, w, b, out, rows, d, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_add_bias(float* x, const float* bias, int rows, int n) {
    const long total = (long)rows * n;
    const int blocks = (int)((total + 255) / 256);
    k_add_bias<<<blocks, 256>>>(x, bias, rows, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_bias_gelu(float* x, const float* bias, int rows, int n) {
    const long total = (long)rows * n;
    const int blocks = (int)((total + 255) / 256);
    k_bias_gelu<<<blocks, 256>>>(x, bias, rows, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_bias_resid(float* out, const float* proj, const float* bias,
                                 const float* resid, int rows, int n) {
    const long total = (long)rows * n;
    const int blocks = (int)((total + 255) / 256);
    k_bias_resid<<<blocks, 256>>>(out, proj, bias, resid, rows, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_bias_rope2d(float* x, const float* bias, const float* pw, const float* ph,
                                  int rows, int heads, int hd, float base, int do_rope) {
    const int total = rows * heads;
    const int blocks = (total + 255) / 256;
    k_bias_rope2d<<<blocks, 256>>>(x, bias, pw, ph, rows, heads, hd, base, do_rope);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_gather_rows(float* dst, const float* src, const float* idx, int rows, int d) {
    const long total = (long)rows * d;
    const int blocks = (int)((total + 255) / 256);
    k_gather_rows<<<blocks, 256>>>(dst, src, idx, rows, d);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_pixel_shuffle(float* dst, const float* src, const float* idx, int n_out, int d) {
    const long total = (long)n_out * 4 * d;
    const int blocks = (int)((total + 255) / 256);
    k_pixel_shuffle<<<blocks, 256>>>(dst, src, idx, n_out, d);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_gelu_inplace(float* x, long n) {
    const int blocks = (int)((n + 255) / 256);
    k_gelu_inplace<<<blocks, 256>>>(x, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int wk_vis_softmax_rows(float* s, int rows, int n, float scale) {
    k_softmax_rows<<<rows, 256>>>(s, n, scale);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
