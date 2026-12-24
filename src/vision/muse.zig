//! Muse-Glimmer 1.5 视觉编码器（mmproj，`clip.projector_type = muse-glimmer-1.5`）。
//!
//! 与 llama.cpp `tools/mtmd/models/muse-glimmer.cpp` 对齐：50 层 ViT（16 头、
//! d=1536、FFN=8960、LayerNorm、2D RoPE、3 层局部窗口 + 1 层全局注意力），
//! 2×2 像素重排（pixel shuffle）后接 `mm.0(6144→4096)+GELU_erf` →
//! `mm.1(4096→4096)+GELU_erf` → `mm.2(4096→6656)`。
//!
//! 主路径用 CUDA：量化线性投影复用 `CudaBackend` 的 matvecBatchK，视觉特有的
//! 逐元素/重排/注意力原语在 `src/backends/cuda/kernels/vision.cu`。
//! 无 CUDA 时退回 CPU 实现（同一套数学，方便测试与无卡环境）。

const std = @import("std");
const gguf = @import("../gguf.zig");
const model_source = @import("../model_source.zig");
const backend = @import("../backend.zig");
const backend_cpu = @import("../backends/cpu/backend.zig");
const image = @import("image.zig");

const A = std.mem.Allocator;
const Io = std.Io;
const Buf = backend.Buf;
const Exec = backend.Exec;
const LinearW = backend.LinearW;

const VisCuda = if (backend.cuda_built) struct {
    extern fn wk_vis_cublas_create(out: *?*anyopaque, ws_bytes: usize) c_int;
    extern fn wk_vis_cublas_destroy(h: ?*anyopaque) void;
    extern fn wk_vis_sgemm(h: ?*anyopaque, transA: c_int, transB: c_int, M: c_int, N: c_int, K: c_int, a: [*]const f32, ldA: c_int, b: [*]const f32, ldB: c_int, c: [*]f32, ldC: c_int, alpha: f32, beta: f32) c_int;
    extern fn wk_vis_im2col(img: [*]const f32, out: [*]f32, w: c_int, h: c_int, patch: c_int) c_int;
    extern fn wk_vis_add_pos_bilinear(x: [*]f32, table: [*]const f32, gw: c_int, gh: c_int, side: c_int, d: c_int) c_int;
    extern fn wk_vis_layernorm(x: [*]const f32, w: [*]const f32, b: [*]const f32, out: [*]f32, rows: c_int, d: c_int, eps: f32) c_int;
    extern fn wk_vis_add_bias(x: [*]f32, bias: [*]const f32, rows: c_int, n: c_int) c_int;
    extern fn wk_vis_bias_gelu(x: [*]f32, bias: [*]const f32, rows: c_int, n: c_int) c_int;
    extern fn wk_vis_bias_resid(out: [*]f32, proj: [*]const f32, bias: [*]const f32, resid: [*]const f32, rows: c_int, n: c_int) c_int;
    extern fn wk_vis_bias_rope2d(x: [*]f32, bias: [*]const f32, pw: [*]const f32, ph: [*]const f32, rows: c_int, heads: c_int, hd: c_int, base: f32, do_rope: c_int) c_int;
    extern fn wk_vis_gather_rows(dst: [*]f32, src: [*]const f32, idx: [*]const f32, rows: c_int, d: c_int) c_int;
    extern fn wk_vis_pixel_shuffle(dst: [*]f32, src: [*]const f32, idx: [*]const f32, n_out: c_int, d: c_int) c_int;
    extern fn wk_vis_gelu_inplace(x: [*]f32, n: c_long) c_int;
    extern fn wk_vis_softmax_rows(s: [*]f32, rows: c_int, n: c_int, scale: f32) c_int;

    fn ok(rc: c_int) !void {
        if (rc != 0) return error.VisionKernelFailed;
    }
} else struct {
    fn wk_vis_cublas_create(out: *?*anyopaque, ws_bytes: usize) c_int {
        _ = .{ out, ws_bytes };
        return -1;
    }
    fn wk_vis_cublas_destroy(h: ?*anyopaque) void {
        _ = h;
    }
    fn wk_vis_sgemm(h: ?*anyopaque, transA: c_int, transB: c_int, M: c_int, N: c_int, K: c_int, a: [*]const f32, ldA: c_int, b: [*]const f32, ldB: c_int, c: [*]f32, ldC: c_int, alpha: f32, beta: f32) c_int {
        _ = .{ h, transA, transB, M, N, K, a, ldA, b, ldB, c, ldC, alpha, beta };
        return -1;
    }
    fn wk_vis_im2col(img: [*]const f32, out: [*]f32, w: c_int, h: c_int, patch: c_int) c_int {
        _ = .{ img, out, w, h, patch };
        return -1;
    }
    fn wk_vis_add_pos_bilinear(x: [*]f32, table: [*]const f32, gw: c_int, gh: c_int, side: c_int, d: c_int) c_int {
        _ = .{ x, table, gw, gh, side, d };
        return -1;
    }
    fn wk_vis_layernorm(x: [*]const f32, w: [*]const f32, b: [*]const f32, out: [*]f32, rows: c_int, d: c_int, eps: f32) c_int {
        _ = .{ x, w, b, out, rows, d, eps };
        return -1;
    }
    fn wk_vis_add_bias(x: [*]f32, bias: [*]const f32, rows: c_int, n: c_int) c_int {
        _ = .{ x, bias, rows, n };
        return -1;
    }
    fn wk_vis_bias_gelu(x: [*]f32, bias: [*]const f32, rows: c_int, n: c_int) c_int {
        _ = .{ x, bias, rows, n };
        return -1;
    }
    fn wk_vis_bias_resid(out: [*]f32, proj: [*]const f32, bias: [*]const f32, resid: [*]const f32, rows: c_int, n: c_int) c_int {
        _ = .{ out, proj, bias, resid, rows, n };
        return -1;
    }
    fn wk_vis_bias_rope2d(x: [*]f32, bias: [*]const f32, pw: [*]const f32, ph: [*]const f32, rows: c_int, heads: c_int, hd: c_int, base: f32, do_rope: c_int) c_int {
        _ = .{ x, bias, pw, ph, rows, heads, hd, base, do_rope };
        return -1;
    }
    fn wk_vis_gather_rows(dst: [*]f32, src: [*]const f32, idx: [*]const f32, rows: c_int, d: c_int) c_int {
        _ = .{ dst, src, idx, rows, d };
        return -1;
    }
    fn wk_vis_pixel_shuffle(dst: [*]f32, src: [*]const f32, idx: [*]const f32, n_out: c_int, d: c_int) c_int {
        _ = .{ dst, src, idx, n_out, d };
        return -1;
    }
    fn wk_vis_gelu_inplace(x: [*]f32, n: c_long) c_int {
        _ = .{ x, n };
        return -1;
    }
    fn wk_vis_softmax_rows(s: [*]f32, rows: c_int, n: c_int, scale: f32) c_int {
        _ = .{ s, rows, n, scale };
        return -1;
    }
    fn ok(rc: c_int) !void {
        if (rc != 0) return error.BackendUnavailable;
    }
};

fn geluErf(v: f32) f32 {
    return 0.5 * v * (1.0 + erf(v * 0.7071067811865476));
}
extern fn erff(f32) f32;
fn erf(x: f32) f32 {
    return erff(x);
}

fn cpuGemm(transA: bool, transB: bool, m: usize, n: usize, k: usize, a: [*]const f32, lda: usize, b: [*]const f32, ldb: usize, c: [*]f32, ldc: usize, alpha: f32, beta: f32) void {
    var i: usize = 0;
    while (i < m) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var acc: f32 = 0;
            var t: usize = 0;
            while (t < k) : (t += 1) {
                const av = if (transA) a[t * lda + i] else a[i * lda + t];
                const bv = if (transB) b[j * ldb + t] else b[t * ldb + j];
                acc += av * bv;
            }
            const idx = i * ldc + j;
            c[idx] = alpha * acc + beta * c[idx];
        }
    }
}

fn cpuLayernorm(x: [*]const f32, w: [*]const f32, b: [*]const f32, out: [*]f32, rows: usize, d: usize, eps: f32) void {
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        const xr = x + r * d;
        var sum: f64 = 0;
        for (0..d) |i| sum += @floatCast(xr[i]);
        const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(d)));
        var var_: f64 = 0;
        for (0..d) |i| {
            const v: f64 = @as(f64, @floatCast(xr[i])) - @as(f64, @floatCast(mean));
            var_ += v * v;
        }
        const inv: f32 = 1.0 / @sqrt(@as(f32, @floatCast(var_ / @as(f64, @floatFromInt(d)))) + eps);
        const orow = out + r * d;
        for (0..d) |i| orow[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

fn cpuBias(x: [*]f32, bias: [*]const f32, rows: usize, n: usize) void {
    for (0..rows) |r| {
        for (0..n) |i| x[r * n + i] += bias[i];
    }
}

fn cpuBiasGelu(x: [*]f32, bias: [*]const f32, rows: usize, n: usize) void {
    for (0..rows) |r| for (0..n) |i| {
        const idx = r * n + i;
        x[idx] = geluErf(x[idx] + bias[i]);
    };
}

fn cpuBiasResid(out: [*]f32, proj: [*]const f32, bias: [*]const f32, resid: [*]const f32, rows: usize, n: usize) void {
    for (0..rows) |r| for (0..n) |i| {
        const idx = r * n + i;
        out[idx] = proj[idx] + bias[i] + resid[idx];
    };
}

fn cpuGeluInplace(x: [*]f32, n: usize) void {
    for (0..n) |i| x[i] = geluErf(x[i]);
}

fn cpuBiasRope2d(x: [*]f32, bias: [*]const f32, pw: [*]const f32, ph: [*]const f32, rows: usize, heads: usize, hd: usize, base: f32, do_rope: bool) void {
    const half = hd / 2;
    const np = half / 2;
    const step: f32 = std.math.pow(f32, base, -2.0 / @as(f32, @floatFromInt(half)));
    for (0..rows) |r| for (0..heads) |h| {
        const p = x + (r * heads + h) * hd;
        const bp = bias + h * hd;
        for (0..hd) |i| p[i] += bp[i];
        if (!do_rope) continue;
        var theta = pw[r];
        for (0..np) |j| {
            const c = @cos(theta);
            const s = @sin(theta);
            const u = p[2 * j];
            const v = p[2 * j + 1];
            p[2 * j] = u * c - v * s;
            p[2 * j + 1] = u * s + v * c;
            theta *= step;
        }
        theta = ph[r];
        for (0..np) |j| {
            const c = @cos(theta);
            const s = @sin(theta);
            const u = p[half + 2 * j];
            const v = p[half + 2 * j + 1];
            p[half + 2 * j] = u * c - v * s;
            p[half + 2 * j + 1] = u * s + v * c;
            theta *= step;
        }
    };
}

fn cpuGather(dst: [*]f32, src: [*]const f32, idx: [*]const f32, rows: usize, d: usize) void {
    for (0..rows) |r| {
        const s: usize = @intFromFloat(idx[r]);
        for (0..d) |c| dst[r * d + c] = src[s * d + c];
    }
}

fn cpuPixelShuffle(dst: [*]f32, src: [*]const f32, idx: [*]const f32, n_out: usize, d: usize) void {
    for (0..n_out) |o| for (0..4) |s| {
        const row: usize = @intFromFloat(idx[o * 4 + s]);
        for (0..d) |c| dst[o * 4 * d + c * 4 + s] = src[row * d + c];
    };
}

fn cpuSoftmax(s: [*]f32, n: usize, scale: f32) void {
    var m: f32 = -std.math.inf(f32);
    for (0..n) |i| {
        s[i] *= scale;
        if (s[i] > m) m = s[i];
    }
    var sum: f32 = 0;
    for (0..n) |i| {
        s[i] = @exp(s[i] - m);
        sum += s[i];
    }
    const inv = 1.0 / sum;
    for (0..n) |i| s[i] *= inv;
}

fn cpuAttention(q: [*]const f32, k: [*]const f32, v: [*]const f32, attn: [*]f32, scores: [*]f32, groups: []const Group, heads: usize, hd: usize) void {
    const d = heads * hd;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    for (groups) |g| {
        for (0..heads) |h| {
            for (0..g.size) |i| {
                const qi = q + (g.off + i) * d + h * hd;
                for (0..g.size) |j| {
                    const kj = k + (g.off + j) * d + h * hd;
                    var dot: f32 = 0;
                    for (0..hd) |t| dot += qi[t] * kj[t];
                    scores[j] = dot;
                }
                cpuSoftmax(scores, g.size, scale);
                for (0..hd) |t| {
                    var acc: f32 = 0;
                    for (0..g.size) |j| acc += scores[j] * v[(g.off + j) * d + h * hd + t];
                    attn[(g.off + i) * d + h * hd + t] = acc;
                }
            }
        }
    }
}

fn cpuIm2col(img: [*]const f32, out: [*]f32, w: usize, h: usize, patch: usize) void {
    const npx = w / patch;
    const npy = h / patch;
    const klen = patch * patch * 3;
    for (0..npy) |py| for (0..npx) |px| {
        const p = py * npx + px;
        for (0..3) |c| for (0..patch) |ky| for (0..patch) |kx| {
            const k = kx + patch * ky + patch * patch * c;
            out[p * klen + k] = img[((py * patch + ky) * w + (px * patch + kx)) * 3 + c];
        };
    };
}

fn cpuAddPos(x: [*]f32, table: [*]const f32, gw: usize, gh: usize, side: usize, d: usize) void {
    for (0..gh) |oy| for (0..gw) |ox| {
        const p = oy * gw + ox;
        const fx = (@as(f32, @floatFromInt(ox)) + 0.5) * @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gw)) - 0.5;
        const fy = (@as(f32, @floatFromInt(oy)) + 0.5) * @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gh)) - 0.5;
        const fxi: i32 = @intFromFloat(@floor(fx));
        const fyi: i32 = @intFromFloat(@floor(fy));
        const x0: usize = @intCast(std.math.clamp(fxi, 0, @as(i32, @intCast(side - 1))));
        const x1: usize = @intCast(std.math.clamp(fxi + 1, 0, @as(i32, @intCast(side - 1))));
        const y0: usize = @intCast(std.math.clamp(fyi, 0, @as(i32, @intCast(side - 1))));
        const y1: usize = @intCast(std.math.clamp(fyi + 1, 0, @as(i32, @intCast(side - 1))));
        const dx = std.math.clamp(fx - @as(f32, @floatFromInt(x0)), 0.0, 1.0);
        const dy = std.math.clamp(fy - @as(f32, @floatFromInt(y0)), 0.0, 1.0);
        for (0..d) |c| {
            const a = table[(y0 * side + x0) * d + c];
            const b = table[(y0 * side + x1) * d + c];
            const cc = table[(y1 * side + x0) * d + c];
            const dd = table[(y1 * side + x1) * d + c];
            x[p * d + c] += a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + dd * dx * dy;
        }
    };
}

// ---------------------------------------------------------------------------
// 图片预处理：muse_glimmer 网格与 Lanczos3 缩放
// ---------------------------------------------------------------------------

const GridInfo = struct {
    target_w: usize,
    target_h: usize,
    grid_w: usize,
    grid_h: usize,
    nx: usize,
    ny: usize,
    n_patches: usize,
    n_out: usize,
};

fn computeGrid(ow: usize, oh: usize, patch_hw: usize, max_tokens: usize) GridInfo {
    const i_nph: f64 = @as(f64, @floatFromInt(oh)) / @as(f64, @floatFromInt(patch_hw));
    const i_npw: f64 = @as(f64, @floatFromInt(ow)) / @as(f64, @floatFromInt(patch_hw));
    const ratio: f64 = if (i_nph > 0) i_npw / i_nph else 1.0;
    var nph = i_nph;
    var npw = i_npw;
    if (nph * npw > @as(f64, @floatFromInt(max_tokens))) {
        nph = @sqrt(@as(f64, @floatFromInt(max_tokens)) / ratio);
        npw = nph * ratio;
    }
    const hs = [_]i64{ @intFromFloat(@floor(nph)), @intFromFloat(@ceil(nph)) };
    const ws = [_]i64{ @intFromFloat(@floor(npw)), @intFromFloat(@ceil(npw)) };
    const target_ar = @as(f64, @floatFromInt(oh)) / @as(f64, @floatFromInt(ow));
    var best_nph: i64 = -1;
    var best_npw: i64 = -1;
    var best_d: f64 = std.math.inf(f64);
    for (hs) |h| for (ws) |w| {
        if (h < 1 or w < 1) continue;
        if (@as(u64, @intCast(h * w)) > @as(u64, @intCast(max_tokens))) continue;
        const d = @abs(@as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(w)) - target_ar);
        const n_tok = h * w;
        if (best_nph < 0 or d < best_d or (d == best_d and n_tok > best_nph * best_npw)) {
            best_d = d;
            best_nph = h;
            best_npw = w;
        }
    };
    if (best_nph < 0) {
        best_nph = @intFromFloat(std.math.clamp(@round(nph), 1, @as(f64, @floatFromInt(max_tokens))));
        best_npw = @intFromFloat(std.math.clamp(@round(npw), 1, @as(f64, @floatFromInt(max_tokens))));
    }
    const np_h: usize = @intCast(best_nph);
    const np_w: usize = @intCast(best_npw);
    return .{
        .target_w = np_w * patch_hw,
        .target_h = np_h * patch_hw,
        .grid_w = np_w * 2,
        .grid_h = np_h * 2,
        .nx = np_w,
        .ny = np_h,
        .n_patches = np_w * np_h * 4,
        .n_out = np_w * np_h,
    };
}

const Filter = struct {
    ksize: usize,
    bounds: []u32,
    weights: []f32,
};

fn sinc(v: f64) f64 {
    if (v == 0) return 1.0;
    const pv = v * std.math.pi;
    return @sin(pv) / pv;
}

fn lanczos(x: f64) f64 {
    if (x < -3.0 or x >= 3.0) return 0.0;
    return sinc(x) * sinc(x / 3.0);
}

fn buildFilter(a: A, in_size: usize, out_size: usize) !Filter {
    const scale: f64 = @as(f64, @floatFromInt(in_size)) / @as(f64, @floatFromInt(out_size));
    const filterscale = @max(1.0, scale);
    const support = 3.0 * filterscale;
    const ksize: usize = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;
    const bounds = try a.alloc(u32, out_size * 2);
    const weights = try a.alloc(f32, out_size * ksize);
    @memset(weights, 0);
    for (0..out_size) |xx| {
        const center = (@as(f64, @floatFromInt(xx)) + 0.5) * scale;
        const ss = 1.0 / filterscale;
        var xmin: i64 = @intFromFloat(@floor(center - support + 0.5));
        if (xmin < 0) xmin = 0;
        var xmax: i64 = @intFromFloat(@floor(center + support + 0.5));
        if (xmax > @as(i64, @intCast(in_size))) xmax = @as(i64, @intCast(in_size));
        const count: usize = @intCast(@max(xmax - xmin, 0));
        bounds[xx * 2] = @intCast(xmin);
        bounds[xx * 2 + 1] = @intCast(count);
        var ww: f64 = 0;
        for (0..count) |x| {
            const w = lanczos((@as(f64, @floatFromInt(@as(u64, @intCast(xmin)) + x)) - center + 0.5) * ss);
            weights[xx * ksize + x] = @floatCast(w);
            ww += w;
        }
        if (ww != 0) {
            for (0..count) |x| {
                weights[xx * ksize + x] = @floatCast(@as(f64, weights[xx * ksize + x]) / ww);
            }
        }
    }
    return .{ .ksize = ksize, .bounds = bounds, .weights = weights };
}

fn clipPixel(v: f64) u8 {
    const r: f64 = @round(v);
    if (r <= 0) return 0;
    if (r >= 255) return 255;
    return @intFromFloat(r);
}

fn resizeNormalized(a: A, img: image.Image, dst_w: usize, dst_h: usize, mean: [3]f32, sd: [3]f32) ![]f32 {
    const src_w: usize = @intCast(img.w);
    const src_h: usize = @intCast(img.h);
    const ch: usize = @intCast(img.channels);
    const stride: usize = @intCast(img.stride);
    const fx = try buildFilter(a, src_w, dst_w);
    defer a.free(fx.bounds);
    defer a.free(fx.weights);
    const fy = try buildFilter(a, src_h, dst_h);
    defer a.free(fy.bounds);
    defer a.free(fy.weights);
    const tmp = try a.alloc(u8, src_h * dst_w * 3);
    defer a.free(tmp);
    // 横向 Lanczos 到 u8
    for (0..src_h) |y| {
        const row = img.pixels + y * stride;
        for (0..dst_w) |ox| {
            const x0 = fx.bounds[ox * 2];
            const cnt = fx.bounds[ox * 2 + 1];
            const wbase = fx.weights.ptr + ox * fx.ksize;
            var acc = [3]f64{ 0, 0, 0 };
            for (0..cnt) |i| {
                const px = row + (x0 + i) * ch;
                const w: f64 = @floatCast(wbase[i]);
                acc[0] += @as(f64, @floatFromInt(px[0])) * w;
                acc[1] += @as(f64, @floatFromInt(px[1])) * w;
                acc[2] += @as(f64, @floatFromInt(px[2])) * w;
            }
            for (0..3) |c| {
                tmp[(y * dst_w + ox) * 3 + c] = clipPixel(acc[c]);
            }
        }
    }
    // 纵向 Lanczos，归一化到 f32
    const out = try a.alloc(f32, dst_h * dst_w * 3);
    for (0..dst_h) |oy| {
        const y0 = fy.bounds[oy * 2];
        const cnt = fy.bounds[oy * 2 + 1];
        const wbase = fy.weights.ptr + oy * fy.ksize;
        for (0..dst_w) |x| {
            var acc = [3]f64{ 0, 0, 0 };
            for (0..cnt) |i| {
                const p = tmp[((y0 + i) * dst_w + x) * 3 ..][0..3];
                const w: f64 = @floatCast(wbase[i]);
                acc[0] += @as(f64, @floatFromInt(p[0])) * w;
                acc[1] += @as(f64, @floatFromInt(p[1])) * w;
                acc[2] += @as(f64, @floatFromInt(p[2])) * w;
            }
            for (0..3) |c| {
                const v = clipPixel(acc[c]);
                const norm = (@as(f32, @floatFromInt(v)) / 255.0 - mean[c]) / sd[c];
                out[(oy * dst_w + x) * 3 + c] = norm;
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 权重、缓冲与编码入口
// ---------------------------------------------------------------------------

const Config = struct {
    d: usize,
    ff: usize,
    heads: usize,
    hd: usize,
    layers: usize,
    patch: usize,
    merge: usize,
    image_size: usize,
    eps: f32,
    rope_theta: f32 = 10000,
    mean: [3]f32,
    sd: [3]f32,
    proj_dim: usize,
    mm_hidden: usize,
    side: usize,
    max_out_tokens: usize,
};

const Layer = struct {
    ln1_w: Buf,
    ln1_b: Buf,
    ln2_w: Buf,
    ln2_b: Buf,
    q_w: LinearW,
    k_w: LinearW,
    v_w: LinearW,
    o_w: LinearW,
    q_b: Buf,
    k_b: Buf,
    v_b: Buf,
    o_b: Buf,
    up_w: LinearW,
    down_w: LinearW,
    up_b: Buf,
    down_b: Buf,
};

const Group = struct { off: usize, size: usize };

pub const Encoder = struct {
    arena: std.heap.ArenaAllocator,
    io: Io,
    loaded: *model_source.ModelSource.Loaded,
    exec: Exec,
    cuda: ?*@import("../backends/cuda/backend.zig").CudaBackend = null,
    cpu: ?*backend_cpu.CpuBackend = null,
    kind: backend.Kind,
    cfg: Config,
    layers: []Layer,
    pre_ln_w: Buf,
    pre_ln_b: Buf,
    post_ln_w: Buf,
    post_ln_b: Buf,
    patch_w: Buf,
    pos_table: Buf,
    mm0: LinearW,
    mm1: LinearW,
    mm2: LinearW,
    // 可复用工作缓冲（按最大 1024 输出 token = 4096 patch 分配）
    x: Buf,
    norm: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn: Buf,
    tmp: Buf,
    ff: Buf,
    mm_a: Buf,
    mm_b: Buf,
    mm_out: Buf,
    imgbuf: Buf,
    im2col: Buf,
    scores: Buf,
    sp_idx: Buf,
    rpos_w: Buf,
    rpos_h: Buf,
    shuffle_idx: Buf,
    cublas: ?*anyopaque = null,
    decoder: image.Decoder,
    max_patches: usize,
    max_out: usize,

    pub const Output = struct { nx: u32, ny: u32, emb: []f32 };

    pub fn open(parent: A, io: Io, path: []const u8, threads: usize, width: usize, prefer_cuda: bool) !*Encoder {
        const self = try parent.create(Encoder);
        self.cuda = null;
        self.cpu = null;
        self.cublas = null;
        errdefer parent.destroy(self);
        self.arena = .init(parent);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.io = io;
        const loaded = try a.create(model_source.ModelSource.Loaded);
        loaded.* = try model_source.load(a, io, path);
        self.loaded = loaded;
        const g = loaded.ggufFile() orelse return error.UnsupportedVisionLayout;
        if (!std.mem.eql(u8, g.getString("clip.vision.projector_type") orelse "", "muse-glimmer-1.5") and
            !std.mem.eql(u8, g.getString("clip.vision.projector_type") orelse "", "muse-glimmer"))
        {
            return error.IncompatibleVisionProjector;
        }
        const d: usize = @intCast(g.getUint("clip.vision.embedding_length") orelse return error.MissingVisionConfig);
        const ff: usize = @intCast(g.getUint("clip.vision.feed_forward_length") orelse return error.MissingVisionConfig);
        const heads: usize = @intCast(g.getUint("clip.vision.attention.head_count") orelse return error.MissingVisionConfig);
        const layers_n: usize = @intCast(g.getUint("clip.vision.block_count") orelse return error.MissingVisionConfig);
        const proj_dim: usize = @intCast(g.getUint("clip.vision.projection_dim") orelse return error.MissingVisionConfig);
        const patch: usize = @intCast(g.getUint("clip.vision.patch_size") orelse return error.MissingVisionConfig);
        const merge: usize = @intCast(g.getUint("clip.vision.spatial_merge_size") orelse 2);
        const image_size: usize = @intCast(g.getUint("clip.vision.image_size") orelse 896);
        if (proj_dim != width or d % heads != 0 or patch != 14 or merge != 2) return error.IncompatibleVisionProjector;
        const hd = d / heads;
        if (hd % 4 != 0) return error.InvalidVisionShape;
        const mean = try visionChannels(g, "clip.vision.image_mean");
        const sd = try visionChannels(g, "clip.vision.image_std");
        const pos_tensor = (try loaded.tensor(a, "v.position_embd.weight")) orelse return error.MissingVisionWeight;
        const pos_rows: usize = @intCast(pos_tensor.nElems() / d);
        const side: usize = @intFromFloat(@sqrt(@as(f64, @floatFromInt(pos_rows))));
        if (side * side != pos_rows) return error.InvalidVisionShape;
        const mm0_tv = (try loaded.tensor(a, "mm.0.weight")) orelse return error.MissingVisionWeight;
        const mm0_dims = mm0_tv.dims;
        const mm_hidden: usize = if (mm0_dims.len >= 2) @intCast(mm0_dims[1]) else return error.InvalidVisionShape;
        if (mm0_dims.len < 2 or mm0_dims[0] != 4 * d) return error.InvalidVisionShape;
        self.cfg = .{
            .d = d,
            .ff = ff,
            .heads = heads,
            .hd = hd,
            .layers = layers_n,
            .patch = patch,
            .merge = merge,
            .image_size = image_size,
            .eps = @floatCast(g.getFloat("clip.vision.attention.layer_norm_epsilon") orelse 1e-5),
            .mean = mean,
            .sd = sd,
            .proj_dim = proj_dim,
            .mm_hidden = mm_hidden,
            .side = side,
            .max_out_tokens = (image_size * image_size) / (patch * patch * merge * merge),
        };
        if (self.cfg.max_out_tokens == 0 or self.cfg.max_out_tokens > 4096) self.cfg.max_out_tokens = 1024;
        const max_out = self.cfg.max_out_tokens;
        const max_patches = max_out * merge * merge;
        self.max_patches = max_patches;
        self.max_out = max_out;

        if (prefer_cuda and backend.cuda_built and backend.cudaDeviceCount() > 0) {
            _ = backend.selectCudaDevice(0);
            const cb = try a.create(@import("../backends/cuda/backend.zig").CudaBackend);
            cb.* = @import("../backends/cuda/backend.zig").CudaBackend.initWithLoadedOnDeviceReserve(a, loaded, 0, 0);
            if (cb.cu == null) {
                a.destroy(cb);
                return error.BackendUnavailable;
            }
            self.cuda = cb;
            self.kind = .cuda;
            self.exec = cb.exec();
        } else {
            const cb = try a.create(backend_cpu.CpuBackend);
            cb.* = backend_cpu.CpuBackend.initWithLoaded(a, loaded);
            self.cpu = cb;
            self.kind = .cpu;
            self.exec = cb.exec();
        }
        // CudaBackend 的 `io` 字段由 setThreads 注入；不调用时路径里的
        // `Io.Clock.Timestamp.now(self.io, ...)` 会解引用未初始化指针。
        self.exec.setThreads(io, if (threads == 0) 4 else threads);
        errdefer self.freeBackend();
        const widest = @max(ff, @max(d, @max(4 * d, self.cfg.mm_hidden)));
        try self.exec.allocScratch(widest);
        try self.exec.allocScratchK(widest, 1024);

        if (self.kind == .cuda) {
            const hs: ?*anyopaque = null;
            var handle = hs;
            if (VisCuda.wk_vis_cublas_create(&handle, 64 << 20) != 0 or handle == null) return error.CudaKernelFailed;
            self.cublas = handle;
        }

        self.pre_ln_w = try self.exec.loadVecF32("v.pre_ln.weight");
        self.pre_ln_b = try self.exec.loadVecF32("v.pre_ln.bias");
        self.post_ln_w = try self.exec.loadVecF32("v.post_ln.weight");
        self.post_ln_b = try self.exec.loadVecF32("v.post_ln.bias");
        self.mm0 = try self.exec.loadLinear("mm.0.weight");
        self.mm1 = try self.exec.loadLinear("mm.1.weight");
        self.mm2 = try self.exec.loadLinear("mm.2.weight");

        self.layers = try a.alloc(Layer, layers_n);
        for (0..layers_n) |i| {
            var b: [96]u8 = undefined;
            const nm = struct {
                fn f(buf: []u8, comptime fmt: []const u8, idx: usize) []const u8 {
                    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
                }
            };
            self.layers[i] = .{
                .ln1_w = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.ln1.weight", i)),
                .ln1_b = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.ln1.bias", i)),
                .ln2_w = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.ln2.weight", i)),
                .ln2_b = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.ln2.bias", i)),
                .q_w = try self.exec.loadLinear(nm.f(&b, "v.blk.{d}.attn_q.weight", i)),
                .k_w = try self.exec.loadLinear(nm.f(&b, "v.blk.{d}.attn_k.weight", i)),
                .v_w = try self.exec.loadLinear(nm.f(&b, "v.blk.{d}.attn_v.weight", i)),
                .o_w = try self.exec.loadLinear(nm.f(&b, "v.blk.{d}.attn_out.weight", i)),
                .q_b = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.attn_q.bias", i)),
                .k_b = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.attn_k.bias", i)),
                .v_b = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.attn_v.bias", i)),
                .o_b = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.attn_out.bias", i)),
                .up_w = try self.exec.loadLinear(nm.f(&b, "v.blk.{d}.ffn_up.weight", i)),
                .down_w = try self.exec.loadLinear(nm.f(&b, "v.blk.{d}.ffn_down.weight", i)),
                .up_b = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.ffn_up.bias", i)),
                .down_b = try self.exec.loadVecF32(nm.f(&b, "v.blk.{d}.ffn_down.bias", i)),
            };
        }

        // patch embedding：静态图等于 w0 + w1 两个卷积核合并；按 [d][588] 行主序上传。
        const patch_cols = patch * patch * 3;
        const pw0 = try tensorF32(loaded, "v.patch_embd.weight");
        const pw1 = try tensorF32(loaded, "v.patch_embd.weight.1");
        if (pw0.len != d * patch_cols or pw1.len != pw0.len) return error.InvalidVisionShape;
        const patch_host = try a.alloc(f32, pw0.len);
        for (0..pw0.len) |i| patch_host[i] = pw0[i] + pw1[i];
        self.patch_w = try self.exec.allocBuf(patch_host.len);
        self.exec.copyFromHost(.{}, self.patch_w, patch_host);
        a.free(patch_host);

        const pos = try tensorF32(loaded, "v.position_embd.weight");
        if (pos.len != d * pos_rows) return error.InvalidVisionShape;
        self.pos_table = try self.exec.allocBuf(pos.len);
        self.exec.copyFromHost(.{}, self.pos_table, pos);

        // 工作缓冲
        self.x = try self.exec.allocBuf(max_patches * d);
        self.norm = try self.exec.allocBuf(max_patches * d);
        self.q = try self.exec.allocBuf(max_patches * d);
        self.k = try self.exec.allocBuf(max_patches * d);
        self.v = try self.exec.allocBuf(max_patches * d);
        self.attn = try self.exec.allocBuf(max_patches * d);
        self.tmp = try self.exec.allocBuf(max_patches * d);
        self.ff = try self.exec.allocBuf(1024 * ff);
        self.mm_a = try self.exec.allocBuf(max_out * mm_hidden);
        self.mm_b = try self.exec.allocBuf(max_out * mm_hidden);
        self.mm_out = try self.exec.allocBuf(max_out * proj_dim);
        self.imgbuf = try self.exec.allocBuf(max_patches * patch_cols);
        self.im2col = try self.exec.allocBuf(max_patches * patch_cols);
        self.scores = try self.exec.allocBuf(max_patches * max_patches);
        self.sp_idx = try self.exec.allocBuf(max_patches);
        self.rpos_w = try self.exec.allocBuf(max_patches);
        self.rpos_h = try self.exec.allocBuf(max_patches);
        self.shuffle_idx = try self.exec.allocBuf(max_patches);
        self.decoder = try image.Decoder.init();
        return self;
    }

    fn freeBackend(self: *Encoder) void {
        if (self.cublas) |h| {
            VisCuda.wk_vis_cublas_destroy(h);
            self.cublas = null;
        }
        if (self.cuda) |cb| {
            cb.deinit();
            self.arena.allocator().destroy(cb);
            self.cuda = null;
        }
        if (self.cpu) |cb| {
            cb.deinit();
            self.arena.allocator().destroy(cb);
            self.cpu = null;
        }
    }

    pub fn close(self: *Encoder) void {
        const parent = self.arena.child_allocator;
        self.decoder.lib.close();
        self.freeBackend();
        self.loaded.deinit(self.io);
        self.arena.deinit();
        parent.destroy(self);
    }

    fn visGemm(self: *Encoder, transA: bool, transB: bool, m: usize, n: usize, k: usize, a: [*]const f32, lda: usize, b: [*]const f32, ldb: usize, c: [*]f32, ldc: usize, alpha: f32, beta: f32) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_sgemm(self.cublas, @intFromBool(transA), @intFromBool(transB), @intCast(m), @intCast(n), @intCast(k), a, @intCast(lda), b, @intCast(ldb), c, @intCast(ldc), alpha, beta));
        } else {
            cpuGemm(transA, transB, m, n, k, a, lda, b, ldb, c, ldc, alpha, beta);
        }
    }

    fn visLayernorm(self: *Encoder, x: Buf, w: Buf, b: Buf, out: Buf, rows: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_layernorm(x.ptr, w.ptr, b.ptr, out.ptr, @intCast(rows), @intCast(self.cfg.d), self.cfg.eps));
        } else {
            cpuLayernorm(x.ptr, w.ptr, b.ptr, out.ptr, rows, self.cfg.d, self.cfg.eps);
        }
    }

    fn visBias(self: *Encoder, x: Buf, bias: Buf, rows: usize, n: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_add_bias(x.ptr, bias.ptr, @intCast(rows), @intCast(n)));
        } else cpuBias(x.ptr, bias.ptr, rows, n);
    }

    fn visBiasGelu(self: *Encoder, x: Buf, bias: Buf, rows: usize, n: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_bias_gelu(x.ptr, bias.ptr, @intCast(rows), @intCast(n)));
        } else cpuBiasGelu(x.ptr, bias.ptr, rows, n);
    }

    fn visBiasResid(self: *Encoder, out: Buf, proj: Buf, bias: Buf, resid: Buf, rows: usize, n: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_bias_resid(out.ptr, proj.ptr, bias.ptr, resid.ptr, @intCast(rows), @intCast(n)));
        } else cpuBiasResid(out.ptr, proj.ptr, bias.ptr, resid.ptr, rows, n);
    }

    fn visGeluInplace(self: *Encoder, x: Buf, n: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_gelu_inplace(x.ptr, @intCast(n)));
        } else cpuGeluInplace(x.ptr, n);
    }

    fn visBiasRope2d(self: *Encoder, x: Buf, bias: Buf, pw: Buf, ph: Buf, rows: usize, do_rope: bool) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_bias_rope2d(x.ptr, bias.ptr, pw.ptr, ph.ptr, @intCast(rows), @intCast(self.cfg.heads), @intCast(self.cfg.hd), self.cfg.rope_theta, @intFromBool(do_rope)));
        } else cpuBiasRope2d(x.ptr, bias.ptr, pw.ptr, ph.ptr, rows, self.cfg.heads, self.cfg.hd, self.cfg.rope_theta, do_rope);
    }

    fn visGather(self: *Encoder, dst: Buf, src: Buf, idx: Buf, rows: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_gather_rows(dst.ptr, src.ptr, idx.ptr, @intCast(rows), @intCast(self.cfg.d)));
        } else cpuGather(dst.ptr, src.ptr, idx.ptr, rows, self.cfg.d);
    }

    fn visPixelShuffle(self: *Encoder, dst: Buf, src: Buf, idx: Buf, n_out: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_pixel_shuffle(dst.ptr, src.ptr, idx.ptr, @intCast(n_out), @intCast(self.cfg.d)));
        } else cpuPixelShuffle(dst.ptr, src.ptr, idx.ptr, n_out, self.cfg.d);
    }

    fn visIm2col(self: *Encoder, img_buf: Buf, out: Buf, w: usize, h: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_im2col(img_buf.ptr, out.ptr, @intCast(w), @intCast(h), @intCast(self.cfg.patch)));
        } else cpuIm2col(img_buf.ptr, out.ptr, w, h, self.cfg.patch);
    }

    fn visAddPos(self: *Encoder, x: Buf, gw: usize, gh: usize) !void {
        if (self.kind == .cuda) {
            try VisCuda.ok(VisCuda.wk_vis_add_pos_bilinear(x.ptr, self.pos_table.ptr, @intCast(gw), @intCast(gh), @intCast(self.cfg.side), @intCast(self.cfg.d)));
        } else cpuAddPos(x.ptr, self.pos_table.ptr, gw, gh, self.cfg.side, self.cfg.d);
    }

    fn linearRows(self: *Encoder, out: Buf, w: LinearW, x: Buf, in_dim: usize, out_dim: usize, tokens: usize) void {
        var i: usize = 0;
        while (i < tokens) {
            const k = @min(@as(usize, 1024), tokens - i);
            self.exec.matvecBatchK(.{}, out.span(i * out_dim, k * out_dim), w, x.span(i * in_dim, k * in_dim), k);
            i += k;
        }
    }

    fn visAttention(self: *Encoder, q: Buf, k: Buf, v: Buf, attn: Buf, groups: []const Group) !void {
        const c = &self.cfg;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        if (self.kind == .cuda) {
            for (groups) |g| {
                for (0..c.heads) |h| {
                    const s = g.size;
                    const qp = q.ptr + g.off * c.d + h * c.hd;
                    const kp = k.ptr + g.off * c.d + h * c.hd;
                    const vp = v.ptr + g.off * c.d + h * c.hd;
                    const op = attn.ptr + g.off * c.d + h * c.hd;
                    try self.visGemm(false, true, s, s, c.hd, qp, c.d, kp, c.d, self.scores.ptr, s, 1.0, 0.0);
                    try VisCuda.ok(VisCuda.wk_vis_softmax_rows(self.scores.ptr, @intCast(s), @intCast(s), scale));
                    try self.visGemm(false, false, s, c.hd, s, self.scores.ptr, s, vp, c.d, op, c.d, 1.0, 0.0);
                }
            }
        } else {
            cpuAttention(q.ptr, k.ptr, v.ptr, attn.ptr, self.scores.ptr, groups, c.heads, c.hd);
        }
    }

    pub fn encode(self: *Encoder, parent: A, data: []const u8, budget: usize) !Output {
        const img = try self.decoder.decode(data);
        defer img.deinit();
        const c = &self.cfg;
        const patch_hw = c.patch * c.merge;
        const grid = computeGrid(@intCast(img.w), @intCast(img.h), patch_hw, c.max_out_tokens);
        if (grid.n_out > budget) return error.ContextLengthExceeded;
        if (grid.n_patches > self.max_patches or grid.n_out > self.max_out) return error.ContextLengthExceeded;
        const n_tok = grid.n_patches;
        const n_out = grid.n_out;
        const d = c.d;
        const patch_cols = c.patch * c.patch * 3;

        const resized = try resizeNormalized(parent, img, grid.target_w, grid.target_h, c.mean, c.sd);
        defer parent.free(resized);
        if (resized.len > self.imgbuf.len) return error.InvalidVisionShape;
        self.exec.copyFromHost(.{}, self.imgbuf.span(0, resized.len), resized);
        try self.visIm2col(self.imgbuf, self.im2col.span(0, n_tok * patch_cols), grid.target_w, grid.target_h);
        // patch embedding + position
        if (self.kind == .cuda) {
            try self.visGemm(false, true, n_tok, d, patch_cols, self.im2col.ptr, patch_cols, self.patch_w.ptr, patch_cols, self.x.ptr, d, 1.0, 0.0);
        } else {
            cpuGemm(false, true, n_tok, d, patch_cols, self.im2col.ptr, patch_cols, self.patch_w.ptr, patch_cols, self.x.ptr, d, 1.0, 0.0);
        }
        try self.visAddPos(self.x, grid.grid_w, grid.grid_h);

        // 窗口重排与 RoPE/像素重排索引
        var sp_perm: [4096]u32 = undefined;
        var inv_perm: [4096]u32 = undefined;
        var rpos_w_h: [4096]f32 = undefined;
        var rpos_h_h: [4096]f32 = undefined;
        var sp_f: [4096]f32 = undefined;
        var shuffle_f: [4096]f32 = undefined;
        var groups_buf: [256]Group = undefined;
        var n_groups: usize = 0;
        const win: usize = c.side;
        var sp_len: usize = 0;
        var wy: usize = 0;
        while (wy < grid.grid_h) : (wy += win) {
            var wx: usize = 0;
            while (wx < grid.grid_w) : (wx += win) {
                const start = sp_len;
                var hh: usize = 0;
                while (hh < win and wy + hh < grid.grid_h) : (hh += 1) {
                    var ww: usize = 0;
                    while (ww < win and wx + ww < grid.grid_w) : (ww += 1) {
                        const orig = (wy + hh) * grid.grid_w + (wx + ww);
                        sp_perm[sp_len] = @intCast(orig);
                        sp_len += 1;
                    }
                }
                const cnt = sp_len - start;
                if (cnt > 0 and n_groups < groups_buf.len) {
                    groups_buf[n_groups] = .{ .off = start, .size = cnt };
                    n_groups += 1;
                }
            }
        }
        if (sp_len != n_tok) return error.InvalidVisionShape;
        for (0..n_tok) |i| {
            const orig = sp_perm[i];
            sp_f[i] = @floatFromInt(orig);
            rpos_w_h[i] = @floatFromInt(orig % grid.grid_w + 1);
            rpos_h_h[i] = @floatFromInt(orig / grid.grid_w + 1);
            inv_perm[orig] = @intCast(i);
        }
        var sh_i: usize = 0;
        for (0..grid.ny) |oy| for (0..grid.nx) |ox| {
            for (0..2) |ry| for (0..2) |rx| {
                const raster = (oy * 2 + ry) * grid.grid_w + (ox * 2 + rx);
                shuffle_f[sh_i] = @floatFromInt(inv_perm[raster]);
                sh_i += 1;
            };
        };
        if (sh_i != n_tok) return error.InvalidVisionShape;
        self.exec.copyFromHost(.{}, self.sp_idx.span(0, n_tok), sp_f[0..n_tok]);
        self.exec.copyFromHost(.{}, self.rpos_w.span(0, n_tok), rpos_w_h[0..n_tok]);
        self.exec.copyFromHost(.{}, self.rpos_h.span(0, n_tok), rpos_h_h[0..n_tok]);
        self.exec.copyFromHost(.{}, self.shuffle_idx.span(0, n_tok), shuffle_f[0..n_tok]);

        // 重排到窗口顺序
        try self.visGather(self.tmp, self.x, self.sp_idx, n_tok);
        self.exec.copyRange(.{}, self.x.span(0, n_tok * d), self.tmp.span(0, n_tok * d));
        // 视觉编码器 pre_ln（在窗口重排之后执行，与上游 build_vit 一致）
        try self.visLayernorm(self.x.span(0, n_tok * d), self.pre_ln_w, self.pre_ln_b, self.norm.span(0, n_tok * d), n_tok);
        self.exec.copyRange(.{}, self.x.span(0, n_tok * d), self.norm.span(0, n_tok * d));

        const x = self.x.span(0, n_tok * d);
        const norm = self.norm.span(0, n_tok * d);
        const q = self.q.span(0, n_tok * d);
        const k = self.k.span(0, n_tok * d);
        const v = self.v.span(0, n_tok * d);
        const attn = self.attn.span(0, n_tok * d);
        const tmp = self.tmp.span(0, n_tok * d);

        for (self.layers, 0..) |*l, li| {
            const is_global = ((li + 1) % 4 == 0) or (li + 1 == c.layers);
            var groups: []const Group = undefined;
            if (is_global) {
                groups_buf[0] = .{ .off = 0, .size = n_tok };
                groups = groups_buf[0..1];
            } else groups = groups_buf[0..n_groups];

            try self.visLayernorm(x, l.ln1_w, l.ln1_b, norm, n_tok);
            self.linearRows(q, l.q_w, norm, d, d, n_tok);
            self.linearRows(k, l.k_w, norm, d, d, n_tok);
            self.linearRows(v, l.v_w, norm, d, d, n_tok);
            try self.visBiasRope2d(q, l.q_b, self.rpos_w, self.rpos_h, n_tok, true);
            try self.visBiasRope2d(k, l.k_b, self.rpos_w, self.rpos_h, n_tok, true);
            try self.visBias(v, l.v_b, n_tok, d);
            try self.visAttention(q, k, v, attn, groups);
            self.linearRows(tmp, l.o_w, attn, d, d, n_tok);
            try self.visBiasResid(x, tmp, l.o_b, x, n_tok, d);

            try self.visLayernorm(x, l.ln2_w, l.ln2_b, norm, n_tok);
            var i: usize = 0;
            while (i < n_tok) : (i += @min(@as(usize, 1024), n_tok - i)) {
                const kk = @min(@as(usize, 1024), n_tok - i);
                const ff_buf = self.ff.span(0, kk * c.ff);
                self.exec.matvecBatchK(.{}, ff_buf, l.up_w, norm.span(i * d, kk * d), kk);
                try self.visBiasGelu(ff_buf, l.up_b, kk, c.ff);
                const out_chunk = tmp.span(i * d, kk * d);
                self.exec.matvecBatchK(.{}, out_chunk, l.down_w, ff_buf, kk);
                try self.visBiasResid(x.span(i * d, kk * d), out_chunk, l.down_b, x.span(i * d, kk * d), kk, d);
            }
        }

        try self.visLayernorm(x, self.post_ln_w, self.post_ln_b, norm, n_tok);
        const hidden_out = self.x.span(0, n_tok * d);
        try self.visPixelShuffle(hidden_out, norm, self.shuffle_idx, n_out);

        const mm_hidden = c.mm_hidden;
        self.linearRows(self.mm_a.span(0, n_out * mm_hidden), self.mm0, hidden_out, 4 * d, mm_hidden, n_out);
        try self.visGeluInplace(self.mm_a, n_out * mm_hidden);
        self.linearRows(self.mm_b.span(0, n_out * mm_hidden), self.mm1, self.mm_a, mm_hidden, mm_hidden, n_out);
        try self.visGeluInplace(self.mm_b, n_out * mm_hidden);
        const out_buf = self.mm_out.span(0, n_out * c.proj_dim);
        self.linearRows(out_buf, self.mm2, self.mm_b, mm_hidden, c.proj_dim, n_out);
        const emb = try parent.alloc(f32, n_out * c.proj_dim);
        self.exec.copyOut(.{}, emb, out_buf);
        return .{ .nx = @intCast(grid.nx), .ny = @intCast(grid.ny), .emb = emb };
    }
};

fn visionChannels(g: *const gguf.File, key: []const u8) ![3]f32 {
    const v = g.findKey(key) orelse return error.MissingVisionConfig;
    if (v.* != .array or v.array.element_type != .float32 or v.array.count != 3) return error.InvalidVisionShape;
    var r = gguf.arrayReader(g, v.array);
    return .{ try r.readF32(), try r.readF32(), try r.readF32() };
}

fn tensorF32(loaded: *const model_source.ModelSource.Loaded, name: []const u8) ![]const f32 {
    const tv = (try loaded.tensor(std.heap.page_allocator, name)) orelse return error.MissingVisionWeight;
    if (tv.ttype != .f32) return error.UnsupportedVisionWeight;
    const p: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
    return p[0..tv.nElems()];
}

test "muse 视觉网格：横向长图与零维钳制" {
    const g = computeGrid(1600, 400, 28, 1024);
    try std.testing.expect(g.n_out <= 1024);
    try std.testing.expect(g.nx >= g.ny);
    const tiny = computeGrid(20, 20, 28, 1024);
    try std.testing.expectEqual(@as(usize, 1), tiny.nx);
    try std.testing.expectEqual(@as(usize, 1), tiny.ny);
}
