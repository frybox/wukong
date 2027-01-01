//! 训练侧 CUDA 原语：设备缓冲、cuBLAS 行主序 GEMM 组合与设备训练算子。
//!
//! 数值语义与 CPU 参考实现（`backends/cpu/host_ops.zig`、`tune/*_train.zig`）一致；
//! 设备内核见 `src/backends/cuda/kernels/train.cu`。仅 `-Dcuda=true` 构建且机器
//! 有可用 GPU 时可用；CPU-only 构建里所有函数返回 `error.CudaNotAvailable`，
//! 不会引入 cudart 链接依赖。

const std = @import("std");
const build_options = @import("build_options");

pub const cuda_linked: bool = build_options.cuda_linked;

pub const CudaError = error{ CudaNotAvailable, CudaFailure };

/// `-Dcuda=true` 构建时链接真实 cudart / train.cu；否则全部为返回失败的桩，
/// 让同一份上层代码在两种构建下都能通过类型检查。
const C = if (cuda_linked) struct {
    pub extern fn cudaMalloc(dev_ptr: *?*anyopaque, size: usize) callconv(.c) c_int;
    pub extern fn cudaFree(dev_ptr: ?*anyopaque) callconv(.c) c_int;
    pub extern fn cudaMemset(dev_ptr: ?*anyopaque, value: c_int, count: usize) callconv(.c) c_int;
    pub extern fn cudaMemcpy(dst: ?*anyopaque, src: ?*const anyopaque, count: usize, kind: c_int) callconv(.c) c_int;
    pub extern fn cudaGetDeviceCount(count: *c_int) callconv(.c) c_int;

    pub extern fn wk_train_blas_create(handle: *?*anyopaque, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_blas_destroy(handle: ?*anyopaque) callconv(.c) void;
    pub extern fn wk_train_gemm_f32(handle: ?*anyopaque, trans_a: c_int, trans_b: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: ?[*]const f32, lda: c_int, b: ?[*]const f32, ldb: c_int, beta: f32, c: ?[*]f32, ldc: c_int, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_adamw_f32(w: ?[*]f32, g: ?[*]const f32, m: ?[*]f32, v: ?[*]f32, n: c_int, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, step: c_int, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_ce_chunk_f32(dlogits: ?[*]f32, row_losses: ?[*]f32, logits: ?[*]const f32, targets: ?[*]const c_int, rows: c_int, vocab: c_int, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_axpy_f32(dst: ?[*]f32, src: ?[*]const f32, n: c_int, scale: f32, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_rmsnorm_bwd_f32(dx: ?[*]f32, x: ?[*]const f32, w: ?[*]const f32, dy: ?[*]const f32, rows: c_int, n: c_int, eps: f32, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_l2norm_bwd_f32(dx: ?[*]f32, x: ?[*]const f32, dy: ?[*]const f32, rows: c_int, n: c_int, eps: f32, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_swiglu_bwd_f32(dgate: ?[*]f32, dup: ?[*]f32, gate: ?[*]const f32, up: ?[*]const f32, dy: ?[*]const f32, n: c_int, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_rope_neox_bwd_f32(grad: ?[*]f32, rows: c_int, heads: c_int, hd: c_int, rotary_dim: c_int, pos0: c_int, base: f32, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_embed_gather_f32(out: ?[*]f32, emb: ?[*]const f32, ids: ?[*]const c_int, tokens: c_int, hidden: c_int, stream: ?*anyopaque) callconv(.c) c_int;
    pub extern fn wk_train_embed_scatter_add_f32(d_emb: ?[*]f32, dx: ?[*]const f32, ids: ?[*]const c_int, tokens: c_int, hidden: c_int, stream: ?*anyopaque) callconv(.c) c_int;
} else struct {
    pub fn cudaMalloc(_: *?*anyopaque, _: usize) c_int {
        return 1;
    }
    pub fn cudaFree(_: ?*anyopaque) c_int {
        return 1;
    }
    pub fn cudaMemset(_: ?*anyopaque, _: c_int, _: usize) c_int {
        return 1;
    }
    pub fn cudaMemcpy(_: ?*anyopaque, _: ?*const anyopaque, _: usize, _: c_int) c_int {
        return 1;
    }
    pub fn cudaGetDeviceCount(_: *c_int) c_int {
        return 1;
    }
    pub fn wk_train_blas_create(_: *?*anyopaque, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_blas_destroy(_: ?*anyopaque) void {}
    pub fn wk_train_gemm_f32(_: ?*anyopaque, _: c_int, _: c_int, _: c_int, _: c_int, _: c_int, _: f32, _: ?[*]const f32, _: c_int, _: ?[*]const f32, _: c_int, _: f32, _: ?[*]f32, _: c_int, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_adamw_f32(_: ?[*]f32, _: ?[*]const f32, _: ?[*]f32, _: ?[*]f32, _: c_int, _: f32, _: f32, _: f32, _: f32, _: f32, _: c_int, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_ce_chunk_f32(_: ?[*]f32, _: ?[*]f32, _: ?[*]const f32, _: ?[*]const c_int, _: c_int, _: c_int, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_axpy_f32(_: ?[*]f32, _: ?[*]const f32, _: c_int, _: f32, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_rmsnorm_bwd_f32(_: ?[*]f32, _: ?[*]const f32, _: ?[*]const f32, _: ?[*]const f32, _: c_int, _: c_int, _: f32, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_l2norm_bwd_f32(_: ?[*]f32, _: ?[*]const f32, _: ?[*]const f32, _: c_int, _: c_int, _: f32, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_swiglu_bwd_f32(_: ?[*]f32, _: ?[*]f32, _: ?[*]const f32, _: ?[*]const f32, _: ?[*]const f32, _: c_int, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_rope_neox_bwd_f32(_: ?[*]f32, _: c_int, _: c_int, _: c_int, _: c_int, _: c_int, _: f32, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_embed_gather_f32(_: ?[*]f32, _: ?[*]const f32, _: ?[*]const c_int, _: c_int, _: c_int, _: ?*anyopaque) c_int {
        return 1;
    }
    pub fn wk_train_embed_scatter_add_f32(_: ?[*]f32, _: ?[*]const f32, _: ?[*]const c_int, _: c_int, _: c_int, _: ?*anyopaque) c_int {
        return 1;
    }
};

fn check(rc: c_int) CudaError!void {
    if (rc != 0) return error.CudaFailure;
}

/// 是否有可用的 GPU（无 CUDA 构建或没有设备时为 false）。
pub fn deviceAvailable() bool {
    if (!cuda_linked) return false;
    var count: c_int = 0;
    if (C.cudaGetDeviceCount(&count) != 0) return false;
    return count > 0;
}

pub const DevBuf = struct {
    ptr: [*]u8,
    bytes: usize,

    pub fn allocBytes(n: usize) CudaError!DevBuf {
        if (!cuda_linked) return error.CudaNotAvailable;
        const bytes = if (n == 0) 1 else n;
        var p: ?*anyopaque = null;
        try check(C.cudaMalloc(&p, bytes));
        return .{ .ptr = @ptrCast(@alignCast(p.?)), .bytes = n };
    }

    pub fn allocF32(n: usize) CudaError!DevBuf {
        return allocBytes(n * @sizeOf(f32));
    }

    pub fn allocI32(n: usize) CudaError!DevBuf {
        return allocBytes(n * @sizeOf(i32));
    }

    pub fn free(self: DevBuf) void {
        if (cuda_linked) _ = C.cudaFree(@ptrCast(self.ptr));
    }

    pub fn zero(self: DevBuf) CudaError!void {
        if (!cuda_linked) return error.CudaNotAvailable;
        try check(C.cudaMemset(@ptrCast(self.ptr), 0, self.bytes));
    }

    pub fn uploadF32(self: DevBuf, src: []const f32) CudaError!void {
        if (!cuda_linked) return error.CudaNotAvailable;
        if (src.len * @sizeOf(f32) > self.bytes) return error.CudaFailure;
        try check(C.cudaMemcpy(@ptrCast(self.ptr), @ptrCast(src.ptr), src.len * @sizeOf(f32), 1));
    }

    pub fn uploadI32(self: DevBuf, src: []const i32) CudaError!void {
        if (!cuda_linked) return error.CudaNotAvailable;
        if (src.len * @sizeOf(i32) > self.bytes) return error.CudaFailure;
        try check(C.cudaMemcpy(@ptrCast(self.ptr), @ptrCast(src.ptr), src.len * @sizeOf(i32), 1));
    }

    pub fn downloadF32(self: DevBuf, dst: []f32) CudaError!void {
        if (!cuda_linked) return error.CudaNotAvailable;
        if (dst.len * @sizeOf(f32) > self.bytes) return error.CudaFailure;
        try check(C.cudaMemcpy(@ptrCast(dst.ptr), @ptrCast(self.ptr), dst.len * @sizeOf(f32), 2));
    }

    pub fn f32Ptr(self: DevBuf) [*]f32 {
        return @ptrCast(@alignCast(self.ptr));
    }

    pub fn i32Ptr(self: DevBuf) [*]i32 {
        return @ptrCast(@alignCast(self.ptr));
    }
};

/// cuBLAS 句柄与训练用的行主序 GEMM 组合。
///
/// `wk_train_gemm_f32` 走 cuBLAS 列主序语义；下面每个方法把行主序张量按
/// “行主序 [R][C] == 列主序 R^T（ld=C）”映射过去。布局推导：
///   linearForward:  out[M,N] = x[M,K] · W[N,K]^T
///   linearBackward: dx[M,K]  += dY[M,N] · W[N,K]
///   loraForwardAdd: out[M,N] += scale · (x[M,K]·A[R,K]^T)·B[N,R]^T
///   loraBackwardAdd: dx/dA/dB 按 `wk_host_lora_backward_f32` 的公式累加。
pub const Blas = struct {
    handle: *anyopaque,

    pub fn init() CudaError!Blas {
        if (!cuda_linked) return error.CudaNotAvailable;
        var h: ?*anyopaque = null;
        try check(C.wk_train_blas_create(&h, null));
        return .{ .handle = h orelse return error.CudaFailure };
    }

    pub fn deinit(self: *Blas) void {
        if (cuda_linked) C.wk_train_blas_destroy(self.handle);
        self.* = undefined;
    }

    fn gemm(self: *const Blas, trans_a: bool, trans_b: bool, m: usize, n: usize, k: usize, alpha: f32, a: DevBuf, lda: usize, b: DevBuf, ldb: usize, beta: f32, c: DevBuf, ldc: usize) CudaError!void {
        if (m == 0 or n == 0 or k == 0) return;
        try check(C.wk_train_gemm_f32(
            self.handle,
            @intFromBool(trans_a),
            @intFromBool(trans_b),
            @intCast(m),
            @intCast(n),
            @intCast(k),
            alpha,
            a.f32Ptr(),
            @intCast(lda),
            b.f32Ptr(),
            @intCast(ldb),
            beta,
            c.f32Ptr(),
            @intCast(ldc),
            null,
        ));
    }

    /// out[t,o] = Σ_i x[t,i] · w[o,i]（覆盖 out）。
    pub fn linearForward(self: *const Blas, out: DevBuf, x: DevBuf, w: DevBuf, tokens: usize, out_dim: usize, in_dim: usize) CudaError!void {
        try self.gemm(true, false, out_dim, tokens, in_dim, 1.0, w, in_dim, x, in_dim, 0.0, out, out_dim);
    }

    /// dx[t,i] += Σ_o dy[t,o] · w[o,i]（累加；调用方先清零）。
    pub fn linearBackwardAdd(self: *const Blas, dx: DevBuf, dy: DevBuf, w: DevBuf, tokens: usize, out_dim: usize, in_dim: usize) CudaError!void {
        try self.gemm(false, false, in_dim, tokens, out_dim, 1.0, w, in_dim, dy, out_dim, 1.0, dx, in_dim);
    }

    /// out[t,o] += scale · (x A)[t,r] B[o,r]；`h` 为 [tokens][rank] 的临时设备缓冲。
    pub fn loraForwardAdd(self: *const Blas, out: DevBuf, x: DevBuf, a: DevBuf, b: DevBuf, h: DevBuf, tokens: usize, in_dim: usize, out_dim: usize, rank: usize, scale: f32) CudaError!void {
        try self.gemm(true, false, rank, tokens, in_dim, 1.0, a, in_dim, x, in_dim, 0.0, h, rank);
        try self.gemm(true, false, out_dim, tokens, rank, scale, b, rank, h, rank, 1.0, out, out_dim);
    }

    /// `dx` / `dA` / `dB` 按 `wk_host_lora_backward_f32` 的公式累加；
    /// `g` 为 [tokens][rank] 的临时设备缓冲，同时作为隐藏层梯度缓存。
    pub fn loraBackwardAdd(self: *const Blas, dx: DevBuf, dA: DevBuf, dB: DevBuf, x: DevBuf, dy: DevBuf, a: DevBuf, b: DevBuf, h: DevBuf, g: DevBuf, tokens: usize, in_dim: usize, out_dim: usize, rank: usize, scale: f32) CudaError!void {
        // h = x · A^T（与 h 缓存解耦，允许调用方传入独立缓冲）
        try self.gemm(true, false, rank, tokens, in_dim, 1.0, a, in_dim, x, in_dim, 0.0, h, rank);
        // g = dy · B（[tokens][rank]）
        try self.gemm(false, false, rank, tokens, out_dim, 1.0, b, rank, dy, out_dim, 0.0, g, rank);
        // dB[o,r] += scale * Σ_t dy[t,o] h[t,r]
        try self.gemm(false, true, rank, out_dim, tokens, scale, h, rank, dy, out_dim, 1.0, dB, rank);
        // dA[r,i] += scale * Σ_t x[t,i] g[t,r]
        try self.gemm(false, true, in_dim, rank, tokens, scale, x, in_dim, g, rank, 1.0, dA, in_dim);
        // dx[t,i] += scale * Σ_r g[t,r] A[r,i]
        try self.gemm(false, false, in_dim, tokens, rank, scale, a, in_dim, g, rank, 1.0, dx, in_dim);
    }
};

// ---------------------------------------------------------------------------
// 设备训练算子（薄封装；前置条件与 host_ops 同名函数一致）
// ---------------------------------------------------------------------------

pub fn axpy(dst: DevBuf, src: DevBuf, n: usize, scale: f32) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_axpy_f32(dst.f32Ptr(), src.f32Ptr(), @intCast(n), scale, null));
}

pub fn adamw(w: DevBuf, g: DevBuf, m: DevBuf, v: DevBuf, n: usize, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, step: i32) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_adamw_f32(w.f32Ptr(), g.f32Ptr(), m.f32Ptr(), v.f32Ptr(), @intCast(n), lr, beta1, beta2, eps, wd, step, null));
}

pub fn ceChunk(dlogits: DevBuf, row_losses: DevBuf, logits: DevBuf, targets: DevBuf, rows: usize, vocab: usize) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_ce_chunk_f32(dlogits.f32Ptr(), row_losses.f32Ptr(), logits.f32Ptr(), targets.i32Ptr(), @intCast(rows), @intCast(vocab), null));
}

pub fn rmsNormBackward(dx: DevBuf, x: DevBuf, w: DevBuf, dy: DevBuf, rows: usize, n: usize, eps: f32) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_rmsnorm_bwd_f32(dx.f32Ptr(), x.f32Ptr(), w.f32Ptr(), dy.f32Ptr(), @intCast(rows), @intCast(n), eps, null));
}

pub fn l2NormBackward(dx: DevBuf, x: DevBuf, dy: DevBuf, rows: usize, n: usize, eps: f32) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_l2norm_bwd_f32(dx.f32Ptr(), x.f32Ptr(), dy.f32Ptr(), @intCast(rows), @intCast(n), eps, null));
}

pub fn swigluBackward(dgate: DevBuf, dup: DevBuf, gate: DevBuf, up: DevBuf, dy: DevBuf, n: usize) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_swiglu_bwd_f32(dgate.f32Ptr(), dup.f32Ptr(), gate.f32Ptr(), up.f32Ptr(), dy.f32Ptr(), @intCast(n), null));
}

pub fn ropeNeoxBackward(grad: DevBuf, rows: usize, heads: usize, hd: usize, rotary_dim: usize, pos0: usize, base: f32) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_rope_neox_bwd_f32(grad.f32Ptr(), @intCast(rows), @intCast(heads), @intCast(hd), @intCast(rotary_dim), @intCast(pos0), base, null));
}

pub fn embedGather(out: DevBuf, emb: DevBuf, ids: DevBuf, tokens: usize, hidden: usize) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_embed_gather_f32(out.f32Ptr(), emb.f32Ptr(), ids.i32Ptr(), @intCast(tokens), @intCast(hidden), null));
}

pub fn embedScatterAdd(d_emb: DevBuf, dx: DevBuf, ids: DevBuf, tokens: usize, hidden: usize) CudaError!void {
    if (!cuda_linked) return error.CudaNotAvailable;
    try check(C.wk_train_embed_scatter_add_f32(d_emb.f32Ptr(), dx.f32Ptr(), ids.i32Ptr(), @intCast(tokens), @intCast(hidden), null));
}

// ---------------------------------------------------------------------------
// GPU 对拍测试：全部在 -Dcuda=true 且存在设备时运行，其余构建里跳过。
// ---------------------------------------------------------------------------

const host_ops = @import("../backends/cpu/host_ops.zig");

fn closeTo(got: []const f32, want: []const f32, tol: f32) !void {
    for (got, want) |g, w| try std.testing.expectApproxEqAbs(w, g, tol * @max(1.0, @abs(w)));
}

fn fillPattern(buf: []f32, seed: f32) void {
    for (buf, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.73 + seed) * 0.6;
}

test "CUDA 训练 GEMM/LoRA：前向与反向和 CPU 参考对拍" {
    if (!cuda_linked or !deviceAvailable()) return;
    const a = std.testing.allocator;
    const tokens = 3;
    const in_dim = 5;
    const out_dim = 4;
    const rank = 2;
    const scale: f32 = 0.75;

    const x = try a.alloc(f32, tokens * in_dim);
    defer a.free(x);
    const w = try a.alloc(f32, out_dim * in_dim);
    defer a.free(w);
    const dy = try a.alloc(f32, tokens * out_dim);
    defer a.free(dy);
    fillPattern(x, 0.1);
    fillPattern(w, 0.2);
    fillPattern(dy, 0.3);
    const lora_a = try a.alloc(f32, rank * in_dim);
    defer a.free(lora_a);
    const lora_b = try a.alloc(f32, out_dim * rank);
    defer a.free(lora_b);
    fillPattern(lora_a, 0.4);
    fillPattern(lora_b, 0.5);

    var blas = try Blas.init();
    defer blas.deinit();

    const dx_dev = try DevBuf.allocF32(tokens * in_dim);
    defer dx_dev.free();
    const x_dev = try DevBuf.allocF32(tokens * in_dim);
    defer x_dev.free();
    const w_dev = try DevBuf.allocF32(out_dim * in_dim);
    defer w_dev.free();
    const dy_dev = try DevBuf.allocF32(tokens * out_dim);
    defer dy_dev.free();
    const out_dev = try DevBuf.allocF32(tokens * out_dim);
    defer out_dev.free();
    const a_dev = try DevBuf.allocF32(rank * in_dim);
    defer a_dev.free();
    const b_dev = try DevBuf.allocF32(out_dim * rank);
    defer b_dev.free();
    const h_dev = try DevBuf.allocF32(tokens * rank);
    defer h_dev.free();
    const g_dev = try DevBuf.allocF32(tokens * rank);
    defer g_dev.free();
    const dA_dev = try DevBuf.allocF32(rank * in_dim);
    defer dA_dev.free();
    const dB_dev = try DevBuf.allocF32(out_dim * rank);
    defer dB_dev.free();

    try x_dev.uploadF32(x);
    try w_dev.uploadF32(w);
    try dy_dev.uploadF32(dy);
    try a_dev.uploadF32(lora_a);
    try b_dev.uploadF32(lora_b);

    // 1) 线性层前向 out = x W^T。
    try blas.linearForward(out_dev, x_dev, w_dev, tokens, out_dim, in_dim);
    const out_got = try a.alloc(f32, tokens * out_dim);
    defer a.free(out_got);
    try out_dev.downloadF32(out_got);
    for (0..tokens) |t| {
        for (0..out_dim) |o| {
            var acc: f64 = 0;
            for (0..in_dim) |i| acc += @as(f64, x[t * in_dim + i]) * w[o * in_dim + i];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), out_got[t * out_dim + o], 2e-5);
        }
    }

    // 2) 线性层反向 dx = dy W（累加语义：先清零再累加一次）。
    try dx_dev.zero();
    try blas.linearBackwardAdd(dx_dev, dy_dev, w_dev, tokens, out_dim, in_dim);
    const dx_got = try a.alloc(f32, tokens * in_dim);
    defer a.free(dx_got);
    try dx_dev.downloadF32(dx_got);
    for (0..tokens) |t| {
        for (0..in_dim) |i| {
            var acc: f64 = 0;
            for (0..out_dim) |o| acc += @as(f64, dy[t * out_dim + o]) * w[o * in_dim + i];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), dx_got[t * in_dim + i], 2e-5);
        }
    }

    // 3) LoRA 前向叠加：与 wk_host_lora_apply_f32 对拍。
    const out_ref = try a.dupe(f32, out_got);
    defer a.free(out_ref);
    const scratch_host = try a.alloc(f32, rank);
    defer a.free(scratch_host);
    host_ops.wk_host_lora_apply_f32(out_ref.ptr, x.ptr, lora_a.ptr, lora_b.ptr, tokens, in_dim, out_dim, rank, scale, in_dim, out_dim, scratch_host.ptr);
    try blas.loraForwardAdd(out_dev, x_dev, a_dev, b_dev, h_dev, tokens, in_dim, out_dim, rank, scale);
    try out_dev.downloadF32(out_got);
    try closeTo(out_got, out_ref, 2e-5);

    // 4) LoRA 反向：dx/dA/dB 累加，与 wk_host_lora_backward_f32 对拍。
    try dx_dev.zero();
    try dA_dev.zero();
    try dB_dev.zero();
    try blas.loraBackwardAdd(dx_dev, dA_dev, dB_dev, x_dev, dy_dev, a_dev, b_dev, h_dev, g_dev, tokens, in_dim, out_dim, rank, scale);
    const ref_dx = try a.alloc(f32, tokens * in_dim);
    defer a.free(ref_dx);
    const ref_dA = try a.alloc(f32, rank * in_dim);
    defer a.free(ref_dA);
    const ref_dB = try a.alloc(f32, out_dim * rank);
    defer a.free(ref_dB);
    @memset(ref_dx, 0);
    @memset(ref_dA, 0);
    @memset(ref_dB, 0);
    const scratch_bwd = try a.alloc(f32, 2 * rank);
    defer a.free(scratch_bwd);
    host_ops.wk_host_lora_backward_f32(ref_dx.ptr, ref_dA.ptr, ref_dB.ptr, x.ptr, dy.ptr, lora_a.ptr, lora_b.ptr, tokens, in_dim, out_dim, rank, scale, in_dim, out_dim, in_dim, scratch_bwd.ptr);
    try dx_dev.downloadF32(dx_got);
    const dA_got = try a.alloc(f32, rank * in_dim);
    defer a.free(dA_got);
    const dB_got = try a.alloc(f32, out_dim * rank);
    defer a.free(dB_got);
    try dA_dev.downloadF32(dA_got);
    try dB_dev.downloadF32(dB_got);
    try closeTo(dx_got, ref_dx, 2e-5);
    try closeTo(dA_got, ref_dA, 2e-5);
    try closeTo(dB_got, ref_dB, 2e-5);
}

test "CUDA 训练 CE 与 AdamW：和 CPU 内核逐值对拍" {
    if (!cuda_linked or !deviceAvailable()) return;
    const a = std.testing.allocator;
    const rows = 3;
    const vocab = 37;

    // CE
    const logits = try a.alloc(f32, rows * vocab);
    defer a.free(logits);
    fillPattern(logits, 0.6);
    for (logits, 0..) |*v, i| v.* = v.* * 3.0 + @as(f32, @floatFromInt(i % 7)) * 0.1;
    const targets = [_]i32{ 5, 0, vocab - 1 };
    const dl_ref = try a.alloc(f32, rows * vocab);
    defer a.free(dl_ref);
    const dl_got = try a.alloc(f32, rows * vocab);
    defer a.free(dl_got);
    const loss_ref = try a.alloc(f32, rows);
    defer a.free(loss_ref);
    const loss_got = try a.alloc(f32, rows);
    defer a.free(loss_got);
    const targets_c = try a.alloc(c_int, rows);
    defer a.free(targets_c);
    for (targets, 0..) |t, i| targets_c[i] = t;
    host_ops.wk_host_softmax_ce_chunk_f32(dl_ref.ptr, loss_ref.ptr, logits.ptr, targets_c.ptr, rows, vocab);

    const logits_dev = try DevBuf.allocF32(rows * vocab);
    defer logits_dev.free();
    const dl_dev = try DevBuf.allocF32(rows * vocab);
    defer dl_dev.free();
    const loss_dev = try DevBuf.allocF32(rows);
    defer loss_dev.free();
    const targets_dev = try DevBuf.allocI32(rows);
    defer targets_dev.free();
    try logits_dev.uploadF32(logits);
    try targets_dev.uploadI32(&targets);
    try ceChunk(dl_dev, loss_dev, logits_dev, targets_dev, rows, vocab);
    try dl_dev.downloadF32(dl_got);
    try loss_dev.downloadF32(loss_got);
    try closeTo(loss_got, loss_ref, 1e-4);
    try closeTo(dl_got, dl_ref, 1e-4);

    // AdamW：多步验证 m/v 与权重衰减。
    const n = 64;
    const w0 = try a.alloc(f32, n);
    defer a.free(w0);
    const g0 = try a.alloc(f32, n);
    defer a.free(g0);
    fillPattern(w0, 0.7);
    fillPattern(g0, 0.8);
    const w_ref = try a.dupe(f32, w0);
    defer a.free(w_ref);
    const m_ref = try a.alloc(f32, n);
    defer a.free(m_ref);
    const v_ref = try a.alloc(f32, n);
    defer a.free(v_ref);
    @memset(m_ref, 0);
    @memset(v_ref, 0);
    const w_dev2 = try DevBuf.allocF32(n);
    defer w_dev2.free();
    const g_dev = try DevBuf.allocF32(n);
    defer g_dev.free();
    const m_dev = try DevBuf.allocF32(n);
    defer m_dev.free();
    const v_dev = try DevBuf.allocF32(n);
    defer v_dev.free();
    try w_dev2.uploadF32(w0);
    try g_dev.uploadF32(g0);
    try m_dev.zero();
    try v_dev.zero();
    const w_got = try a.alloc(f32, n);
    defer a.free(w_got);
    const m_got = try a.alloc(f32, n);
    defer a.free(m_got);
    const v_got = try a.alloc(f32, n);
    defer a.free(v_got);
    for (0..4) |step_index| {
        const step: c_int = @intCast(step_index + 1);
        host_ops.wk_host_adamw_f32(w_ref.ptr, g0.ptr, m_ref.ptr, v_ref.ptr, n, 0.01, 0.9, 0.999, 1e-8, 0.05, step);
        try adamw(w_dev2, g_dev, m_dev, v_dev, n, 0.01, 0.9, 0.999, 1e-8, 0.05, step);
        try w_dev2.downloadF32(w_got);
        try m_dev.downloadF32(m_got);
        try v_dev.downloadF32(v_got);
        try closeTo(w_got, w_ref, 1e-5);
        try closeTo(m_got, m_ref, 1e-5);
        try closeTo(v_got, v_ref, 1e-5);
    }
}

test "CUDA 训练反向算子：RMSNorm/L2Norm/SwiGLU/RoPE 与 CPU 对拍" {
    if (!cuda_linked or !deviceAvailable()) return;
    const a = std.testing.allocator;

    // RMSNorm 反向（带权重）
    {
        const rows = 2;
        const n = 12;
        const eps: f32 = 1e-5;
        const x = try a.alloc(f32, rows * n);
        defer a.free(x);
        const w = try a.alloc(f32, n);
        defer a.free(w);
        const dy = try a.alloc(f32, rows * n);
        defer a.free(dy);
        fillPattern(x, 0.15);
        fillPattern(w, 0.25);
        for (w) |*v| v.* = 1.0 + 0.2 * v.*;
        fillPattern(dy, 0.35);
        const ref = try a.alloc(f32, rows * n);
        defer a.free(ref);
        for (0..rows) |r| host_ops.wk_host_rms_norm_backward(ref.ptr + r * n, x.ptr + r * n, w.ptr, dy.ptr + r * n, n, eps);
        const x_dev = try DevBuf.allocF32(rows * n);
        defer x_dev.free();
        const w_dev = try DevBuf.allocF32(n);
        defer w_dev.free();
        const dy_dev = try DevBuf.allocF32(rows * n);
        defer dy_dev.free();
        const dx_dev = try DevBuf.allocF32(rows * n);
        defer dx_dev.free();
        try x_dev.uploadF32(x);
        try w_dev.uploadF32(w);
        try dy_dev.uploadF32(dy);
        try rmsNormBackward(dx_dev, x_dev, w_dev, dy_dev, rows, n, eps);
        const got = try a.alloc(f32, rows * n);
        defer a.free(got);
        try dx_dev.downloadF32(got);
        try closeTo(got, ref, 1e-4);
    }

    // L2Norm 反向（eps 在平方和内部）
    {
        const rows = 2;
        const n = 7;
        const eps: f32 = 1e-6;
        const x = try a.alloc(f32, rows * n);
        defer a.free(x);
        const dy = try a.alloc(f32, rows * n);
        defer a.free(dy);
        fillPattern(x, 0.45);
        fillPattern(dy, 0.55);
        const ref = try a.alloc(f32, rows * n);
        defer a.free(ref);
        for (0..rows) |r| host_ops.wk_host_l2norm_backward(ref.ptr + r * n, x.ptr + r * n, dy.ptr + r * n, n, eps);
        const x_dev = try DevBuf.allocF32(rows * n);
        defer x_dev.free();
        const dy_dev = try DevBuf.allocF32(rows * n);
        defer dy_dev.free();
        const dx_dev = try DevBuf.allocF32(rows * n);
        defer dx_dev.free();
        try x_dev.uploadF32(x);
        try dy_dev.uploadF32(dy);
        try l2NormBackward(dx_dev, x_dev, dy_dev, rows, n, eps);
        const got = try a.alloc(f32, rows * n);
        defer a.free(got);
        try dx_dev.downloadF32(got);
        try closeTo(got, ref, 1e-4);
    }

    // SwiGLU 反向
    {
        const n = 20;
        const gate = try a.alloc(f32, n);
        defer a.free(gate);
        const up = try a.alloc(f32, n);
        defer a.free(up);
        const dy = try a.alloc(f32, n);
        defer a.free(dy);
        fillPattern(gate, 0.65);
        fillPattern(up, 0.75);
        fillPattern(dy, 0.85);
        const dgate_ref = try a.alloc(f32, n);
        defer a.free(dgate_ref);
        const dup_ref = try a.alloc(f32, n);
        defer a.free(dup_ref);
        host_ops.wk_host_swiglu_backward(dgate_ref.ptr, dup_ref.ptr, gate.ptr, up.ptr, dy.ptr, n);
        const gate_dev = try DevBuf.allocF32(n);
        defer gate_dev.free();
        const up_dev = try DevBuf.allocF32(n);
        defer up_dev.free();
        const dy_dev = try DevBuf.allocF32(n);
        defer dy_dev.free();
        const dgate_dev = try DevBuf.allocF32(n);
        defer dgate_dev.free();
        const dup_dev = try DevBuf.allocF32(n);
        defer dup_dev.free();
        try gate_dev.uploadF32(gate);
        try up_dev.uploadF32(up);
        try dy_dev.uploadF32(dy);
        try swigluBackward(dgate_dev, dup_dev, gate_dev, up_dev, dy_dev, n);
        const dgate_got = try a.alloc(f32, n);
        defer a.free(dgate_got);
        const dup_got = try a.alloc(f32, n);
        defer a.free(dup_got);
        try dgate_dev.downloadF32(dgate_got);
        try dup_dev.downloadF32(dup_got);
        try closeTo(dgate_got, dgate_ref, 1e-4);
        try closeTo(dup_got, dup_ref, 1e-4);
    }

    // NEOX RoPE 反向（部分旋转，位置偏移）
    {
        const rows = 3;
        const heads = 2;
        const hd = 8;
        const rotary_dim = 4;
        const pos0 = 5;
        const base: f32 = 10000.0;
        const grad = try a.alloc(f32, rows * heads * hd);
        defer a.free(grad);
        fillPattern(grad, 0.95);
        const ref = try a.dupe(f32, grad);
        defer a.free(ref);
        for (0..rows) |r| {
            for (0..heads) |hh| {
                const ptr = ref.ptr + (r * heads + hh) * hd;
                host_ops.wk_host_rope_neox_backward(ptr, 1, hd, rotary_dim, @intCast(pos0 + r), base);
            }
        }
        const grad_dev = try DevBuf.allocF32(rows * heads * hd);
        defer grad_dev.free();
        try grad_dev.uploadF32(grad);
        try ropeNeoxBackward(grad_dev, rows, heads, hd, rotary_dim, pos0, base);
        const got = try a.alloc(f32, rows * heads * hd);
        defer a.free(got);
        try grad_dev.downloadF32(got);
        try closeTo(got, ref, 1e-4);
    }
}

test "CUDA 训练 embedding 查表与梯度散射" {
    if (!cuda_linked or !deviceAvailable()) return;
    const a = std.testing.allocator;
    const vocab = 4;
    const hidden = 6;
    const ids = [_]i32{ 2, 0, 2 };
    const emb = try a.alloc(f32, vocab * hidden);
    defer a.free(emb);
    fillPattern(emb, 1.05);
    const dx = try a.alloc(f32, ids.len * hidden);
    defer a.free(dx);
    fillPattern(dx, 1.15);

    const emb_dev = try DevBuf.allocF32(vocab * hidden);
    defer emb_dev.free();
    const ids_dev = try DevBuf.allocI32(ids.len);
    defer ids_dev.free();
    const dx_dev = try DevBuf.allocF32(ids.len * hidden);
    defer dx_dev.free();
    const out_dev = try DevBuf.allocF32(ids.len * hidden);
    defer out_dev.free();
    const demb_dev = try DevBuf.allocF32(vocab * hidden);
    defer demb_dev.free();
    try emb_dev.uploadF32(emb);
    try ids_dev.uploadI32(&ids);
    try dx_dev.uploadF32(dx);
    try demb_dev.zero();

    try embedGather(out_dev, emb_dev, ids_dev, ids.len, hidden);
    const out_got = try a.alloc(f32, ids.len * hidden);
    defer a.free(out_got);
    try out_dev.downloadF32(out_got);
    for (0..ids.len) |t| {
        for (0..hidden) |j| {
            try std.testing.expectEqual(emb[@as(usize, @intCast(ids[t])) * hidden + j], out_got[t * hidden + j]);
        }
    }

    try embedScatterAdd(demb_dev, dx_dev, ids_dev, ids.len, hidden);
    const demb_got = try a.alloc(f32, vocab * hidden);
    defer a.free(demb_got);
    try demb_dev.downloadF32(demb_got);
    const demb_ref = try a.alloc(f32, vocab * hidden);
    defer a.free(demb_ref);
    @memset(demb_ref, 0);
    for (ids, 0..) |id, t| {
        for (0..hidden) |j| demb_ref[@as(usize, @intCast(id)) * hidden + j] += dx[t * hidden + j];
    }
    try closeTo(demb_got, demb_ref, 1e-6);
}
