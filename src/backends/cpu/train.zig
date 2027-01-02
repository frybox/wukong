//! CPU 训练后端：实现 `src/tune/train_ops.zig` 的 `TrainOps` 接口（模型无关）。
//!
//! 线性层/LoRA/AdamW/CE 与反向算子复用 `host_ops.c`、`train_matmul.zig` 与
//! `elementwise.zig`；注意力前向、GDN conv/l2norm/递推等循环逻辑在 CPU 侧以
//! 标量参考实现运行。内部临时缓冲用 `std.heap.c_allocator` 分配并在调用内释放。

const std = @import("std");
const c_alloc = std.heap.c_allocator;
const backend = @import("../../backend.zig");
const backend_cpu = @import("backend.zig");
const elementwise = @import("elementwise.zig");
const host_ops = @import("host_ops.zig");
const train_matmul = @import("train_matmul.zig");
const train_ops = @import("../../tune/train_ops.zig");
const gguf = @import("../../gguf.zig");

fn cAllocF32(n: usize) []f32 {
    return c_alloc.alloc(f32, n) catch @panic("cpu train: out of memory");
}

fn cAllocZeroF32(n: usize) []f32 {
    const b = cAllocF32(n);
    @memset(b, 0);
    return b;
}

pub const Backend = struct {
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Backend {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Backend) void {
        self.* = undefined;
    }

    pub fn trainBackend(self: *Backend) train_ops.TrainBackend {
        return .{ .ops = &ops_table, .state = @ptrCast(self), .host_alloc = self.allocator };
    }
};

fn asBackend(ctx: *anyopaque) *Backend {
    return @ptrCast(@alignCast(ctx));
}

// ---------------------------------------------------------------------------
// 内存与基础张量操作
// ---------------------------------------------------------------------------

fn opAllocF32(ctx: *anyopaque, n: usize) anyerror![]f32 {
    return asBackend(ctx).allocator.alloc(f32, n);
}

fn opFreeF32(ctx: *anyopaque, buf: []f32) void {
    asBackend(ctx).allocator.free(buf);
}

fn opUpload(_: *anyopaque, dst: []f32, src: []const f32) void {
    @memcpy(dst[0..src.len], src);
}

fn opDownload(_: *anyopaque, dst: []f32, src: []const f32) void {
    @memcpy(dst[0..src.len], src);
}

fn opZero(_: *anyopaque, x: []f32) void {
    @memset(x, 0);
}

fn opCopy(_: *anyopaque, dst: []f32, src: []const f32) void {
    @memcpy(dst[0..src.len], src);
}

fn opAdd(_: *anyopaque, dst: []f32, src: []const f32) void {
    for (dst[0..src.len], src) |*d, s| d.* += s;
}

fn opScale(_: *anyopaque, x: []f32, s: f32) void {
    for (x) |*v| v.* *= s;
}

fn opSum(_: *anyopaque, x: []const f32) f64 {
    var total: f64 = 0;
    for (x) |v| total += @as(f64, v);
    return total;
}

fn opSetTargets(_: *anyopaque, targets: []c_int, ids: []const usize, offset: usize) void {
    for (targets, 0..) |*t, i| t.* = @intCast(ids[offset + i]);
}

fn opDequantRow(_: *anyopaque, dst: []f32, row: *const gguf.QuantRow, row_index: usize) void {
    backend_cpu.dequantRowInto(dst, row.*, row_index);
}

fn opEmbedGather(_: *anyopaque, out: []f32, emb: []const f32, ids: []const usize, hidden: usize) void {
    for (ids, 0..) |id, t| {
        @memcpy(out[t * hidden ..][0..hidden], emb[id * hidden ..][0..hidden]);
    }
}

// ---------------------------------------------------------------------------
// 线性层 / LoRA / AdamW / CE
// ---------------------------------------------------------------------------

/// 基座前向：out[t][o] = Σ_i W[o][i] * x[t][i]。量化权重逐行反量化后点积。
fn opLinearForward(_: *anyopaque, out: []f32, x: []const f32, w: backend.LinearW, tokens: usize, rows: usize, cols: usize) void {
    switch (w) {
        .f32 => |m| {
            std.debug.assert(m.len == rows * cols);
            for (0..tokens) |t| {
                for (0..rows) |o| {
                    var acc: f32 = 0;
                    for (0..cols) |i| acc += m[o * cols + i] * x[t * cols + i];
                    out[t * rows + o] = acc;
                }
            }
        },
        .quant => |q| {
            std.debug.assert(q.rows == rows and q.cols() == cols);
            const row_buf = cAllocF32(cols);
            defer c_alloc.free(row_buf);
            for (0..rows) |o| {
                backend_cpu.dequantRowInto(row_buf, q, o);
                for (0..tokens) |t| {
                    var acc: f32 = 0;
                    for (0..cols) |i| acc += row_buf[i] * x[t * cols + i];
                    out[t * rows + o] = acc;
                }
            }
        },
    }
}

fn opLinearBackwardAdd(_: *anyopaque, dx: []f32, dy: []const f32, w: backend.LinearW, tokens: usize, rows: usize, cols: usize) void {
    train_matmul.transposeMatvecBatchAdd(c_alloc, dx, dy, w, tokens, rows, cols) catch
        @panic("cpu train: linear backward failed");
}

fn opLoraForwardAdd(_: *anyopaque, out: []f32, x: []const f32, a: []const f32, b: []const f32, tokens: usize, in_dim: usize, out_dim: usize, rank: usize, scale: f32) void {
    const h = cAllocF32(rank);
    defer c_alloc.free(h);
    host_ops.wk_host_lora_apply_f32(out.ptr, x.ptr, a.ptr, b.ptr, @intCast(tokens), @intCast(in_dim), @intCast(out_dim), @intCast(rank), scale, @intCast(in_dim), @intCast(out_dim), h.ptr);
}

fn opLoraBackwardAdd(_: *anyopaque, dx: []f32, dA: []f32, dB: []f32, x: []const f32, dy: []const f32, a: []const f32, b: []const f32, tokens: usize, in_dim: usize, out_dim: usize, rank: usize, scale: f32) void {
    const scratch = cAllocF32(2 * rank);
    defer c_alloc.free(scratch);
    host_ops.wk_host_lora_backward_f32(dx.ptr, dA.ptr, dB.ptr, x.ptr, dy.ptr, a.ptr, b.ptr, @intCast(tokens), @intCast(in_dim), @intCast(out_dim), @intCast(rank), scale, @intCast(in_dim), @intCast(out_dim), @intCast(in_dim), scratch.ptr);
}

fn opAdamw(_: *anyopaque, w: []f32, g: []const f32, m: []f32, v: []f32, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, step: i32) void {
    host_ops.wk_host_adamw_f32(w.ptr, g.ptr, m.ptr, v.ptr, @intCast(w.len), lr, beta1, beta2, eps, wd, step);
}

fn opCeChunk(_: *anyopaque, dlogits: []f32, losses: []f32, logits: []const f32, targets: []const c_int, rows: usize, vocab: usize) void {
    host_ops.wk_host_softmax_ce_chunk_f32(dlogits.ptr, losses.ptr, logits.ptr, targets.ptr, @intCast(rows), @intCast(vocab));
}

fn opCeChunkMasked(_: *anyopaque, dlogits: []f32, losses: []f32, logits: []const f32, targets: []const c_int, mask: []const f32, rows: usize, vocab: usize) void {
    for (0..rows) |r| {
        const off = r * vocab;
        if (mask[r] == 0) {
            @memset(dlogits[off..][0..vocab], 0);
            losses[r] = 0;
        } else {
            host_ops.wk_host_softmax_ce_chunk_f32(dlogits[off..].ptr, losses[r..].ptr, logits[off..].ptr, targets[r..].ptr, 1, @intCast(vocab));
        }
    }
}

// ---------------------------------------------------------------------------
// 归一化 / 激活 / 旋转
// ---------------------------------------------------------------------------

fn opRmsNorm(_: *anyopaque, dst: []f32, src: []const f32, w: []const f32, rows: usize, n: usize, eps: f32) void {
    for (0..rows) |r| {
        elementwise.rmsNorm(dst[r * n ..][0..n], src[r * n ..][0..n], w, eps);
    }
}

fn opRmsNormBackward(_: *anyopaque, dx: []f32, x: []const f32, w: []const f32, dy: []const f32, rows: usize, n: usize, eps: f32) void {
    for (0..rows) |r| {
        host_ops.wk_host_rms_norm_backward(dx[r * n ..].ptr, x[r * n ..].ptr, w.ptr, dy[r * n ..].ptr, @intCast(n), eps);
    }
}

fn opL2NormBackward(_: *anyopaque, dx: []f32, x: []const f32, dy: []const f32, rows: usize, n: usize, eps: f32) void {
    for (0..rows) |r| {
        host_ops.wk_host_l2norm_backward(dx[r * n ..].ptr, x[r * n ..].ptr, dy[r * n ..].ptr, @intCast(n), eps);
    }
}

fn opSwiglu(_: *anyopaque, gate: []f32, up: []const f32, n: usize) void {
    host_ops.wk_host_swiglu(gate.ptr, up.ptr, @intCast(n));
}

fn opSwigluBackward(_: *anyopaque, dgate: []f32, dup: []f32, gate: []const f32, up: []const f32, dy: []const f32, n: usize) void {
    host_ops.wk_host_swiglu_backward(dgate.ptr, dup.ptr, gate.ptr, up.ptr, dy.ptr, @intCast(n));
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn siluPrime(x: f32) f32 {
    const s = 1.0 / (1.0 + @exp(-x));
    return s * (1.0 + x * (1.0 - s));
}

fn opMulSilu(_: *anyopaque, out: []f32, x: []const f32, gate: []const f32, n: usize) void {
    for (0..n) |i| out[i] = x[i] * silu(gate[i]);
}

fn opMulSiluBackward(_: *anyopaque, dx: []f32, dgate: []f32, dy: []const f32, x: []const f32, gate: []const f32, n: usize) void {
    for (0..n) |i| {
        dx[i] = dy[i] * silu(gate[i]);
        dgate[i] = dy[i] * x[i] * siluPrime(gate[i]);
    }
}

fn opRopeNeoxRows(_: *anyopaque, x: []f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize, pos0: usize, base: f32) void {
    for (0..rows) |r| {
        for (0..heads) |hh| {
            const p = x[((r * heads + hh) * hd)..].ptr;
            host_ops.wk_host_rope_neox(p, 1, @intCast(rotary_dim), @intCast(pos0 + r), base);
        }
    }
}

fn opRopeNeoxRowsBackward(_: *anyopaque, x: []f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize, pos0: usize, base: f32) void {
    for (0..rows) |r| {
        for (0..heads) |hh| {
            const p = x[((r * heads + hh) * hd)..].ptr;
            host_ops.wk_host_rope_neox_backward(p, 1, @intCast(hd), @intCast(rotary_dim), @intCast(pos0 + r), base);
        }
    }
}

fn opDeinterleaveQg(_: *anyopaque, q: []f32, gate: []f32, qg: []const f32, tokens: usize, heads: usize, hd: usize) void {
    const qd = heads * hd;
    for (0..tokens) |t| {
        for (0..heads) |hh| {
            const src = t * 2 * qd + hh * 2 * hd;
            const dst = t * qd + hh * hd;
            @memcpy(q[dst..][0..hd], qg[src..][0..hd]);
            @memcpy(gate[dst..][0..hd], qg[src + hd ..][0..hd]);
        }
    }
}

fn opInterleaveQg(_: *anyopaque, qg: []f32, q: []const f32, gate: []const f32, tokens: usize, heads: usize, hd: usize) void {
    const qd = heads * hd;
    for (0..tokens) |t| {
        for (0..heads) |hh| {
            const dst = t * 2 * qd + hh * 2 * hd;
            const src = t * qd + hh * hd;
            @memcpy(qg[dst..][0..hd], q[src..][0..hd]);
            @memcpy(qg[dst + hd ..][0..hd], gate[src..][0..hd]);
        }
    }
}

// ---------------------------------------------------------------------------
// 因果 GQA 门控注意力
// ---------------------------------------------------------------------------

fn opAttnForward(_: *anyopaque, gout: []f32, q: []const f32, gate: []const f32, k: []const f32, v: []const f32, rows: usize, pos0: usize, total_keys: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32) void {
    const qd = heads * hd;
    const kvd = kv_heads * hd;
    const gqa = heads / kv_heads;
    const scores = cAllocF32(rows);
    defer c_alloc.free(scores);
    for (0..rows) |r| {
        var limit = pos0 + r + 1;
        if (limit > total_keys) limit = total_keys;
        if (limit <= 0) continue;
        for (0..heads) |hh| {
            const kvh = hh / gqa;
            var mx: f32 = -std.math.inf(f32);
            for (0..limit) |t| {
                var acc: f32 = 0;
                for (0..hd) |i| acc += q[r * qd + hh * hd + i] * k[t * kvd + kvh * hd + i];
                scores[t] = acc * scale;
                if (scores[t] > mx) mx = scores[t];
            }
            var sum: f32 = 0;
            for (0..limit) |t| {
                scores[t] = @exp(scores[t] - mx);
                sum += scores[t];
            }
            for (0..hd) |j| {
                var pv: f32 = 0;
                for (0..limit) |t| pv += (scores[t] / sum) * v[t * kvd + kvh * hd + j];
                const s = 1.0 / (1.0 + @exp(-gate[r * qd + hh * hd + j]));
                gout[r * qd + hh * hd + j] = pv * s;
            }
        }
    }
}

fn opAttnBackward(_: *anyopaque, dq: []f32, dk: []f32, dv: []f32, dgate: []f32, q: []const f32, gate: []const f32, k: []const f32, v: []const f32, dy: []const f32, rows: usize, pos0: usize, total_keys: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32) void {
    const scratch = cAllocF32(2 * total_keys + hd);
    defer c_alloc.free(scratch);
    host_ops.wk_host_attn_backward_f32(dq.ptr, dk.ptr, dv.ptr, dgate.ptr, q.ptr, gate.ptr, k.ptr, v.ptr, dy.ptr, @intCast(rows), @intCast(pos0), @intCast(total_keys), @intCast(heads), @intCast(kv_heads), @intCast(hd), scale, scratch.ptr);
}

// ---------------------------------------------------------------------------
// GDN 块算子
// ---------------------------------------------------------------------------

fn opGdnGammaBeta(_: *anyopaque, beta: []f32, gamma: []f32, a_raw: []const f32, b_raw: []const f32, ssm_a: []const f32, dt_bias: []const f32, tokens: usize, nv: usize) void {
    for (0..tokens) |t| {
        for (0..nv) |hh| {
            const a = a_raw[t * nv + hh];
            beta[t * nv + hh] = 1.0 / (1.0 + @exp(-b_raw[t * nv + hh]));
            gamma[t * nv + hh] = @exp(ssm_a[hh] * elementwise.softplus(a + dt_bias[hh]));
        }
    }
}

fn opGdnConvSilu(_: *anyopaque, qkv: []f32, pre: []f32, qkv_raw: []const f32, conv_w: []const f32, tokens: usize, cd: usize) void {
    const hist = cAllocZeroF32(cd * 3);
    defer c_alloc.free(hist);
    for (0..tokens) |t| {
        for (0..cd) |i| {
            const p = conv_w[i * 4 + 0] * hist[i * 3 + 0] +
                conv_w[i * 4 + 1] * hist[i * 3 + 1] +
                conv_w[i * 4 + 2] * hist[i * 3 + 2] +
                conv_w[i * 4 + 3] * qkv_raw[t * cd + i];
            pre[t * cd + i] = p;
            qkv[t * cd + i] = silu(p);
            hist[i * 3 + 0] = hist[i * 3 + 1];
            hist[i * 3 + 1] = hist[i * 3 + 2];
            hist[i * 3 + 2] = qkv_raw[t * cd + i];
        }
    }
}

fn opGdnL2NormQk(_: *anyopaque, qkv: []f32, q_pre: []f32, k_pre: []f32, tokens: usize, nk: usize, kd: usize, cd: usize, qscale: f32) void {
    const kqd = nk * kd;
    for (0..tokens) |t| {
        @memcpy(q_pre[t * kqd ..][0..kqd], qkv[t * cd ..][0..kqd]);
        @memcpy(k_pre[t * kqd ..][0..kqd], qkv[t * cd + kqd ..][0..kqd]);
    }
    for (0..tokens) |t| {
        for (0..nk) |hh| {
            elementwise.l2norm(qkv[t * cd + hh * kd ..][0..kd]);
            elementwise.l2norm(qkv[t * cd + kqd + hh * kd ..][0..kd]);
            for (0..kd) |j| qkv[t * cd + hh * kd + j] *= qscale;
        }
    }
}

fn opGdnRecurrence(_: *anyopaque, gout: []f32, qkv: []const f32, beta: []const f32, gamma: []const f32, tokens: usize, nk: usize, nv: usize, kd: usize, vd: usize, cd: usize) void {
    const kqd = nk * kd;
    const vdim = nv * vd;
    const state = cAllocZeroF32(nv * kd * vd);
    defer c_alloc.free(state);
    const km = cAllocF32(vd);
    defer c_alloc.free(km);
    const delta = cAllocF32(vd);
    defer c_alloc.free(delta);
    for (0..tokens) |t| {
        for (0..nv) |hh| {
            const kh = hh % nk;
            const qrow = qkv[t * cd + kh * kd ..][0..kd];
            const krow = qkv[t * cd + kqd + kh * kd ..][0..kd];
            const vrow = qkv[t * cd + 2 * kqd + hh * vd ..][0..vd];
            const s = state[hh * kd * vd ..][0 .. kd * vd];
            const gam = gamma[t * nv + hh];
            const bet = beta[t * nv + hh];
            @memset(km, 0);
            for (0..kd) |i| {
                for (0..vd) |j| s[i * vd + j] *= gam;
                for (0..vd) |j| km[j] += s[i * vd + j] * krow[i];
            }
            for (0..vd) |j| delta[j] = bet * (vrow[j] - km[j]);
            for (0..kd) |i| {
                for (0..vd) |j| s[i * vd + j] += krow[i] * delta[j];
            }
            for (0..vd) |j| {
                var acc: f32 = 0;
                for (0..kd) |i| acc += s[i * vd + j] * qrow[i];
                gout[t * vdim + hh * vd + j] = acc;
            }
        }
    }
}

fn opGdnRecurrenceBackward(_: *anyopaque, dq: []f32, dk: []f32, dv: []f32, dbeta: []f32, dgamma: []f32, dgout: []const f32, qkv: []const f32, beta: []const f32, gamma: []const f32, tokens: usize, nk: usize, nv: usize, kd: usize, vd: usize, cd: usize) void {
    const kqd = nk * kd;
    const vdim = nv * vd;
    @memset(dq[0 .. tokens * kqd], 0);
    @memset(dk[0 .. tokens * kqd], 0);
    @memset(dv[0 .. tokens * vdim], 0);

    const head_scratch = (tokens + 2) * kd * vd + 4 * vd + 16;
    const scratch = cAllocF32(head_scratch);
    defer c_alloc.free(scratch);
    const q_h = cAllocF32(tokens * kd);
    defer c_alloc.free(q_h);
    const k_h = cAllocF32(tokens * kd);
    defer c_alloc.free(k_h);
    const v_h = cAllocF32(tokens * kd);
    defer c_alloc.free(v_h);
    const beta_h = cAllocF32(tokens);
    defer c_alloc.free(beta_h);
    const gamma_h = cAllocF32(tokens);
    defer c_alloc.free(gamma_h);
    const dgout_h = cAllocF32(tokens * vd);
    defer c_alloc.free(dgout_h);
    const dq_h = cAllocF32(tokens * kd);
    defer c_alloc.free(dq_h);
    const dk_h = cAllocF32(tokens * kd);
    defer c_alloc.free(dk_h);
    const dv_h = cAllocF32(tokens * vd);
    defer c_alloc.free(dv_h);
    const dbeta_h = cAllocF32(tokens);
    defer c_alloc.free(dbeta_h);
    const dgamma_h = cAllocF32(tokens);
    defer c_alloc.free(dgamma_h);
    const S0 = cAllocZeroF32(kd * vd);
    defer c_alloc.free(S0);
    const dS0 = cAllocF32(kd * vd);
    defer c_alloc.free(dS0);

    for (0..nv) |hh| {
        const kh = hh % nk;
        for (0..tokens) |t| {
            @memcpy(q_h[t * kd ..][0..kd], qkv[t * cd + kh * kd ..][0..kd]);
            @memcpy(k_h[t * kd ..][0..kd], qkv[t * cd + kqd + kh * kd ..][0..kd]);
            @memcpy(v_h[t * kd ..][0..kd], qkv[t * cd + 2 * kqd + hh * vd ..][0..vd]);
            beta_h[t] = beta[t * nv + hh];
            gamma_h[t] = gamma[t * nv + hh];
            @memcpy(dgout_h[t * vd ..][0..vd], dgout[t * vdim + hh * vd ..][0..vd]);
        }
        @memset(dq_h, 0);
        @memset(dk_h, 0);
        @memset(dv_h, 0);
        @memset(dbeta_h, 0);
        @memset(dgamma_h, 0);
        host_ops.wk_host_gdn_backward_head_f32(dS0.ptr, dq_h.ptr, dk_h.ptr, dv_h.ptr, dbeta_h.ptr, dgamma_h.ptr, S0.ptr, q_h.ptr, k_h.ptr, v_h.ptr, beta_h.ptr, gamma_h.ptr, dgout_h.ptr, @intCast(tokens), @intCast(kd), @intCast(vd), scratch.ptr);
        for (0..tokens) |t| {
            for (0..kd) |j| {
                dq[t * kqd + kh * kd + j] += dq_h[t * kd + j];
                dk[t * kqd + kh * kd + j] += dk_h[t * kd + j];
            }
            for (0..vd) |j| dv[t * vdim + hh * vd + j] += dv_h[t * vd + j];
            dbeta[t * nv + hh] = dbeta_h[t];
            dgamma[t * nv + hh] = dgamma_h[t];
        }
    }
}

fn opGdnGammaBackward(_: *anyopaque, da: []f32, db: []f32, beta: []const f32, a_raw: []const f32, ssm_a: []const f32, dt_bias: []const f32, dbeta: []const f32, dgamma: []const f32, tokens: usize, nv: usize) void {
    for (0..tokens) |t| {
        host_ops.wk_host_gdn_gamma_backward_f32(da[t * nv ..].ptr, db[t * nv ..].ptr, beta[t * nv ..].ptr, a_raw[t * nv ..].ptr, ssm_a.ptr, dt_bias.ptr, dbeta[t * nv ..].ptr, dgamma[t * nv ..].ptr, @intCast(nv));
    }
}

fn opGdnConvSiluBackward(_: *anyopaque, dqkv: []f32, pre: []const f32, conv_w: []const f32, tokens: usize, cd: usize) void {
    const d_raw = cAllocZeroF32(tokens * cd);
    defer c_alloc.free(d_raw);
    for (0..tokens) |t| {
        for (0..cd) |i| {
            const dpre = dqkv[t * cd + i] * siluPrime(pre[t * cd + i]);
            d_raw[t * cd + i] += dpre * conv_w[i * 4 + 3];
            if (t >= 1) d_raw[(t - 1) * cd + i] += dpre * conv_w[i * 4 + 2];
            if (t >= 2) d_raw[(t - 2) * cd + i] += dpre * conv_w[i * 4 + 1];
            if (t >= 3) d_raw[(t - 3) * cd + i] += dpre * conv_w[i * 4 + 0];
        }
    }
    @memcpy(dqkv[0 .. tokens * cd], d_raw[0 .. tokens * cd]);
}

fn opGdnBuildDqkv(_: *anyopaque, dqkv: []f32, dq: []const f32, dk: []const f32, dv: []const f32, tokens: usize, kqd: usize, vdim: usize, cd: usize) void {
    for (0..tokens) |t| {
        @memcpy(dqkv[t * cd ..][0..kqd], dq[t * kqd ..][0..kqd]);
        @memcpy(dqkv[t * cd + kqd ..][0..kqd], dk[t * kqd ..][0..kqd]);
        @memcpy(dqkv[t * cd + 2 * kqd ..][0..vdim], dv[t * vdim ..][0..vdim]);
    }
}

const ops_table = train_ops.TrainOps{
    .allocF32 = opAllocF32,
    .freeF32 = opFreeF32,
    .upload = opUpload,
    .download = opDownload,
    .zero = opZero,
    .copy = opCopy,
    .add = opAdd,
    .scale = opScale,
    .sum = opSum,
    .embedGather = opEmbedGather,
    .setTargets = opSetTargets,
    .dequantRow = opDequantRow,
    .linearForward = opLinearForward,
    .linearBackwardAdd = opLinearBackwardAdd,
    .loraForwardAdd = opLoraForwardAdd,
    .loraBackwardAdd = opLoraBackwardAdd,
    .adamw = opAdamw,
    .ceChunk = opCeChunk,
    .ceChunkMasked = opCeChunkMasked,
    .rmsNorm = opRmsNorm,
    .rmsNormBackward = opRmsNormBackward,
    .l2NormBackward = opL2NormBackward,
    .swiglu = opSwiglu,
    .swigluBackward = opSwigluBackward,
    .mulSilu = opMulSilu,
    .mulSiluBackward = opMulSiluBackward,
    .ropeNeoxRows = opRopeNeoxRows,
    .ropeNeoxRowsBackward = opRopeNeoxRowsBackward,
    .deinterleaveQg = opDeinterleaveQg,
    .interleaveQg = opInterleaveQg,
    .attnForward = opAttnForward,
    .attnBackward = opAttnBackward,
    .gdnGammaBeta = opGdnGammaBeta,
    .gdnConvSilu = opGdnConvSilu,
    .gdnL2NormQk = opGdnL2NormQk,
    .gdnRecurrence = opGdnRecurrence,
    .gdnRecurrenceBackward = opGdnRecurrenceBackward,
    .gdnGammaBackward = opGdnGammaBackward,
    .gdnConvSiluBackward = opGdnConvSiluBackward,
    .gdnBuildDqkv = opGdnBuildDqkv,
};
