//! 视觉投影器统一入口：按 `clip.projector_type` 分发到 Qwen3-VL 或
//! Muse-Glimmer 编码器，调用方（server/vision.zig）无需关心具体模型。
const std = @import("std");
const gguf = @import("../gguf.zig");
const qwen = @import("qwen.zig");
const muse = @import("muse.zig");

const A = std.mem.Allocator;

pub const Encoder = struct {
    alloc: A,
    kind: enum { qwen, muse },
    q: ?*qwen.Encoder = null,
    m: ?*muse.Encoder = null,

    pub const Output = struct { nx: u32, ny: u32, emb: []f32 };

    pub fn open(parent: A, io: std.Io, path: []const u8, threads: usize, width: usize, prefer_cuda: bool) !*Encoder {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size: usize = @intCast((try file.stat(io)).size);
        var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = size, .protection = .{ .read = true } });
        defer map.destroy(io);
        var g = try gguf.parse(parent, map.memory);
        defer g.deinit();
        const ptype = g.getString("clip.vision.projector_type") orelse g.getString("clip.projector_type") orelse return error.IncompatibleVisionProjector;
        const self = try parent.create(Encoder);
        errdefer parent.destroy(self);
        if (std.mem.eql(u8, ptype, "qwen3vl_merger")) {
            self.* = .{ .alloc = parent, .kind = .qwen };
            self.q = try qwen.Encoder.open(parent, io, path, threads, width);
            return self;
        }
        if (std.mem.eql(u8, ptype, "muse-glimmer-1.5") or std.mem.eql(u8, ptype, "muse-glimmer")) {
            self.* = .{ .alloc = parent, .kind = .muse };
            self.m = try muse.Encoder.open(parent, io, path, threads, width, prefer_cuda);
            return self;
        }
        return error.IncompatibleVisionProjector;
    }

    pub fn close(self: *Encoder) void {
        const parent = self.alloc;
        switch (self.kind) {
            .qwen => if (self.q) |q| q.close(),
            .muse => if (self.m) |m| m.close(),
        }
        self.q = null;
        self.m = null;
        parent.destroy(self);
    }

    pub fn encode(self: *Encoder, parent: A, data: []const u8, budget: usize) !Output {
        switch (self.kind) {
            .qwen => {
                const out = try self.q.?.encode(parent, data, budget);
                return .{ .nx = out.nx, .ny = out.ny, .emb = out.emb };
            },
            .muse => {
                const out = try self.m.?.encode(parent, data, budget);
                return .{ .nx = out.nx, .ny = out.ny, .emb = out.emb };
            },
        }
    }

    /// 图像在 token 流中的占位符（chat template 已经产出的那个 token）。
    pub fn placeholderToken(self: *const Encoder) []const u8 {
        return switch (self.kind) {
            .qwen => "<|image_pad|>",
            .muse => "<|patch|>",
        };
    }

    /// Muse 需要额外的 `<|image_start|>` / `<|image_end|>` 包裹图像嵌入。
    pub fn needsBoundaryMarkers(self: *const Encoder) bool {
        return self.kind == .muse;
    }
};
