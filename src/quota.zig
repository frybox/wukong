const std = @import("std");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

/// 带存活字节上限的分配器。所有请求转发给 parent；累计存活字节超过 limit 时
/// 返回 null，让调用方得到 OutOfMemory，而不是让宿主进程被拖垮。
pub const Quota = struct {
    parent: Allocator,
    limit: usize,
    used: usize = 0,
    /// 是否因配额拒绝过请求，供执行入口把 OutOfMemory 映射为 MemoryLimit。
    exceeded: bool = false,

    pub fn allocator(self: *Quota) Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = alloc,
            .resize = resize,
            .remap = remap,
            .free = free,
        } };
    }

    fn reserve(self: *Quota, len: usize) bool {
        if (len > self.limit -| self.used) {
            self.exceeded = true;
            return false;
        }
        return true;
    }

    fn releaseBytes(self: *Quota, len: usize) void {
        self.used -= @min(self.used, len);
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: Alignment, ret_addr: usize) ?[*]u8 {
        const self: *Quota = @ptrCast(@alignCast(ctx));
        if (!self.reserve(len)) return null;
        const out = self.parent.vtable.alloc(self.parent.ptr, len, alignment, ret_addr) orelse return null;
        self.used += len;
        return out;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *Quota = @ptrCast(@alignCast(ctx));
        const grow = new_len > memory.len;
        const delta = if (grow) new_len - memory.len else memory.len - new_len;
        if (grow and !self.reserve(delta)) return false;
        if (!self.parent.vtable.resize(self.parent.ptr, memory, alignment, new_len, ret_addr)) return false;
        if (grow) self.used += delta else self.releaseBytes(delta);
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Quota = @ptrCast(@alignCast(ctx));
        const grow = new_len > memory.len;
        const delta = if (grow) new_len - memory.len else memory.len - new_len;
        if (grow and !self.reserve(delta)) return null;
        const out = self.parent.vtable.remap(self.parent.ptr, memory, alignment, new_len, ret_addr) orelse return null;
        if (grow) self.used += delta else self.releaseBytes(delta);
        return out;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: Alignment, ret_addr: usize) void {
        const self: *Quota = @ptrCast(@alignCast(ctx));
        self.parent.vtable.free(self.parent.ptr, memory, alignment, ret_addr);
        self.releaseBytes(memory.len);
    }
};

test "quota allocator accounts live bytes and rejects over-limit requests" {
    const a = std.testing.allocator;
    var quota = Quota{ .parent = a, .limit = 64 };
    const qa = quota.allocator();

    const first = try qa.alloc(u8, 32);
    try std.testing.expectEqual(@as(usize, 32), quota.used);
    try std.testing.expectError(error.OutOfMemory, qa.alloc(u8, 33));
    try std.testing.expect(quota.exceeded);

    const grown = try qa.realloc(first, 48);
    try std.testing.expectEqual(@as(usize, 48), quota.used);
    try std.testing.expectError(error.OutOfMemory, qa.realloc(grown, 65));
    try std.testing.expectEqual(@as(usize, 48), quota.used);

    qa.free(grown);
    try std.testing.expectEqual(@as(usize, 0), quota.used);
}

test "quota allocator allows unlimited use" {
    const a = std.testing.allocator;
    var quota = Quota{ .parent = a, .limit = std.math.maxInt(usize) };
    const qa = quota.allocator();
    const bytes = try qa.alloc(u8, 4096);
    qa.free(bytes);
    try std.testing.expectEqual(@as(usize, 0), quota.used);
}
