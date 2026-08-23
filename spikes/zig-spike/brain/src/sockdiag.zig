// Windows IOCP 路径诊断：std.Io.net 在 wine 下 listen/connect/read 到底挂哪步。
const std = @import("std");

var served: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);

fn serverThread(io: std.Io, server: *std.Io.net.Server) void {
    serverThreadInner(io, server) catch |e| std.debug.print("server err: {s}\n", .{@errorName(e)});
}

fn serverThreadInner(io: std.Io, server: *std.Io.net.Server) !void {
    std.debug.print("[diag] accepting...\n", .{});
    var stream = try server.accept(io);
    defer stream.close(io);
    std.debug.print("[diag] accepted, writing 3 lines...\n", .{});
    var wbuf: [1024]u8 = undefined;
    var w = stream.writer(io, &wbuf);
    for (0..3) |i| {
        var lb: [32]u8 = undefined;
        const line = try std.fmt.bufPrint(&lb, "line-{d}\n", .{i});
        try w.interface.writeAll(line);
    }
    try w.interface.flush();
    std.debug.print("[diag] wrote 3 lines\n", .{});
    served.store(true, .release);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    std.debug.print("[diag] parsing addr...\n", .{});
    const addr = std.Io.net.IpAddress.parse("127.0.0.1", 0) catch unreachable;
    std.debug.print("[diag] listening...\n", .{});
    var server = try addr.listen(io, .{});
    const port = server.socket.address.getPort();
    std.debug.print("[diag] listening on {d}, spawning thread...\n", .{port});
    var fut = try std.Io.concurrent(io, serverThread, .{ io, &server });
    errdefer {
        server.deinit(io);
        _ = fut.await(io);
    }
    std.debug.print("[diag] connecting...\n", .{});
    var stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    std.debug.print("[diag] connected, reading...\n", .{});
    var rbuf: [4096]u8 = undefined;
    var r = stream.reader(io, &rbuf);
    var got: usize = 0;
    while (got < 3) {
        const line = (r.interface.takeDelimiter('\n') catch |e| {
            std.debug.print("[diag] read err: {s}\n", .{@errorName(e)});
            return e;
        }) orelse break;
        got += 1;
        std.debug.print("[diag] line {d}: {s}\n", .{ got, line });
    }
    server.deinit(io);
    _ = fut.await(io);
    if (got == 3) {
        std.debug.print("[diag] PASS ({d} lines)\n", .{got});
    } else {
        std.debug.print("[diag] FAIL (only {d} lines)\n", .{got});
        return error.DiagFail;
    }
}
