// 最小复现：线程写 27 行，主线程行读。不涉及 HTTP。
const std = @import("std");

var total_wrote: usize = 0;

fn writer(io: std.Io, server: *std.Io.net.Server) void {
    writerInner(io, server) catch |e| std.debug.print("writer err {s}\n", .{@errorName(e)});
}

fn writerInner(io: std.Io, server: *std.Io.net.Server) !void {
    var stream = try server.accept(io);
    defer stream.close(io);
    var wbuf: [4096]u8 = undefined;
    var w = stream.writer(io, &wbuf);
    for (0..27) |i| {
        var line_buf: [64]u8 = undefined;
        const line = try std.fmt.bufPrint(&line_buf, "line-{d}\n", .{i});
        try w.interface.writeAll(line);
        try w.interface.flush();
        total_wrote += 1;
    }
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", 19872);
    var server = try addr.listen(io, .{ .reuse_address = true });
    var fut = try std.Io.concurrent(io, writer, .{ io, &server });
    errdefer {
        server.deinit(io);
        _ = fut.await(io);
    }

    var stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    var rbuf: [4096]u8 = undefined;
    var r = stream.reader(io, &rbuf);
    var got: usize = 0;
    while (got < 27) {
        const line = r.interface.takeDelimiterExclusive('\n') catch |e| {
            std.debug.print("read err {s} after {d}\n", .{ @errorName(e), got });
            break;
        };
        got += 1;
        if (got <= 3 or got == 27) std.debug.print("got: {s}\n", .{line});
    }
    std.debug.print("done: read {d}/27 (wrote {d})\n", .{ got, total_wrote });
    server.deinit(io);
    _ = fut.await(io);
}
