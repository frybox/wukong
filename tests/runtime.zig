const std = @import("std");
const rt = @import("runtime");
const c = std.c;

fn passThrough(cap: rt.FileReadCap) rt.FileReadCap {
    return cap;
}

test "owned descriptor, returned alias, revocation, EOF and OS error" {
    var pipe: [2]c_int = undefined;
    try std.testing.expectEqual(0, c.pipe(&pipe));
    var reader_open = true;
    defer if (reader_open) {
        _ = c.close(pipe[0]);
    };
    var writer_open = true;
    defer if (writer_open) {
        _ = c.close(pipe[1]);
    };
    const reader = try rt.rHostGrantFileRead(pipe[0]);
    defer _ = rt.rHostRevokeFileRead(reader);
    const alias = passThrough(reader);
    const writer = try rt.rHostGrantFileRead(pipe[1]);
    defer _ = rt.rHostRevokeFileRead(writer);
    try std.testing.expectEqual(rt.RuyiError.Io, rt.rReadByte(writer).err);
    try std.testing.expect(rt.rHostRevokeFileRead(writer));
    try std.testing.expectEqual(2, c.write(pipe[1], "AB", 2));
    _ = c.close(pipe[1]);
    writer_open = false;
    try std.testing.expectEqual(@as(u8, 'A'), rt.rReadByte(alias).ok);
    try std.testing.expect(rt.rHostRevokeFileRead(reader));
    const replacement = try rt.rHostGrantFileRead(pipe[0]);
    defer _ = rt.rHostRevokeFileRead(replacement);
    _ = c.close(pipe[0]);
    reader_open = false;
    try std.testing.expectEqual(rt.RuyiError.Denied, rt.rReadByte(alias).err);
    try std.testing.expect(!rt.rHostRevokeFileRead(alias));
    try std.testing.expectEqual(@as(u8, 'B'), rt.rReadByte(replacement).ok);
    try std.testing.expectEqual(rt.RuyiError.EndOfInput, rt.rReadByte(replacement).err);
    try std.testing.expectError(error.Io, rt.rHostGrantFileRead(-1));
}
