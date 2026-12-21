const std = @import("std");
const Io = std.Io;
const wk = @import("engine");

fn reportTemplateError(out: *Io.Writer, source: []const u8, diag: wk.chat_template.Diagnostic, err: anyerror) !void {
    const prefix = source[0..diag.offset];
    const line = 1 + std.mem.count(u8, prefix, "\n");
    const start = if (std.mem.lastIndexOfScalar(u8, prefix, '\n')) |i| i + 1 else 0;
    try out.print("chat template {d}:{d}: {s}: {s}\n", .{ line, diag.offset - start + 1, @errorName(err), diag.message });
    try out.flush();
}

pub fn render(arena: std.mem.Allocator, source: []const u8, context: std.json.Value, err_out: *Io.Writer) ![]const wk.chat_template.Part {
    var diag: wk.chat_template.Diagnostic = .{};
    const template = wk.chat_template.Template.compile(arena, source, &diag) catch |e| {
        try reportTemplateError(err_out, source, diag, e);
        return e;
    };
    return template.render(arena, context, &diag) catch |e| {
        try reportTemplateError(err_out, source, diag, e);
        return e;
    };
}
