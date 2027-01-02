//! `wukong adapter`：独立开发模式下的 adapter 版本目录管理。
//!
//! 正式集成模式由悟空维护 active.json；本命令用于开发/CI 与离线验证，
//! 与悟空使用同一套目录和 manifest/active 格式。

const std = @import("std");
const Io = std.Io;
const wk = @import("engine");

fn usage(err_out: *Io.Writer) !void {
    try err_out.writeAll(
        \\usage: wukong adapter list [--root DIR]
        \\       wukong adapter promote ID [--root DIR]
        \\       wukong adapter rollback [--root DIR]
        \\       wukong adapter active [--root DIR]
        \\       wukong adapter gate ID --active-eval FILE --candidate-eval FILE
        \\              [--apply] [--json] [--root DIR] [--target-tolerance F]
        \\              [--regression-tolerance F] [--max-invalid-utf8 F]
        \\
    );
    try err_out.flush();
}

fn report(err_out: *Io.Writer, err: anyerror) !void {
    try err_out.print("error: {s}\n", .{@errorName(err)});
    try err_out.flush();
}

pub fn run(arena: std.mem.Allocator, io: Io, args: []const [:0]const u8, out: *Io.Writer, err_out: *Io.Writer) !void {
    if (args.len < 3) {
        try usage(err_out);
        return error.MissingArgument;
    }
    const cmd = args[2];
    var root_arg: ?[]const u8 = null;
    var id_arg: ?[]const u8 = null;
    var active_eval: ?[]const u8 = null;
    var candidate_eval: ?[]const u8 = null;
    var apply = false;
    var json_out = false;
    var thr = wk.tune_gate.Thresholds{};
    var i: usize = 3;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--root")) {
            i += 1;
            if (i >= args.len) {
                try usage(err_out);
                return error.MissingArgument;
            }
            root_arg = args[i];
            continue;
        }
        if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
            try usage(err_out);
            return;
        }
        if (std.mem.eql(u8, args[i], "--apply")) {
            apply = true;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--json")) {
            json_out = true;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--active-eval") or std.mem.eql(u8, args[i], "--candidate-eval") or
            std.mem.eql(u8, args[i], "--target-tolerance") or std.mem.eql(u8, args[i], "--regression-tolerance") or
            std.mem.eql(u8, args[i], "--max-invalid-utf8"))
        {
            const flag = args[i];
            i += 1;
            if (i >= args.len) {
                try usage(err_out);
                return error.MissingArgument;
            }
            const val = args[i];
            if (std.mem.eql(u8, flag, "--active-eval")) {
                active_eval = val;
            } else if (std.mem.eql(u8, flag, "--candidate-eval")) {
                candidate_eval = val;
            } else {
                const f = std.fmt.parseFloat(f64, val) catch return error.InvalidArgument;
                if (std.mem.eql(u8, flag, "--target-tolerance")) {
                    thr.target_tolerance = f;
                } else if (std.mem.eql(u8, flag, "--regression-tolerance")) {
                    thr.regression_tolerance = f;
                } else {
                    thr.max_invalid_utf8_rate = f;
                }
            }
            continue;
        }
        if (id_arg == null) {
            id_arg = args[i];
        } else {
            try err_out.writeAll("error: unexpected extra argument\n");
            try err_out.flush();
            return error.InvalidArgument;
        }
    }
    const root = wk.adapter_store.resolveRoot(arena, root_arg) catch |err| {
        try report(err_out, err);
        return err;
    };

    if (std.mem.eql(u8, cmd, "list")) {
        const ids = wk.adapter_store.listAdapterIds(arena, io, root) catch |err| {
            try report(err_out, err);
            return err;
        };
        const state = wk.adapter_store.readActive(arena, io, root) catch |err| {
            try report(err_out, err);
            return err;
        };
        if (ids.len == 0) {
            try out.print("no adapters under {s}\n", .{root});
            try out.flush();
            return;
        }
        for (ids) |id| {
            const is_active = state.active != null and std.mem.eql(u8, state.active.?, id);
            const is_prev = state.previous != null and std.mem.eql(u8, state.previous.?, id);
            const marker: []const u8 = if (is_active) "* " else "  ";
            const manifest = wk.adapter_store.readManifest(arena, io, root, id) catch |err| {
                try out.print("{s}{s}  (invalid: {s})\n", .{ marker, id, @errorName(err) });
                continue;
            };
            try out.print("{s}{s}  file={s}", .{ marker, id, manifest.file });
            if (manifest.rank) |r| try out.print(" rank={d}", .{r});
            if (manifest.alpha) |al| try out.print(" alpha={d}", .{al});
            if (manifest.dtype) |d| try out.print(" dtype={s}", .{d});
            if (is_active) try out.writeAll("  [active]");
            if (is_prev) try out.writeAll("  [previous]");
            try out.writeAll("\n");
        }
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "gate")) {
        const id = id_arg orelse {
            try usage(err_out);
            return error.MissingArgument;
        };
        const ae = active_eval orelse {
            try usage(err_out);
            return error.MissingArgument;
        };
        const ce = candidate_eval orelse {
            try usage(err_out);
            return error.MissingArgument;
        };
        const dec = wk.tune_gate.evaluate(arena, ae, ce, thr, io) catch |err| {
            try report(err_out, err);
            return err;
        };
        if (json_out) {
            const json = try std.json.Stringify.valueAlloc(arena, dec, .{ .whitespace = .indent_2, .emit_null_optional_fields = false });
            try out.print("{s}\n", .{json});
        } else {
            try out.print("gate: {s} (candidate={s} active={s})\n", .{ dec.decision, ce, ae });
            for (dec.checks) |c| {
                try out.print("  [{s}] {s}", .{ if (c.pass) "pass" else "FAIL", c.name });
                if (c.active) |av| try out.print(" active={d:.4}", .{av});
                if (c.candidate) |cv| try out.print(" candidate={d:.4}", .{cv});
                if (!c.pass and c.detail.len > 0) try out.print(" ({s})", .{c.detail});
                try out.writeAll("\n");
            }
            if (dec.reasons.len > 0) {
                try out.writeAll("  reasons:");
                for (dec.reasons) |r| try out.print(" {s}", .{r});
                try out.writeAll("\n");
            }
        }
        try out.flush();
        if (std.mem.eql(u8, dec.decision, "promote")) {
            if (apply) {
                wk.adapter_store.promote(arena, io, root, id) catch |err| {
                    try report(err_out, err);
                    return err;
                };
                if (!json_out) {
                    try out.print("promoted {s}\n", .{id});
                    try out.flush();
                }
            }
            return;
        }
        return error.GateRejected;
    }

    if (std.mem.eql(u8, cmd, "promote")) {
        const id = id_arg orelse {
            try usage(err_out);
            return error.MissingArgument;
        };
        wk.adapter_store.promote(arena, io, root, id) catch |err| {
            try report(err_out, err);
            return err;
        };
        try out.print("promoted {s}\n", .{id});
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "rollback")) {
        if (id_arg != null) {
            try err_out.writeAll("error: rollback takes no adapter id\n");
            try err_out.flush();
            return error.InvalidArgument;
        }
        const back = wk.adapter_store.rollback(arena, io, root) catch |err| {
            try report(err_out, err);
            return err;
        };
        try out.print("rolled back to {s}\n", .{back});
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "active") or std.mem.eql(u8, cmd, "path")) {
        if (id_arg != null) {
            try err_out.writeAll("error: active takes no adapter id\n");
            try err_out.flush();
            return error.InvalidArgument;
        }
        const path = wk.adapter_store.activeAdapterFile(arena, io, root) catch |err| {
            try report(err_out, err);
            return err;
        };
        try out.print("{s}\n", .{path});
        try out.flush();
        return;
    }

    try usage(err_out);
    return error.InvalidArgument;
}
