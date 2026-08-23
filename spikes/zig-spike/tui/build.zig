const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseSmall });

    const exe = b.addExecutable(.{
        .name = "tui-spike",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    // libvaxis 需要链接 libc（各平台终端 API）
    exe.root_module.link_libc = true;
    // md4c：CommonMark SAX 解析器（C 源码 vendor 在 c-src/md4c）
    exe.root_module.addCSourceFiles(.{
        .files = &.{ "c-src/md4c/md4c.c", "c-src/md4c/entity.c" },
        .flags = &.{ "-std=c99" },
    });
    exe.root_module.addIncludePath(b.path("c-src/md4c"));
    const vaxis = b.dependency("vaxis", .{
        .target = target,
        .optimize = optimize,
    });
    exe.root_module.addImport("vaxis", vaxis.module("vaxis"));
    b.installArtifact(exe);

    // 单测：markdown 桥 + 高亮（同样要链 C 源与 libc）
    const unit = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/markdown.zig"),
            .target = target,
            .optimize = .Debug,
        }),
    });
    unit.root_module.link_libc = true;
    unit.root_module.addCSourceFiles(.{
        .files = &.{ "c-src/md4c/md4c.c", "c-src/md4c/entity.c" },
        .flags = &.{ "-std=c99" },
    });
    unit.root_module.addIncludePath(b.path("c-src/md4c"));
    unit.root_module.addImport("vaxis", vaxis.module("vaxis"));
    const run_unit = b.addRunArtifact(unit);
    const test_step = b.step("test", "run unit tests");
    test_step.dependOn(&run_unit.step);
}
