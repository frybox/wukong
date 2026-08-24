const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // -Dstrip：体积门量测用（NFR-1：haomao strip 后 ≤1MB）
    const strip = b.option(bool, "strip", "去除调试符号（体积门口径）") orelse false;

    const haomao = b.addExecutable(.{
        .name = "haomao",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
        }),
    });
    b.installArtifact(haomao);

    // haomao 协议层：wukong 模块经导入名访问（跨模块路径，见 §13.4 驱动层）
    const protocol_mod = b.createModule(.{
        .root_source_file = b.path("src/protocol.zig"),
        .target = target,
        .optimize = optimize,
    });

    const wukong = b.addExecutable(.{
        .name = "wukong",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wukong/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "haomao_protocol", .module = protocol_mod },
            },
        }),
    });
    b.installArtifact(wukong);

    const run_haomao = b.addRunArtifact(haomao);
    run_haomao.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_haomao.addArgs(args);
    const run_haomao_step = b.step("run-haomao", "运行 haomao");
    run_haomao_step.dependOn(&run_haomao.step);

    const run_wukong = b.addRunArtifact(wukong);
    run_wukong.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_wukong.addArgs(args);
    const run_wukong_step = b.step("run-wukong", "运行 wukong");
    run_wukong_step.dependOn(&run_wukong.step);

    const haomao_tests = b.addTest(.{ .root_module = haomao.root_module });
    const wukong_tests = b.addTest(.{ .root_module = wukong.root_module });

    const test_all = b.step("test", "运行全部单元测试");
    const run_ht = b.addRunArtifact(haomao_tests);
    test_all.dependOn(&run_ht.step);
    const run_wt = b.addRunArtifact(wukong_tests);
    test_all.dependOn(&run_wt.step);
}
