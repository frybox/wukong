const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const is_linux = target.result.os.tag == .linux;
    const tests = b.step("test", "Run Zig unit tests and VM acceptance tests");

    // ruyi 当前依赖 Linux 系统调用，非 Linux 目标只构建悟空。
    var ruyi_exe: ?*std.Build.Step.Compile = null;
    if (is_linux) {
        const exe = b.addExecutable(.{
            .name = "ruyi",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/main.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
            }),
        });
        b.installArtifact(exe);
        ruyi_exe = exe;
        for ([_][]const u8{ "src/compiler.zig", "src/bytecode.zig", "src/verify.zig", "src/vm.zig", "src/packages.zig", "src/entry.zig", "src/quota.zig" }) |file| {
            const unit = b.addTest(.{ .root_module = b.createModule(.{
                .root_source_file = b.path(file),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
            }) });
            tests.dependOn(&b.addRunArtifact(unit).step);
        }
    }

    const wukong = b.addExecutable(.{
        .name = "wukong",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wukong/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    b.installArtifact(wukong);
    for ([_][]const u8{ "src/wukong/selection.zig", "src/wukong/hardware.zig" }) |file| {
        const unit = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path(file),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }) });
        tests.dependOn(&b.addRunArtifact(unit).step);
    }

    if (ruyi_exe) |exe| {
        for ([_][]const u8{ "tests/engine.sh", "tests/control-flow.sh", "tests/script.sh", "tests/tools.sh", "tests/stdlib.sh", "tests/agent.sh" }) |script| {
            const acceptance = b.addSystemCommand(&.{"bash"});
            acceptance.addFileArg(b.path(script));
            acceptance.addArtifactArg(exe);
            tests.dependOn(&acceptance.step);
        }
        const wukong_test = b.addSystemCommand(&.{"bash"});
        wukong_test.addFileArg(b.path("tests/wukong.sh"));
        wukong_test.addArtifactArg(wukong);
        tests.dependOn(&wukong_test.step);
    }

    const bench = b.step("bench", "Run runtime benchmarks");
    if (ruyi_exe) |exe| {
        const benchmark = b.addSystemCommand(&.{"bash"});
        benchmark.addFileArg(b.path("tests/bench.sh"));
        benchmark.addArtifactArg(exe);
        bench.dependOn(&benchmark.step);
    }
}
