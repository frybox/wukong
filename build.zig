const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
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
    const tests = b.step("test", "Run Zig unit tests and VM acceptance tests");
    for ([_][]const u8{ "src/compiler.zig", "src/bytecode.zig", "src/verify.zig", "src/vm.zig", "src/packages.zig", "src/entry.zig", "src/quota.zig" }) |file| {
        const unit = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path(file),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }) });
        tests.dependOn(&b.addRunArtifact(unit).step);
    }
    for ([_][]const u8{ "tests/engine.sh", "tests/control-flow.sh", "tests/script.sh", "tests/tools.sh", "tests/stdlib.sh", "tests/agent.sh" }) |script| {
        const acceptance = b.addSystemCommand(&.{"bash"});
        acceptance.addFileArg(b.path(script));
        acceptance.addArtifactArg(exe);
        tests.dependOn(&acceptance.step);
    }
    const bench = b.step("bench", "Run runtime benchmarks");
    const benchmark = b.addSystemCommand(&.{"bash"});
    benchmark.addFileArg(b.path("tests/bench.sh"));
    benchmark.addArtifactArg(exe);
    bench.dependOn(&benchmark.step);
}
