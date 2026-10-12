const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // -Dstrip：体积量测口径（NFR-1 软量测；2026-09-02 起原 haomao ≤1MB 发布门废止，见产品方向 6.8）
    const strip = b.option(bool, "strip", "去除调试符号（体积量测口径）") orelse false;

    // ---------------------------------------------------------------------
    // 产物结构（2026-10 整理）：`zig build` 只装两个产物 —— wukong 与 houtou。
    //   src/wukong/  → wukong（含 exec/ 下 haomao 执行核心，编译进同一二进制）
    //   src/houtou/  → houtou（本地推理引擎）
    // bench / houtou-mock 是测试件，不随安装分发，按需 `zig build build-bench`
    // / `build-mock` 构建（tests/gate.sh 与 CI 负责在跑测试前构建）。
    // ---------------------------------------------------------------------

    // haomao 协议层：wukong 模块经导入名访问（跨模块路径，见 §13.4 驱动层）
    const protocol_mod = b.createModule(.{
        .root_source_file = b.path("src/wukong/exec/protocol.zig"),
        .target = target,
        .optimize = optimize,
    });

    // TUI（FR-3）：libvaxis 0.6.0（差分渲染/键盘/alt screen），与 spike 同版本
    const vaxis_dep = b.dependency("vaxis", .{
        .target = target,
        .optimize = optimize,
    });

    // haomao 角色入口模块（2026-09-09 起并入单一 wukong 可执行，产品方向 6.8 修订）：
    // src/wukong/exec/main.zig 即 haomao 原入口，经导入名暴露给 wukong/main.zig 的
    // `--internal-haomao` 分派（进程边界不变：每次 spawn 仍是独立进程）。
    const haomao_entry_mod = b.createModule(.{
        .root_source_file = b.path("src/wukong/exec/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            // haomao 树（main/executor/pty）以 @import("protocol.zig") 引用协议层；
            // 此处把同名导入名指向 wukong 模块共用的 protocol_mod，保证全编译
            // 单元只有一份 protocol 模块实例（文件不得分属两个模块）。
            // 独立 haomao 产物无此导入名，@import 回退为模块内文件解析。
            .{ .name = "protocol.zig", .module = protocol_mod },
        },
    });

    const wukong_mod = b.createModule(.{
        .root_source_file = b.path("src/wukong/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "haomao_protocol", .module = protocol_mod },
            .{ .name = "haomao_entry", .module = haomao_entry_mod },
            // TUI 渲染（markdown.zig/highlight.zig/tui.zig 经导入名访问）
            .{ .name = "vaxis", .module = vaxis_dep.module("vaxis") },
        },
    });
    // vaxis 需要 libc（终端 API）；md4c：CommonMark SAX 解析器（vendor C 源）
    wukong_mod.link_libc = true;
    wukong_mod.addCSourceFiles(.{
        .files = &.{ "c-src/md4c/md4c.c", "c-src/md4c/entity.c" },
        .flags = &.{ "-std=c99" },
    });
    wukong_mod.addIncludePath(b.path("c-src/md4c"));

    const wukong = b.addExecutable(.{
        .name = "wukong",
        .root_module = wukong_mod,
    });
    b.installArtifact(wukong);

    // 模型下载源目录（v2）：模型 id → 下载源（url/sha256/size）。
    // model download / model serve --model <id> 运行时读取；
    // 装到 bin/ 与 wukong 同目录（siblingExePath 解析，WUKONG_MODELS_TOML 可覆盖）。
    b.installBinFile("models.toml", "models.toml");

    // M2.5 ⑨ bench（NFR-1）：直接 fork vs haomao JSONL 托管往返延迟量测。
    // 测试件，不安装：`zig build build-bench` 构建，`zig build bench` 构建+运行；
    // tests/bench/wukong_bench.sh 以 ReleaseFast 前缀树驱动。
    const bench = b.addExecutable(.{
        .name = "wukong-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wukong/bench.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "haomao_protocol", .module = protocol_mod },
            },
        }),
    });
    b.step("build-bench", "构建 wukong-bench（测试件，不安装）").dependOn(&b.addInstallArtifact(bench, .{}).step);

    // houtou mock（阶段 3 FR-2 验证底座）：真协议形态的 OpenAI 兼容 SSE server。
    // 测试件，不安装：`zig build build-mock` 构建；e2e / llama-server 托管验证用
    // （测试内嵌时经 @import 直接 import mock_houtou.zig，不依赖本产物）。
    const mock_houtou = b.addExecutable(.{
        .name = "wukong-mock-houtou",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wukong/mock_houtou.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
        }),
    });
    b.step("build-mock", "构建 wukong-mock-houtou（测试件，不安装）").dependOn(&b.addInstallArtifact(mock_houtou, .{}).step);

    const run_bench = b.addRunArtifact(bench);
    run_bench.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_bench.addArgs(args);
    const bench_step = b.step("bench", "运行 NFR-1 实例级往返延迟基准（直接 fork vs haomao JSONL）");
    bench_step.dependOn(&run_bench.step);

    const run_wukong = b.addRunArtifact(wukong);
    run_wukong.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_wukong.addArgs(args);
    const run_wukong_step = b.step("run-wukong", "运行 wukong");
    run_wukong_step.dependOn(&run_wukong.step);

    // 猴头（houtou）推理引擎（自研，不依赖 llama.cpp）。
    // 独立子项目（架构设计 §14.2）：与 wukong 并列、wukong 不 import；
    // 本轮为 CPU 变体桩实现（src/houtou/main.zig），真引擎到时替换 main.zig。
    // 产物 zig-out/bin/houtou —— daemon 经符号链接 ~/.wukong/bin/houtou 启动
    // （符号链接分发由 wukong 侧硬件判断/下载流程落地，见 daemon.zig resolveHoutouServer）。
    const houtou = b.addExecutable(.{
        .name = "houtou",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/houtou/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
        }),
    });
    b.installArtifact(houtou);

    // haomao 执行核心自带的单测块（src/wukong/exec/*.zig）经此以模块为根运行；
    // 它已并入 wukong 二进制，但单测仍需独立入口。
    const haomao_tests = b.addTest(.{ .root_module = haomao_entry_mod });
    const wukong_tests = b.addTest(.{ .root_module = wukong.root_module });
    const houtou_tests = b.addTest(.{ .root_module = houtou.root_module });

    const test_all = b.step("test", "运行全部单元测试");
    const run_ht = b.addRunArtifact(haomao_tests);
    test_all.dependOn(&run_ht.step);
    const run_wt = b.addRunArtifact(wukong_tests);
    test_all.dependOn(&run_wt.step);
    const run_ot = b.addRunArtifact(houtou_tests);
    test_all.dependOn(&run_ot.step);
}
