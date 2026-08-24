// wukong agent loop —— 纯决策层（架构设计 §13.4）
//
// 任务目标（goal）→ 规划（plan）→ 逐步执行 → 决策（继续/中止/完成）。
// 本模块无 IO、无副作用，单测全覆盖；实例侧 loop 骨架（agent 实例子进程）
// 调用本层，把每个 run_shell 动作经 haomao_driver 真实执行并回喂退出码。
//
// M2.5 为参考决策（无本地脑）：goal 是换行分隔的步骤列表，实例按序逐步
// 执行（每步一个 run_shell 工具调用），任一步非零退出即中止（决策：失败
// 不继续）。本地脑落地（阶段 3 FR-2）后，decide 换成 LLM 决策——输入不变
// （plan + 上一步结果），loop 骨架与事件流形态不动。

const std = @import("std");

/// 任务目标解析出的步骤列表（顺序执行；每步一条 shell 命令）。
pub const Plan = struct {
    steps: [][]const u8,
};

/// 解析目标文本 → 步骤列表：按 '\n' 切行、去首尾空白、跳过空行与 '#' 注释行。
/// 步骤 dup 进 a（不依赖 goal 生命周期）。
pub fn parsePlan(a: std.mem.Allocator, goal: []const u8) !Plan {
    var steps = std.ArrayList([]const u8).empty;
    errdefer {
        for (steps.items) |s| a.free(s);
        steps.deinit(a);
    }
    var lines = std.mem.splitScalar(u8, goal, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        try steps.append(a, try a.dupe(u8, line));
    }
    return .{ .steps = try steps.toOwnedSlice(a) };
}

/// 决策输出：执行一步 / 完成 / 中止。
pub const Action = union(enum) {
    run_shell: []const u8,
    finish,
    abort,
};

/// 参考决策：step_idx 越界 → finish；上一步非零退出 → abort（失败不继续）；
/// 否则 → run_shell(steps[step_idx])。last_code=null 表示尚无已执行步骤。
/// 本地脑落地后本函数替换为 LLM 决策（入参/出参不变，loop 骨架不动）。
pub fn decide(plan: Plan, step_idx: usize, last_code: ?u32) Action {
    if (step_idx >= plan.steps.len) return .finish;
    if (last_code) |c| {
        if (c != 0) return .abort;
    }
    return .{ .run_shell = plan.steps[step_idx] };
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

test "parsePlan：多行切分/去空白/跳注释" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const p = try parsePlan(a, "echo alpha\n  echo beta  \n\n# 注释行\necho gamma\n");
    defer {
        for (p.steps) |s| a.free(s);
        a.free(p.steps);
    }
    try testing.expectEqual(@as(usize, 3), p.steps.len);
    try testing.expectEqualStrings("echo alpha", p.steps[0]);
    try testing.expectEqualStrings("echo beta", p.steps[1]);
    try testing.expectEqualStrings("echo gamma", p.steps[2]);
}

test "parsePlan：空/纯注释 → 空 plan" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const p1 = try parsePlan(a, "");
    defer a.free(p1.steps);
    try testing.expectEqual(@as(usize, 0), p1.steps.len);

    const p2 = try parsePlan(a, "# 只有注释\n\n  \n");
    defer a.free(p2.steps);
    try testing.expectEqual(@as(usize, 0), p2.steps.len);
}

test "decide：空 plan → finish" {
    const p = Plan{ .steps = &.{} };
    try testing.expect(decide(p, 0, null) == .finish);
    try testing.expect(decide(p, 0, 0) == .finish);
    try testing.expect(decide(p, 3, null) == .finish);
}

test "decide：首步执行 / 成功续步 / 失败中止 / 耗尽完成" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try parsePlan(a, "echo one\necho two\necho three");
    defer {
        for (p.steps) |s| a.free(s);
        a.free(p.steps);
    }

    // 首步：无上一步结果 → 执行
    try testing.expectEqualStrings("echo one", decide(p, 0, null).run_shell);
    // 上一步成功（0）→ 续下一步
    try testing.expectEqualStrings("echo two", decide(p, 1, 0).run_shell);
    try testing.expectEqualStrings("echo three", decide(p, 2, 0).run_shell);
    // 步骤耗尽 → 完成
    try testing.expect(decide(p, 3, 0) == .finish);
    // 任一步失败 → 中止（不再执行后续）
    try testing.expect(decide(p, 1, 1) == .abort);
    try testing.expect(decide(p, 1, 143) == .abort);
}
