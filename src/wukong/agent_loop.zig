// wukong agent loop —— 纯决策层（架构设计 §13.4）
//
// 任务目标（goal）→ 规划（plan）→ 逐步执行 → 决策（继续/中止/完成）。
// 本模块无 IO、无副作用，单测全覆盖；实例侧 loop 骨架（agent 实例子进程）
// 调用本层，把每个动作经工具注册表真实执行并回喂退出码。
//
// M2.5 为参考决策（无houtou）：goal 是换行分隔的步骤列表，实例按序逐步
// 执行，任一步非零退出即中止（决策：失败不继续）。步骤两类：普通行 =
// shell 步骤（每步一个 run_shell 工具调用）；以 '@' 开头 = 工具步骤
// （`@<工具名> <参数JSON>`，参数缺省 {}）。houtou落地（阶段 3 FR-2）后，
// decide 换成 LLM 决策——输入不变（plan + 上一步结果），loop 骨架与事件
// 流形态不动。

const std = @import("std");

/// 单步动作：shell 命令 / 工具调用（工具名 + 参数 JSON）。
pub const Step = union(enum) {
    shell: []const u8,
    tool: struct { name: []const u8, args_json: []const u8 },
};

/// 任务目标解析出的步骤列表（顺序执行）。
pub const Plan = struct {
    steps: []Step,
};

/// 解析目标文本 → 步骤列表：按 '\n' 切行、去首尾空白、跳过空行与 '#' 注释行。
/// '@' 开头 → 工具步骤（首空白前为工具名，其余为参数 JSON，空则 {}）。
/// 名称/参数/命令 dup 进 a（不依赖 goal 生命周期）。
pub fn parsePlan(a: std.mem.Allocator, goal: []const u8) !Plan {
    var steps = std.ArrayList(Step).empty;
    errdefer {
        for (steps.items) |s| switch (s) {
            .shell => |c| a.free(c),
            .tool => |t| {
                a.free(t.name);
                a.free(t.args_json);
            },
        };
        steps.deinit(a);
    }
    var lines = std.mem.splitScalar(u8, goal, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (line[0] == '@') {
            const rest = line[1..];
            var i: usize = 0;
            while (i < rest.len and rest[i] != ' ' and rest[i] != '\t') i += 1;
            const name = rest[0..i];
            if (name.len == 0) continue; // 裸 '@' → 跳过
            const args_raw = std.mem.trim(u8, rest[i..], " \t");
            const args_json = if (args_raw.len == 0) try a.dupe(u8, "{}") else try a.dupe(u8, args_raw);
            try steps.append(a, .{ .tool = .{ .name = try a.dupe(u8, name), .args_json = args_json } });
            continue;
        }
        try steps.append(a, .{ .shell = try a.dupe(u8, line) });
    }
    return .{ .steps = try steps.toOwnedSlice(a) };
}

/// 决策输出：执行一步 / 完成 / 中止。
pub const Action = union(enum) {
    run_shell: []const u8,
    run_tool: struct { name: []const u8, args_json: []const u8 },
    finish,
    abort,
};

/// 参考决策：step_idx 越界 → finish；上一步非零退出 → abort（失败不继续）；
/// 否则 → run_shell/run_tool(steps[step_idx])。last_code=null 表示尚无已执行步骤。
/// houtou落地后本函数替换为 LLM 决策（入参/出参不变，loop 骨架不动）。
pub fn decide(plan: Plan, step_idx: usize, last_code: ?u32) Action {
    if (step_idx >= plan.steps.len) return .finish;
    if (last_code) |c| {
        if (c != 0) return .abort;
    }
    return switch (plan.steps[step_idx]) {
        .shell => |c| .{ .run_shell = c },
        .tool => |t| .{ .run_tool = .{ .name = t.name, .args_json = t.args_json } },
    };
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

/// 回收 plan：释放各步骤（union 分派）与步骤数组。
fn freePlan(a: std.mem.Allocator, p: Plan) void {
    for (p.steps) |s| switch (s) {
        .shell => |c| a.free(c),
        .tool => |t| {
            a.free(t.name);
            a.free(t.args_json);
        },
    };
    a.free(p.steps);
}

test "parsePlan：多行切分/去空白/跳注释" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const p = try parsePlan(a, "echo alpha\n  echo beta  \n\n# 注释行\necho gamma\n");
    defer freePlan(a, p);
    try testing.expectEqual(@as(usize, 3), p.steps.len);
    try testing.expectEqualStrings("echo alpha", p.steps[0].shell);
    try testing.expectEqualStrings("echo beta", p.steps[1].shell);
    try testing.expectEqualStrings("echo gamma", p.steps[2].shell);
}

test "parsePlan：空/纯注释 → 空 plan" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const p1 = try parsePlan(a, "");
    defer freePlan(a, p1);
    try testing.expectEqual(@as(usize, 0), p1.steps.len);

    const p2 = try parsePlan(a, "# 只有注释\n\n  \n");
    defer freePlan(a, p2);
    try testing.expectEqual(@as(usize, 0), p2.steps.len);
}

test "parsePlan：工具步骤——@工具名 + 参数 JSON / 空参 {} / 裸 @ 跳过" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const p = try parsePlan(a, "@read_file {\"path\":\"/tmp/x\"}\n@get_env\necho hi\n@\n  @list_dir  ");
    defer freePlan(a, p);
    try testing.expectEqual(@as(usize, 4), p.steps.len);

    try testing.expect(p.steps[0] == .tool);
    try testing.expectEqualStrings("read_file", p.steps[0].tool.name);
    try testing.expectEqualStrings("{\"path\":\"/tmp/x\"}", p.steps[0].tool.args_json);

    try testing.expect(p.steps[1] == .tool);
    try testing.expectEqualStrings("get_env", p.steps[1].tool.name);
    try testing.expectEqualStrings("{}", p.steps[1].tool.args_json); // 空参 → {}

    try testing.expect(p.steps[2] == .shell);
    try testing.expectEqualStrings("echo hi", p.steps[2].shell);

    // 裸 '@' 跳过，'@  '（名称为空）也跳过；带空格的 '@list_dir  ' → 空参 {}
    try testing.expect(p.steps[3] == .tool);
    try testing.expectEqualStrings("list_dir", p.steps[3].tool.name);
    try testing.expectEqualStrings("{}", p.steps[3].tool.args_json);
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
    defer freePlan(a, p);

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

test "decide：工具步骤 → run_tool，失败同样中止" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try parsePlan(a, "@read_file {\"path\":\"/tmp/x\"}\n@get_env");
    defer freePlan(a, p);

    const act = decide(p, 0, null);
    try testing.expect(act == .run_tool);
    try testing.expectEqualStrings("read_file", act.run_tool.name);
    try testing.expectEqualStrings("{\"path\":\"/tmp/x\"}", act.run_tool.args_json);

    try testing.expectEqualStrings("get_env", decide(p, 1, 0).run_tool.name);
    // 工具步失败（last_code≠0）→ 中止，不再执行后续
    try testing.expect(decide(p, 1, 1) == .abort);
}
