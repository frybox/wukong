//! NVIDIA GPU 运行时指标（温度、功耗、利用率、显存），通过动态加载 NVML 获取；
//! 没有 NVIDIA 驱动或 NVML 不可用时返回空值，不影响 TUI 其他功能。
const std = @import("std");
const builtin = @import("builtin");
const windows = builtin.os.tag == .windows;
const Library = if (windows) @import("../windows_library.zig").Library else std.DynLib;

const Handle = *anyopaque;
const Utilization = extern struct { gpu: c_uint, memory: c_uint };
const Memory = extern struct { total: c_ulonglong, free: c_ulonglong, used: c_ulonglong };
const Api = struct {
    nvmlInit_v2: *const fn () callconv(.c) c_int,
    nvmlShutdown: *const fn () callconv(.c) c_int,
    nvmlDeviceGetHandleByIndex_v2: *const fn (c_uint, *Handle) callconv(.c) c_int,
    nvmlDeviceGetTemperature: *const fn (Handle, c_uint, *c_uint) callconv(.c) c_int,
    nvmlDeviceGetPowerUsage: *const fn (Handle, *c_uint) callconv(.c) c_int,
    nvmlDeviceGetEnforcedPowerLimit: *const fn (Handle, *c_uint) callconv(.c) c_int,
    nvmlDeviceGetUtilizationRates: *const fn (Handle, *Utilization) callconv(.c) c_int,
    nvmlDeviceGetMemoryInfo: *const fn (Handle, *Memory) callconv(.c) c_int,
};

pub const Readings = struct {
    temp_c: ?u32 = null,
    power_w: ?f64 = null,
    power_limit_w: ?f64 = null,
    util_pct: ?f64 = null,
    mem_used_mb: ?u64 = null,
    mem_total_mb: ?u64 = null,
};

pub const Nvml = struct {
    lib: Library,
    api: Api,
    handle: Handle,

    pub fn init() !Nvml {
        const filename = if (windows) "nvml.dll" else "libnvidia-ml.so.1";
        var lib = Library.open(filename) catch return error.NvmlUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        inline for (@typeInfo(Api).@"struct".field_names) |name| {
            @field(api, name) = lib.lookup(@TypeOf(@field(api, name)), name) orelse return error.NvmlUnavailable;
        }
        if (api.nvmlInit_v2() != 0) return error.NvmlUnavailable;
        errdefer _ = api.nvmlShutdown();
        var handle: Handle = undefined;
        if (api.nvmlDeviceGetHandleByIndex_v2(0, &handle) != 0) return error.NvmlUnavailable;
        return .{ .lib = lib, .api = api, .handle = handle };
    }

    pub fn deinit(self: *Nvml) void {
        _ = self.api.nvmlShutdown();
        self.lib.close();
        self.* = undefined;
    }

    pub fn read(self: *const Nvml) Readings {
        var out: Readings = .{};
        var v: c_uint = 0;
        // 0 = NVML_TEMPERATURE_GPU
        if (self.api.nvmlDeviceGetTemperature(self.handle, 0, &v) == 0) out.temp_c = @intCast(v);
        if (self.api.nvmlDeviceGetPowerUsage(self.handle, &v) == 0) out.power_w = @as(f64, @floatFromInt(v)) / 1000.0;
        if (self.api.nvmlDeviceGetEnforcedPowerLimit(self.handle, &v) == 0 and v > 0) {
            out.power_limit_w = @as(f64, @floatFromInt(v)) / 1000.0;
        }
        var util = Utilization{ .gpu = 0, .memory = 0 };
        if (self.api.nvmlDeviceGetUtilizationRates(self.handle, &util) == 0) out.util_pct = @floatFromInt(util.gpu);
        var mem = Memory{ .total = 0, .free = 0, .used = 0 };
        if (self.api.nvmlDeviceGetMemoryInfo(self.handle, &mem) == 0 and mem.total > 0) {
            out.mem_total_mb = mem.total >> 20;
            out.mem_used_mb = mem.used >> 20;
        }
        return out;
    }
};
