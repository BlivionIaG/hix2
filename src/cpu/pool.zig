const std = @import("std");

/// Persistent thread pool with dynamic atomic work-stealing for `parallelFor`.
pub const ThreadPool = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    num_threads: usize,
    workers: []std.Thread,

    submit_mutex: std.Io.Mutex = .init,
    mutex: std.Io.Mutex = .init,
    cv_work: std.Io.Condition = .init,
    cv_done: std.Io.Condition = .init,

    stop: bool = false,
    generation: u64 = 0,
    workers_remaining: usize = 0,

    job_fn: ?*const fn (ctx: *const anyopaque, start: usize, end: usize) void = null,
    job_ctx: *const anyopaque = undefined,
    job_total: usize = 0,
    job_grain: usize = 1,
    cursor: std.atomic.Value(usize) = .init(0),

    pub fn init(allocator: std.mem.Allocator, requested_threads: usize) !*ThreadPool {
        const resolved: usize = if (requested_threads == 0)
            @max(@as(usize, 1), @min(std.Thread.getCpuCount() catch 1, 32))
        else
            requested_threads;

        const pool = try allocator.create(ThreadPool);
        errdefer allocator.destroy(pool);

        const n_workers: usize = resolved - 1;
        const workers = try allocator.alloc(std.Thread, n_workers);
        errdefer allocator.free(workers);

        pool.* = .{
            .allocator = allocator,
            .io = std.Io.Threaded.global_single_threaded.io(),
            .num_threads = resolved,
            .workers = workers,
        };

        var spawned: usize = 0;
        errdefer {
            pool.mutex.lockUncancelable(pool.io);
            pool.stop = true;
            pool.cv_work.broadcast(pool.io);
            pool.mutex.unlock(pool.io);
            for (workers[0..spawned]) |thr| thr.join();
        }

        for (0..n_workers) |i| {
            workers[i] = try std.Thread.spawn(.{}, workerMain, .{pool});
            spawned += 1;
        }

        return pool;
    }

    pub fn deinit(self: *ThreadPool) void {
        if (self.workers.len > 0) {
            self.mutex.lockUncancelable(self.io);
            self.stop = true;
            self.cv_work.broadcast(self.io);
            self.mutex.unlock(self.io);
            for (self.workers) |thr| thr.join();
        }
        self.allocator.free(self.workers);
        self.allocator.destroy(self);
    }

    fn runChunks(
        self: *ThreadPool,
        fn_ptr: *const fn (ctx: *const anyopaque, start: usize, end: usize) void,
        ctx_ptr: *const anyopaque,
        total: usize,
        grain: usize,
    ) void {
        while (true) {
            const cur = self.cursor.load(.monotonic);
            if (cur >= total) break;
            const end = @min(cur +| grain, total);
            if (self.cursor.cmpxchgWeak(cur, end, .acq_rel, .monotonic) == null) {
                fn_ptr(ctx_ptr, cur, end);
            }
        }
    }

    fn workerMain(self: *ThreadPool) void {
        var seen_gen: u64 = 0;
        self.mutex.lockUncancelable(self.io);
        while (true) {
            while (!self.stop and self.generation == seen_gen) {
                self.cv_work.waitUncancelable(self.io, &self.mutex);
            }
            if (self.stop) {
                self.mutex.unlock(self.io);
                return;
            }
            seen_gen = self.generation;
            const fn_ptr = self.job_fn.?;
            const ctx_ptr = self.job_ctx;
            const total = self.job_total;
            const grain = self.job_grain;
            self.mutex.unlock(self.io);

            self.runChunks(fn_ptr, ctx_ptr, total, grain);

            self.mutex.lockUncancelable(self.io);
            self.workers_remaining -= 1;
            if (self.workers_remaining == 0) {
                self.cv_done.signal(self.io);
            }
        }
    }

    pub fn parallelFor(
        self: *ThreadPool,
        total: usize,
        grain: usize,
        ctx: anytype,
        comptime workFn: fn (@TypeOf(ctx), usize, usize) void,
    ) void {
        if (total == 0) return;
        const eff_grain = @max(grain, 1);
        if (self.num_threads == 1 or total <= eff_grain) {
            workFn(ctx, 0, total);
            return;
        }

        const CtxType = @TypeOf(ctx);
        const ctx_copy: CtxType = ctx;
        const Adapter = struct {
            fn run(raw_ctx: *const anyopaque, start: usize, end: usize) void {
                const typed: *const CtxType = @ptrCast(@alignCast(raw_ctx));
                workFn(typed.*, start, end);
            }
        };

        self.submit_mutex.lockUncancelable(self.io);
        defer self.submit_mutex.unlock(self.io);

        self.mutex.lockUncancelable(self.io);
        self.job_fn = &Adapter.run;
        self.job_ctx = @ptrCast(&ctx_copy);
        self.job_total = total;
        self.job_grain = eff_grain;
        self.cursor.store(0, .release);
        self.workers_remaining = self.workers.len;
        self.generation +%= 1;
        self.cv_work.broadcast(self.io);
        self.mutex.unlock(self.io);

        self.runChunks(&Adapter.run, @ptrCast(&ctx_copy), total, eff_grain);

        self.mutex.lockUncancelable(self.io);
        while (self.workers_remaining > 0) {
            self.cv_done.waitUncancelable(self.io, &self.mutex);
        }
        self.job_fn = null;
        self.mutex.unlock(self.io);
    }
};

test "ThreadPool inline (num_threads=1), auto (num_threads=0), and parallel work-stealing" {
    const allocator = std.testing.allocator;

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    try std.testing.expectEqual(@as(usize, 1), p1.num_threads);
    try std.testing.expectEqual(@as(usize, 0), p1.workers.len);

    var arr1: [17]u32 = @splat(0);
    const Ctx = struct {
        buf: []u32,
        add: u32,
    };
    const work = struct {
        fn run(ctx: Ctx, start: usize, end: usize) void {
            for (start..end) |i| {
                ctx.buf[i] += ctx.add + @as(u32, @intCast(i));
            }
        }
    }.run;

    p1.parallelFor(arr1.len, 4, Ctx{ .buf = &arr1, .add = 10 }, work);
    for (arr1, 0..) |v, i| {
        try std.testing.expectEqual(@as(u32, 10 + @as(u32, @intCast(i))), v);
    }

    const p0 = try ThreadPool.init(allocator, 0);
    defer p0.deinit();
    try std.testing.expect(p0.num_threads >= 1 and p0.num_threads <= 32);

    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();
    try std.testing.expectEqual(@as(usize, 4), p4.num_threads);

    var arr4: [1023]u32 = @splat(0);
    // Run multiple rounds consecutively to verify generation/barrier reuse
    for (0..5) |_| {
        p4.parallelFor(arr4.len, 7, Ctx{ .buf = &arr4, .add = 1 }, work);
    }
    p4.parallelFor(0, 4, Ctx{ .buf = &arr4, .add = 999 }, work);
    for (arr4, 0..) |v, i| {
        try std.testing.expectEqual(@as(u32, 5 * (1 + @as(u32, @intCast(i)))), v);
    }
}
