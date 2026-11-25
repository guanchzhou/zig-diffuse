//! The action of the matrix exponential, exp(tA) b, without forming exp(tA) (Al-Mohy and
//! Higham 2011, Algorithm 3.2). A is shifted by mu = trace(A) / n, and the truncated Taylor
//! series of exp(tA/s) is applied s times, stopping each series early once two consecutive
//! terms are negligible.
//!
//! The degree m and the scaling s minimise m * s subject to s >= ||t(A - mu I)||_1 / theta_m,
//! with theta_m the double-precision table of the paper. The exact 1-norm is used throughout;
//! the paper's sharper estimate for large norms can save matrix-vector products but never
//! changes the error bound.

const std = @import("std");
const Csr = @import("sparse.zig").Csr;
const unchecked = @import("unchecked.zig");

const theta = [_]struct { m: u32, t: f64 }{
    .{ .m = 1, .t = 2.29e-16 }, .{ .m = 2, .t = 2.58e-8 },  .{ .m = 3, .t = 1.39e-5 },  .{ .m = 4, .t = 3.40e-4 },
    .{ .m = 5, .t = 2.40e-3 },  .{ .m = 6, .t = 9.07e-3 },  .{ .m = 7, .t = 2.38e-2 },  .{ .m = 8, .t = 5.00e-2 },
    .{ .m = 9, .t = 8.96e-2 },  .{ .m = 10, .t = 1.44e-1 }, .{ .m = 11, .t = 2.14e-1 }, .{ .m = 12, .t = 3.00e-1 },
    .{ .m = 13, .t = 4.00e-1 }, .{ .m = 14, .t = 5.14e-1 }, .{ .m = 15, .t = 6.41e-1 }, .{ .m = 16, .t = 7.81e-1 },
    .{ .m = 17, .t = 9.31e-1 }, .{ .m = 18, .t = 1.09 },    .{ .m = 19, .t = 1.26 },    .{ .m = 20, .t = 1.44 },
    .{ .m = 21, .t = 1.62 },    .{ .m = 22, .t = 1.82 },    .{ .m = 23, .t = 2.01 },    .{ .m = 24, .t = 2.22 },
    .{ .m = 25, .t = 2.43 },    .{ .m = 26, .t = 2.64 },    .{ .m = 27, .t = 2.86 },    .{ .m = 28, .t = 3.08 },
    .{ .m = 29, .t = 3.31 },    .{ .m = 30, .t = 3.54 },    .{ .m = 35, .t = 4.7 },     .{ .m = 40, .t = 6.0 },
    .{ .m = 45, .t = 7.2 },     .{ .m = 50, .t = 8.5 },     .{ .m = 55, .t = 9.9 },
};

const tol = std.math.pow(f64, 2, -53);

/// Matrix-vector products are bounded by m * s, so a norm this large is rejected rather than run.
const max_steps = 1 << 24;

pub const Stats = struct { m: u32, s: u64, matvecs: u64 };

pub const Error = error{ OutOfMemory, NormTooLarge, InvalidCsr, LengthMismatch, NotFinite };

fn infNorm(x: []const f64) f64 {
    const lanes = 4;
    const Vec = @Vector(lanes, f64);
    var vm: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) {
        const vx: Vec = x[i..][0..lanes].*;
        vm = @max(vm, @abs(vx));
    }
    var m: f64 = @reduce(.Max, vm);
    while (i < x.len) : (i += 1) m = @max(m, @abs(x[i]));
    return m;
}

/// ||A - mu I||_1, the largest absolute column sum, reusing caller-supplied buffers.
fn shiftedNorm1(a: Csr, mu: f64, col: []f64, diag: []f64) f64 {
    @memset(col, 0);
    @memset(diag, 0);
    for (0..a.n) |r| {
        for (a.row_ptr[r]..a.row_ptr[r + 1]) |k| {
            if (a.col[k] == r) diag[r] += a.val[k] else col[a.col[k]] += @abs(a.val[k]);
        }
    }
    var norm: f64 = 0;
    for (col, diag) |c, d| {
        const v = c + @abs(d - mu);
        if (!std.math.isFinite(v)) return v;
        norm = @max(norm, v);
    }
    return norm;
}

/// out = exp(tA) b. `out` may not alias `b`.
pub fn action(gpa: std.mem.Allocator, a: Csr, t: f64, b: []const f64, out: []f64) Error!Stats {
    try a.validate();
    const n = a.n;
    if (b.len != n or out.len != n) return error.LengthMismatch;
    if (!std.math.isFinite(t)) return error.NotFinite;
    for (a.val) |v| if (!std.math.isFinite(v)) return error.NotFinite;
    for (b) |v| if (!std.math.isFinite(v)) return error.NotFinite;
    @memcpy(out, b);
    if (n == 0 or t == 0) return .{ .m = 0, .s = 1, .matvecs = 0 };
    const mu = unchecked.trace(a) / @as(f64, @floatFromInt(n));
    if (!std.math.isFinite(mu)) return error.NotFinite;

    const term = try gpa.alloc(f64, n);
    defer gpa.free(term);
    const tmp = try gpa.alloc(f64, n);
    defer gpa.free(tmp);

    const norm = @abs(t) * shiftedNorm1(a, mu, term, tmp);
    if (!std.math.isFinite(norm)) return error.NotFinite;
    if (norm == 0) {
        const e = @exp(t * mu);
        for (out) |*v| v.* *= e;
        return .{ .m = 0, .s = 1, .matvecs = 0 };
    }

    var best_m: u32 = 0;
    var best_s: u64 = 0;
    for (theta) |th| {
        const sf = @max(@as(f64, 1.0), @ceil(norm / th.t));
        if (!(sf * @as(f64, @floatFromInt(th.m)) <= max_steps)) continue;
        const s: u64 = @intFromFloat(sf);
        if (best_m == 0 or th.m * s < best_m * best_s) {
            best_m = th.m;
            best_s = s;
        }
    }
    if (best_m == 0) return error.NormTooLarge;

    @memcpy(term, b);
    const sf: f64 = @floatFromInt(best_s);
    const eta = @exp(t * mu / sf);
    const lanes = 4;
    const Vec = @Vector(lanes, f64);
    const vmu: Vec = @splat(mu);
    const veta: Vec = @splat(eta);
    var matvecs: u64 = 0;
    for (0..best_s) |_| {
        var c1 = infNorm(term);
        for (0..best_m) |j| {
            unchecked.mul(a, term, tmp);
            matvecs += 1;
            const coeff = t / (sf * @as(f64, @floatFromInt(j + 1)));
            const vcoeff: Vec = @splat(coeff);
            var vc2: Vec = @splat(0.0);
            var vout: Vec = @splat(0.0);
            var idx: usize = 0;
            while (idx + lanes <= n) : (idx += lanes) {
                const vv: Vec = term[idx..][0..lanes].*;
                const vav: Vec = tmp[idx..][0..lanes].*;
                const vf: Vec = out[idx..][0..lanes].*;
                const vnv = vcoeff * (vav - vmu * vv);
                term[idx..][0..lanes].* = vnv;
                vc2 = @max(vc2, @abs(vnv));
                const vnf = vf + vnv;
                out[idx..][0..lanes].* = vnf;
                vout = @max(vout, @abs(vnf));
            }
            var c2: f64 = @reduce(.Max, vc2);
            var out_norm: f64 = @reduce(.Max, vout);
            while (idx < n) : (idx += 1) {
                const nv = coeff * (tmp[idx] - mu * term[idx]);
                term[idx] = nv;
                c2 = @max(c2, @abs(nv));
                const nf = out[idx] + nv;
                out[idx] = nf;
                out_norm = @max(out_norm, @abs(nf));
            }
            if (c1 + c2 <= tol * out_norm) break;
            c1 = c2;
        }
        var idx: usize = 0;
        while (idx + lanes <= n) : (idx += lanes) {
            const scaled: Vec = @as(Vec, out[idx..][0..lanes].*) * veta;
            out[idx..][0..lanes].* = scaled;
            term[idx..][0..lanes].* = scaled;
        }
        while (idx < n) : (idx += 1) {
            const scaled = out[idx] * eta;
            out[idx] = scaled;
            term[idx] = scaled;
        }
    }
    return .{ .m = best_m, .s = best_s, .matvecs = matvecs };
}

test "diagonal matrix" {
    const gpa = std.testing.allocator;
    const sparse = @import("sparse.zig");
    const a = try sparse.fromEntries(gpa, 3, &.{
        .{ .row = 0, .col = 0, .val = -1 },
        .{ .row = 1, .col = 1, .val = 2 },
        .{ .row = 2, .col = 2, .val = 0.5 },
    }, .sum);
    defer a.deinit(gpa);
    var out: [3]f64 = undefined;
    _ = try action(gpa, a, 3, &.{ 1, 1, 2 }, &out);
    // The error bound is relative to the norm of the result, not to each entry.
    const want = [_]f64{ @exp(-3.0), @exp(6.0), 2 * @exp(1.5) };
    for (want, out) |w, o| try std.testing.expectApproxEqAbs(w, o, 1e-14 * @exp(6.0));
}

test "rotation generator" {
    const gpa = std.testing.allocator;
    const sparse = @import("sparse.zig");
    const a = try sparse.fromEntries(gpa, 2, &.{ .{ .row = 0, .col = 1, .val = -1 }, .{ .row = 1, .col = 0, .val = 1 } }, .sum);
    defer a.deinit(gpa);
    var out: [2]f64 = undefined;
    const st = try action(gpa, a, 30, &.{ 1, 0 }, &out);
    try std.testing.expect(st.s > 1);
    try std.testing.expectApproxEqAbs(@cos(30.0), out[0], 1e-12);
    try std.testing.expectApproxEqAbs(@sin(30.0), out[1], 1e-12);
}

test "zero matrix and t = 0" {
    const gpa = std.testing.allocator;
    const sparse = @import("sparse.zig");
    const a = try sparse.fromEntries(gpa, 2, &.{}, .sum);
    defer a.deinit(gpa);
    var out: [2]f64 = undefined;
    const st = try action(gpa, a, 5, &.{ 3, 4 }, &out);
    try std.testing.expectEqual(@as(u64, 0), st.matvecs);
    try std.testing.expectEqualSlices(f64, &.{ 3, 4 }, &out);
}

test "rejects a malformed matrix and mismatched vectors" {
    const gpa = std.testing.allocator;
    var row_ptr = [_]u32{ 0, 2 };
    var col = [_]u32{ 0, 0 };
    var val = [_]f64{ 1, 1 };
    const ok: Csr = .{ .n = 1, .row_ptr = &row_ptr, .col = &col, .val = &val };
    var bad = ok;
    bad.col = col[0..1];
    var out: [1]f64 = undefined;
    try std.testing.expectError(error.InvalidCsr, action(gpa, bad, 1, &.{1}, &out));
    try std.testing.expectError(error.LengthMismatch, action(gpa, ok, 1, &.{ 1, 2 }, &out));
    try std.testing.expectError(error.LengthMismatch, action(gpa, ok, 1, &.{1}, out[0..0]));
}

test "rejects non-finite t, matrix values, rhs, and overflowing norm" {
    const gpa = std.testing.allocator;
    const sparse = @import("sparse.zig");
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);

    const a = try sparse.fromEntries(gpa, 2, &.{ .{ .row = 0, .col = 1, .val = 1 }, .{ .row = 1, .col = 0, .val = 1 } }, .sum);
    defer a.deinit(gpa);
    var out: [2]f64 = undefined;
    try std.testing.expectError(error.NotFinite, action(gpa, a, nan, &.{ 1, 0 }, &out));
    try std.testing.expectError(error.NotFinite, action(gpa, a, inf, &.{ 1, 0 }, &out));
    try std.testing.expectError(error.NotFinite, action(gpa, a, 1, &.{ nan, 0 }, &out));
    try std.testing.expectError(error.NotFinite, action(gpa, a, 1, &.{ 0, inf }, &out));

    const bad_a = try sparse.fromEntries(gpa, 2, &.{ .{ .row = 0, .col = 1, .val = nan }, .{ .row = 1, .col = 0, .val = 1 } }, .sum);
    defer bad_a.deinit(gpa);
    try std.testing.expectError(error.NotFinite, action(gpa, bad_a, 1, &.{ 1, 0 }, &out));

    const huge = try sparse.fromEntries(gpa, 2, &.{ .{ .row = 0, .col = 1, .val = 1e308 }, .{ .row = 1, .col = 0, .val = 1e308 } }, .sum);
    defer huge.deinit(gpa);
    try std.testing.expectError(error.NotFinite, action(gpa, huge, 1e10, &.{ 1, 0 }, &out));
}

test "subnormal norm clamps scaling to at least one step" {
    const gpa = std.testing.allocator;
    const sparse = @import("sparse.zig");
    const tiny = std.math.floatTrueMin(f64);
    const a = try sparse.fromEntries(gpa, 2, &.{ .{ .row = 0, .col = 1, .val = tiny }, .{ .row = 1, .col = 0, .val = tiny } }, .sum);
    defer a.deinit(gpa);
    var out: [2]f64 = undefined;
    const st = try action(gpa, a, 1.0, &.{ 1, 2 }, &out);
    try std.testing.expect(st.s >= 1);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), out[0], 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), out[1], 1e-15);
}

test "SIMD Taylor path matches scalar for n >= 4" {
    const gpa = std.testing.allocator;
    const sparse = @import("sparse.zig");
    const a = try sparse.fromEntries(gpa, 6, &.{
        .{ .row = 0, .col = 0, .val = -1 },
        .{ .row = 1, .col = 1, .val = 0.5 },
        .{ .row = 2, .col = 2, .val = 2 },
        .{ .row = 3, .col = 3, .val = -0.25 },
        .{ .row = 4, .col = 4, .val = 1.5 },
        .{ .row = 5, .col = 5, .val = 0 },
    }, .sum);
    defer a.deinit(gpa);
    const b = [_]f64{ 1, 2, 0.5, -1, 0.25, 3 };
    var out: [6]f64 = undefined;
    _ = try action(gpa, a, 1.2, &b, &out);
    const diag = [_]f64{ -1, 0.5, 2, -0.25, 1.5, 0 };
    for (diag, b, out) |d, bv, ov| {
        try std.testing.expectApproxEqAbs(bv * @exp(1.2 * d), ov, 1e-13 * @exp(2.4));
    }
}
