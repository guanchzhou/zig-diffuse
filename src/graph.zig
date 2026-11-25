//! Graph operators built from edge lists.
//!
//! - `symmetric`: undirected weights W, w_ij = w_ji = the largest weight of any edge between i
//!   and j in either direction. Self loops are dropped.
//! - `normalizedAdjacency`: S = D^(-1/2) W D^(-1/2), with D the weighted degrees.
//! - `laplacian`: the symmetric normalised Laplacian L = I - S on nodes with a positive degree,
//!   and 0 on isolated nodes (Chung's convention), so diffusion leaves an isolated node alone.
//! - `advection`: L_adv = D_out - A^T for directed edges i -> j with weights a_ij (Chapman and
//!   Mesbahi 2011). Under dx/dt = -L_adv x each node sends mass along its outgoing edges in
//!   proportion to their weights, and the total sum of x is conserved.
//! - `knn`: a k-nearest-neighbour graph over vectors by cosine similarity.

const std = @import("std");
const sparse = @import("sparse.zig");
const unchecked = @import("unchecked.zig");
const Csr = sparse.Csr;
const Entry = sparse.Entry;

pub const Edge = struct { from: u32, to: u32, weight: f64 = 1 };

fn checkEdges(n: usize, edges: []const Edge) error{ NodeOutOfRange, InvalidWeight }!void {
    for (edges) |e| {
        if (e.from >= n or e.to >= n) return error.NodeOutOfRange;
        if (!(e.weight >= 0 and std.math.isFinite(e.weight))) return error.InvalidWeight;
    }
}

/// Weights must be non-negative and finite.
pub fn symmetric(gpa: std.mem.Allocator, n: usize, edges: []const Edge) !Csr {
    try checkEdges(n, edges);
    var off_diag: usize = 0;
    for (edges) |e| if (e.from != e.to) {
        off_diag += 1;
    };
    var list: std.ArrayList(Entry) = .empty;
    defer list.deinit(gpa);
    try list.ensureTotalCapacity(gpa, try std.math.mul(usize, 2, off_diag));
    for (edges) |e| {
        if (e.from == e.to) continue;
        list.appendAssumeCapacity(.{ .row = e.from, .col = e.to, .val = e.weight });
        list.appendAssumeCapacity(.{ .row = e.to, .col = e.from, .val = e.weight });
    }
    return sparse.fromEntries(gpa, n, list.items, .max);
}

/// Row sums of W.
pub fn degrees(w: Csr, out: []f64) error{ InvalidCsr, LengthMismatch }!void {
    try w.validate();
    if (out.len != w.n) return error.LengthMismatch;
    unchecked.rowSums(w, out);
}

pub fn normalizedAdjacency(gpa: std.mem.Allocator, w: Csr) !Csr {
    try w.validate();
    const inv_sqrt = try gpa.alloc(f64, w.n);
    defer gpa.free(inv_sqrt);
    unchecked.rowSums(w, inv_sqrt);
    for (inv_sqrt) |*dv| {
        dv.* = if (dv.* > 0 and std.math.isFinite(dv.*)) 1.0 / @sqrt(dv.*) else 0.0;
    }

    const row_ptr = try gpa.dupe(u32, w.row_ptr);
    errdefer gpa.free(row_ptr);
    const col = try gpa.dupe(u32, w.col);
    errdefer gpa.free(col);
    const val = try gpa.alloc(f64, w.val.len);

    for (0..w.n) |r| {
        const isr = inv_sqrt[r];
        for (w.row_ptr[r]..w.row_ptr[r + 1]) |k| {
            const isc = inv_sqrt[w.col[k]];
            val[k] = if (isr > 0 and isc > 0) (w.val[k] * isr) * isc else 0.0;
        }
    }
    return .{ .n = w.n, .row_ptr = row_ptr, .col = col, .val = val };
}

pub fn laplacian(gpa: std.mem.Allocator, w: Csr) !Csr {
    try w.validate();
    const n = w.n;
    const inv_sqrt = try gpa.alloc(f64, n);
    defer gpa.free(inv_sqrt);
    unchecked.rowSums(w, inv_sqrt);
    for (inv_sqrt) |*dv| {
        dv.* = if (dv.* > 0 and std.math.isFinite(dv.*)) 1.0 / @sqrt(dv.*) else 0.0;
    }

    const row_ptr = try gpa.alloc(u32, n + 1);
    errdefer gpa.free(row_ptr);
    row_ptr[0] = 0;

    var total_nnz: usize = 0;
    for (0..n) |r| {
        const start = w.row_ptr[r];
        const end = w.row_ptr[r + 1];
        var has_diag = false;
        for (start..end) |k| {
            if (w.col[k] == r) {
                has_diag = true;
                break;
            }
        }
        total_nnz += (end - start) + @intFromBool(inv_sqrt[r] > 0 and !has_diag);
        if (total_nnz > std.math.maxInt(u32)) return error.TooManyNonzeros;
        row_ptr[r + 1] = @intCast(total_nnz);
    }

    const col = try gpa.alloc(u32, total_nnz);
    errdefer gpa.free(col);
    const val = try gpa.alloc(f64, total_nnz);

    var out_k: usize = 0;
    for (0..n) |r| {
        const isr = inv_sqrt[r];
        const r_u32: u32 = @intCast(r);
        var inserted_diag = !(isr > 0);
        for (w.row_ptr[r]..w.row_ptr[r + 1]) |k| {
            const c = w.col[k];
            if (!inserted_diag and c > r_u32) {
                col[out_k] = r_u32;
                val[out_k] = 1.0;
                out_k += 1;
                inserted_diag = true;
            }
            const isc = inv_sqrt[c];
            const s_val = if (isr > 0 and isc > 0) (w.val[k] * isr) * isc else 0.0;
            col[out_k] = c;
            if (c == r_u32) {
                val[out_k] = (if (!inserted_diag) @as(f64, 1.0) else @as(f64, 0.0)) - s_val;
                inserted_diag = true;
            } else {
                val[out_k] = -s_val;
            }
            out_k += 1;
        }
        if (!inserted_diag) {
            col[out_k] = r_u32;
            val[out_k] = 1.0;
            out_k += 1;
        }
    }
    return .{ .n = n, .row_ptr = row_ptr, .col = col, .val = val };
}

/// Repeated edges i -> j keep the largest weight. Self loops are dropped. Weights must be
/// non-negative and finite.
pub fn advection(gpa: std.mem.Allocator, n: usize, edges: []const Edge) !Csr {
    try checkEdges(n, edges);
    var off_diag: usize = 0;
    for (edges) |e| if (e.from != e.to) {
        off_diag += 1;
    };
    var direct: std.ArrayList(Entry) = .empty;
    defer direct.deinit(gpa);
    try direct.ensureTotalCapacity(gpa, off_diag);
    for (edges) |e| {
        if (e.from != e.to) direct.appendAssumeCapacity(.{ .row = e.from, .col = e.to, .val = e.weight });
    }
    const a = try sparse.fromEntries(gpa, n, direct.items, .max);
    defer a.deinit(gpa);
    var list: std.ArrayList(Entry) = .empty;
    defer list.deinit(gpa);
    try list.ensureTotalCapacity(gpa, try std.math.mul(usize, 2, a.val.len));
    for (0..n) |i| {
        for (a.row_ptr[i]..a.row_ptr[i + 1]) |k| {
            list.appendAssumeCapacity(.{ .row = @intCast(i), .col = @intCast(i), .val = a.val[k] });
            list.appendAssumeCapacity(.{ .row = a.col[k], .col = @intCast(i), .val = -a.val[k] });
        }
    }
    return sparse.fromEntries(gpa, n, list.items, .sum);
}

fn vecDot(a: []const f64, b: []const f64) f64 {
    const lanes = 4;
    const Vec = @Vector(lanes, f64);
    var acc: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + lanes <= a.len) : (i += lanes) {
        const va: Vec = a[i..][0..lanes].*;
        const vb: Vec = b[i..][0..lanes].*;
        acc = @mulAdd(Vec, va, vb, acc);
    }
    var sum = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

const Cand = struct { j: u32, cos: f64 };

fn better(_: void, x: Cand, y: Cand) bool {
    return x.cos > y.cos or (x.cos == y.cos and x.j < y.j);
}

/// A binary heap with the worst candidate at the root.
fn siftDown(h: []Cand, start: usize) void {
    var i = start;
    while (true) {
        const l = 2 * i + 1;
        if (l >= h.len) return;
        const w = if (l + 1 < h.len and better({}, h[l], h[l + 1])) l + 1 else l;
        if (!better({}, h[i], h[w])) return;
        std.mem.swap(Cand, &h[i], &h[w]);
        i = w;
    }
}

fn siftUp(h: []Cand, start: usize) void {
    var i = start;
    while (i > 0) {
        const p = (i - 1) / 2;
        if (!better({}, h[p], h[i])) return;
        std.mem.swap(Cand, &h[p], &h[i]);
        i = p;
    }
}

/// For each of the n vectors (row-major, d values each, d > 0), an edge to each of its k most
/// cosine-similar other vectors with a positive similarity, weighted by that similarity. Ties go
/// to the lower index. Zero vectors get no edges. Pass the result to `symmetric` for the
/// undirected graph. Caller owns the returned slice.
pub fn knn(gpa: std.mem.Allocator, vectors: []const f64, d: usize, k: usize) ![]Edge {
    if (d == 0 or vectors.len % d != 0) return error.LengthMismatch;
    const n = vectors.len / d;
    if (n > 0 and n - 1 > std.math.maxInt(u32)) return error.TooManyNodes;
    if (n == 0 or k == 0) return gpa.alloc(Edge, 0);
    const norms = try gpa.alloc(f64, n);
    defer gpa.free(norms);
    var non_zero: usize = 0;
    for (0..n) |i| {
        const row = vectors[i * d ..][0..d];
        norms[i] = @sqrt(vecDot(row, row));
        if (norms[i] > 0) non_zero += 1;
    }
    const max_k = @min(k, n -| 1);
    const heap = try gpa.alloc(Cand, max_k);
    defer gpa.free(heap);
    var out: std.ArrayList(Edge) = .empty;
    errdefer out.deinit(gpa);
    if (std.math.mul(usize, non_zero, @min(max_k, non_zero -| 1))) |cap| {
        try out.ensureTotalCapacity(gpa, cap);
    } else |_| {}
    for (0..n) |i| {
        if (norms[i] == 0) continue;
        const row_i = vectors[i * d ..][0..d];
        var m: usize = 0;
        for (0..n) |j| {
            if (j == i or norms[j] == 0) continue;
            const denom = norms[i] * norms[j];
            if (denom <= 0) continue;
            const dot = vecDot(row_i, vectors[j * d ..][0..d]);
            const c = dot / denom;
            if (!(c > 0 and std.math.isFinite(c))) continue;
            const cand: Cand = .{ .j = @intCast(j), .cos = c };
            if (m < heap.len) {
                heap[m] = cand;
                m += 1;
                siftUp(heap[0..m], m - 1);
            } else if (better({}, cand, heap[0])) {
                heap[0] = cand;
                siftDown(heap[0..m], 0);
            }
        }
        std.mem.sort(Cand, heap[0..m], {}, better);
        for (heap[0..m]) |c| try out.append(gpa, .{ .from = @intCast(i), .to = c.j, .weight = c.cos });
    }
    return out.toOwnedSlice(gpa);
}

test "laplacian of a path, with an isolated node" {
    const gpa = std.testing.allocator;
    const w = try symmetric(gpa, 4, &.{ .{ .from = 0, .to = 1 }, .{ .from = 1, .to = 2 }, .{ .from = 2, .to = 1, .weight = 0.5 } });
    defer w.deinit(gpa);
    const l = try laplacian(gpa, w);
    defer l.deinit(gpa);
    var y: [4]f64 = undefined;
    // The kernel of L is spanned by D^(1/2) 1 on the connected part.
    try l.mul(&.{ 1, @sqrt(2.0), 1, 7 }, &y);
    for (y) |v| try std.testing.expectApproxEqAbs(@as(f64, 0), v, 1e-15);
}

test "advection conserves mass" {
    const gpa = std.testing.allocator;
    const l = try advection(gpa, 3, &.{ .{ .from = 0, .to = 1, .weight = 2 }, .{ .from = 0, .to = 2 }, .{ .from = 1, .to = 2 } });
    defer l.deinit(gpa);
    var y: [3]f64 = undefined;
    try l.mul(&.{ 1, 2, 3 }, &y);
    try std.testing.expectEqualSlices(f64, &.{ 3, 0, -3 }, &y);
}

test "knn keeps the k most similar, ties to the lower index" {
    const gpa = std.testing.allocator;
    const e = try knn(gpa, &.{ 1, 0, 1, 0, 1, 0, 0, 1, 0, 0 }, 2, 1);
    defer gpa.free(e);
    try std.testing.expectEqual(@as(usize, 3), e.len);
    try std.testing.expectEqual(@as(u32, 1), e[0].to);
    try std.testing.expectEqual(@as(u32, 0), e[1].to);
    try std.testing.expectEqual(@as(u32, 0), e[2].to);
}

test "edge lists with an out-of-range node or a bad weight are rejected" {
    const gpa = std.testing.allocator;
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    try std.testing.expectError(error.NodeOutOfRange, symmetric(gpa, 2, &.{.{ .from = 0, .to = 2 }}));
    try std.testing.expectError(error.NodeOutOfRange, symmetric(gpa, 2, &.{.{ .from = 2, .to = 2 }}));
    try std.testing.expectError(error.InvalidWeight, symmetric(gpa, 2, &.{.{ .from = 0, .to = 1, .weight = -1 }}));
    try std.testing.expectError(error.InvalidWeight, symmetric(gpa, 2, &.{.{ .from = 0, .to = 1, .weight = nan }}));
    try std.testing.expectError(error.InvalidWeight, symmetric(gpa, 2, &.{.{ .from = 0, .to = 1, .weight = inf }}));
    try std.testing.expectError(error.NodeOutOfRange, advection(gpa, 2, &.{.{ .from = 3, .to = 0 }}));
    try std.testing.expectError(error.InvalidWeight, advection(gpa, 2, &.{.{ .from = 0, .to = 1, .weight = nan }}));
    try std.testing.expectError(error.InvalidWeight, advection(gpa, 2, &.{.{ .from = 0, .to = 1, .weight = inf }}));
    try std.testing.expectError(error.InvalidWeight, advection(gpa, 2, &.{.{ .from = 1, .to = 1, .weight = -0.5 }}));
}

test "normalizedAdjacency and laplacian handle extreme weight scales without overflow or underflow" {
    const gpa = std.testing.allocator;
    for ([_]f64{ 1e155, 1e-155 }) |scale| {
        const w = try symmetric(gpa, 2, &.{.{ .from = 0, .to = 1, .weight = scale }});
        defer w.deinit(gpa);
        const s = try normalizedAdjacency(gpa, w);
        defer s.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), s.val.len);
        for (s.val) |v| try std.testing.expectApproxEqAbs(@as(f64, 1.0), v, 1e-12);

        const l = try laplacian(gpa, w);
        defer l.deinit(gpa);
        var y: [2]f64 = undefined;
        try l.mul(&.{ 1, 1 }, &y);
        for (y) |v| try std.testing.expectApproxEqAbs(@as(f64, 0.0), v, 1e-12);
    }
}

test "laplacian adds identity diagonal only once when input CSR has duplicate diagonal entries" {
    const gpa = std.testing.allocator;
    var row_ptr = [_]u32{ 0, 2 };
    var col = [_]u32{ 0, 0 };
    var val = [_]f64{ 1, 1 };
    const w: Csr = .{ .n = 1, .row_ptr = &row_ptr, .col = &col, .val = &val };
    const l = try laplacian(gpa, w);
    defer l.deinit(gpa);
    var y: [1]f64 = undefined;
    try l.mul(&.{1}, &y);
    // D = 2, S = (1 + 1)/2 = 1, so L = I - S = 0.
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), y[0], 1e-15);
}

test "operators reject a malformed matrix and a short degree slice" {
    const gpa = std.testing.allocator;
    var row_ptr = [_]u32{ 0, 1, 1 };
    var col = [_]u32{5};
    var val = [_]f64{1};
    const bad: Csr = .{ .n = 2, .row_ptr = &row_ptr, .col = &col, .val = &val };
    var d: [2]f64 = undefined;
    try std.testing.expectError(error.InvalidCsr, degrees(bad, &d));
    try std.testing.expectError(error.InvalidCsr, normalizedAdjacency(gpa, bad));
    try std.testing.expectError(error.InvalidCsr, laplacian(gpa, bad));

    const w = try symmetric(gpa, 2, &.{.{ .from = 0, .to = 1 }});
    defer w.deinit(gpa);
    try std.testing.expectError(error.LengthMismatch, degrees(w, d[0..1]));
}

test "knn rejects a zero or non-dividing dimension" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.LengthMismatch, knn(gpa, &.{ 1, 2 }, 0, 1));
    try std.testing.expectError(error.LengthMismatch, knn(gpa, &.{ 1, 2, 3 }, 2, 1));
}

fn knnBySort(gpa: std.mem.Allocator, vectors: []const f64, d: usize, k: usize) ![]Edge {
    const n = vectors.len / d;
    if (n == 0 or k == 0) return gpa.alloc(Edge, 0);
    const norms = try gpa.alloc(f64, n);
    defer gpa.free(norms);
    for (0..n) |i| {
        const row = vectors[i * d ..][0..d];
        norms[i] = @sqrt(vecDot(row, row));
    }
    const cands = try gpa.alloc(Cand, n);
    defer gpa.free(cands);
    var out: std.ArrayList(Edge) = .empty;
    errdefer out.deinit(gpa);
    for (0..n) |i| {
        if (norms[i] == 0) continue;
        const row_i = vectors[i * d ..][0..d];
        var m: usize = 0;
        for (0..n) |j| {
            if (j == i or norms[j] == 0) continue;
            const denom = norms[i] * norms[j];
            if (denom <= 0) continue;
            const c = vecDot(row_i, vectors[j * d ..][0..d]) / denom;
            if (c > 0 and std.math.isFinite(c)) {
                cands[m] = .{ .j = @intCast(j), .cos = c };
                m += 1;
            }
        }
        std.mem.sort(Cand, cands[0..m], {}, better);
        for (cands[0..@min(k, m)]) |c| try out.append(gpa, .{ .from = @intCast(i), .to = c.j, .weight = c.cos });
    }
    return out.toOwnedSlice(gpa);
}

test "knn with a heap matches a full sort, ties included" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6b6e6e);
    const random = prng.random();
    var vectors: [60 * 3]f64 = undefined;
    for (0..200) |_| {
        const d = random.intRangeAtMost(usize, 1, 3);
        const n = random.intRangeAtMost(usize, 0, 60);
        // Small integer coordinates make exact cosine ties and zero vectors common.
        for (vectors[0 .. n * d]) |*v| v.* = @floatFromInt(random.intRangeAtMost(i8, -2, 2));
        const k = random.intRangeAtMost(usize, 0, n + 2);
        const got = try knn(gpa, vectors[0 .. n * d], d, k);
        defer gpa.free(got);
        const want = try knnBySort(gpa, vectors[0 .. n * d], d, k);
        defer gpa.free(want);
        try std.testing.expectEqualSlices(Edge, want, got);
    }
}
