"""Deterministic reference routes to valid goal sets; no straight-line fallback.

Exact shortest path on the saved eight-connected grid plus endpoint connectors,
not a claim of continuous-space or dynamically feasible robot optimality.
"""

import ctypes
import math
import heapq
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np


@lru_cache(maxsize=1)
def compile_native():
    source = Path(__file__).with_suffix(".cpp")
    try:
        with tempfile.TemporaryDirectory(prefix="livin-grid-") as cache:
            library = Path(cache) / "grid.so"
            subprocess.run(
                ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(library)],
                check=True,
                capture_output=True,
            )
            fn = ctypes.CDLL(str(library)).goal_field
    except (OSError, subprocess.CalledProcessError):
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn.restype = None
    return fn


def python_field(walk, cell, seeds, costs, dist, parent, target):
    height, width = walk.shape
    dist.fill(math.inf)
    parent.fill(-1)
    target.fill(-1)
    queue = []
    for index, (node, cost) in enumerate(zip(seeds.tolist(), costs.tolist())):
        if cost < dist[node]:
            dist[node], target[node] = cost, index
            heapq.heappush(queue, (cost, node))
    diagonal = cell * math.sqrt(2.0)
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != dist[node]:
            continue
        row, column = divmod(node, width)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = row + dy, column + dx
                if not (0 <= yy < height and 0 <= xx < width and walk[yy, xx]):
                    continue
                if dx and dy and not (walk[yy, column] and walk[row, xx]):
                    continue
                neighbor = yy * width + xx
                new = cost + (diagonal if dx and dy else cell)
                if new < dist[neighbor]:
                    dist[neighbor], parent[neighbor], target[neighbor] = new, node, target[node]
                    heapq.heappush(queue, (new, neighbor))


def line_clear(a, b, walk, origin, cell):
    # Supercover of the exact connector, including both sides of grid boundaries.
    a = (np.asarray(a) - origin) / cell
    b = (np.asarray(b) - origin) / cell
    delta = b - a
    ts = [0.0, 1.0]
    for axis in range(2):
        if abs(delta[axis]) > 1e-12:
            for k in range(math.floor(min(a[axis], b[axis])), math.ceil(max(a[axis], b[axis])) + 1):
                t = (k - a[axis]) / delta[axis]
                if 0 < t < 1:
                    ts.append(t)
    ts = sorted(set(ts))
    ts += [(x + y) / 2 for x, y in zip(ts, ts[1:])]
    for t in ts:
        p = a + delta * t
        for dx, dy in ((-1e-8, -1e-8), (-1e-8, 1e-8), (1e-8, -1e-8), (1e-8, 1e-8)):
            x, y = np.floor(p + [dx, dy]).astype(int)
            if not (0 <= y < walk.shape[0] and 0 <= x < walk.shape[1]) or not walk[y, x]:
                return False
    return True


class GoalField:
    """A terminal-cost field includes continuation cost in reference_length_m.

    With terminal_costs, callers must append the selected continuation before
    treating points_xy as a complete reference route.
    """

    def __init__(self, walk, origin, cell, candidates, *, native="auto", terminal_costs=None):
        self.walk = np.ascontiguousarray(walk, dtype=np.uint8)
        self.origin = np.asarray(origin)
        self.cell = float(cell)
        self.candidates = candidates
        self.h, self.w = self.walk.shape
        self.terminal_costs = terminal_costs
        self.seed_candidates = []
        seeds = []
        cost = []
        for i, c in enumerate(candidates):
            xy = c["xy"]
            x, y = np.floor((np.array(xy) - self.origin) / self.cell).astype(int)
            if not (0 <= x < self.w and 0 <= y < self.h):
                continue
            center = self.origin + (np.array([x, y]) + 0.5) * self.cell
            if self.walk[y, x] and (
                np.array_equal(xy, center) or line_clear(xy, center, self.walk, self.origin, self.cell)
            ):
                extra = 0.0 if terminal_costs is None else float(terminal_costs[i])
                if not math.isfinite(extra):
                    continue
                if extra < 0:
                    raise ValueError("Negative terminal cost")
                seeds.append(y * self.w + x)
                cost.append(math.dist(xy, center) + extra)
                self.seed_candidates.append(i)
        self.dist = np.empty(self.h * self.w, np.float64)
        self.parent = np.empty(self.h * self.w, np.int32)
        self.target = np.empty(self.h * self.w, np.int32)
        seeds = np.asarray(seeds, np.int32)
        cost = np.asarray(cost, np.float64)
        if native == "auto":
            native = compile_native()
        if native is None:
            python_field(self.walk, self.cell, seeds, cost, self.dist, self.parent, self.target)
        else:
            native(
                self.walk.ctypes.data,
                self.h,
                self.w,
                self.cell,
                seeds.ctypes.data,
                cost.ctypes.data,
                len(seeds),
                self.dist.ctypes.data,
                self.parent.ctypes.data,
                self.target.ctypes.data,
            )
        self.exact_cost = {}
        for index in self.seed_candidates:
            key = tuple(candidates[index]["xy"])
            value = 0.0 if terminal_costs is None else terminal_costs[index]
            self.exact_cost[key] = min(self.exact_cost.get(key, math.inf), value)

    def route(self, start):
        start = list(start[:2])
        x, y = np.floor((np.asarray(start) - self.origin) / self.cell).astype(int)
        if not (0 <= x < self.w and 0 <= y < self.h):
            return dict(status="start_outside_grid")
        p = int(y * self.w + x)
        center = (self.origin + (np.array([x, y]) + 0.5) * self.cell).tolist()
        if not line_clear(start, center, self.walk, self.origin, self.cell):
            return dict(status="start_blocked_in_reference_grid")
        if not self.seed_candidates:
            return dict(status="no_goal_with_valid_grid_connector")
        if not math.isfinite(self.dist[p]):
            return dict(status="no_reachable_goal_in_reference_grid")
        candidate_index = self.seed_candidates[self.target[p]]
        points = [start]
        distance = float(self.dist[p]) + math.dist(start, center)
        while True:
            points.append((self.origin + (np.array([p % self.w, p // self.w]) + 0.5) * self.cell).tolist())
            if self.parent[p] < 0:
                break
            p = int(self.parent[p])
        points.append(self.candidates[candidate_index]["xy"])
        # An identical start/goal needs no grid-center detour.
        if self.exact_cost.get(tuple(start), math.inf) < distance:
            distance = self.exact_cost[tuple(start)]
            candidate_index = next(
                i
                for i in self.seed_candidates
                if tuple(self.candidates[i]["xy"]) == tuple(start)
                and (self.terminal_costs is None or self.terminal_costs[i] == distance)
            )
            points = [start, start]
        return dict(
            status="found",
            points_xy=points,
            candidate_index=candidate_index,
            reference_length_m=distance,
            selection="shortest_reachable_goal_on_eight_connected_grid_with_exact_endpoint_connectors",
            continuous_shortest_path_verified=False,
            physics_verified=False,
        )


def route_from_actual_start(field, start, source_free, *, max_connector_m=0.3):
    """Keep the measured start and allow a short exit from its inflation band.

    Only the initial connector may violate the disk clearance. Every connector
    cell/edge must remain free in the source authoring geometry. The rest of the
    route uses the unchanged clearance grid. No coordinate snapping or wall
    crossing; this does not certify full-body clearance on the initial segment.
    """
    ordinary = field.route(start)
    if ordinary["status"] != "start_blocked_in_reference_grid":
        return ordinary
    start = list(start[:2])
    free = np.asarray(source_free, bool)
    assert free.shape == field.walk.shape
    x, y = np.floor((np.asarray(start) - field.origin) / field.cell).astype(int)
    center = (field.origin + (np.array([x, y]) + 0.5) * field.cell).tolist()
    if not line_clear(start, center, free, field.origin, field.cell):
        return dict(ordinary, start_connector_status="actual_start_blocked_in_source_geometry")
    root = int(y * field.w + x)
    initial = math.dist(start, center)
    queue = [(initial, root)]
    cost = {root: initial}
    parents = {}
    best = None
    while queue:
        value, node = heapq.heappop(queue)
        if value != cost[node] or value > max_connector_m:
            continue
        if best is not None and value >= best[0]:
            break
        nx, ny = node % field.w, node // field.w
        if field.walk[ny, nx]:
            if math.isfinite(field.dist[node]):
                total = value + float(field.dist[node])
                if best is None or (total, node) < best:
                    best = (total, node)
            # The normal distance field owns all subsequent movement.
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            xx, yy = nx + dx, ny + dy
            if not (0 <= xx < field.w and 0 <= yy < field.h) or not free[yy, xx]:
                continue
            if dx and dy and not (free[ny, xx] and free[yy, nx]):
                continue
            target = yy * field.w + xx
            new = value + math.hypot(dx, dy) * field.cell
            if new <= max_connector_m and new < cost.get(target, math.inf):
                cost[target] = new
                parents[target] = node
                heapq.heappush(queue, (new, target))
    if best is None:
        return dict(ordinary, start_connector_status="no_source_free_local_connector_to_reachable_clearance_grid")
    node = best[1]
    chain = [node]
    while node != root:
        node = parents[node]
        chain.append(node)
    prefix = [start] + [
        (field.origin + (np.array([n % field.w, n // field.w]) + 0.5) * field.cell).tolist() for n in reversed(chain)
    ]
    assert all(line_clear(a, b, free, field.origin, field.cell) for a, b in zip(prefix, prefix[1:]))
    tail = field.route(prefix[-1])
    assert tail["status"] == "found"
    tail.update(
        points_xy=prefix + tail["points_xy"][1:],
        reference_length_m=best[0],
        selection="shortest_grid_reference_with_bounded_source_free_actual_start_connector",
        start_connector=dict(
            points_xy=prefix,
            length_m=cost[best[1]],
            max_length_m=max_connector_m,
            actual_start_preserved=True,
            source_geometry_clear=True,
            disk_clearance_verified=False,
        ),
    )
    return tail


def distance_at(field, xy):
    column, row = np.floor((np.asarray(xy) - field.origin) / field.cell).astype(int)
    if not (0 <= column < field.w and 0 <= row < field.h):
        return math.inf
    center = field.origin + (np.array([column, row]) + 0.5) * field.cell
    if not line_clear(xy, center, field.walk, field.origin, field.cell):
        return math.inf
    return min(
        field.exact_cost.get(tuple(xy), math.inf), float(field.dist[row * field.w + column]) + math.dist(xy, center)
    )


def ordered_prefix_length(walk, source_free, origin, cell, start, stages):
    if not stages or not all(stages):
        return dict(status="no_valid_goal_viewpoint")
    field = GoalField(walk, origin, cell, stages[-1])
    for candidates in reversed(stages[:-1]):
        costs = [distance_at(field, candidate["xy"]) for candidate in candidates]
        field = GoalField(walk, origin, cell, candidates, terminal_costs=costs)
    return route_from_actual_start(field, start, source_free, max_connector_m=0.3)
