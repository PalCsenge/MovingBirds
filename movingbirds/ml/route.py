import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROUTE_CELL_M = 200.0
ROUTE_MAX_CELLS = 300
ROUTE_MARGIN = (5000.0, 0.5)
ROUTE_TOLERANCE = 0.05
ROUTE_SUBSAMPLES = 3
ROUTE_SMOOTH_M = 500.0
NEIGHBOURS = ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1))
THERMAL_COST_FLOOR = 1e-3


def thermal_cost(weight, cell):
    weight = np.asarray(weight, dtype=float)
    relative = weight / max(float(np.mean(weight)), THERMAL_COST_FLOOR)
    smooth = ndimage.gaussian_filter(relative, ROUTE_SMOOTH_M / cell, mode="nearest")
    return np.maximum(1.0, 1.0 / np.sqrt(np.maximum(smooth, THERMAL_COST_FLOOR)))


class RoutePlanner:
    def __init__(self, ground, start, goal, extent=None, cell_m=ROUTE_CELL_M):
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        margin = max(ROUTE_MARGIN[0], ROUTE_MARGIN[1] * np.hypot(*(goal - start)))
        low, high = np.minimum(start, goal) - margin, np.maximum(start, goal) + margin
        if extent is not None:
            low, high = np.maximum(low, extent[:2]), np.minimum(high, extent[2:])
        low, high = np.minimum(low, np.minimum(start, goal)), np.maximum(high, np.maximum(start, goal))
        self.cell = max(float(cell_m), float((high - low).max()) / ROUTE_MAX_CELLS)
        nx, ny = (np.ceil((high - low) / self.cell).astype(int) + 1)
        self.origin, self.goal = low, goal
        self.x, self.y = np.meshgrid(low[0] + self.cell * np.arange(nx), low[1] + self.cell * np.arange(ny))
        sub = (np.arange(ROUTE_SUBSAMPLES) + 0.5) / ROUTE_SUBSAMPLES - 0.5
        ox, oy = (a.ravel() * self.cell for a in np.meshgrid(sub, sub))
        heights = ground((self.x.ravel()[:, None] + ox).ravel(), (self.y.ravel()[:, None] + oy).ravel())
        heights = np.asarray(heights, dtype=float).reshape(-1, ox.size).mean(axis=1).reshape(self.x.shape)
        self.heights = ndimage.gaussian_filter(heights, ROUTE_SMOOTH_M / self.cell, mode="nearest")
        index = np.arange(nx * ny).reshape(ny, nx)
        tails, heads, lengths = [], [], []
        for dy, dx in NEIGHBOURS:
            a = index[:ny - dy, max(0, -dx):nx - max(0, dx)].ravel()
            b = index[dy:, max(0, dx):nx + min(0, dx)].ravel()
            tails += [a, b]
            heads += [b, a]
            lengths += [np.full(a.size, np.hypot(dx, dy) * self.cell)] * 2
        self.tails, self.heads, self.lengths = np.concatenate(tails), np.concatenate(heads), np.concatenate(lengths)
        numbers = np.arange(1, self.tails.size + 1, dtype=float)
        self.graph = coo_matrix((numbers, (self.tails, self.heads)), shape=(nx * ny, nx * ny)).tocsr()
        self.slot = self.graph.data.astype(np.int64) - 1

    def covers(self, point):
        far = self.origin + self.cell * (np.array(self.x.shape[::-1]) - 1)
        return bool(np.all(point >= self.origin) & np.all(point <= far))

    def _cell(self, point):
        col, row = np.clip(np.rint((np.asarray(point) - self.origin) / self.cell).astype(int), 0, np.array(self.x.shape[::-1]) - 1)
        return row * self.x.shape[1] + col

    def effective_heights(self, start, altitude, glide_ratio, clearance):
        glide = altitude - clearance - np.hypot(self.x - start[0], self.y - start[1]) / glide_ratio
        return np.maximum(self.heights, glide)

    def plan(self, start, altitude, grade, climb_cost, glide_ratio, clearance, thermal=None):
        start = np.asarray(start, dtype=float)
        surface = self.effective_heights(start, altitude, glide_ratio, clearance)
        price = np.ones_like(surface) if thermal is None else np.asarray(thermal, dtype=float)
        flat, rate = surface.ravel(), price.ravel()
        weights = (self.lengths * (rate[self.tails] + rate[self.heads]) / 2.0
                   + climb_cost * np.maximum(flat[self.heads] - flat[self.tails] - grade * self.lengths, 0.0))
        self.graph.data = weights[self.slot]
        first, last = self._cell(start), self._cell(self.goal)
        cost, previous = dijkstra(self.graph, indices=first, return_predecessors=True)
        path = [last]
        while path[-1] != first and previous[path[-1]] >= 0:
            path.append(previous[path[-1]])
        path = np.array(path[::-1])
        points = np.column_stack([self.x.ravel()[path], self.y.ravel()[path]])
        points[0], points[-1] = start, self.goal
        return self._straighten(points, cost[path], surface, price, grade, climb_cost)

    def segment_costs(self, surface, price, a, ends, grade, climb_cost):
        lengths = np.hypot(ends[:, 0] - a[0], ends[:, 1] - a[1])
        steps = np.maximum(np.ceil(lengths / (self.cell / 2.0)), 1).astype(int)
        segment = np.repeat(np.arange(len(ends)), steps + 1)
        first = np.cumsum(steps + 1) - (steps + 1)
        t = (np.arange(segment.size) - first[segment]) / steps[segment]
        px = a[0] + (ends[segment, 0] - a[0]) * t
        py = a[1] + (ends[segment, 1] - a[1]) * t
        rows, cols = (py - self.origin[1]) / self.cell, (px - self.origin[0]) / self.cell
        h = ndimage.map_coordinates(surface, [rows, cols], order=1, mode="nearest")
        rate = ndimage.map_coordinates(price, [rows, cols], order=1, mode="nearest")
        same = segment[1:] == segment[:-1]
        step = (lengths / steps)[segment[1:]]
        each = step * (rate[1:] + rate[:-1]) / 2.0 + climb_cost * np.maximum(np.diff(h) - grade * step, 0.0)
        return np.bincount(segment[1:][same], weights=each[same], minlength=len(ends))

    def _straighten(self, points, cost, surface, price, grade, climb_cost):
        keep, i = [0], 0
        while i < len(points) - 1:
            ends = np.arange(i + 1, len(points))
            straight = self.segment_costs(surface, price, points[i], points[ends], grade, climb_cost)
            ok = straight <= (cost[ends] - cost[i]) * (1.0 + ROUTE_TOLERANCE) + self.cell
            i = int(ends[ok].max()) if ok.any() else i + 1
            keep.append(i)
        return points[keep]


class Route:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)
        self.lengths = np.hypot(*np.diff(self.points, axis=0).T)
        self.along = np.r_[0.0, np.cumsum(self.lengths)]
        self.progress = 0.0

    @property
    def length(self):
        return float(self.along[-1])

    def point_at(self, distance):
        distance = float(np.clip(distance, 0.0, self.length))
        if len(self.lengths) == 0:
            return self.points[0].copy()
        i = int(np.clip(np.searchsorted(self.along, distance, side="right") - 1, 0, len(self.lengths) - 1))
        share = (distance - self.along[i]) / max(self.lengths[i], 1e-9)
        return self.points[i] + (self.points[i + 1] - self.points[i]) * share

    def follow(self, position, lookahead):
        if len(self.lengths):
            start, length = self.along[:-1], np.maximum(self.lengths, 1e-9)
            low = np.clip((self.progress - start) / length, 0.0, 1.0)
            high = np.clip((self.progress + lookahead - start) / length, 0.0, 1.0)
            window = (start + self.lengths >= self.progress) & (start <= self.progress + lookahead)
            a, d = self.points[:-1], np.diff(self.points, axis=0)
            share = np.clip(((position - a) * d).sum(axis=1) / length ** 2, low, high)
            gap = np.hypot(*(a + d * share[:, None] - position).T)
            best = int(np.argmin(np.where(window, gap, np.inf)))
            self.progress = max(self.progress, float(start[best] + share[best] * self.lengths[best]))
        ahead = min(self.progress + lookahead, self.length)
        return self.point_at(ahead), self.length - ahead
