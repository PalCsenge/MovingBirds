import logging
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from movingbirds import config
from movingbirds.sources import terraintiles

log = logging.getLogger(__name__)

MODEL_ZOOM = 9
SLOPE_STEP_M = 300.0
RING_M = 1500.0
RING_POINTS = 8
AHEAD_M = (1000.0, 3000.0)
METERS_PER_DEG = math.radians(1.0) * 6_371_000.0


class TileDem:
    def __init__(self, session, cache_dir, zoom=MODEL_ZOOM):
        self.session, self.zoom = session, zoom
        self.cache_dir = cache_dir / config.TILE_DIRECTORY if cache_dir is not None else None
        self.tiles = {}

    def _tile(self, x, y):
        key = (x, y)
        if key not in self.tiles:
            self.tiles[key] = np.maximum(terraintiles.load_tile(self.session, self.zoom, x, y, self.cache_dir), 0.0).astype(np.float32)
        return self.tiles[key]

    def prefetch(self, latitude, longitude, workers=8):
        px, py = terraintiles._mercator_pixel(np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float), self.zoom)
        keys = set(zip((np.atleast_1d(px) // terraintiles.TILE_SIZE).astype(int).tolist(),
                       (np.atleast_1d(py) // terraintiles.TILE_SIZE).astype(int).tolist()))
        missing = [key for key in keys if key not in self.tiles]
        if not missing:
            return
        log.info("domborzat: %d csempe (%d. nagyítás)", len(missing), self.zoom)
        with ThreadPoolExecutor(workers) as pool:
            for key, tile in zip(missing, pool.map(lambda k: np.maximum(terraintiles.load_tile(
                    self.session, self.zoom, k[0], k[1], self.cache_dir), 0.0).astype(np.float32), missing)):
                self.tiles[key] = tile

    def heights(self, latitude, longitude):
        latitude, longitude = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
        shape = np.broadcast(latitude, longitude).shape
        px, py = terraintiles._mercator_pixel(np.broadcast_to(latitude, shape).ravel(), np.broadcast_to(longitude, shape).ravel(), self.zoom)
        size = terraintiles.TILE_SIZE
        tx, ty = (px // size).astype(np.int64), (py // size).astype(np.int64)
        key = tx * 1_000_000 + ty
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        starts = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])
        ends = np.r_[starts[1:], len(order)]
        out = np.empty(len(key))
        for start, end in zip(starts, ends):
            index = order[start:end]
            x, y = int(tx[index[0]]), int(ty[index[0]])
            tile = self._tile(x, y)
            fx = np.clip(px[index] - x * size - 0.5, 0, size - 1)
            fy = np.clip(py[index] - y * size - 0.5, 0, size - 1)
            x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
            x1, y1 = np.minimum(x0 + 1, size - 1), np.minimum(y0 + 1, size - 1)
            wx, wy = fx - x0, fy - y0
            out[index] = (tile[y0, x0] * (1 - wx) * (1 - wy) + tile[y0, x1] * wx * (1 - wy)
                          + tile[y1, x0] * (1 - wx) * wy + tile[y1, x1] * wx * wy)
        return out.reshape(shape)


def offset_latlon(latitude, longitude, east_m, north_m):
    latitude = np.asarray(latitude, dtype=float)
    return (latitude + np.asarray(north_m) / METERS_PER_DEG,
            np.asarray(longitude, dtype=float) + np.asarray(east_m) / (METERS_PER_DEG * np.cos(np.radians(latitude))))


def terrain_features(dem, latitude, longitude, heading_deg, wind_u, wind_v):
    latitude, longitude = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
    heading = np.radians(np.asarray(heading_deg, dtype=float))
    fx, fy = np.sin(heading), np.cos(heading)
    rx, ry = np.cos(heading), -np.sin(heading)
    n = latitude.size
    angles = np.linspace(0.0, 2.0 * np.pi, RING_POINTS, endpoint=False)
    east = [np.zeros(n), SLOPE_STEP_M * fx, -SLOPE_STEP_M * fx, SLOPE_STEP_M * rx, -SLOPE_STEP_M * rx,
            AHEAD_M[0] * fx, AHEAD_M[1] * fx] + [np.full(n, RING_M * np.sin(a)) for a in angles]
    north = [np.zeros(n), SLOPE_STEP_M * fy, -SLOPE_STEP_M * fy, SLOPE_STEP_M * ry, -SLOPE_STEP_M * ry,
             AHEAD_M[0] * fy, AHEAD_M[1] * fy] + [np.full(n, RING_M * np.cos(a)) for a in angles]
    lat, lon = offset_latlon(latitude[None, :], longitude[None, :], np.array(east), np.array(north))
    h = dem.heights(lat, lon)
    slope_fwd = (h[1] - h[2]) / (2 * SLOPE_STEP_M)
    slope_right = (h[3] - h[4]) / (2 * SLOPE_STEP_M)
    grad_east = slope_fwd * fx + slope_right * rx
    grad_north = slope_fwd * fy + slope_right * ry
    return {
        "ground_m": h[0],
        "slope_fwd": slope_fwd,
        "slope_right": slope_right,
        "prominence": h[0] - h[7:].mean(axis=0),
        "rise_1km": h[5] - h[0],
        "rise_3km": h[6] - h[0],
        "orographic": np.asarray(wind_u) * grad_east + np.asarray(wind_v) * grad_north,
    }
