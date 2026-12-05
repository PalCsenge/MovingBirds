import io
import math
from pathlib import Path

import numpy as np
from PIL import Image

from movingbirds.config import HTTP_TIMEOUT_SECONDS

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
TILE_SIZE = 256
MAX_ZOOM = 12
MAX_TILES = 150
OVERSAMPLING = 4


def _mercator_pixel(latitude, longitude, zoom):
    world = TILE_SIZE * 2 ** zoom
    lat = np.radians(np.clip(latitude, -85.0511, 85.0511))
    x = (np.asarray(longitude) + 180.0) / 360.0 * world
    y = (1.0 - np.log(np.tan(lat) + 1.0 / np.cos(lat)) / math.pi) / 2.0 * world
    return x, y


def choose_zoom(bbox, cols):
    zoom = math.ceil(math.log2(OVERSAMPLING * cols * 360.0 / ((bbox.east - bbox.west) * TILE_SIZE)))
    zoom = max(0, min(MAX_ZOOM, zoom))
    while zoom > 0 and _tile_count(bbox, zoom) > MAX_TILES:
        zoom -= 1
    return zoom


def _tile_range(bbox, zoom):
    x0, y0 = _mercator_pixel(bbox.north, bbox.west, zoom)
    x1, y1 = _mercator_pixel(bbox.south, bbox.east, zoom)
    last = 2 ** zoom - 1
    return (int(x0 // TILE_SIZE), min(last, int(x1 // TILE_SIZE)),
            int(y0 // TILE_SIZE), min(last, int(y1 // TILE_SIZE)))


def _tile_count(bbox, zoom):
    tx0, tx1, ty0, ty1 = _tile_range(bbox, zoom)
    return (tx1 - tx0 + 1) * (ty1 - ty0 + 1)


def _decode(png_bytes):
    rgb = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.float64)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0


def tile_path(cache_dir, zoom, x, y):
    return Path(cache_dir) / str(zoom) / str(x) / f"{y}.png"


def load_tile(session, zoom, x, y, cache_dir=None):
    path = tile_path(cache_dir, zoom, x, y) if cache_dir is not None else None
    if path is not None and path.exists():
        return _decode(path.read_bytes())
    response = session.get(TILE_URL.format(z=zoom, x=x, y=y), timeout=HTTP_TIMEOUT_SECONDS)
    response.raise_for_status()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(response.content)
        tmp.replace(path)
    return _decode(response.content)


class TileSampler:
    def __init__(self, session, zoom, cache_dir=None):
        self.session, self.zoom, self.cache_dir = session, zoom, cache_dir
        self.tiles = {}

    def tile(self, x, y):
        if (x, y) not in self.tiles:
            self.tiles[(x, y)] = np.maximum(load_tile(self.session, self.zoom, x, y, self.cache_dir), 0.0)
        return self.tiles[(x, y)]

    def heights(self, latitude, longitude):
        px, py = _mercator_pixel(np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float), self.zoom)
        px, py = np.atleast_1d(px), np.atleast_1d(py)
        out = np.full(px.shape, np.nan)
        known = np.isfinite(px) & np.isfinite(py)
        tx, ty = (px[known] // TILE_SIZE).astype(int), (py[known] // TILE_SIZE).astype(int)
        values = np.empty(len(tx))
        for x, y in set(zip(tx.tolist(), ty.tolist())):
            inside = (tx == x) & (ty == y)
            tile = self.tile(x, y)
            fx = np.clip(px[known][inside] - x * TILE_SIZE - 0.5, 0, TILE_SIZE - 1)
            fy = np.clip(py[known][inside] - y * TILE_SIZE - 0.5, 0, TILE_SIZE - 1)
            x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
            x1, y1 = np.minimum(x0 + 1, TILE_SIZE - 1), np.minimum(y0 + 1, TILE_SIZE - 1)
            wx, wy = fx - x0, fy - y0
            values[inside] = (tile[y0, x0] * (1 - wx) * (1 - wy) + tile[y0, x1] * wx * (1 - wy)
                              + tile[y1, x0] * (1 - wx) * wy + tile[y1, x1] * wx * wy)
        out[known] = values
        return out


def fetch_heights(session, bbox, rows, cols):
    zoom = choose_zoom(bbox, cols)
    tx0, tx1, ty0, ty1 = _tile_range(bbox, zoom)
    mosaic = np.zeros(((ty1 - ty0 + 1) * TILE_SIZE, (tx1 - tx0 + 1) * TILE_SIZE))
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            response = session.get(TILE_URL.format(z=zoom, x=tx, y=ty), timeout=HTTP_TIMEOUT_SECONDS)
            response.raise_for_status()
            top, left = (ty - ty0) * TILE_SIZE, (tx - tx0) * TILE_SIZE
            mosaic[top:top + TILE_SIZE, left:left + TILE_SIZE] = _decode(response.content)

    points = np.array(bbox.grid(rows, cols))
    px, py = _mercator_pixel(points[:, 0], points[:, 1], zoom)
    px = np.clip(px - tx0 * TILE_SIZE - 0.5, 0, mosaic.shape[1] - 1)
    py = np.clip(py - ty0 * TILE_SIZE - 0.5, 0, mosaic.shape[0] - 1)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    x1, y1 = np.minimum(x0 + 1, mosaic.shape[1] - 1), np.minimum(y0 + 1, mosaic.shape[0] - 1)
    fx, fy = px - x0, py - y0
    heights = (mosaic[y0, x0] * (1 - fx) * (1 - fy) + mosaic[y0, x1] * fx * (1 - fy)
               + mosaic[y1, x0] * (1 - fx) * fy + mosaic[y1, x1] * fx * fy)
    heights = np.maximum(heights, 0.0)
    return heights.reshape(rows, cols).astype(np.float32), zoom
