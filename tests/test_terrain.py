from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from movingbirds import terrain
from movingbirds.models import BoundingBox
from movingbirds.sources import terraintiles


def test_geotiff_round_trip_keeps_heights_and_bbox(tmp_path):
    bbox = BoundingBox(16.0, 45.5, 23.0, 48.5)
    heights = np.arange(12, dtype=np.float32).reshape(3, 4) * 100
    path = tmp_path / "t.tif"
    terrain.write_geotiff(path, terrain.TerrainGrid(bbox, heights, "test"))

    loaded = terrain.read_geotiff(path, "test")
    assert np.array_equal(loaded.heights, heights)
    assert loaded.bbox == bbox


def test_sample_interpolates_between_pixel_centers():
    bbox = BoundingBox(0.0, 0.0, 2.0, 1.0)
    grid = terrain.TerrainGrid(bbox, np.array([[0.0, 100.0]], dtype=np.float32), "test")
    assert grid.sample(0.5, 0.5) == 0.0
    assert grid.sample(0.5, 1.0) == 50.0
    assert grid.sample(0.5, 1.5) == 100.0
    assert grid.sample(5.0, 1.0) is None


def test_grid_shape_keeps_cells_roughly_square():
    rows, cols = terrain.grid_shape(BoundingBox(16.0, 45.7, 23.0, 48.6), 256)
    assert cols == 256
    assert rows == pytest.approx(256 * 2.9 / (7.0 * np.cos(np.radians(47.15))), abs=1)


def test_terrarium_decoding():
    rgb = np.array([[[128, 100, 128]]], dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(rgb, "RGB").save(buffer, format="PNG")
    assert terraintiles._decode(buffer.getvalue())[0, 0] == pytest.approx(100.5)


def test_zoom_respects_tile_limit():
    europe = BoundingBox(-11.0, 34.0, 42.0, 60.0)
    zoom = terraintiles.choose_zoom(europe, 2048)
    assert terraintiles._tile_count(europe, zoom) <= terraintiles.MAX_TILES


def terrarium_png(height):
    value = height + 32768.0
    red, green = int(value // 256), int(value % 256)
    buffer = BytesIO()
    Image.fromarray(np.full((256, 256, 3), (red, green, 0), dtype=np.uint8), "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


class TileResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


class TileSession:
    def __init__(self):
        self.urls = []

    def get(self, url, timeout=None):
        self.urls.append(url)
        z, x, y = (int(part) for part in url.rsplit(".", 1)[0].split("/")[-3:])
        return TileResponse(terrarium_png(1000.0 + x - 2 * y if y < 200 else -50.0))


def test_tile_sampler_reads_each_tile_once_and_caches_it_on_disk(tmp_path):
    session = TileSession()
    sampler = terraintiles.TileSampler(session, 9, tmp_path)
    latitude, longitude = np.array([47.70, 47.71, 36.0, np.nan]), np.array([9.0, 9.01, -5.6, 9.0])
    heights = sampler.heights(latitude, longitude)
    x, y = terraintiles._mercator_pixel(47.70, 9.0, 9)
    assert heights[0] == pytest.approx(1000.0 + int(x // 256) - 2 * int(y // 256))
    assert heights[1] == heights[0] and np.isnan(heights[3])
    assert len(session.urls) == 2
    assert terraintiles.tile_path(tmp_path, 9, int(x // 256), int(y // 256)).exists()
    fresh = TileSession()
    assert terraintiles.TileSampler(fresh, 9, tmp_path).heights(latitude[:2], longitude[:2]) == pytest.approx(heights[:2])
    assert fresh.urls == []


def test_tile_sampler_treats_the_sea_as_zero(tmp_path):
    sampler = terraintiles.TileSampler(TileSession(), 9, tmp_path)
    assert sampler.heights([-60.0], [0.0])[0] == 0.0
