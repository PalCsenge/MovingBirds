import logging
from dataclasses import dataclass

import numpy as np
from PIL import Image, TiffImagePlugin

from movingbirds.models import BoundingBox
from movingbirds.sources import opentopography, terraintiles

log = logging.getLogger(__name__)

TAG_MODEL_PIXEL_SCALE = 33550
TAG_MODEL_TIEPOINT = 33922
TAG_GEO_KEY_DIRECTORY = 34735
TIFF_DOUBLE, TIFF_SHORT = 12, 3
GEO_KEYS_WGS84 = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)


@dataclass
class TerrainGrid:
    bbox: BoundingBox
    heights: np.ndarray
    source: str

    @property
    def pixel_size(self):
        rows, cols = self.heights.shape
        return (self.bbox.east - self.bbox.west) / cols, (self.bbox.north - self.bbox.south) / rows

    def sample(self, latitude, longitude):
        if not self.bbox.contains(latitude, longitude):
            return None
        rows, cols = self.heights.shape
        pixel_w, pixel_h = self.pixel_size
        x = np.clip((longitude - self.bbox.west) / pixel_w - 0.5, 0, cols - 1)
        y = np.clip((self.bbox.north - latitude) / pixel_h - 0.5, 0, rows - 1)
        x0, y0 = int(x), int(y)
        x1, y1 = min(x0 + 1, cols - 1), min(y0 + 1, rows - 1)
        fx, fy = x - x0, y - y0
        top = self.heights[y0, x0] * (1 - fx) + self.heights[y0, x1] * fx
        bottom = self.heights[y1, x0] * (1 - fx) + self.heights[y1, x1] * fx
        return round(float(top * (1 - fy) + bottom * fy), 1)

    def sample_many(self, latitude, longitude):
        latitude, longitude = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
        rows, cols = self.heights.shape
        pixel_w, pixel_h = self.pixel_size
        x = np.clip((longitude - self.bbox.west) / pixel_w - 0.5, 0, cols - 1)
        y = np.clip((self.bbox.north - latitude) / pixel_h - 0.5, 0, rows - 1)
        known = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(known, x, 0.0), np.where(known, y, 0.0)
        x0, y0 = x.astype(int), y.astype(int)
        x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
        fx, fy = x - x0, y - y0
        h = self.heights
        value = (h[y0, x0] * (1 - fx) * (1 - fy) + h[y0, x1] * fx * (1 - fy) + h[y1, x0] * (1 - fx) * fy + h[y1, x1] * fx * fy)
        return np.where(known, value, np.nan)


def write_geotiff(path, terrain):
    pixel_w, pixel_h = terrain.pixel_size
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[TAG_MODEL_PIXEL_SCALE] = (pixel_w, pixel_h, 0.0)
    tags.tagtype[TAG_MODEL_PIXEL_SCALE] = TIFF_DOUBLE
    tags[TAG_MODEL_TIEPOINT] = (0.0, 0.0, 0.0, terrain.bbox.west, terrain.bbox.north, 0.0)
    tags.tagtype[TAG_MODEL_TIEPOINT] = TIFF_DOUBLE
    tags[TAG_GEO_KEY_DIRECTORY] = GEO_KEYS_WGS84
    tags.tagtype[TAG_GEO_KEY_DIRECTORY] = TIFF_SHORT
    image = Image.fromarray(terrain.heights.astype(np.float32), mode="F")
    tmp = path.with_suffix(".part")
    image.save(tmp, format="TIFF", tiffinfo=tags)
    tmp.replace(path)


def read_geotiff(path, source, max_size=None):
    with Image.open(path) as image:
        scale = image.tag_v2[TAG_MODEL_PIXEL_SCALE]
        tiepoint = image.tag_v2[TAG_MODEL_TIEPOINT]
        width, height = image.size
        bbox = BoundingBox(
            west=tiepoint[3],
            south=tiepoint[4] - height * scale[1],
            east=tiepoint[3] + width * scale[0],
            north=tiepoint[4],
        )
        image = image.convert("F")
        if max_size and max(width, height) > max_size:
            ratio = max_size / max(width, height)
            image = image.resize((max(1, round(width * ratio)), max(1, round(height * ratio))), Image.Resampling.BOX)
        heights = np.array(image, dtype=np.float32)
    return TerrainGrid(bbox, heights, source)


def grid_shape(bbox, resolution):
    height_km = bbox.north - bbox.south
    width_km = (bbox.east - bbox.west) * np.cos(np.radians(bbox.center[0]))
    if width_km >= height_km:
        return max(2, round(resolution * height_km / width_km)), resolution
    return resolution, max(2, round(resolution * width_km / height_km))


def terrain_path(cache_dir, bbox, suffix):
    def fmt(value):
        return f"{value:g}"
    return cache_dir / f"terrain_bbox_{fmt(bbox.south)}_{fmt(bbox.west)}_{fmt(bbox.north)}_{fmt(bbox.east)}_{suffix}.tif"


def load_or_fetch(session, bbox, cache_dir, resolution, opentopography_api_key=None):
    cache_dir.mkdir(parents=True, exist_ok=True)
    area = opentopography.bbox_area_km2(bbox)
    if opentopography_api_key and area <= opentopography.MAX_AREA_KM2:
        path = terrain_path(cache_dir, bbox, opentopography.DEM_TYPE.lower())
        try:
            if not path.exists():
                log.info("Domborzat letöltése: OpenTopography %s (%.0f km²)", opentopography.DEM_TYPE, area)
                opentopography.download_dem(session, bbox, opentopography_api_key, path)
            return read_geotiff(path, f"OpenTopography {opentopography.DEM_TYPE}", max_size=resolution), path
        except Exception as error:
            log.warning("OpenTopography nem elérhető (%s), AWS Terrain Tiles-t használok", error)

    path = terrain_path(cache_dir, bbox, f"r{resolution}")
    source = "AWS Terrain Tiles (SRTM / Copernicus / ETOPO1)"
    if path.exists():
        return read_geotiff(path, source), path

    rows, cols = grid_shape(bbox, resolution)
    heights, zoom = terraintiles.fetch_heights(session, bbox, rows, cols)
    log.info("Domborzati rács: %d×%d pont (AWS Terrain Tiles, %d. nagyítás)", rows, cols, zoom)
    terrain = TerrainGrid(bbox, heights, source)
    write_geotiff(path, terrain)
    return terrain, path
