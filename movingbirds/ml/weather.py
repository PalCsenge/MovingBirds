import json
import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from movingbirds import config
from movingbirds.net import get_json

log = logging.getLogger(__name__)

CELL_DEG = 1.0
VARIABLES = ("wind_speed_100m", "wind_direction_100m", "boundary_layer_height")
DEFAULT_BLH_M = 800.0


def cell_of(latitude, longitude):
    return (float(np.floor(latitude / CELL_DEG) * CELL_DEG + CELL_DEG / 2),
            float(np.floor(longitude / CELL_DEG) * CELL_DEG + CELL_DEG / 2))


def fetch_hourly(session, latitude, longitude, first_day, last_day):
    data = get_json(session, config.OPEN_METEO_ARCHIVE_API, params={
        "latitude": latitude, "longitude": longitude,
        "start_date": first_day.isoformat(), "end_date": last_day.isoformat(),
        "hourly": ",".join(VARIABLES), "wind_speed_unit": "ms", "timezone": "GMT", "models": "era5",
    })
    hourly = data["hourly"]
    times = np.array(hourly["time"], dtype="datetime64[s]").astype("int64")
    speed = np.array(hourly["wind_speed_100m"], dtype=float)
    direction = np.radians(np.array(hourly["wind_direction_100m"], dtype=float))
    blh = np.array([np.nan if value is None else value for value in hourly["boundary_layer_height"]], dtype=float)
    return {"t": times.tolist(), "u": (-speed * np.sin(direction)).round(3).tolist(),
            "v": (-speed * np.cos(direction)).round(3).tolist(), "blh": np.round(blh, 1).tolist()}


def _cache_path(cache_dir, cell, first_day, last_day):
    return Path(cache_dir) / config.ML_DIRECTORY / "weather" / f"era5_{cell[0]:g}_{cell[1]:g}_{first_day}_{last_day}.json"


def load_cell(session, cache_dir, cell, first_day, last_day):
    path = _cache_path(cache_dir, cell, first_day, last_day)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    series = fetch_hourly(session, cell[0], cell[1], first_day, last_day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(series), encoding="utf-8")
    return series


class WeatherTable:
    def __init__(self, series_by_cell):
        self.cells = {}
        for cell, series in series_by_cell.items():
            t = np.asarray(series["t"], dtype=float)
            order = np.argsort(t)
            blh = np.asarray(series["blh"], dtype=float)[order]
            blh = np.where(np.isfinite(blh), blh, DEFAULT_BLH_M)
            self.cells[tuple(cell)] = (t[order], np.asarray(series["u"], dtype=float)[order],
                                       np.asarray(series["v"], dtype=float)[order], blh)

    @classmethod
    def for_visits(cls, session, cache_dir, latitude, longitude, seconds):
        latitude, longitude, seconds = map(np.asarray, (latitude, longitude, seconds))
        lat_c = np.floor(latitude / CELL_DEG) * CELL_DEG + CELL_DEG / 2
        lon_c = np.floor(longitude / CELL_DEG) * CELL_DEG + CELL_DEG / 2
        days = seconds // 86400
        keys = np.unique(np.column_stack([lat_c, lon_c]), axis=0)
        series = {}
        for number, (lat, lon) in enumerate(keys):
            inside = (lat_c == lat) & (lon_c == lon)
            first = date(1970, 1, 1) + timedelta(days=int(days[inside].min()) - 1)
            last = date(1970, 1, 1) + timedelta(days=int(days[inside].max()) + 1)
            series[(float(lat), float(lon))] = load_cell(session, cache_dir, (float(lat), float(lon)), first, last)
            if number % 20 == 19:
                log.info("időjárás: %d / %d cella", number + 1, len(keys))
        return cls(series)

    def lookup(self, latitude, longitude, seconds):
        latitude, longitude, seconds = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (latitude, longitude, seconds))
        latitude, longitude, seconds = np.broadcast_arrays(latitude, longitude, seconds)
        u, v, blh = (np.empty(latitude.shape) for _ in range(3))
        lat_c = np.floor(latitude / CELL_DEG) * CELL_DEG + CELL_DEG / 2
        lon_c = np.floor(longitude / CELL_DEG) * CELL_DEG + CELL_DEG / 2
        known = np.array(list(self.cells))
        for lat, lon in np.unique(np.column_stack([lat_c.ravel(), lon_c.ravel()]), axis=0):
            inside = (lat_c == lat) & (lon_c == lon)
            key = (float(lat), float(lon))
            if key not in self.cells:
                key = tuple(known[np.argmin(np.hypot(known[:, 0] - lat, known[:, 1] - lon))])
            t, cu, cv, cb = self.cells[key]
            u[inside] = np.interp(seconds[inside], t, cu)
            v[inside] = np.interp(seconds[inside], t, cv)
            blh[inside] = np.interp(seconds[inside], t, cb)
        return u, v, blh

    def to_json(self):
        return [{"cell": list(cell), "t": t.astype(int).tolist(), "u": u.round(3).tolist(), "v": v.round(3).tolist(),
                 "blh": b.round(1).tolist()} for cell, (t, u, v, b) in self.cells.items()]

    @classmethod
    def from_json(cls, rows):
        return cls({tuple(row["cell"]): row for row in rows})
