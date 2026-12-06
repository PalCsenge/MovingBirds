import json
import logging
import queue
import sys
import threading
from datetime import date
from pathlib import Path

import numpy as np

from movingbirds import config, terrain
from movingbirds.cache import read_json, write_json
from movingbirds.ml import dem as dem_module
from movingbirds.ml import flock_train, geo, simulate
from movingbirds.ml.weather import WeatherTable, cell_of, load_cell
from movingbirds.models import BoundingBox
from movingbirds.net import create_session

log = logging.getLogger(__name__)

DEFAULT_LATITUDE, DEFAULT_LONGITUDE = 42.644, 2.582
DEFAULT_DATE = date(2014, 8, 26)
DEFAULT_SOLAR_HOUR = 11.0
DEFAULT_BIRDS = 30
BIRDS_RANGE = (4, 80)
DEFAULT_RADIUS_M = 25000.0
MODEL_MARGIN_M = 4000.0
CHUNK_S = 5
MAX_SECONDS = 4 * 3600
LAYOUT_RADIUS_M = 25.0
LAYOUT_SPACING_M = 2.0


def scene_box(latitude, longitude, radius_m):
    k = np.radians(1.0) * geo.EARTH_RADIUS_M
    dlat, dlon = radius_m / k, radius_m / (k * np.cos(np.radians(latitude)))
    return BoundingBox(west=round(longitude - dlon, 5), south=round(latitude - dlat, 5),
                       east=round(longitude + dlon, 5), north=round(latitude + dlat, 5))


def prepare(cache_dir, day=None, solar_hour=DEFAULT_SOLAR_HOUR, birds=DEFAULT_BIRDS, radius_m=DEFAULT_RADIUS_M,
            latitude=None, longitude=None, terrain_resolution=1024, session=None):
    cache_dir = Path(cache_dir)
    session = session or create_session()
    bundle = flock_train.load(cache_dir)
    latitude = DEFAULT_LATITUDE if latitude is None else float(latitude)
    longitude = DEFAULT_LONGITUDE if longitude is None else float(longitude)
    day = day or DEFAULT_DATE
    box = scene_box(latitude, longitude, radius_m)
    grid, path = terrain.load_or_fetch(session, box, cache_dir, terrain_resolution)
    projection = geo.LocalProjection(latitude, longitude)
    x0, y0 = projection.to_xy(box.south, box.west)
    x1, y1 = projection.to_xy(box.north, box.east)
    model_box = scene_box(latitude, longitude, radius_m + MODEL_MARGIN_M)
    dem = dem_module.TileDem(session, cache_dir)
    lat_grid, lon_grid = np.meshgrid(np.linspace(model_box.south, model_box.north, 40), np.linspace(model_box.west, model_box.east, 40))
    dem.prefetch(lat_grid.ravel(), lon_grid.ravel())
    cell = cell_of(latitude, longitude)
    series = load_cell(session, cache_dir, cell, date.fromordinal(day.toordinal() - 1), date.fromordinal(day.toordinal() + 1))
    weather = WeatherTable({cell: series})
    start_utc = geo.solar_to_utc(day, solar_hour, longitude).timestamp()
    u, v, blh = weather.lookup(latitude, longitude, start_utc)
    ground = float(grid.sample(latitude, longitude) or 0.0)
    cache = {
        "MetaData": {
            "mode": "journey",
            "time_window": {"start": day.isoformat(), "end": day.isoformat()},
            "scene": {"origin": {"latitude": latitude, "longitude": longitude}, "meters_per_unit": 1.0,
                      "extent": {"min": [round(float(x0), 1), round(float(y0), 1)], "max": [round(float(x1), 1), round(float(y1), 1)]}},
            "terrain": {"file": path.name, "shape": list(grid.heights.shape), "max_elevation_m": float(grid.heights.max()),
                        "source": grid.source},
            "sun": geo.sun_position(day, solar_hour, latitude, longitude),
            "flyways": {"western": [], "eastern": []},
        },
        "Journey": {
            "individual": None, "date": day.isoformat(), "environment_year": day.year, "solar_hour": solar_hour, "birds": birds,
            "radius_m": radius_m, "ground_m": round(ground, 1),
            "start": {"latitude": latitude, "longitude": longitude, "x": 0.0, "y": 0.0},
            "destination": None,
            "weather": weather.to_json(),
            "weather_at_start": {"wind_u": round(float(u[0]), 2), "wind_v": round(float(v[0]), 2), "blh_m": round(float(blh[0]))},
            "model": {"file": flock_train.MODEL_FILE, "temperature": bundle["policy"].temperature,
                      "drift_factor": round(bundle["drift_factor"], 3)},
        },
    }
    write_json(cache_dir / config.JOURNEY_CACHE_FILE, cache)
    return cache


def describe(cache):
    meta, info = cache["MetaData"], cache["Journey"]
    weather = info["weather_at_start"]
    wind = np.hypot(weather["wind_u"], weather["wind_v"])
    direction = geo.compass_heading(-weather["wind_u"], -weather["wind_v"])
    extent = meta["scene"]["extent"]
    return [
        f"Pihenőhely: {info['start']['latitude']:.4f}° É, {info['start']['longitude']:.4f}° K, a talaj {info['ground_m']:.0f} m-en",
        f"Nap: {info['date']}, indulás {int(info['solar_hour']):02d}:{int(round(info['solar_hour'] % 1 * 60)):02d} helyi napidő, "
        f"a nap {meta['sun']['elevation_deg']:.0f}° magasan",
        f"Időjárás (ERA5): szél {wind:.1f} m/s {direction:.0f}° felől, határréteg {weather['blh_m']} m",
        f"Domborzat: {(extent['max'][0] - extent['min'][0]) / 1000:.0f} × {(extent['max'][1] - extent['min'][1]) / 1000:.0f} km, "
        f"{meta['terrain']['shape'][1]} × {meta['terrain']['shape'][0]} pont, legmagasabb {meta['terrain']['max_elevation_m']:.0f} m "
        f"({meta['terrain']['source']})",
        f"Gólyák: {info['birds']}",
    ]


def ground_layout(count, seed, start, wind):
    rng = np.random.default_rng(seed)
    points = []
    while len(points) < count:
        radius, angle = LAYOUT_RADIUS_M * np.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * np.pi)
        candidate = (start[0] + radius * np.cos(angle), start[1] + radius * np.sin(angle))
        if all(np.hypot(candidate[0] - p[0], candidate[1] - p[1]) >= LAYOUT_SPACING_M for p in points) or rng.uniform() < 0.01:
            points.append(candidate)
    points = np.array(points)
    if np.hypot(*wind) > 2.0:
        yaw = geo.compass_heading(-wind[0], -wind[1]) + rng.normal(0.0, 25.0, count)
    else:
        yaw = rng.uniform(0.0, 360.0, count)
    return points, yaw % 360.0


class JourneyWorker:
    def __init__(self, cache_dir, out=None, session=None):
        self.cache_dir = Path(cache_dir)
        self.out = out or sys.stdout
        cache = read_json(self.cache_dir / config.JOURNEY_CACHE_FILE)
        if cache is None:
            raise ValueError("Nincs vándorlási jelenet – futtasd előbb: python -m movingbirds journey")
        self.meta, self.info = cache["MetaData"], cache["Journey"]
        self.bundle = flock_train.load(self.cache_dir)
        grid = terrain.read_geotiff(self.cache_dir / self.meta["terrain"]["file"], "jelenet")
        self.projection = geo.LocalProjection(self.info["start"]["latitude"], self.info["start"]["longitude"])
        self.grid = grid
        self.weather = WeatherTable.from_json(self.info["weather"])
        self.dem = dem_module.TileDem(session or create_session(), self.cache_dir)
        self.start = np.array([self.info["start"]["x"], self.info["start"]["y"]])
        self.flock = None
        self.reset()

    def ground(self, x, y):
        lat, lon = self.projection.to_latlon(x, y)
        heights = self.grid.sample_many(lat, lon)
        return np.where(np.isfinite(heights), heights, 0.0)

    def weather_at(self, lat, lon, t):
        return self.weather.lookup(lat, lon, np.full(np.shape(lat), t))

    def environment(self, solar_hour):
        day = date.fromisoformat(self.info["date"])
        start_utc = geo.solar_to_utc(day, solar_hour, self.info["start"]["longitude"]).timestamp()
        extent = self.meta["scene"]["extent"]
        return simulate.Environment(projection=self.projection, dem=self.dem, ground=self.ground, weather=self.weather_at,
                                    drift_factor=self.bundle["drift_factor"], start_utc=start_utc,
                                    extent=tuple(extent["min"]) + tuple(extent["max"]))

    def wind_at_start(self, solar_hour):
        env = self.environment(solar_hour)
        u, v, _ = env.weather(np.array([self.info["start"]["latitude"]]), np.array([self.info["start"]["longitude"]]), env.start_utc)
        return float(u[0]), float(v[0])

    def emit(self, message):
        self.out.write(json.dumps(message, separators=(",", ":")) + "\n")
        self.out.flush()

    def reset(self):
        self.flock, self.launched, self.computed, self.target, self.finished = None, False, 0, 0, False
        self.flown = False

    def layout(self, count, seed, solar_hour=None):
        points, yaw = ground_layout(count, seed, self.start, self.wind_at_start(solar_hour or self.info["solar_hour"]))
        z = self.ground(points[:, 0], points[:, 1])
        return np.column_stack([points, z]), yaw

    def visible_count(self, count):
        typical = self.bundle["flight"].get("tagged_neighbours_p90", 12)
        return int(min(count, max(4, round(typical) + 1)))

    def launch(self, command):
        count = int(np.clip(command.get("birds", self.info["birds"]), *BIRDS_RANGE))
        solar_hour = float(command.get("solar_hour", self.info["solar_hour"]))
        seed = int(command.get("seed", 0))
        positions, yaw = self.layout(count, seed, solar_hour)
        rng = np.random.default_rng(seed + 1)
        visible = np.zeros(count, dtype=bool)
        visible[rng.choice(count, self.visible_count(count), replace=False)] = True
        thermals = simulate.ThermalField(self._thermal_settings(), rng)
        policy = self.bundle["policy"]
        self.flock = simulate.Flock(policy, self.environment(solar_hour), thermals, count, rng, visible=visible,
                                    glide_sink=self.bundle["flight"].get("glide_vz_ms", simulate.GLIDE_SINK_MS))
        self.flock.place_ground(positions[:, 0], positions[:, 1], yaw)
        self.flock.set_goal(command["goal"], depart_now=True)
        self.launched, self.computed, self.target, self.finished, self.flown = True, 0, 0, False, False
        day = date.fromisoformat(self.info["date"])
        first = int(np.argmin(self.flock.depart))
        self.emit({"type": "launched", "goal": list(map(float, command["goal"])), "birds": count, "solar_hour": solar_hour,
                   "visible": visible.astype(int).tolist(), "positions": np.round(positions, 2).tolist(),
                   "yaw": np.round(yaw, 1).tolist(), "first": first,
                   "sun": geo.sun_position(day, solar_hour, self.info["start"]["latitude"], self.info["start"]["longitude"])})

    def _thermal_settings(self):
        from movingbirds.ml.evaluate import thermal_settings

        return thermal_settings(self.bundle)

    def handle(self, command):
        kind = command.get("command")
        if kind == "layout":
            count = int(np.clip(command.get("birds", self.info["birds"]), *BIRDS_RANGE))
            positions, yaw = self.layout(count, int(command.get("seed", 0)))
            self.emit({"type": "layout", "birds": count, "seed": int(command.get("seed", 0)),
                       "positions": np.round(positions, 2).tolist(), "yaw": np.round(yaw, 1).tolist()})
        elif kind == "goal":
            if not self.launched:
                self.launch(command)
            else:
                self.flock.set_goal(command["goal"])
                self.finished = False
                self.emit({"type": "goal", "goal": list(map(float, command["goal"]))})
        elif kind == "clock":
            self.target = max(self.target, float(command.get("second", 0.0)) + float(command.get("lead", 0.0)))
        elif kind == "reset":
            self.reset()
        elif kind == "quit":
            return False
        return True

    def simulate_chunk(self):
        flock = self.flock
        positions, bank, pose, yaw = [], [], [], []
        for _ in range(CHUNK_S):
            b, p = flock.step()
            positions.append(np.column_stack([flock.x, flock.y, flock.z]))
            bank.append(b)
            pose.append(p)
            yaw.append(flock.heading.copy())
        first = self.computed + 1
        self.computed += CHUNK_S
        phases = flock.phases()
        self.flown = self.flown or (phases["takeoff"] + phases["air"] + phases["landing"]) > 0
        self.emit({"type": "chunk", "first": first,
                   "positions": np.round(np.stack(positions, axis=1), 2).tolist(),
                   "bank": np.round(np.stack(bank, axis=1), 1).tolist(),
                   "pose": np.stack(pose, axis=1).astype(int).tolist(),
                   "yaw": np.round(np.stack(yaw, axis=1), 1).tolist()})
        centre = flock.centre()
        arrived = self.flown and phases["landed"] == flock.n
        self.emit({"type": "status", "second": self.computed, "distance_m": round(float(np.hypot(*(flock.goal - centre))), 1),
                   "centre": np.round(centre, 1).tolist(), "agl_m": round(flock.agl(), 1), "arrived": bool(arrived),
                   "thermals": flock.thermals.known_count, "guards": flock.guards.shares(),
                   "phases": {**phases, "ground": phases["ground"] + phases["landed"]}})
        if arrived:
            self.finished = True
            self.emit({"type": "arrived", "second": self.computed})
        elif self.computed >= MAX_SECONDS:
            self.finished = True
            self.emit({"type": "timeout", "second": self.computed})

    def run(self, commands):
        self.emit({"type": "ready", "start": [float(self.start[0]), float(self.start[1]), float(self.ground(self.start[:1], self.start[1:])[0])],
                   "birds": self.info["birds"], "solar_hour": self.info["solar_hour"]})
        while True:
            busy = self.launched and not self.finished and self.computed < self.target
            try:
                command = commands.get(timeout=0.0 if busy else 0.5)
            except queue.Empty:
                command = None
            if command is not None:
                if command.get("command") == "eof" or not self.handle(command):
                    return 0
                continue
            if busy:
                try:
                    self.simulate_chunk()
                except Exception as error:
                    log.exception("szimulációs hiba")
                    self.emit({"type": "error", "message": str(error)})
                    self.finished = True


def read_commands(stream, commands):
    for line in stream:
        line = line.strip()
        if not line:
            continue
        try:
            commands.put(json.loads(line))
        except json.JSONDecodeError:
            log.warning("érvénytelen parancs: %s", line[:200])
    commands.put({"command": "eof"})


def serve(cache_dir):
    logging.getLogger().handlers.clear()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(message)s")
    try:
        worker = JourneyWorker(cache_dir)
    except ValueError as error:
        print(json.dumps({"type": "error", "message": str(error)}), flush=True)
        return 2
    commands = queue.Queue()
    threading.Thread(target=read_commands, args=(sys.stdin, commands), daemon=True).start()
    return worker.run(commands)
