import io
import json
import queue

import numpy as np
import pytest

from movingbirds import config, terrain
from movingbirds.cache import write_json
from movingbirds.ml import flock_train, journey
from movingbirds.models import BoundingBox
from tests.ml_fakes import FlatDem, SteerToGoal, flight_stats


@pytest.fixture
def scene(tmp_path, monkeypatch):
    box = journey.scene_box(43.0, 0.0, 6000.0)
    grid = terrain.TerrainGrid(BoundingBox(box.west, box.south, box.east, box.north), np.full((64, 64), 300.0, dtype=np.float32), "sík")
    terrain.write_geotiff(tmp_path / "flat.tif", grid)
    series = {"t": [1408838400 + 3600 * h for h in range(72)], "u": [3.0] * 72, "v": [0.0] * 72, "blh": [1200.0] * 72}
    write_json(tmp_path / config.JOURNEY_CACHE_FILE, {
        "MetaData": {"mode": "journey", "terrain": {"file": "flat.tif", "shape": [64, 64], "max_elevation_m": 300.0},
                     "scene": {"origin": {"latitude": 43.0, "longitude": 0.0}, "meters_per_unit": 1.0,
                               "extent": {"min": [-6000.0, -6000.0], "max": [6000.0, 6000.0]}}},
        "Journey": {"date": "2014-08-24", "solar_hour": 11.0, "birds": 6, "radius_m": 6000.0,
                    "start": {"latitude": 43.0, "longitude": 0.0, "x": 0.0, "y": 0.0}, "destination": None,
                    "weather": [{"cell": [43.5, 0.5], **series}]},
    })
    bundle = {"policy": SteerToGoal(), "drift_factor": 0.5, "flight": flight_stats()}
    monkeypatch.setattr(flock_train, "load", lambda cache_dir: bundle)
    monkeypatch.setattr(journey.dem_module, "TileDem", lambda session, cache_dir: FlatDem())
    return tmp_path


class IdleInbox:
    def __init__(self, commands):
        self.commands = list(commands)

    def get(self, timeout=None):
        if timeout == 0.0:
            raise queue.Empty
        return self.commands.pop(0) if self.commands else {"command": "quit"}


def run_worker(cache_dir, commands):
    out = io.StringIO()
    worker = journey.JourneyWorker(cache_dir, out=out, session=object())
    assert worker.run(IdleInbox(commands)) == 0
    return [json.loads(line) for line in out.getvalue().splitlines()], worker


def test_layout_is_on_the_ground_into_the_wind_and_repeatable(scene):
    messages, _ = run_worker(scene, [{"command": "layout", "birds": 12, "seed": 3}, {"command": "layout", "birds": 12, "seed": 3}])
    assert messages[0]["type"] == "ready" and messages[0]["start"][2] == pytest.approx(300.0)
    first, second = messages[1], messages[2]
    assert first == second and first["type"] == "layout"
    positions = np.array(first["positions"])
    assert positions.shape == (12, 3) and np.allclose(positions[:, 2], 300.0)
    assert np.hypot(positions[:, 0], positions[:, 1]).max() <= journey.LAYOUT_RADIUS_M + 1e-6
    yaw = np.array(first["yaw"])
    assert abs(np.median(((yaw - 270.0) + 180.0) % 360.0 - 180.0)) < 20.0


def test_goal_launches_and_chunks_follow_the_clock(scene):
    messages, worker = run_worker(scene, [
        {"command": "goal", "goal": [3000.0, 0.0], "birds": 6, "solar_hour": 11.0, "seed": 0},
        {"command": "clock", "second": 12.0, "lead": 0.0},
    ])
    kinds = [m["type"] for m in messages]
    assert kinds[:2] == ["ready", "launched"]
    launched = messages[1]
    assert launched["birds"] == 6 and len(launched["positions"]) == 6 and len(launched["visible"]) == 6
    assert 0 <= launched["first"] < 6 and set(launched["sun"]) == {"elevation_deg", "azimuth_deg"}
    chunks = [m for m in messages if m["type"] == "chunk"]
    assert [c["first"] for c in chunks] == [1, 6, 11]
    chunk = chunks[0]
    assert np.array(chunk["positions"]).shape == (6, journey.CHUNK_S, 3)
    assert np.array(chunk["bank"]).shape == np.array(chunk["pose"]).shape == np.array(chunk["yaw"]).shape == (6, journey.CHUNK_S)
    status = [m for m in messages if m["type"] == "status"][-1]
    assert status["second"] == 15 and set(status["phases"]) >= {"ground", "takeoff", "air", "landing"}
    pose = np.array([c["pose"] for c in chunks]).transpose(1, 0, 2).reshape(6, -1)
    assert pose[launched["first"], 0] == 1


def test_flock_arrives_lands_and_reports_it(scene):
    messages, worker = run_worker(scene, [
        {"command": "goal", "goal": [2000.0, 500.0], "birds": 5, "solar_hour": 12.0, "seed": 1},
        {"command": "clock", "second": 1800.0, "lead": 0.0},
    ])
    arrived = [m for m in messages if m["type"] == "arrived"]
    assert len(arrived) == 1
    last = [m for m in messages if m["type"] == "chunk"][-1]
    assert np.array(last["pose"])[:, -1].tolist() == [0] * 5
    final = np.array(last["positions"])[:, -1]
    assert np.hypot(final[:, 0] - 2000.0, final[:, 1] - 500.0).max() < 80.0
    assert np.allclose(final[:, 2], 300.0, atol=0.5)


def test_prepare_writes_a_scene_the_blender_script_can_read(tmp_path, monkeypatch):
    from datetime import date
    from types import SimpleNamespace

    from movingbirds.blender import scene as blender_scene

    def fake_terrain(session, box, cache_dir, resolution):
        grid = terrain.TerrainGrid(box, np.full((32, 48), 250.0, dtype=np.float32), "teszt")
        path = cache_dir / "terrain_test.tif"
        terrain.write_geotiff(path, grid)
        return grid, path

    hours = [int(np.datetime64("2014-08-25T00:00", "s").astype(int)) + 3600 * h for h in range(72)]
    monkeypatch.setattr(journey.terrain, "load_or_fetch", fake_terrain)
    monkeypatch.setattr(journey, "load_cell", lambda session, cache_dir, cell, first, last: {
        "t": hours, "u": [2.0] * 72, "v": [-1.0] * 72, "blh": [1100.0] * 72})
    monkeypatch.setattr(journey.dem_module, "TileDem", lambda session, cache_dir: FlatDem())
    monkeypatch.setattr(flock_train, "load", lambda cache_dir: {"policy": SteerToGoal(), "drift_factor": 0.57, "flight": flight_stats()})
    cache = journey.prepare(tmp_path, date(2014, 8, 26), 11.0, 12, 10000.0, 42.644, 2.582, session=object())
    stored = json.loads((tmp_path / config.JOURNEY_CACHE_FILE).read_text(encoding="utf-8"))
    assert stored == json.loads(json.dumps(cache))
    meta, info = stored["MetaData"], stored["Journey"]
    scale = blender_scene.SceneScale(meta, SimpleNamespace(vertical_exaggeration=1.0, bird_size=None))
    assert scale.contains(0.0, 0.0) and scale.width == pytest.approx(20000.0, rel=0.01)
    assert (tmp_path / meta["terrain"]["file"]).exists() and meta["terrain"]["shape"] == [32, 48]
    assert info["start"] == {"latitude": 42.644, "longitude": 2.582, "x": 0.0, "y": 0.0} and info["destination"] is None
    assert info["weather_at_start"] == {"wind_u": 2.0, "wind_v": -1.0, "blh_m": 1100}
    assert 40 < meta["sun"]["elevation_deg"] < 65 and 100 < meta["sun"]["azimuth_deg"] < 180
    text = "\n".join(journey.describe(stored))
    assert "2014-08-26" in text and "11:00" in text and "Gólyák: 12" in text


def test_new_goal_in_flight_and_reset(scene):
    messages, worker = run_worker(scene, [
        {"command": "goal", "goal": [4000.0, 0.0], "birds": 4, "solar_hour": 11.0, "seed": 0},
        {"command": "clock", "second": 30.0, "lead": 0.0},
        {"command": "goal", "goal": [-4000.0, 0.0]},
        {"command": "clock", "second": 60.0, "lead": 0.0},
        {"command": "reset"},
    ])
    assert "goal" in [m["type"] for m in messages]
    assert worker.flock is None and not worker.launched
