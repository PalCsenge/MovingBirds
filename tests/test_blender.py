import json
import subprocess
import sys

import numpy as np
import pytest

from movingbirds import cli
from movingbirds.blender import launcher


def test_background_command_runs_scene_script_with_cache(tmp_path):
    command = launcher.build_command("blender", tmp_path / "cache.json", True, ["--frames", 10])
    assert command[:2] == ["blender", "--background"]
    assert command[command.index("--python") + 1] == str(launcher.SCENE_SCRIPT)
    assert command[command.index("--python-exit-code") + 1] == "1"
    assert command[command.index("--") + 1:] == ["--cache", str((tmp_path / "cache.json").resolve()), "--frames", "10"]


def test_interactive_command_keeps_blender_open(tmp_path):
    assert "--background" not in launcher.build_command("blender", tmp_path / "cache.json", False)


def test_find_blender_prefers_explicit_path_then_environment(tmp_path, monkeypatch):
    explicit, from_env = tmp_path / "blender.exe", tmp_path / "env-blender.exe"
    explicit.write_text("")
    from_env.write_text("")
    monkeypatch.setenv("BLENDER_PATH", str(from_env))
    assert launcher.find_blender(str(explicit)) == explicit
    assert launcher.find_blender() == from_env


def test_find_blender_returns_none_when_nothing_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("BLENDER_PATH", str(tmp_path / "missing.exe"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    assert launcher.find_blender() is None


def test_cli_background_mode_requires_an_output_and_a_goal(capsys):
    assert cli.main(["blender", "--background"]) == 2
    assert "--render" in capsys.readouterr().err
    assert cli.main(["blender", "--background", "--still", "x.png"]) == 2
    assert "--goal" in capsys.readouterr().err


def test_cli_reports_missing_blender(tmp_path, monkeypatch, capsys):
    (tmp_path / "journey_cache.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(launcher, "find_blender", lambda explicit=None: None)
    assert cli.main(["blender", "--cache-dir", str(tmp_path)]) == 2
    assert "BLENDER_PATH" in capsys.readouterr().err


def synthetic_prediction_cache():
    route = [[48.0 - 0.6 * day, 19.0 - 0.3 * day] for day in range(6)]
    wide = [[48.0 - 0.5 * day, 19.0 + 0.2 * day] for day in range(6)]
    return {
        "MetaData": {
            "mode": "prediction",
            "time_window": {"start": "2017-01-01", "end": "2017-12-31"},
            "bounding_box": {"west": 16.3, "south": 43.65, "east": 21.7, "north": 48.35},
            "scene": {
                "origin": {"latitude": 46.0, "longitude": 19.0},
                "meters_per_unit": 1000.0,
                "extent": {"min": [-210.0, -260.0], "max": [210.0, 260.0]},
            },
            "terrain": None,
            "flyways": {"western": [], "eastern": [{"name": "Boszporusz", "latitude": 41.1, "longitude": 29.0}]},
        },
        "Prediction": {
            "train_years": [2015, 2016], "predict_year": 2017, "environment_year": 2016, "start_date": "2017-08-20", "days": 6,
            "tracks": [
                {"individual": "a", "medoid": 0, "members": [route, wide], "actual": [route[0], None, *wide[2:]]},
                {"individual": "b", "medoid": 1, "members": [wide, [[47.0, 19.5]] * 6], "actual": [None] * 6},
            ],
        },
    }
@pytest.mark.skipif(launcher.find_blender() is None, reason="nincs telepített Blender (BLENDER_PATH)")
def test_prediction_playback_builds_and_renders_headless(tmp_path):
    cache_path = tmp_path / "prediction_cache.json"
    cache_path.write_text(json.dumps(synthetic_prediction_cache()), encoding="utf-8")
    command = launcher.build_command(launcher.find_blender(), cache_path, True, [
        "--engine", "workbench", "--resolution", "160x90", "--show-actual", "--from", "2017-08-21",
        "--still", tmp_path / "last.png", "--save", tmp_path / "scene.blend",
    ])
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "jóslat: 2017" in result.stdout and "5 nap" in result.stdout
    assert (tmp_path / "last.png").exists()
    assert (tmp_path / "scene.blend").exists()


def synthetic_flight_cache():
    t = np.arange(31, dtype=float)
    birds = []
    for k in range(4):
        angle = k * np.pi / 2 - np.radians(20.0) * t
        birds.append(np.column_stack([30.0 * np.cos(angle) + 3.0 * t, 30.0 * np.sin(angle), 600.0 + 0.8 * t]))
    positions = np.stack(birds)
    return {
        "MetaData": {
            "mode": "flight",
            "time_window": {"start": "2017-08-27", "end": "2017-08-27"},
            "scene": {"origin": {"latitude": 46.0, "longitude": 6.0}, "meters_per_unit": 1.0,
                      "extent": {"min": [-20000.0, -20000.0], "max": [20000.0, 20000.0]}},
            "terrain": None,
            "sun": {"elevation_deg": 45.0, "azimuth_deg": 160.0},
            "flyways": {"western": [], "eastern": []},
        },
        "Flight": {"individual": "teszt", "date": "2017-08-27", "solar_hour": 11.0, "seconds": 30,
                   "visible": [1, 1, 0, 0], "positions": positions.round(2).tolist(),
                   "bank_deg": np.full((4, 31), -26.0).tolist()},
    }


@pytest.mark.skipif(launcher.find_blender() is None, reason="nincs telepített Blender (BLENDER_PATH)")
def test_flight_scene_builds_at_real_scale_and_renders_headless(tmp_path):
    cache_path = tmp_path / "flight_cache.json"
    cache_path.write_text(json.dumps(synthetic_flight_cache()), encoding="utf-8")
    command = launcher.build_command(launcher.find_blender(), cache_path, True, [
        "--engine", "workbench", "--resolution", "160x90", "--speed", "4", "--start", "2",
        "--still", tmp_path / "last.png", "--save", tmp_path / "flight.blend",
    ])
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "valós lépték" in result.stdout and "4 madár" in result.stdout
    assert (tmp_path / "last.png").exists() and (tmp_path / "flight.blend").exists()


ORIENTATION_CHECK = """
import math
import bpy
scene = bpy.context.scene
lowest, worst_bank, count = 1.0, 0.0, 0
for frame in range(scene.frame_start, scene.frame_end + 1, 4):
    scene.frame_set(frame)
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        if instance.is_instance and instance.parent and instance.parent.name == "MB_Flocks":
            matrix = instance.matrix_world
            up, forward = matrix.col[2].to_3d().normalized(), matrix.col[0].to_3d().normalized()
            lowest = min(lowest, up.z)
            side = forward.cross(up)
            worst_bank = max(worst_bank, abs(abs(math.degrees(math.asin(max(-1.0, min(1.0, side.z))))) - 26.0))
            count += 1
print(f"ORIENTATION {count} {lowest:.4f} {worst_bank:.2f}")
"""


@pytest.mark.skipif(launcher.find_blender() is None, reason="nincs telepített Blender (BLENDER_PATH)")
def test_flight_birds_stay_upright_in_every_direction(tmp_path):
    cache_path = tmp_path / "flight_cache.json"
    cache_path.write_text(json.dumps(synthetic_flight_cache()), encoding="utf-8")
    command = launcher.build_command(launcher.find_blender(), cache_path, True, [
        "--engine", "workbench", "--resolution", "160x90", "--save", tmp_path / "flight.blend",
    ])
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    check = subprocess.run([str(launcher.find_blender()), "--background", str(tmp_path / "flight.blend"),
                            "--python-expr", ORIENTATION_CHECK],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    line = next((row for row in check.stdout.splitlines() if row.startswith("ORIENTATION")), None)
    assert line, check.stdout[-3000:] + check.stderr[-3000:]
    _, count, lowest, worst_bank = line.split()
    assert int(count) > 100
    assert float(lowest) > 0.85
    assert float(worst_bank) < 3.0


FAKE_WORKER = """
import json
import sys


def emit(message):
    print(json.dumps(message), flush=True)


emit({"type": "ready", "start": [0.0, 0.0, 0.0], "birds": 5, "solar_hour": 11.0})
step, goal, birds = 0, None, 5


def place(k, s):
    return [20.0 * k, 0.0, 0.0] if s <= 2 * k else [20.0 * k + 10.0 * s, 0.0, 300.0 + s]


for line in sys.stdin:
    command = json.loads(line)
    if command["command"] == "quit":
        break
    if command["command"] == "layout":
        count = command["birds"]
        emit({"type": "layout", "birds": count, "seed": command["seed"], "positions": [[20.0 * k, 0.0, 0.0] for k in range(count)],
              "yaw": [90.0] * count})
    if command["command"] == "goal" and goal is None:
        goal, birds = command["goal"], command["birds"]
        emit({"type": "launched", "goal": goal, "birds": birds, "solar_hour": command["solar_hour"], "visible": [1] * birds,
              "positions": [[20.0 * k, 0.0, 0.0] for k in range(birds)], "yaw": [90.0] * birds, "first": 0,
              "sun": {"elevation_deg": 50.0, "azimuth_deg": 150.0}})
    if command["command"] == "clock" and goal is not None:
        while step < command["second"] + 5:
            seconds = range(step + 1, step + 6)
            emit({"type": "chunk", "first": step + 1, "bank": [[5.0] * 5 for _ in range(birds)],
                  "pose": [[int(2 * k < s < 40 + k) for s in seconds] for k in range(birds)],
                  "yaw": [[90.0] * 5 for _ in range(birds)],
                  "positions": [[place(k, s) for s in seconds] for k in range(birds)]})
            step += 5
            emit({"type": "status", "second": step, "distance_m": 3000.0 - 10.0 * step, "centre": [10.0 * step, 0.0],
                  "agl_m": 300.0 + step, "arrived": False, "thermals": 0, "guards": {},
                  "phases": {"ground": 0, "takeoff": 0, "air": birds, "landing": 0, "landed": 0}})
"""


def synthetic_journey_cache():
    cache = synthetic_flight_cache()
    cache["MetaData"]["mode"] = "journey"
    del cache["Flight"]
    cache["Journey"] = {"individual": "teszt", "date": "2017-08-27", "environment_year": 2016, "solar_hour": 11.0, "birds": 5,
                        "radius_m": 20000.0, "weather": None,
                        "start": {"latitude": 46.0, "longitude": 6.0, "x": 0.0, "y": 0.0},
                        "destination": {"latitude": 45.95, "longitude": 6.1, "x": 8000.0, "y": -6000.0}}
    return cache


JOURNEY_CHECK = """
import bpy
scene = bpy.context.scene


def instances():
    return [tuple(round(v, 1) for v in instance.matrix_world.translation)
            for instance in bpy.context.evaluated_depsgraph_get().object_instances
            if instance.is_instance and instance.parent and instance.parent.name == "MB_Flocks"]


scene.frame_set(1 + 24)
print("EARLY", sorted(point[:2] for point in instances()))
scene.frame_set(scene.frame_end)
points = instances()
samples = len(bpy.data.objects["MB_FlightSamples"].data.vertices)
path = len(bpy.data.objects["MB_JourneyPath"].data.vertices)
action = bpy.data.objects["MB_Camera"].animation_data.action
curves = list(action.fcurves) if hasattr(action, "fcurves") else [curve for layer in action.layers for strip in layer.strips
                                                                   for bag in strip.channelbags for curve in bag.fcurves]
keys = len(curves[0].keyframe_points)
goal = tuple(round(v) for v in bpy.data.objects["MB_Goal"].location)
print("JOURNEY", scene.frame_end, samples, path, keys, goal, bpy.data.objects["MB_Waiting"].hide_render, sorted(points))
standing = [tuple(round(v, 1) for v in instance.matrix_world.translation)[:2]
            for instance in bpy.context.evaluated_depsgraph_get().object_instances
            if instance.is_instance and instance.parent and instance.parent.name == "MB_Flocks" and "Standing" in instance.object.name]
print("LANDED", standing)
"""


@pytest.mark.skipif(launcher.find_blender() is None, reason="nincs telepített Blender (BLENDER_PATH)")
def test_journey_scene_streams_the_flock_from_the_worker_and_keeps_it_for_rendering(tmp_path):
    cache_path = tmp_path / "journey_cache.json"
    cache_path.write_text(json.dumps(synthetic_journey_cache()), encoding="utf-8")
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER, encoding="utf-8")
    command = launcher.build_command(launcher.find_blender(), cache_path, True, [
        "--engine", "workbench", "--resolution", "160x90", "--worker", json.dumps([sys.executable, str(worker)]),
        "--journey-goal", "3000", "0", "--journey-seconds", "40", "--still", tmp_path / "last.png", "--save", tmp_path / "journey.blend",
    ])
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "vándorlás: 40 mp, 5 gólya" in result.stdout
    assert (tmp_path / "last.png").exists() and (tmp_path / "journey.blend").exists()
    check = subprocess.run([str(launcher.find_blender()), "--background", str(tmp_path / "journey.blend"), "--python-expr", JOURNEY_CHECK],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    line = next((row for row in check.stdout.splitlines() if row.startswith("JOURNEY")), None)
    assert line, check.stdout[-3000:] + check.stderr[-3000:]
    frame_end, samples, path, keys, *rest = line.split(" ", 5)[1:]
    assert int(frame_end) == 1 + 40 * 24 and int(samples) == 41 * 5 and int(path) == 9 and int(keys) == 41
    assert "(3000, 0, 0) True" in line
    for k in range(1, 5):
        assert f"({20.0 * k + 400.0}, 0.0, 340.0)" in line
    landed = next(row for row in check.stdout.splitlines() if row.startswith("LANDED"))
    assert landed == "LANDED [(400.0, 0.0)]"
    early = next(row for row in check.stdout.splitlines() if row.startswith("EARLY"))
    assert early == "EARLY [(10.0, 0.0), (20.0, 0.0), (40.0, 0.0), (60.0, 0.0), (80.0, 0.0)]"


def test_cli_journey_starts_blender_with_the_simulation_worker(tmp_path, monkeypatch):
    (tmp_path / "journey_cache.json").write_text("{}", encoding="utf-8")
    captured = {}
    monkeypatch.setattr(launcher, "find_blender", lambda explicit=None: tmp_path / "blender.exe")
    monkeypatch.setattr(launcher, "run", lambda command: captured.setdefault("command", command) and 0)
    assert cli.main(["blender", "--goal", "100", "200", "--camera", "flock", "--cache-dir", str(tmp_path)]) == 0
    command = captured["command"]
    worker = json.loads(command[command.index("--worker") + 1])
    assert worker[1:4] == ["-m", "movingbirds", "journey-worker"] and worker[-1] == str(tmp_path.resolve())
    assert command[command.index("--journey-goal") + 1:command.index("--journey-goal") + 3] == ["100.0", "200.0"]
    assert command[command.index("--journey-camera") + 1] == "FLOCK"
    assert "--speed" not in command and command[command.index("--worker-cwd") + 1] == str(cli.PROJECT_ROOT)


def test_cli_journey_needs_the_prepared_scene(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "find_blender", lambda explicit=None: tmp_path / "blender.exe")
    assert cli.main(["blender", "--cache-dir", str(tmp_path)]) == 2
    assert "python -m movingbirds journey" in capsys.readouterr().err
    assert cli.main(["journey", "--birds", "2", "--cache-dir", str(tmp_path)]) == 2
    assert "--birds 4–80" in capsys.readouterr().err
    assert cli.main(["journey", "--time", "20:00", "--cache-dir", str(tmp_path)]) == 2
    assert "07:00" in capsys.readouterr().err
