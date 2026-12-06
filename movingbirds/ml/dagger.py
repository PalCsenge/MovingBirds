import logging
import time
from pathlib import Path

import numpy as np

from movingbirds.ml import evaluate, geo
from movingbirds.ml.weather import WeatherTable

log = logging.getLogger(__name__)

STARTS = 120
HORIZON_S = 120
TEMPERATURE = {"turn": 0.25, "vz": 1.0, "dspeed": 1.0}
LOOKAHEAD_S = 5
GAIN = 0.25
CLIMB_TAU_S = 8.0
ALONG_TAU_S = 8.0
DEAD_ZONE_M = (30.0, 100.0)
DEAD_ZONE_DZ_M = (15.0, 45.0)
MAX_FIX = {"turn": 12.0, "vz": 0.6, "dspeed": 1.0}
MAX_OFFSET_M = 300.0
MAX_DZ_M = 150.0
WEIGHT = 2.0


class Recorder:
    def __init__(self, policy):
        self.policy, self.X = policy, None

    def advance_noise(self, noise, rng):
        return self.policy.advance_noise(noise, rng)

    def act(self, X, noise, temperature=None):
        self.X = X
        return self.policy.act(X, noise, temperature)


def _desired_heading(x, y, tx, ty, drift_x, drift_y):
    return geo.compass_heading((tx - x) / LOOKAHEAD_S - drift_x, (ty - y) / LOOKAHEAD_S - drift_y)


def corrected_targets(sim, real, drift):
    dx, dy = drift
    wanted_sim = _desired_heading(sim["x"], sim["y"], real["tx"], real["ty"], dx, dy)
    wanted_real = _desired_heading(real["x"], real["y"], real["tx"], real["ty"], dx, dy)
    correction = geo.wrap_deg(wanted_sim - sim["heading"]) - geo.wrap_deg(wanted_real - real["heading"])
    forward = np.sin(np.radians(sim["heading"])), np.cos(np.radians(sim["heading"]))
    along = (real["x"] - sim["x"]) * forward[0] + (real["y"] - sim["y"]) * forward[1]
    offset = np.hypot(real["x"] - sim["x"], real["y"] - sim["y"])
    dz = real["z"] - sim["z"]
    near, full = DEAD_ZONE_M
    ramp = np.clip((offset - near) / (full - near), 0.0, 1.0)
    near_z, full_z = DEAD_ZONE_DZ_M
    ramp_z = np.clip((np.abs(dz) - near_z) / (full_z - near_z), 0.0, 1.0)
    fix = {
        "turn": ramp * GAIN * geo.wrap_deg(correction),
        "vz": ramp_z * GAIN * dz / CLIMB_TAU_S,
        "dspeed": ramp * GAIN * ((real["speed"] - sim["speed"]) + along / ALONG_TAU_S),
    }
    return {name: real[f"{name}_next"] + np.clip(fix[name], -MAX_FIX[name], MAX_FIX[name]) for name in fix}


def rollout(bundle, b, observations, dem, weather, start, temperature, rng, horizon=HORIZON_S):
    recorder = Recorder(bundle["policy"])
    setup = evaluate.start_flock({**bundle, "policy": recorder}, b, observations, dem, weather, start, temperature, rng)
    if setup is None:
        return None
    flock, real, seconds, projection, _, _ = setup
    t0 = start[0]
    columns = list(range(t0, t0 + seconds + 1))
    rx, ry = projection.to_xy(real["latitude"][columns].to_numpy(), real["longitude"][columns].to_numpy())
    track = {name: real[name][columns].to_numpy() for name in ("altitude_m", "heading", "speed", "turn_next", "vz_next", "dspeed_next")}
    k = flock.env.drift_factor
    rows, targets = [], {"turn": [], "vz": [], "dspeed": []}
    for s in range(min(horizon, seconds - LOOKAHEAD_S)):
        sim = {"x": flock.x.copy(), "y": flock.y.copy(), "z": flock.z.copy(), "heading": flock.heading.copy(), "speed": flock.speed.copy()}
        _, _, u, v, _ = flock.weather_at(sim["x"], sim["y"])
        recorder.X = None
        flock.step()
        if recorder.X is None or len(recorder.X) != flock.n:
            continue
        here = {"x": rx[:, s], "y": ry[:, s], "z": track["altitude_m"][:, s], "heading": track["heading"][:, s],
                "speed": track["speed"][:, s], "tx": rx[:, s + LOOKAHEAD_S], "ty": ry[:, s + LOOKAHEAD_S],
                **{name: track[name][:, s] for name in ("turn_next", "vz_next", "dspeed_next")}}
        labels = corrected_targets(sim, here, (k * u, k * v))
        ok = (np.hypot(here["x"] - sim["x"], here["y"] - sim["y"]) < MAX_OFFSET_M) & (np.abs(here["z"] - sim["z"]) < MAX_DZ_M)
        ok &= np.isfinite(here["tx"]) & np.isfinite(here["ty"])
        for values in labels.values():
            ok &= np.isfinite(values)
        if ok.any():
            rows.append(recorder.X[ok])
            for name, values in labels.items():
                targets[name].append(values[ok].astype(np.float32))
    if not rows:
        return None
    return np.vstack(rows), {name: np.concatenate(values) for name, values in targets.items()}


def collect(bundle, b, observations, dem, days, session, cache_dir, rng, starts=STARTS, horizon=HORIZON_S, temperature=TEMPERATURE):
    started = time.time()
    weather = WeatherTable.for_visits(session, Path(cache_dir), b["latitude"].to_numpy(), b["longitude"].to_numpy(), b["t"].to_numpy())
    chosen = evaluate.flock_starts(b, days, starts, rng)
    rows, targets, used = [], {"turn": [], "vz": [], "dspeed": []}, 0
    for i, start in enumerate(chosen):
        result = rollout(bundle, b, observations, dem, weather, start, temperature, np.random.default_rng(int(rng.integers(1 << 31))), horizon)
        if result is None:
            continue
        used += 1
        rows.append(result[0])
        for name in targets:
            targets[name].append(result[1][name])
        if (i + 1) % 20 == 0:
            log.info("javító repülések: %d / %d (%d sor)", i + 1, len(chosen), sum(len(r) for r in rows))
    X = np.vstack(rows)
    targets = {name: np.concatenate(values) for name, values in targets.items()}
    summary = {"flocks": used, "rows": int(len(X)), "horizon_s": horizon, "temperature": temperature, "weight": WEIGHT,
               "seconds": round(time.time() - started)}
    return X, targets, summary
