import logging
from pathlib import Path

import numpy as np
import pandas as pd

from movingbirds.ml import flock_data, geo, simulate
from movingbirds.ml.weather import WeatherTable

log = logging.getLogger(__name__)

START_OFFSET_S = 14
MIN_BIRDS = 4
CLUSTER_M = 1000.0
MAX_SECONDS = 284
MIN_SECONDS = 90
SELECTION_RUNS = 40
HOLDOUT_RUNS = 40
HILLY_SLOPE = np.tan(np.radians(5.0))
HILLY_GROUND_M = 800.0
METRICS = ("nn_m", "spread_m", "polarisation", "circling", "climb_circling", "vz_gliding", "speed", "turn_rate",
           "reversals_per_min", "progress_ms")
SCORED = ("nn_m", "spread_m", "polarisation", "circling", "turn_rate", "reversals_per_min", "speed", "progress_ms")
SCORED_VERTICAL = {"climb_circling": 0.5, "vz_gliding": 0.5}


def _clusters(x, y):
    n = len(x)
    label = -np.ones(n, dtype=int)
    current = 0
    for i in range(n):
        if label[i] >= 0:
            continue
        stack, label[i] = [i], current
        while stack:
            j = stack.pop()
            near = np.flatnonzero((label < 0) & (np.hypot(x - x[j], y - y[j]) < CLUSTER_M))
            label[near] = current
            stack.extend(near.tolist())
        current += 1
    return label


def flock_starts(b, days, count, rng):
    sub = b[b["day"].isin(days)]
    slot_start = sub.groupby("burst")["t"].transform("first")
    candidates = sub[(sub["t"] == slot_start + START_OFFSET_S) & (sub["speed"] >= flock_data.FLYING_SPEED_MS) & (sub["agl"] > 30)]
    starts = []
    for t0, moment in candidates.groupby("t"):
        if len(moment) < MIN_BIRDS:
            continue
        projection = geo.LocalProjection(moment["latitude"].mean(), moment["longitude"].mean())
        x, y = projection.to_xy(moment["latitude"], moment["longitude"])
        labels = _clusters(np.asarray(x), np.asarray(y))
        for label in np.unique(labels):
            members = moment[labels == label]
            if len(members) >= MIN_BIRDS:
                starts.append((int(t0), members["burst"].tolist()))
    if len(starts) > count:
        starts = [starts[i] for i in sorted(rng.choice(len(starts), count, replace=False))]
    return starts


def real_window(b, bursts, t0):
    rows = b[b["burst"].isin(bursts) & (b["t"] >= t0 - 10)]
    end = rows.groupby("burst")["t"].max().min()
    seconds = int(min(end - t0, MAX_SECONDS))
    if seconds < MIN_SECONDS:
        return None
    rows = rows[rows["t"] <= t0 + seconds]
    pivot = {column: rows.pivot(index="burst", columns="t", values=column).reindex(bursts)
             for column in ("latitude", "longitude", "altitude_m", "speed", "heading", "vz", "turn", "ground_m",
                            "goal_dx", "goal_dy", "gvx", "gvy", "turn_next", "vz_next", "dspeed_next")}
    return pivot, seconds


def statistics(x, y, z, heading, turn, vz, speed, gvx, gvy, goal_x, goal_y, ground, slope):
    birds, seconds = x.shape
    dx = x[:, None, :] - x[None, :, :]
    dy = y[:, None, :] - y[None, :, :]
    distance = np.hypot(dx, dy)
    distance[np.arange(birds), np.arange(birds), :] = np.inf
    nn = np.nanmin(distance, axis=1)
    cx, cy = np.nanmedian(x, axis=0), np.nanmedian(y, axis=0)
    spread = np.hypot(x - cx, y - cy)
    hx, hy = np.sin(np.radians(heading)), np.cos(np.radians(heading))
    polarisation = np.hypot(np.nanmean(hx, axis=0), np.nanmean(hy, axis=0))
    smooth = pd.DataFrame(turn.T).rolling(9, center=True, min_periods=5).mean().to_numpy().T
    circling = np.abs(smooth) >= flock_data.CIRCLING_TURN_DEG_S
    gliding = np.abs(smooth) <= 2.0
    short = pd.DataFrame(turn.T).rolling(5, center=True, min_periods=3).mean().to_numpy().T
    signs = np.sign(np.where(np.abs(short) >= 1.0, short, np.nan))
    reversals = np.nansum((signs[:, 1:] * signs[:, :-1]) < 0) / max(np.isfinite(signs).sum() / 60.0, 1e-9)
    to_goal_x, to_goal_y = goal_x - x, goal_y - y
    norm = np.maximum(np.hypot(to_goal_x, to_goal_y), 1.0)
    progress = (gvx * to_goal_x + gvy * to_goal_y) / norm
    hilly = (slope >= HILLY_SLOPE) | (ground >= HILLY_GROUND_M)
    straight_climb = (vz > 0.3) & ~circling
    out = {
        "nn_m": float(np.nanmedian(nn)), "spread_m": float(np.nanmedian(spread)), "polarisation": float(np.nanmean(polarisation)),
        "circling": float(np.nanmean(circling)), "climb_circling": float(np.nanmedian(vz[circling])) if circling.any() else np.nan,
        "vz_gliding": float(np.nanmedian(vz[gliding])) if gliding.any() else np.nan, "speed": float(np.nanmedian(speed)),
        "turn_rate": float(np.nanmedian(np.abs(turn))), "reversals_per_min": float(reversals),
        "progress_ms": float(np.nanmean(progress)),
    }
    for name, mask in (("flat", ~hilly), ("hilly", hilly)):
        if mask.sum() >= 30:
            out[f"{name}_straight_climb"] = float(np.mean(straight_climb[mask]))
            out[f"{name}_vz_not_circling"] = float(np.nanmedian(vz[mask & ~circling])) if (mask & ~circling).any() else np.nan
            out[f"{name}_circling"] = float(np.mean(circling[mask]))
            out[f"{name}_seconds"] = int(mask.sum())
    return out


def _environment(bundle, weather, dem, projection, start_utc):
    def ground(x, y):
        lat, lon = projection.to_latlon(x, y)
        return dem.heights(lat, lon)

    return simulate.Environment(projection=projection, dem=dem, ground=ground,
                                weather=lambda lat, lon, t: weather.lookup(lat, lon, np.full(np.shape(lat), t)),
                                drift_factor=bundle["drift_factor"], start_utc=float(start_utc))


def thermal_settings(bundle):
    flight = bundle["flight"]
    return simulate.ThermalSettings(density_per_km2=flight["thermal_density_per_km2"], lifetime_s=flight["thermal_lifetime_s"],
                                    core_m=flight["thermal_core_m"],
                                    lift_ms=flight.get("thermal_lift_peak_ms", simulate.ThermalSettings.lift_ms))


def start_flock(bundle, b, observations, dem, weather, start, temperature, rng):
    t0, bursts = start
    window = real_window(b, bursts, t0)
    if window is None:
        return None
    real, seconds = window
    times = list(range(t0 - 10, t0 + seconds + 1))
    lat0 = real["latitude"].reindex(columns=times)
    if lat0[t0].isna().any():
        return None
    projection = geo.LocalProjection(float(lat0[t0].mean()), float(real["longitude"][t0].mean()))
    env = _environment(bundle, weather, dem, projection, t0)
    thermals = simulate.ThermalField(thermal_settings(bundle), rng)
    flock = simulate.Flock(bundle["policy"], env, thermals, len(bursts), rng, temperature=temperature,
                           glide_sink=bundle["flight"].get("glide_vz_ms", simulate.GLIDE_SINK_MS))
    x0, y0 = projection.to_xy(real["latitude"][t0].to_numpy(), real["longitude"][t0].to_numpy())
    history = real["turn"].reindex(columns=range(t0 - 9, t0 + 1)).fillna(0.0).to_numpy()
    vz_history = real["vz"].reindex(columns=range(t0 - 4, t0 + 1)).fillna(0.0).to_numpy()
    flock.place_air(x0, y0, real["altitude_m"][t0].to_numpy(), real["speed"][t0].to_numpy(), real["heading"][t0].to_numpy(),
                    real["vz"][t0].to_numpy(), history, vz_history)
    gx = x0 + real["goal_dx"][t0].to_numpy()
    gy = y0 + real["goal_dy"][t0].to_numpy()
    flock.goal_points = np.column_stack([gx, gy])
    used = observations[(observations["t"] > t0 - flock_data.THERMAL_MEMORY_S) & (observations["t"] <= t0 + seconds)]
    if len(used):
        lat, lon, when = used["latitude"].to_numpy(), used["longitude"].to_numpy(), used["t"].to_numpy()
        ox, oy = projection.to_xy(lat, lon)
        u, v, _ = weather.lookup(lat, lon, when)
        age = (when - t0).astype(float)
        k = bundle["drift_factor"]
        ox, oy = ox - k * u * age, oy - k * v * age
        near = np.hypot(ox - x0.mean(), oy - y0.mean()) < 5000 + 15.0 * seconds
        past = near & (age <= 0)
        future = near & (age > 0)
        thermals.add_known(ox[past], oy[past], age[past])
        thermals.add_hidden(ox[future], oy[future], age[future] + thermals.settings.lifetime_s / 2)
    return flock, real, seconds, projection, gx, gy


def run_once(bundle, b, observations, dem, weather, start, temperature, rng):
    setup = start_flock(bundle, b, observations, dem, weather, start, temperature, rng)
    if setup is None:
        return None
    flock, real, seconds, projection, gx, gy = setup
    t0, bursts = start
    track = {name: np.zeros((len(bursts), seconds)) for name in ("x", "y", "z", "heading", "turn", "vz", "speed", "gvx", "gvy")}
    for second in range(seconds):
        px, py = flock.x.copy(), flock.y.copy()
        flock.step()
        track["x"][:, second], track["y"][:, second], track["z"][:, second] = flock.x, flock.y, flock.z
        track["heading"][:, second], track["turn"][:, second] = flock.heading, flock.turn_hist[:, -1]
        track["vz"][:, second], track["speed"][:, second] = flock.vz, flock.speed
        track["gvx"][:, second], track["gvy"][:, second] = flock.x - px, flock.y - py
    lat, lon = projection.to_latlon(track["x"], track["y"])
    ground = dem.heights(lat, lon)
    slope = _slope(dem, lat, lon)
    sim = statistics(track["x"], track["y"], track["z"], track["heading"], track["turn"], track["vz"], track["speed"],
                     track["gvx"], track["gvy"], gx[:, None], gy[:, None], ground, slope)
    cols = list(range(t0 + 1, t0 + seconds + 1))
    rx, ry = projection.to_xy(real["latitude"][cols].to_numpy(), real["longitude"][cols].to_numpy())
    rlat, rlon = real["latitude"][cols].to_numpy(), real["longitude"][cols].to_numpy()
    actual = statistics(rx, ry, real["altitude_m"][cols].to_numpy(), real["heading"][cols].to_numpy(), real["turn"][cols].to_numpy(),
                        real["vz"][cols].to_numpy(), real["speed"][cols].to_numpy(), real["gvx"][cols].to_numpy(),
                        real["gvy"][cols].to_numpy(), gx[:, None], gy[:, None], real["ground_m"][cols].to_numpy(),
                        _slope(dem, rlat, rlon))
    return {"sim": sim, "real": actual, "seconds": seconds, "birds": len(bursts), "guards": flock.guards.shares()}


def _slope(dem, lat, lon):
    step = 300.0
    k = np.radians(1.0) * geo.EARTH_RADIUS_M
    east = (dem.heights(lat, lon + step / (k * np.cos(np.radians(lat)))) - dem.heights(lat, lon - step / (k * np.cos(np.radians(lat))))) / (2 * step)
    north = (dem.heights(lat + step / k, lon) - dem.heights(lat - step / k, lon)) / (2 * step)
    return np.hypot(east, north)


def summarise(runs):
    runs = [run for run in runs if run is not None]
    out = {"runs": len(runs), "bird_seconds": int(sum(r["birds"] * r["seconds"] for r in runs))}
    for side in ("real", "sim"):
        keys = sorted({key for run in runs for key in run[side] if not key.endswith("_seconds")})
        out[side] = {key: round(float(np.nanmedian([run[side].get(key, np.nan) for run in runs])), 3) for key in keys}
    guards = {}
    for run in runs:
        for name, share in run["guards"].items():
            guards[name] = guards.get(name, 0.0) + share * run["birds"] * run["seconds"]
    out["guards"] = {name: round(value / max(out["bird_seconds"], 1), 4) for name, value in guards.items()}
    return out


def score(summary):
    total = 0.0
    for key in SCORED:
        real, sim = summary["real"].get(key), summary["sim"].get(key)
        if real is None or sim is None or not np.isfinite(real) or not np.isfinite(sim) or real <= 0:
            continue
        total += abs(np.log(max(sim, real * 0.05) / real))
    for key, scale in SCORED_VERTICAL.items():
        real, sim = summary["real"].get(key), summary["sim"].get(key)
        if real is not None and sim is not None and np.isfinite(real) and np.isfinite(sim):
            total += abs(sim - real) / scale
    return total


def temperature_label(temperature):
    if isinstance(temperature, dict):
        return " / ".join(f"{name} {value:g}" for name, value in temperature.items())
    return f"{temperature:g}"


def evaluate(bundle, b, observations, dem, train_days, holdout_days, session, cache_dir, seed=0, temperatures=(1.0,),
             selection_runs=SELECTION_RUNS, holdout_runs=HOLDOUT_RUNS):
    rng = np.random.default_rng(seed)
    weather = WeatherTable.for_visits(session, Path(cache_dir), b["latitude"].to_numpy(), b["longitude"].to_numpy(), b["t"].to_numpy())
    selection = flock_starts(b, train_days, selection_runs, rng)
    tried, options = {}, {}
    for temperature in temperatures:
        runs = [run_once(bundle, b, observations, dem, weather, start, temperature, np.random.default_rng(seed + i))
                for i, start in enumerate(selection)]
        summary = summarise(runs)
        label = temperature_label(temperature)
        tried[label], options[label] = round(score(summary), 3), temperature
        log.info("hőmérséklet %s: eltérés %.3f (%d raj)", label, tried[label], summary["runs"])
    best = options[min(tried, key=tried.get)]
    holdout = flock_starts(b, holdout_days, holdout_runs, rng)
    runs = [run_once(bundle, b, observations, dem, weather, start, best, np.random.default_rng(seed + 1000 + i))
            for i, start in enumerate(holdout)]
    result = summarise(runs)
    result["temperature_scores"] = tried
    result["temperature"] = best
    return result, best


LABELS = {
    "nn_m": "legközelebbi társ (medián, m)", "spread_m": "távolság a raj közepétől (m)", "polarisation": "egy irányba repülés (0–1)",
    "circling": "körözés aránya", "climb_circling": "függőleges körözve (m/s)", "vz_gliding": "függőleges siklásban (m/s)",
    "speed": "sebesség a légtérhez képest (m/s)", "turn_rate": "fordulási sebesség (medián, °/s)",
    "reversals_per_min": "fordulásirány-váltás / perc / madár", "progress_ms": "haladás a napi cél felé (m/s)",
    "flat_straight_climb": "sík: egyenes emelkedés aránya", "hilly_straight_climb": "dombos: egyenes emelkedés aránya",
    "flat_vz_not_circling": "sík: függőleges körözés nélkül (m/s)", "hilly_vz_not_circling": "dombos: függőleges körözés nélkül (m/s)",
    "flat_circling": "sík: körözés aránya", "hilly_circling": "dombos: körözés aránya",
}


def describe(result):
    lines = [f"Zárt hurkú szimuláció a kihagyott napok {result['runs']} valódi rajhelyzetéből (mintavételi hőmérséklet "
             f"{temperature_label(result['temperature'])}; a választás a tanítónapokon, eltérés: "
             + ", ".join(f"{t}: {s}" for t, s in result["temperature_scores"].items()) + "):",
             f"  {'':44s} {'valódi':>9s} {'szimulált':>10s}"]
    for key, label in LABELS.items():
        if key in result["real"] or key in result["sim"]:
            lines.append(f"  {label:44s} {result['real'].get(key, float('nan')):9.3f} {result['sim'].get(key, float('nan')):10.3f}")
    guards = ", ".join(f"{name} {share:.1%}" for name, share in result["guards"].items() if share > 0)
    lines.append(f"  fizikai korlátok (a madár-másodpercek arányában): {guards or 'egyszer sem'}")
    return lines
