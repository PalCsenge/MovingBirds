import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from movingbirds import config
from movingbirds.ml import geo
from movingbirds.sources import movebank

log = logging.getLogger(__name__)

RAW_COLUMNS = {
    "individual-local-identifier": "individual",
    "timestamp": "timestamp",
    "location-lat": "latitude",
    "location-long": "longitude",
    "height-above-ellipsoid": "height_m",
    "eobs:horizontal-accuracy-estimate": "accuracy_m",
}
FLAG_COLUMNS = ("visible", "algorithm-marked-outlier")
MAX_ACCURACY_M = 15.0
GEOID_OFFSET_M = 47.0
MIN_BURST_S = 60
SMOOTH_HORIZONTAL_S = 3
SMOOTH_VERTICAL_S = 5
FLYING_SPEED_MS = 4.0
MAX_SPEED_MS = 35.0
MAX_VERTICAL_MS = 12.0
SESSION_GAP_S = 300
FLOCK_LINK_M = 3000.0
RAW_FILE = "flock_2014_raw.pkl"
BURSTS_FILE = "flock_2014_bursts.pkl"


def short_name(identifier):
    return str(identifier).split(" / ")[0].strip()


def read_raw(path, chunksize=1_000_000):
    path = Path(path)
    wanted = set(RAW_COLUMNS) | set(FLAG_COLUMNS)
    parts = []
    with zipfile.ZipFile(path) as archive:
        name = movebank._largest_csv(archive)
        with archive.open(name) as file:
            reader = pd.read_csv(file, usecols=lambda c: c in wanted, chunksize=chunksize, low_memory=False,
                                 dtype={"individual-local-identifier": "category"})
            for number, chunk in enumerate(reader):
                keep = chunk["visible"].astype(str).str.lower() != "false"
                if "algorithm-marked-outlier" in chunk:
                    keep &= chunk["algorithm-marked-outlier"].astype(str).str.lower() != "true"
                keep &= chunk["eobs:horizontal-accuracy-estimate"].le(MAX_ACCURACY_M)
                chunk = chunk[keep].rename(columns=RAW_COLUMNS)
                chunk = chunk.dropna(subset=["latitude", "longitude", "height_m", "timestamp"])
                stamp = pd.to_datetime(chunk["timestamp"], format="%Y-%m-%d %H:%M:%S.%f", utc=True)
                parts.append(pd.DataFrame({
                    "individual": chunk["individual"].astype(str).map(short_name),
                    "t": ((stamp - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(milliseconds=1)).round(-3).floordiv(1000).astype("int64"),
                    "latitude": chunk["latitude"].astype("float64"),
                    "longitude": chunk["longitude"].astype("float64"),
                    "altitude_m": (chunk["height_m"] - GEOID_OFFSET_M).astype("float32"),
                }))
                if number % 3 == 0:
                    log.info("beolvasva: %d millió sor", (number + 1) * chunksize // 1_000_000)
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.drop_duplicates(["individual", "t"]).sort_values(["individual", "t"]).reset_index(drop=True)
    raw["individual"] = raw["individual"].astype("category")
    return raw


def split_bursts(raw):
    same_bird = raw["individual"].eq(raw["individual"].shift())
    step = raw["t"].diff()
    new = ~(same_bird & step.le(2))
    burst = new.cumsum() - 1
    length = burst.map(burst.value_counts())
    raw = raw.assign(burst=burst)[length >= MIN_BURST_S]
    raw["burst"] = pd.factorize(raw["burst"])[0]
    return raw.reset_index(drop=True)


def _fill_seconds(burst):
    seconds = np.arange(burst["t"].iloc[0], burst["t"].iloc[-1] + 1)
    out = pd.DataFrame({"t": seconds})
    for column in ("latitude", "longitude", "altitude_m"):
        out[column] = np.interp(seconds, burst["t"].to_numpy(), burst[column].to_numpy(dtype=float))
    return out


def kinematics(bursts):
    frames = []
    for (bird, burst_id), burst in bursts.groupby(["individual", "burst"], observed=True, sort=False):
        b = _fill_seconds(burst)
        projection = geo.LocalProjection(b["latitude"].iloc[0], b["longitude"].iloc[0])
        x, y = projection.to_xy(b["latitude"], b["longitude"])
        x = pd.Series(x).rolling(SMOOTH_HORIZONTAL_S, center=True, min_periods=1).mean().to_numpy()
        y = pd.Series(y).rolling(SMOOTH_HORIZONTAL_S, center=True, min_periods=1).mean().to_numpy()
        z = b["altitude_m"].rolling(SMOOTH_VERTICAL_S, center=True, min_periods=1).mean().to_numpy()
        latitude, longitude = projection.to_latlon(x, y)
        vx, vy, vz = np.gradient(x), np.gradient(y), np.gradient(z)
        frames.append(pd.DataFrame({
            "individual": bird, "burst": burst_id, "t": b["t"].to_numpy(),
            "latitude": latitude, "longitude": longitude, "altitude_m": z,
            "gvx": vx, "gvy": vy, "vz": vz,
        }))
    return pd.concat(frames, ignore_index=True)


def load_bursts(session, cache_dir):
    ml_dir = Path(cache_dir) / config.ML_DIRECTORY
    ml_dir.mkdir(parents=True, exist_ok=True)
    path = ml_dir / BURSTS_FILE
    if path.exists():
        return pd.read_pickle(path)
    archive = movebank.download_repository_dataset(session, movebank.FLOCK_DATASET, cache_dir)
    log.info("A 2014-es raj beolvasása (1,8 GB CSV, néhány perc)…")
    raw = read_raw(archive)
    log.info("%d pontos fix, %d madár", len(raw), raw["individual"].nunique())
    bursts = split_bursts(raw)
    log.info("%d másodperces sorozat", bursts["burst"].nunique())
    bursts = kinematics(bursts)
    bursts["individual"] = bursts["individual"].astype("category")
    bursts.to_pickle(path)
    return bursts


CIRCLING_TURN_DEG_S = 5.0
TURN_SMOOTH_S = 9
MIN_CIRCLING_S = 20
THERMAL_CENTRE_S = 21
THERMAL_SAMPLE_S = 5
THERMAL_SEARCH_M = 5000.0
THERMAL_MEMORY_S = 600
SLOT_S = 900
DRIFT_MIN_S = 60
DRIFT_MIN_WIND_MS = 3.0
ENVIRONMENT_FILE = "flock_2014_environment.pkl"


def _per_burst(frame, column, function):
    return frame.groupby("burst", sort=False)[column].transform(function)


def trailing_mean(frame, column, window):
    return _per_burst(frame, column, lambda s: s.rolling(window, min_periods=1).mean())


def centred_mean(frame, column, window, min_periods=None):
    return _per_burst(frame, column, lambda s: s.rolling(window, center=True, min_periods=min_periods or window // 2 + 1).mean())


def add_environment(bursts, session, cache_dir, dem=None):
    from movingbirds.ml import dem as dem_module
    from movingbirds.ml.weather import WeatherTable

    b = bursts
    lat, lon, t = b["latitude"].to_numpy(), b["longitude"].to_numpy(), b["t"].to_numpy()
    weather = WeatherTable.for_visits(session, cache_dir, lat, lon, t)
    u, v, blh = weather.lookup(lat, lon, t)
    dem = dem or dem_module.TileDem(session, Path(cache_dir))
    dem.prefetch(lat, lon)
    ground = dem.heights(lat, lon)
    return b.assign(wind_u=u.astype(np.float32), wind_v=v.astype(np.float32), blh=blh.astype(np.float32),
                    ground_m=ground.astype(np.float32), agl=(b["altitude_m"] - ground).astype(np.float32)), weather, dem


def turn_rate(b, heading_column):
    nxt = b.groupby("burst", sort=False)[heading_column].shift(-1)
    return pd.Series(geo.wrap_deg(nxt - b[heading_column]), index=b.index)


def detect_circling(b, turn):
    smooth = turn.groupby(b["burst"], sort=False).transform(
        lambda s: s.rolling(TURN_SMOOTH_S, center=True, min_periods=TURN_SMOOTH_S // 2 + 1).mean())
    flying = np.hypot(b["gvx"], b["gvy"]) >= FLYING_SPEED_MS
    candidate = flying & (smooth.abs() >= CIRCLING_TURN_DEG_S)
    run = (candidate != candidate.groupby(b["burst"], sort=False).shift()).cumsum()
    length = candidate.groupby(run).transform("size")
    return candidate & (length >= MIN_CIRCLING_S), smooth


def thermal_drift_factor(b, circling):
    ratios = []
    run = (circling != circling.groupby(b["burst"], sort=False).shift()).cumsum()
    for _, part in b[circling].groupby(run[circling]):
        if len(part) < DRIFT_MIN_S:
            continue
        wind = np.array([part["wind_u"].mean(), part["wind_v"].mean()], dtype=float)
        if np.hypot(*wind) < DRIFT_MIN_WIND_MS:
            continue
        projection = geo.LocalProjection(part["latitude"].iloc[0], part["longitude"].iloc[0])
        x, y = projection.to_xy(part["latitude"], part["longitude"])
        cx = pd.Series(x).rolling(THERMAL_CENTRE_S, center=True).mean().to_numpy()
        cy = pd.Series(y).rolling(THERMAL_CENTRE_S, center=True).mean().to_numpy()
        t = part["t"].to_numpy(dtype=float)
        ok = np.isfinite(cx)
        if ok.sum() < DRIFT_MIN_S // 2:
            continue
        drift = np.array([np.polyfit(t[ok], cx[ok], 1)[0], np.polyfit(t[ok], cy[ok], 1)[0]])
        ratios.append(drift @ wind / (wind @ wind))
    ratios = np.array(ratios)
    return (float(np.clip(np.median(ratios), 0.0, 1.0)) if len(ratios) else 0.5), len(ratios)


def add_air_motion(b, drift_factor):
    avx = b["gvx"] - drift_factor * b["wind_u"]
    avy = b["gvy"] - drift_factor * b["wind_v"]
    b = b.assign(speed=np.hypot(avx, avy).astype(np.float32), heading=geo.compass_heading(avx, avy).astype(np.float32))
    turn = turn_rate(b, "heading")
    circling, smooth = detect_circling(b, turn)
    previous = turn.groupby(b["burst"], sort=False).shift(1)
    b = b.assign(turn=previous.astype(np.float32), turn_next=turn.astype(np.float32),
                 turn_smooth=smooth.astype(np.float32), circling=circling)
    b["turn_3s"] = trailing_mean(b, "turn", 3).astype(np.float32)
    b["turn_10s"] = trailing_mean(b, "turn", 10).astype(np.float32)
    b["vz_5s"] = trailing_mean(b, "vz", 5).astype(np.float32)
    nxt = lambda column: b.groupby("burst", sort=False)[column].shift(-1)
    b["vz_next"] = nxt("vz").astype(np.float32)
    b["dspeed_next"] = (nxt("speed") - b["speed"]).astype(np.float32)
    b["solar_hour"] = geo.solar_hour_of(b["t"].to_numpy(), b["longitude"].to_numpy()).astype(np.float32)
    return b


def add_daily_goal(b):
    day = ((b["t"] + b["longitude"] / 15.0 * 3600.0) // 86400).astype("int64")
    last = b.assign(day=day).sort_values("t").groupby(["individual", "day"], observed=True)[["latitude", "longitude"]].last()
    goal = last.reindex(pd.MultiIndex.from_arrays([b["individual"], day])).to_numpy()
    k = np.radians(1.0) * geo.EARTH_RADIUS_M
    gx = (goal[:, 1] - b["longitude"].to_numpy()) * k * np.cos(np.radians(b["latitude"].to_numpy()))
    gy = (goal[:, 0] - b["latitude"].to_numpy()) * k
    return b.assign(goal_dx=gx.astype(np.float32), goal_dy=gy.astype(np.float32), day=day.astype("int32"))


def thermal_observations(b):
    lat_c = centred_mean(b, "latitude", THERMAL_CENTRE_S, THERMAL_CENTRE_S // 2)
    lon_c = centred_mean(b, "longitude", THERMAL_CENTRE_S, THERMAL_CENTRE_S // 2)
    pick = b["circling"] & (b["t"] % THERMAL_SAMPLE_S == 0)
    return pd.DataFrame({"t": b["t"][pick].to_numpy(), "bird": b["individual"][pick].cat.codes.to_numpy(),
                         "latitude": lat_c[pick].to_numpy(), "longitude": lon_c[pick].to_numpy()})


def nearest_thermal(rows, observations):
    from scipy.spatial import cKDTree

    n = len(rows)
    dx, dy, age, valid = np.zeros(n), np.zeros(n), np.full(n, float(THERMAL_MEMORY_S)), np.zeros(n, dtype=bool)
    if observations.empty:
        return dx, dy, age, valid
    row_t, row_lat, row_lon = rows["t"].to_numpy(), rows["latitude"].to_numpy(), rows["longitude"].to_numpy()
    row_slot, obs_slot = row_t // SLOT_S, observations["t"].to_numpy() // SLOT_S
    row_bird = rows["individual"].cat.codes.to_numpy()
    obs_t_all, obs_b_all = observations["t"].to_numpy(), observations["bird"].to_numpy()
    obs_lat_all, obs_lon_all = observations["latitude"].to_numpy(), observations["longitude"].to_numpy()
    for slot in np.unique(row_slot):
        index = np.flatnonzero(row_slot == slot)
        chosen = (obs_slot == slot) | (obs_slot == slot - 1)
        if not chosen.any():
            continue
        projection = geo.LocalProjection(row_lat[index[0]], row_lon[index[0]])
        ox, oy = projection.to_xy(obs_lat_all[chosen], obs_lon_all[chosen])
        rx, ry = projection.to_xy(row_lat[index], row_lon[index])
        obs_t, obs_b = obs_t_all[chosen], obs_b_all[chosen]
        tree = cKDTree(np.column_stack([ox, oy]))
        k = min(32, len(ox))
        distance, found = tree.query(np.column_stack([rx, ry]), k=k, distance_upper_bound=THERMAL_SEARCH_M)
        distance, found = distance.reshape(len(index), k), found.reshape(len(index), k)
        ok = np.isfinite(distance)
        safe = np.where(ok, found, 0)
        t_row = row_t[index][:, None]
        ok &= (obs_b[safe] != row_bird[index][:, None]) & (obs_t[safe] <= t_row) & (t_row - obs_t[safe] <= THERMAL_MEMORY_S)
        has = ok.any(axis=1)
        pick = safe[np.arange(len(index)), ok.argmax(axis=1)]
        dx[index[has]] = (ox[pick] - rx)[has]
        dy[index[has]] = (oy[pick] - ry)[has]
        age[index[has]] = (t_row[:, 0] - obs_t[pick])[has]
        valid[index[has]] = True
    return dx, dy, age, valid


def load_environment(session, cache_dir):
    path = Path(cache_dir) / config.ML_DIRECTORY / ENVIRONMENT_FILE
    if path.exists():
        stored = pd.read_pickle(path)
        return stored["table"], stored["info"]
    bursts = load_bursts(session, cache_dir)
    log.info("Időjárás és domborzat minden másodpercre…")
    b, weather, _ = add_environment(bursts, session, cache_dir)
    ground_frame = b.assign(heading=geo.compass_heading(b["gvx"], b["gvy"]))
    circling_ground, _ = detect_circling(ground_frame, turn_rate(ground_frame, "heading"))
    drift_factor, drift_samples = thermal_drift_factor(b, circling_ground)
    log.info("Termiksodródás: a 100 m-es szél %.2f-szerese (%d körözésből)", drift_factor, drift_samples)
    b = add_air_motion(b, drift_factor)
    b = add_daily_goal(b)
    info = {"drift_factor": drift_factor, "drift_samples": drift_samples, "weather_cells": len(weather.cells)}
    pd.to_pickle({"table": b, "info": info}, path)
    return b, info
