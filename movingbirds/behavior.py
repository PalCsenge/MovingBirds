import math

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0
FLYING_SPEED_MS = 4.0
MAX_SPEED_MS = 40.0
MAX_VERTICAL_MS = 15.0
CIRCLING_TURN_DEG_S = 5.0
GLIDING_TURN_DEG_S = 2.0
TURN_WINDOW_S = 9
GROUP_SAMPLE_EVERY_S = 5
SAME_FLOCK_M = 1000.0
DISTANCE_BINS_M = (0, 10, 20, 40, 80, 160, 320, 640, 1000)
DCD_PAIR_DISTANCE_M = 100.0
DCD_WINDOW_S = 30
DCD_MAX_LAG_S = 6
DCD_MAX_EVENTS = 20000
SECTORS = ("elöl", "elöl-oldalt", "oldalt", "hátul-oldalt", "hátul")


def _number(value, digits=2):
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def add_kinematics(tracks):
    t = tracks.sort_values(["individual", "timestamp"]).reset_index(drop=True)
    seconds = (t.timestamp - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
    t["second"] = seconds
    same = t.individual.eq(t.individual.shift(-1))
    dt = seconds.shift(-1) - seconds
    step = same & dt.eq(1)

    lat = np.radians(t.latitude)
    vx = np.radians(t.longitude.shift(-1) - t.longitude) * np.cos(lat) * EARTH_RADIUS_M
    vy = np.radians(t.latitude.shift(-1) - t.latitude) * EARTH_RADIUS_M
    vz = t.height_m.shift(-1) - t.height_m
    speed = np.hypot(vx, vy)
    valid = step & (speed < MAX_SPEED_MS) & (vz.abs() < MAX_VERTICAL_MS)
    t["vx"], t["vy"], t["vz"] = vx.where(valid), vy.where(valid), vz.where(valid)
    t["speed"] = speed.where(valid)
    t["heading"] = np.degrees(np.arctan2(t.vx, t.vy)) % 360

    next_valid = valid.shift(-1, fill_value=False) & step
    turn = (t.heading.shift(-1) - t.heading + 180) % 360 - 180
    t["turn"] = turn.where(valid & next_valid & (t.speed >= FLYING_SPEED_MS))
    run = (~step).cumsum().shift(1, fill_value=0)
    window = dict(window=TURN_WINDOW_S, center=True, min_periods=TURN_WINDOW_S // 2 + 1)
    one_run = run.rolling(**window).max().eq(run.rolling(**window).min())
    t["turn_smooth"] = t.turn.rolling(**window).mean().where(one_run)

    flying = t.speed >= FLYING_SPEED_MS
    t["mode"] = np.select(
        [flying & (t.turn_smooth.abs() >= CIRCLING_TURN_DEG_S), flying & (t.turn_smooth.abs() <= GLIDING_TURN_DEG_S), flying],
        ["circling", "gliding", "other"], default="ground")
    return t


def flight_statistics(t):
    gliding, circling = t[t["mode"] == "gliding"], t[t["mode"] == "circling"]
    flying = (t["mode"] != "ground").sum()
    per_bird_speed = gliding.groupby("individual").speed.median()
    per_bird_speed = per_bird_speed[gliding.groupby("individual").size() > 600]
    variation = per_bird_speed.std() / per_bird_speed.mean() if len(per_bird_speed) >= 2 else 0.0
    turn_rad = np.radians(circling.turn_smooth.abs())
    glide_turn = gliding.turn.dropna()
    noise = 1.4826 * (glide_turn - glide_turn.median()).abs().median()
    return {
        "glide_speed_ms": _number(gliding.speed.median()),
        "glide_vertical_ms": _number(gliding.vz.median()),
        "circling_speed_ms": _number(circling.speed.median()),
        "circling_turn_rate_deg_s": _number(circling.turn_smooth.abs().median(), 1),
        "circling_radius_m": _number((circling.speed / turn_rad).median(), 1),
        "thermal_climb_ms": _number(circling.vz.median()),
        "circling_fraction": _number(len(circling) / max(flying, 1), 3),
        "gliding_fraction": _number(len(gliding) / max(flying, 1), 3),
        "speed_variation_between_individuals": _number(variation, 3),
        "glide_turn_noise_deg_s": _number(noise),
    }


def group_statistics(t):
    flying = t[(t["mode"] != "ground") & t.speed.notna()]
    sample = flying[flying.second % GROUP_SAMPLE_EVERY_S == 0].sort_values("second")
    seconds = sample.second.to_numpy()
    starts = np.flatnonzero(np.r_[True, seconds[1:] != seconds[:-1]])
    ends = np.r_[starts[1:], len(seconds)]
    lat, lon = sample.latitude.to_numpy(), sample.longitude.to_numpy()
    height, heading = sample.height_m.to_numpy(), np.radians(sample.heading.to_numpy())
    modes = sample["mode"].to_numpy()
    birds = sample.individual.to_numpy()

    nn, nn3d, nn_mode, bearing = [], [], [], []
    pair_distance, pair_alignment, pair_mode = [], [], []
    close_pairs = []
    for start, end in zip(starts, ends):
        if end - start < 2:
            continue
        sl = slice(start, end)
        k = math.radians(1) * EARTH_RADIUS_M
        x = (lon[sl] - lon[start]) * math.cos(math.radians(lat[start])) * k
        y = (lat[sl] - lat[start]) * k
        dx, dy = x[None, :] - x[:, None], y[None, :] - y[:, None]
        distance = np.hypot(dx, dy)
        np.fill_diagonal(distance, np.inf)
        nearest = distance.argmin(axis=1)
        nearest_distance = distance[np.arange(len(x)), nearest]
        in_flock = nearest_distance < SAME_FLOCK_M
        if not in_flock.any():
            continue
        idx = np.flatnonzero(in_flock)
        nb = nearest[idx]
        nn.append(nearest_distance[idx])
        nn3d.append(np.hypot(nearest_distance[idx], height[sl][nb] - height[sl][idx]))
        nn_mode.append(modes[sl][idx])
        relative = np.degrees(np.arctan2(dx[idx, nb], dy[idx, nb]) - heading[sl][idx])
        bearing.append((relative + 180) % 360 - 180)

        i, j = np.triu_indices(len(x), k=1)
        near = distance[i, j] < SAME_FLOCK_M
        i, j = i[near], j[near]
        pair_distance.append(distance[i, j])
        pair_alignment.append(np.cos(heading[sl][i] - heading[sl][j]))
        mode_i, mode_j = modes[sl][i], modes[sl][j]
        pair_mode.append(np.where(mode_i == mode_j, mode_i, "mixed"))
        close = distance[i, j] < DCD_PAIR_DISTANCE_M
        for a, b in zip(i[close], j[close]):
            close_pairs.append((seconds[start], birds[start + a], birds[start + b]))

    def joined(parts):
        return np.concatenate(parts) if parts else np.array([])

    nn, nn3d, nn_mode, bearing = map(joined, (nn, nn3d, nn_mode, bearing))
    pair_distance, pair_alignment, pair_mode = map(joined, (pair_distance, pair_alignment, pair_mode))

    def percentiles(values):
        return {f"p{q}": _number(np.percentile(values, q), 1) if len(values) else None for q in (10, 25, 50, 75, 90)}

    alignment_by_distance = []
    for low, high in zip(DISTANCE_BINS_M[:-1], DISTANCE_BINS_M[1:]):
        in_bin = (pair_distance >= low) & (pair_distance < high)
        row = {"min_m": low, "max_m": high, "pairs": int(in_bin.sum())}
        for mode in ("gliding", "circling"):
            values = pair_alignment[in_bin & (pair_mode == mode)]
            row[mode] = _number(values.mean(), 3) if len(values) >= 50 else None
        alignment_by_distance.append(row)

    gliding_bearing = np.abs(bearing[nn_mode == "gliding"])
    sector_edges = (0, 22.5, 67.5, 112.5, 157.5, 180.01)
    formation = {
        name: _number(((gliding_bearing >= lo) & (gliding_bearing < hi)).mean(), 3) if len(gliding_bearing) else None
        for name, lo, hi in zip(SECTORS, sector_edges[:-1], sector_edges[1:])
    }
    return {
        "nearest_neighbour_m": {
            "all": percentiles(nn),
            "gliding": percentiles(nn[nn_mode == "gliding"]),
            "circling": percentiles(nn[nn_mode == "circling"]),
        },
        "nearest_neighbour_3d_m": percentiles(nn3d),
        "alignment_by_distance": alignment_by_distance,
        "gliding_neighbour_position": formation,
        "samples": {"bird_seconds": int(len(nn)), "pairs": int(len(pair_distance))},
    }, close_pairs


def correlation_delay(t, close_pairs, seed=0):
    flying = t[(t["mode"] != "ground") & t.speed.notna()]
    series = {
        bird: (group.second.to_numpy(), (group.vx / group.speed).to_numpy(), (group.vy / group.speed).to_numpy())
        for bird, group in flying.groupby("individual")
    }
    rng = np.random.default_rng(seed)
    events = close_pairs if len(close_pairs) <= DCD_MAX_EVENTS else [
        close_pairs[i] for i in rng.choice(len(close_pairs), DCD_MAX_EVENTS, replace=False)]
    window = np.arange(-DCD_WINDOW_S, DCD_WINDOW_S + 1)
    lags = np.arange(-DCD_MAX_LAG_S, DCD_MAX_LAG_S + 1)

    def on_window(bird, center):
        seconds, ux, uy = series[bird]
        wanted = center + window
        pos = np.clip(np.searchsorted(seconds, wanted), 0, len(seconds) - 1)
        hit = seconds[pos] == wanted
        return np.where(hit, ux[pos], np.nan), np.where(hit, uy[pos], np.nan)

    delays, peaks = [], []
    for center, a, b in events:
        ax, ay = on_window(a, center)
        bx, by = on_window(b, center)
        correlation = []
        for lag in lags:
            if lag >= 0:
                dot = ax[:len(ax) - lag] * bx[lag:] + ay[:len(ay) - lag] * by[lag:]
            else:
                dot = ax[-lag:] * bx[:lag] + ay[-lag:] * by[:lag]
            correlation.append(np.nanmean(dot) if np.isfinite(dot).sum() >= DCD_WINDOW_S else np.nan)
        correlation = np.array(correlation)
        if np.isnan(correlation).all():
            continue
        best = int(np.nanargmax(correlation))
        if correlation[best] < 0.5:
            continue
        delays.append(abs(lags[best]))
        peaks.append(correlation[best])
    delays = np.array(delays)
    return {
        "pairs_analysed": int(len(delays)),
        "median_s": _number(np.median(delays), 1) if len(delays) else None,
        "mean_s": _number(delays.mean()) if len(delays) else None,
        "p90_s": _number(np.percentile(delays, 90), 1) if len(delays) else None,
        "leader_follower_fraction": _number((delays > 0).mean(), 3) if len(delays) else None,
        "peak_correlation": _number(np.median(peaks), 3) if peaks else None,
    }


def analyse(tracks, source):
    t = add_kinematics(tracks)
    flight = flight_statistics(t)
    group, close_pairs = group_statistics(t)
    delay = correlation_delay(t, close_pairs)
    return {
        "source": {
            **source,
            "individuals": int(tracks.individual.nunique()),
            "fixes": int(len(tracks)),
            "period": {"start": tracks.timestamp.min().isoformat(), "end": tracks.timestamp.max().isoformat()},
        },
        "flight": flight,
        "group": group,
        "following_delay": delay,
    }
