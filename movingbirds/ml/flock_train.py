import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from movingbirds import __version__, config
from movingbirds.ml import dagger
from movingbirds.ml import dem as dem_module
from movingbirds.ml import features as fx
from movingbirds.ml import flock_data
from movingbirds.ml import geo, simulate
from movingbirds.ml.policy import HEADS, LIMITS, FlightPolicy, bin_of

log = logging.getLogger(__name__)

MODEL_FILE = "flight_model.joblib"
DETAILS_FILE = "flight_model.json"
DAGGER_ROUNDS = 3
SAMPLE_EVERY_S = 4
HOLDOUT_EVERY = 4
MIN_FLIGHT_DAY_S = 20000
CORE_M = simulate.ThermalSettings.core_m
DEFAULT_TEMPERATURE = {"turn": 0.25, "vz": 0.5, "dspeed": 0.5}
TEMPERATURES = tuple({"turn": turn, "vz": other, "dspeed": other} for turn, other in
                     ((0.5, 1.0), (0.35, 1.0), (0.25, 1.0), (0.35, 0.5), (0.25, 0.5)))
CLEAN = {"speed": (4.0, 30.0), "vz": (-8.0, 8.0), "turn_next": (-60.0, 60.0), "vz_next": (-8.0, 8.0),
         "dspeed_next": (-5.0, 5.0), "agl": (-50.0, 4000.0)}


def model_path(cache_dir):
    return Path(cache_dir) / config.ML_DIRECTORY / MODEL_FILE


def split_days(b):
    flying_days = b.loc[b["speed"] >= flock_data.FLYING_SPEED_MS, "day"].value_counts()
    days = sorted(flying_days[flying_days >= MIN_FLIGHT_DAY_S].index.tolist())
    holdout = days[2::HOLDOUT_EVERY]
    return [d for d in days if d not in holdout], holdout


THERMAL_LIFETIME_S = 900.0


def flight_statistics(b):
    flying = b["speed"] >= flock_data.FLYING_SPEED_MS
    circling = b["circling"]
    gliding = flying & ~circling & (b["turn_smooth"].abs() <= 2.0)
    climb = float(b.loc[circling, "vz"].median())
    glide_speed, glide_sink = float(b.loc[gliding, "speed"].median()), float(b.loc[gliding, "vz"].median())
    rows = b[circling]
    profile = simulate.thermal_profile(simulate.thermal_height_ratio(rows["agl"].to_numpy(), rows["blh"].to_numpy()))
    needed = rows["vz"].to_numpy() - simulate.own_sink(rows["speed"].to_numpy(), rows["turn_smooth"].to_numpy(), glide_sink)
    usable = profile > 0.3
    lift_peak = float(np.median(needed[usable] / profile[usable]))
    run = (circling != circling.groupby(b["burst"], sort=False).shift()).cumsum()
    parts = b[circling].groupby(run[circling])
    first, last = parts["t"].first(), parts["t"].last()
    duration = last - first + 1
    burst_first = b.groupby("burst")["t"].transform("first")[circling].groupby(run[circling]).first()
    burst_last = b.groupby("burst")["t"].transform("last")[circling].groupby(run[circling]).last()
    climbing = parts["vz"].mean() > 0.2
    entries = (first > burst_first + 5) & climbing & ((duration >= 30) | (last >= burst_last - 2))
    glide_km = float(b.loc[flying & ~circling, "speed"].sum()) / 1000.0
    distance_km = glide_km / max(int(entries.sum()), 1)
    complete = (first > burst_first + 5) & (last < burst_last - 5) & climbing & (duration >= 60)
    gain = (parts["altitude_m"].last() - parts["altitude_m"].first())[complete]
    return {
        "climb_circling_ms": round(climb, 2), "thermal_lift_peak_ms": round(lift_peak, 2), "glide_speed_ms": round(glide_speed, 2), "glide_vz_ms": round(glide_sink, 2),
        "thermal_entries": int(entries.sum()), "glide_km": round(glide_km),
        "gain_per_climb_m": round(float(gain.median()), 1) if len(gain) else None,
        "circling_s_median": float(duration.median()),
        "thermal_distance_km": round(distance_km, 2),
        "thermal_density_per_km2": round(1.0 / max(distance_km * 2 * CORE_M / 1000.0, 1e-3), 3),
        "thermal_lifetime_s": THERMAL_LIFETIME_S,
        "thermal_core_m": CORE_M,
    }


def _neighbour_arrays(table, sel):
    sub = table.iloc[sel].sort_values(["t"]).reset_index()
    sizes = sub.groupby("t")["t"].transform("size").to_numpy()
    result = {name: np.zeros(len(sub)) for name in fx.SOCIAL}
    lat, lon, z = sub["latitude"].to_numpy(), sub["longitude"].to_numpy(), sub["altitude_m"].to_numpy(dtype=float)
    heading = np.nan_to_num(sub["heading"].to_numpy(dtype=float))
    vz = np.nan_to_num(sub["vz"].to_numpy(dtype=float))
    turn = np.nan_to_num(sub["turn"].to_numpy(dtype=float))
    k_lat = np.radians(1.0) * geo.EARTH_RADIUS_M
    chunks = []
    for size in np.unique(sizes):
        groups = np.flatnonzero(sizes == size).reshape(-1, size)
        chunks += np.array_split(groups, int(np.ceil(groups.size * size / 2_000_000)))
    for index in chunks:
        size = index.shape[1]
        g = lambda a: a[index]
        la, lo, zz, hh, vv, tt = map(g, (lat, lon, z, heading, vz, turn))
        dx = (lo[:, None, :] - lo[:, :, None]) * k_lat * np.cos(np.radians(la[:, :, None]))
        dy = (la[:, None, :] - la[:, :, None]) * k_lat
        dz = zz[:, None, :] - zz[:, :, None]
        valid = ~np.eye(size, dtype=bool)[None].repeat(len(index), axis=0)
        flat = lambda a: a.reshape(-1, size)
        social = fx.social_features(hh.reshape(-1), flat(dx), flat(dy), flat(dz),
                                    flat(np.broadcast_to(hh[:, None, :], dx.shape)), flat(np.broadcast_to(vv[:, None, :], dx.shape)),
                                    flat(np.broadcast_to(tt[:, None, :], dx.shape)), flat(valid))
        for name, values in social.items():
            result[name][index.reshape(-1)] = values
    out = pd.DataFrame(result, index=sub["index"].to_numpy())
    return out


def build_rows(b, observations, dem, sample_every=SAMPLE_EVERY_S):
    ok = b["speed"].between(*CLEAN["speed"]) & b["agl"].between(*CLEAN["agl"])
    for column in ("turn_next", "vz_next", "dspeed_next", "vz"):
        ok &= b[column].between(*CLEAN.get(column, (-np.inf, np.inf)))
    ok &= b["turn"].notna() & b["goal_dx"].notna()
    sampled = (b["t"] % sample_every == 0).to_numpy()
    focal = np.flatnonzero(ok.to_numpy() & sampled)
    log.info("%d tanítósor, társak és termikek…", len(focal))
    social = _neighbour_arrays(b, np.flatnonzero(sampled)).loc[focal]
    rows = b.iloc[focal]
    tdx, tdy, tage, tvalid = flock_data.nearest_thermal(rows, observations)
    log.info("domborzati jellemzők…")
    terrain = dem_module.terrain_features(dem, rows["latitude"].to_numpy(), rows["longitude"].to_numpy(),
                                          rows["heading"].to_numpy(dtype=float), rows["wind_u"].to_numpy(dtype=float),
                                          rows["wind_v"].to_numpy(dtype=float))
    own = {"speed": rows["speed"].to_numpy(dtype=float), "heading": rows["heading"].to_numpy(dtype=float),
           "vz": rows["vz"].to_numpy(dtype=float), "vz_5s": rows["vz_5s"].to_numpy(dtype=float),
           "turn": rows["turn"].to_numpy(dtype=float), "turn_3s": np.nan_to_num(rows["turn_3s"].to_numpy(dtype=float)),
           "turn_10s": np.nan_to_num(rows["turn_10s"].to_numpy(dtype=float)), "agl": rows["agl"].to_numpy(dtype=float)}
    atmosphere = {"solar_hour": rows["solar_hour"].to_numpy(dtype=float), "blh": rows["blh"].to_numpy(dtype=float),
                  "wind_u": rows["wind_u"].to_numpy(dtype=float), "wind_v": rows["wind_v"].to_numpy(dtype=float)}
    goal = {"dx": rows["goal_dx"].to_numpy(dtype=float), "dy": rows["goal_dy"].to_numpy(dtype=float)}
    X = fx.feature_matrix(own, atmosphere, goal, terrain, {name: social[name].to_numpy() for name in fx.SOCIAL},
                          {"dx": tdx, "dy": tdy, "age": tage, "valid": tvalid})
    targets = {"turn": rows["turn_next"].to_numpy(dtype=float), "vz": rows["vz_next"].to_numpy(dtype=float),
               "dspeed": rows["dspeed_next"].to_numpy(dtype=float)}
    meta = rows[["individual", "burst", "t", "day", "circling", "agl", "ground_m"]].reset_index(drop=True)
    meta["slope"] = np.hypot(terrain["slope_fwd"], terrain["slope_right"])
    return X, targets, meta


def random_mirror(X, turn, rng):
    flip = rng.random(len(X)) < 0.5
    X = X.copy()
    X[flip] = fx.mirror(X[flip])
    return X, np.where(flip, -turn, turn)


def baselines(train_targets, test_targets, train_X, test_X):
    previous = {"turn": fx.FEATURES.index("turn"), "vz": fx.FEATURES.index("vz")}
    out = {}
    for name, edges in HEADS.items():
        low, high = LIMITS[name]
        train_bins = bin_of(np.clip(train_targets[name], low, high), edges)
        test_bins = bin_of(np.clip(test_targets[name], low, high), edges)
        k = len(edges) - 1
        marginal = (np.bincount(train_bins, minlength=k) + 1.0) / (len(train_bins) + k)
        result = {"marginal": float(-np.log(marginal[test_bins]).mean())}
        if name in previous:
            prev_train = bin_of(np.clip(train_X[:, previous[name]], low, high), edges)
            prev_test = bin_of(np.clip(test_X[:, previous[name]], low, high), edges)
            table = np.ones((k, k))
            np.add.at(table, (prev_train, train_bins), 1.0)
            table /= table.sum(axis=1, keepdims=True)
            result["persistence"] = float(-np.log(table[prev_test, test_bins]).mean())
        out[name] = result
    return out


def train(session, cache_dir, seed=0, dagger_rounds=DAGGER_ROUNDS, evaluate=True):
    started = time.time()
    cache_dir = Path(cache_dir)
    b, info = flock_data.load_environment(session, cache_dir)
    train_days, holdout_days = split_days(b)
    stats = flight_statistics(b)
    observations = flock_data.thermal_observations(b)
    dem = dem_module.TileDem(session, cache_dir)
    X, targets, meta = build_rows(b, observations, dem)
    stats["tagged_neighbours_p90"] = float(np.percentile(X[:, fx.FEATURES.index("n_1000")], 90))
    is_test = meta["day"].isin(holdout_days).to_numpy()
    is_train = meta["day"].isin(train_days).to_numpy()
    rng = np.random.default_rng(seed)
    X_train, turn_train = random_mirror(X[is_train], targets["turn"][is_train], rng)
    train_targets = {"turn": turn_train, "vz": targets["vz"][is_train], "dspeed": targets["dspeed"][is_train]}
    test_targets = {name: values[is_test] for name, values in targets.items()}
    policy = FlightPolicy(fx.FEATURES)
    policy.fit(X_train, train_targets["turn"], train_targets["vz"], train_targets["dspeed"], seed=seed, log=log.info)
    imitation = policy.log_losses(X[is_test], test_targets["turn"], test_targets["vz"], test_targets["dspeed"])
    corrections, rounds = [], []
    for round_ in range(dagger_rounds):
        log.info("javító kör %d / %d: a modell repül a tanítónapok rajhelyzeteiből", round_ + 1, dagger_rounds)
        Xd, targets_d, summary = dagger.collect({"policy": policy, "drift_factor": info["drift_factor"], "flight": stats},
                                                b, observations, dem, train_days, session, cache_dir, rng)
        Xd, turn_d = random_mirror(Xd, targets_d["turn"], rng)
        corrections.append((Xd, {**targets_d, "turn": turn_d}))
        summary["round"] = round_ + 1
        rounds.append(summary)
        log.info("javító sorok: %d (%d raj)", summary["rows"], summary["flocks"])
        X_fit = np.vstack([X_train] + [c[0] for c in corrections])
        fit_targets = {name: np.concatenate([train_targets[name]] + [c[1][name] for c in corrections]) for name in HEADS}
        weight = np.concatenate([np.ones(len(X_train))] + [np.full(len(c[0]), dagger.WEIGHT) for c in corrections])
        policy = FlightPolicy(fx.FEATURES)
        policy.fit(X_fit, fit_targets["turn"], fit_targets["vz"], fit_targets["dspeed"], weight=weight, seed=seed, log=log.info)
    policy.temperature = dict(DEFAULT_TEMPERATURE)
    losses = policy.log_losses(X[is_test], test_targets["turn"], test_targets["vz"], test_targets["dspeed"])
    reference = baselines(train_targets, test_targets, X_train, X[is_test])
    details = {
        "version": __version__,
        "trained": time.strftime("%Y-%m-%d %H:%M"),
        "data": {"dataset": "Fall migration of white storks in 2014 (Movebank, CC0)", "birds": int(b["individual"].nunique()),
                 "bird_seconds": int(len(b)), "training_rows": int(is_train.sum()), "test_rows": int(is_test.sum()),
                 "sample_every_s": SAMPLE_EVERY_S, "train_days": len(train_days), "holdout_days": len(holdout_days),
                 "holdout": [str(pd.Timestamp(d * 86400, unit="s").date()) for d in holdout_days]},
        "environment": info,
        "flight": stats,
        "features": fx.FEATURES,
        "log_loss": {name: {"model": round(losses[name], 3), "imitation": round(imitation[name], 3),
                            **{k: round(v, 3) for k, v in reference[name].items()}} for name in HEADS},
        "corrections": rounds,
        "iterations": {name: int(head.classifier.n_iter_) for name, head in policy.heads.items()},
    }
    details["seconds"] = round(time.time() - started)
    bundle = {"policy": policy, "drift_factor": info["drift_factor"], "flight": stats, "details": details}
    if evaluate:
        from movingbirds.ml import evaluate as evaluation

        details["closed_loop"], policy.temperature = evaluation.evaluate(bundle, b, observations, dem, train_days, holdout_days,
                                                                         session, cache_dir, seed=seed, temperatures=TEMPERATURES)
        details["temperature"] = policy.temperature
    details["seconds"] = round(time.time() - started)
    path = model_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    (path.parent / DETAILS_FILE).write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle, details


def load(cache_dir):
    path = model_path(cache_dir)
    if not path.exists():
        raise ValueError(f"Nincs repülési modell: {path} – futtasd előbb: python -m movingbirds train-flock")
    return joblib.load(path)


def _thousands(number):
    return f"{int(number):,}".replace(",", " ")


def describe(details):
    data, flight = details["data"], details["flight"]
    lines = [
        f"Adat: {data['birds']} gólya, {_thousands(data['bird_seconds'])} madár-másodperc; tanítósor {_thousands(data['training_rows'])} "
        f"({data['train_days']} nap), ellenőrzés {_thousands(data['test_rows'])} ({data['holdout_days']} kihagyott nap)",
        f"Termiksodródás: a 100 m-es szél {details['environment']['drift_factor']:.2f}-szerese; körözve {flight['climb_circling_ms']:+.2f} m/s, "
        f"siklás {flight['glide_speed_ms']:.1f} m/s és {flight['glide_vz_ms']:+.2f} m/s; két termik között "
        f"~{flight['thermal_distance_km']:.1f} km siklás ({flight['thermal_entries']} termikbe lépésből)",
        "Egylépéses log loss a kihagyott napokon (kisebb a jobb):",
    ]
    for name, row in details["log_loss"].items():
        persistence = f", ugyanúgy folytatja {row['persistence']:.3f}" if "persistence" in row else ""
        imitation = f" (javító sorok nélkül {row['imitation']:.3f})" if "imitation" in row and details.get("corrections") else ""
        lines.append(f"  {name:7s} modell {row['model']:.3f}{imitation}, csak az eloszlás {row['marginal']:.3f}{persistence}")
    for summary in details.get("corrections", []):
        lines.append(f"Javító kör {summary['round']}: a modell {summary['flocks']} valódi rajhelyzetből repült "
                     f"{summary['horizon_s']} mp-ig; {_thousands(summary['rows'])} javító sor {summary['weight']:g}-szoros súllyal")
    if "closed_loop" in details:
        from movingbirds.ml import evaluate as evaluation

        lines += evaluation.describe(details["closed_loop"])
    lines.append(f"Idő: {details['seconds'] // 60} perc")
    return lines
