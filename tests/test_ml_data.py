import numpy as np
import pandas as pd
import pytest

from movingbirds.ml import flock_data, geo
from movingbirds.ml.policy import FlightPolicy, Head, bin_of


def raw_track(bird, t0, seconds, x, y, z, lat0=43.0, lon0=0.0):
    projection = geo.LocalProjection(lat0, lon0)
    lat, lon = projection.to_latlon(x, y)
    return pd.DataFrame({"individual": bird, "t": t0 + np.arange(seconds), "latitude": lat, "longitude": lon,
                         "altitude_m": np.asarray(z, dtype=np.float32)})


def circling_track(bird="a", t0=1_408_870_800, seconds=180, rate=20.0, radius=30.0, drift=(0.0, 0.0), climb=1.0):
    t = np.arange(seconds)
    angle = np.radians(rate * t)
    x = radius * np.sin(angle) + drift[0] * t
    y = radius * np.cos(angle) + drift[1] * t
    return raw_track(bird, t0, seconds, x, y, 500.0 + climb * t)


def test_bursts_split_on_gaps_and_short_runs_are_dropped():
    a = raw_track("a", 1000, 100, np.arange(100) * 10.0, np.zeros(100), np.full(100, 500.0))
    b = raw_track("a", 2000, 30, np.zeros(30), np.zeros(30), np.full(30, 500.0))
    c = raw_track("b", 1000, 80, np.zeros(80), np.arange(80) * 10.0, np.full(80, 500.0))
    raw = pd.concat([a.drop(index=[50]), b, c], ignore_index=True)
    raw["individual"] = raw["individual"].astype("category")
    bursts = flock_data.split_bursts(raw)
    assert bursts.groupby("burst").size().tolist() == [99, 80]


def test_kinematics_of_straight_level_flight():
    raw = raw_track("a", 1000, 120, np.arange(120) * 12.0, np.zeros(120), np.full(120, 600.0))
    raw["burst"] = 0
    k = flock_data.kinematics(raw)
    middle = k.iloc[10:-10]
    assert np.hypot(middle["gvx"], middle["gvy"]).to_numpy() == pytest.approx(12.0, rel=1e-3)
    assert middle["vz"].abs().max() < 1e-3


def prepared(frames, wind=(0.0, 0.0)):
    raw = pd.concat(frames, ignore_index=True)
    raw["individual"] = raw["individual"].astype("category")
    bursts = flock_data.kinematics(flock_data.split_bursts(raw))
    bursts["individual"] = bursts["individual"].astype("category")
    return bursts.assign(wind_u=np.float32(wind[0]), wind_v=np.float32(wind[1]), blh=np.float32(1000.0),
                         ground_m=np.float32(0.0), agl=bursts["altitude_m"].astype(np.float32))


def test_circling_is_detected_and_thermal_drift_is_measured():
    b = prepared([circling_track(drift=(3.0, 0.0), seconds=240)], wind=(6.0, 0.0))
    ground = b.assign(heading=geo.compass_heading(b["gvx"], b["gvy"]))
    circling, _ = flock_data.detect_circling(ground, flock_data.turn_rate(ground, "heading"))
    assert circling.mean() > 0.8
    factor, samples = flock_data.thermal_drift_factor(b, circling)
    assert samples == 1 and factor == pytest.approx(0.5, abs=0.05)
    air = flock_data.add_air_motion(b, factor)
    middle = air.iloc[30:-30]
    assert middle["turn"].median() == pytest.approx(20.0, abs=1.0)
    assert middle["vz_next"].median() == pytest.approx(1.0, abs=0.05)


def test_daily_goal_is_the_last_fix_of_the_day():
    morning = raw_track("a", 1_408_870_800, 100, np.arange(100) * 10.0, np.zeros(100), np.full(100, 500.0))
    evening = raw_track("a", 1_408_870_800 + 6 * 3600, 100, 50000.0 + np.arange(100) * 10.0, np.zeros(100), np.full(100, 500.0))
    b = flock_data.add_daily_goal(prepared([morning, evening]))
    first = b.iloc[0]
    assert first["goal_dx"] == pytest.approx(50990.0, rel=1e-3) and abs(first["goal_dy"]) < 1.0


def test_thermals_come_only_from_other_birds_and_the_past():
    a = circling_track("a", seconds=120)
    b_track = raw_track("b", 1_408_870_800, 120, 400.0 + np.arange(120) * 10.0, np.zeros(120), np.full(120, 600.0))
    table = flock_data.add_air_motion(prepared([a, b_track]), 0.0)
    observations = flock_data.thermal_observations(table)
    assert len(observations) > 0 and set(observations["bird"]) == {table["individual"].cat.categories.get_loc("a")}
    dx, dy, age, valid = flock_data.nearest_thermal(table, observations)
    is_a = (table["individual"] == "a").to_numpy()
    assert not valid[is_a].any()
    later = ~is_a & (table["t"] > table["t"].min() + 60).to_numpy()
    assert valid[later].all() and (age[later] >= 0).all() and (age[later] <= 600).all()


def test_head_samples_inside_the_chosen_bin_and_temperature_sharpens():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 3)).astype(np.float32)
    y = np.where(X[:, 0] > 0, 15.0, -15.0) + rng.normal(0, 1.0, 4000)
    head = Head("turn", np.array([-np.inf, -10, 10, np.inf])).fit(X, y)
    proba = head.proba(np.array([[2.0, 0, 0], [-2.0, 0, 0]], dtype=np.float32))
    assert proba[0, 2] > 0.9 and proba[1, 0] > 0.9
    values = head.sample(np.array([[0.2, 0.3, 0.5]] * 3), np.array([0.1, 0.4, 0.9]))
    assert bin_of(values, head.edges).tolist() == [0, 1, 2]
    sharp = head.sample(np.array([[0.2, 0.3, 0.5]]), np.array([0.45]), temperature=0.25)
    assert bin_of(sharp, head.edges)[0] == 2


def test_policy_chain_learns_from_synthetic_turns():
    rng = np.random.default_rng(1)
    n = 6000
    X = rng.normal(size=(n, 4)).astype(np.float32)
    turn = 20.0 * np.tanh(X[:, 0]) + rng.normal(0, 2, n)
    vz = 0.05 * np.abs(turn) - 0.5 + rng.normal(0, 0.2, n)
    dspeed = rng.normal(0, 0.3, n)
    policy = FlightPolicy(["a", "b", "c", "d"]).fit(X, turn, vz, dspeed)
    test = np.array([[2.0, 0, 0, 0], [-2.0, 0, 0, 0]], dtype=np.float32)
    t, v, s = policy.act(test, np.zeros((3, 2)))
    assert t[0] > 10 and t[1] < -10 and (v > -0.5).all()
    losses = policy.log_losses(X[:500], turn[:500], vz[:500], dspeed[:500])
    assert losses["turn"] < 1.5
    for name, head in policy.heads.items():
        inputs = X[:300] if name == "turn" else np.hstack([X[:300], rng.normal(0, 5, (300, 1 if name == "vz" else 2)).astype(np.float32)])
        assert np.abs(head.fast.proba(inputs) - head.classifier.predict_proba(inputs)).max() < 1e-9
