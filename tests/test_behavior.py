import math

import numpy as np
import pandas as pd
import pytest

from movingbirds import behavior

METERS_PER_DEG_LAT = math.radians(1) * behavior.EARTH_RADIUS_M
START = pd.Timestamp("2014-08-25 10:00:00", tz="UTC")
DURATION_S = 240


def track(name, x, y, z, lat0=47.0, lon0=8.0):
    seconds = np.arange(len(x))
    return pd.DataFrame({
        "individual": name,
        "timestamp": START + pd.to_timedelta(seconds, unit="s"),
        "latitude": lat0 + np.asarray(y) / METERS_PER_DEG_LAT,
        "longitude": lon0 + np.asarray(x) / (METERS_PER_DEG_LAT * math.cos(math.radians(lat0))),
        "height_m": np.asarray(z, dtype=float),
    })


def glider(heading_deg, speed=12.0, offset=(0.0, 0.0)):
    heading = np.radians(heading_deg)
    x = offset[0] + np.cumsum(speed * np.sin(heading))
    y = offset[1] + np.cumsum(speed * np.cos(heading))
    return x, y, 800 - 0.8 * np.arange(len(heading))


@pytest.fixture(scope="module")
def tracks():
    t = np.arange(DURATION_S)
    lead_heading = 90 + 20 * np.sin(2 * np.pi * t / 60)
    follow_heading = 90 + 20 * np.sin(2 * np.pi * (t - 2) / 60)
    lead = track("lead", *glider(lead_heading))
    follow = track("follow", *glider(follow_heading, offset=(0.0, 20.0)))
    omega = np.radians(20.0)
    circler = track("circler", 3000 + 30 * np.cos(omega * t), 3000 + 30 * np.sin(omega * t), 600 + 1.0 * t)
    sitter = track("sitter", np.zeros(DURATION_S), np.zeros(DURATION_S) - 3000, np.full(DURATION_S, 300.0))
    return pd.concat([lead, follow, circler, sitter], ignore_index=True)


@pytest.fixture(scope="module")
def kinematics(tracks):
    return behavior.add_kinematics(tracks)


def test_kinematics_recovers_speed_and_flight_modes(kinematics):
    lead = kinematics[kinematics.individual == "lead"]
    assert lead.speed.median() == pytest.approx(12.0, rel=0.02)
    assert (kinematics[kinematics.individual == "sitter"]["mode"] == "ground").all()
    circler = kinematics[kinematics.individual == "circler"]
    assert (circler["mode"] == "circling").mean() > 0.9


def test_flight_statistics_measure_thermal_circling(kinematics):
    flight = behavior.flight_statistics(kinematics)
    assert flight["circling_turn_rate_deg_s"] == pytest.approx(20.0, abs=0.5)
    assert flight["circling_radius_m"] == pytest.approx(30.0, rel=0.05)
    assert flight["thermal_climb_ms"] == pytest.approx(1.0, abs=0.05)
    assert flight["glide_vertical_ms"] == pytest.approx(-0.8, abs=0.05)
    assert flight["speed_variation_between_individuals"] == 0.0


def true_lead_follow_distance(tracks):
    lead, follow = (tracks[tracks.individual == name].reset_index() for name in ("lead", "follow"))
    dy = (follow.latitude - lead.latitude) * METERS_PER_DEG_LAT
    dx = (follow.longitude - lead.longitude) * METERS_PER_DEG_LAT * math.cos(math.radians(47.0))
    return float(np.median(np.hypot(dx, dy)))


def test_group_statistics_measure_neighbour_distance(tracks, kinematics):
    group, close_pairs = behavior.group_statistics(kinematics)
    expected = true_lead_follow_distance(tracks)
    assert group["nearest_neighbour_m"]["all"]["p50"] == pytest.approx(expected, rel=0.1)
    assert {(a, b) for _, a, b in close_pairs} <= {("follow", "lead"), ("lead", "follow")}
    assert group["samples"]["bird_seconds"] > 0


def test_correlation_delay_finds_the_two_second_lag(kinematics):
    _, close_pairs = behavior.group_statistics(kinematics)
    delay = behavior.correlation_delay(kinematics, close_pairs)
    assert delay["pairs_analysed"] > 0
    assert delay["median_s"] == 2.0
    assert delay["leader_follower_fraction"] == 1.0


def test_analyse_summarises_flight_group_and_delay(tracks):
    profile = behavior.analyse(tracks, {"title": "teszt"})
    assert set(profile) == {"source", "flight", "group", "following_delay"}
    assert profile["source"]["individuals"] == 4
    assert profile["following_delay"]["mean_s"] == pytest.approx(2.0, abs=0.1)
    gliding = profile["group"]["nearest_neighbour_m"]["gliding"]["p50"]
    assert gliding == pytest.approx(true_lead_follow_distance(tracks), rel=0.1)
