from datetime import date

import numpy as np
import pytest

from movingbirds.ml import dem as dem_module
from movingbirds.ml import features as fx
from movingbirds.ml import geo
from tests.ml_fakes import FlatDem


def test_projection_round_trip_matches_the_blender_scene():
    projection = geo.LocalProjection(43.0, -0.12)
    x, y = projection.to_xy(43.01, -0.1)
    lat, lon = projection.to_latlon(x, y)
    assert (lat, lon) == pytest.approx((43.01, -0.1))
    assert x == pytest.approx(np.radians(0.02) * geo.EARTH_RADIUS_M * np.cos(np.radians(43.0)))


def test_angles_and_bank():
    assert geo.wrap_deg(350.0) == -10.0 and geo.wrap_deg(-190.0) == 170.0
    assert geo.compass_heading(1.0, 0.0) == 90.0 and geo.compass_heading(0.0, -1.0) == 180.0
    assert geo.bank_angle_deg(10.0, 20.0) > 0 > geo.bank_angle_deg(10.0, -20.0)
    assert geo.bank_angle_deg(10.0, 20.0) == pytest.approx(np.degrees(np.arctan(10 * np.radians(20) / 9.81)))


def test_solar_time_round_trip_and_noon_sun():
    moment = geo.solar_to_utc(date(2014, 8, 24), 11.0, -0.12)
    assert geo.solar_hour_of(moment.timestamp(), -0.12) == pytest.approx(11.0, abs=0.02)
    noon = geo.sun_position(date(2014, 6, 21), 12.0, 47.0, 19.0)
    assert noon["elevation_deg"] == pytest.approx(90 - 47 + 23.44, abs=0.5) and noon["azimuth_deg"] == pytest.approx(180, abs=1)
    morning = geo.sun_position(date(2014, 8, 24), 9.0, 43.0, 0.0)
    assert 90 < morning["azimuth_deg"] < 180


def test_sun_direction_matches_the_sun_position_and_is_a_unit_vector():
    for hour in (7.0, 12.0, 17.5):
        moment = geo.solar_to_utc(date(2014, 8, 26), hour, 2.58).timestamp()
        east, north, up = geo.sun_direction(np.array([moment, moment]), 42.64, 2.58)
        expected = geo.sun_position(date(2014, 8, 26), hour, 42.64, 2.58)
        assert np.hypot(np.hypot(east, north), up) == pytest.approx(1.0)
        assert np.degrees(np.arcsin(up[0])) == pytest.approx(expected["elevation_deg"], abs=0.1)
        assert geo.compass_heading(east[0], north[0]) == pytest.approx(expected["azimuth_deg"], abs=0.2)


def neighbours(*points):
    rows = np.array(points, dtype=float).T[:, None, :]
    dx, dy, dz, heading = rows
    valid = np.ones(dx.shape, dtype=bool)
    return fx.social_features(np.array([0.0]), dx, dy, dz, heading, np.zeros(dx.shape), np.zeros(dx.shape), valid)


def test_social_features_are_in_the_bird_frame():
    social = neighbours((24.0, 32.0, 5.0, 90.0), (500.0, 0.0, 0.0, 0.0), (0.0, -2000.0, 0.0, 0.0))
    assert social["n_50"][0] == 1 and social["n_200"][0] == 1 and social["n_1000"][0] == 2
    assert social["nn_dist"][0] == pytest.approx(40.0)
    assert social["nn_fwd"][0] == pytest.approx(32.0) and social["nn_right"][0] == pytest.approx(24.0)
    assert social["nn_heading_sin"][0] == pytest.approx(1.0)
    assert social["local_n"][0] == 1 and social["flock_right"][0] == pytest.approx(262.0)


def test_no_neighbours_gives_neutral_values():
    empty = np.zeros((2, 0))
    social = fx.social_features(np.zeros(2), empty, empty, empty, empty, empty, empty, empty.astype(bool))
    assert social["nn_dist"].tolist() == [fx.NO_NEIGHBOUR_M] * 2 and social["nn_heading_cos"].tolist() == [1.0, 1.0]
    invisible = neighbours((10.0, 10.0, 0.0, 0.0))
    assert invisible["n_50"][0] == 1


def sample_matrix(heading=0.0, crosswind=2.0):
    n = 1
    own = {"speed": np.array([11.0]), "heading": np.array([heading]), "vz": np.array([0.5]), "vz_5s": np.array([0.4]),
           "turn": np.array([12.0]), "turn_3s": np.array([10.0]), "turn_10s": np.array([8.0]), "agl": np.array([400.0])}
    atmosphere = {"solar_hour": np.array([12.0]), "blh": np.array([1000.0]), "wind_u": np.array([crosswind]), "wind_v": np.array([1.0])}
    terrain = {name: np.array([0.01]) for name in ("slope_fwd", "slope_right", "prominence", "rise_1km", "rise_3km", "orographic")}
    social = neighbours((30.0, 40.0, 5.0, 90.0))
    thermal = {"dx": np.array([300.0]), "dy": np.array([400.0]), "age": np.array([30.0]), "valid": np.array([True])}
    return fx.feature_matrix(own, atmosphere, {"dx": np.array([1000.0]), "dy": np.array([1000.0])}, terrain, social, thermal)[:n]


def test_feature_matrix_columns_and_mirror():
    X = sample_matrix()
    assert X.shape == (1, len(fx.FEATURES)) and X.dtype == np.float32
    row = dict(zip(fx.FEATURES, X[0]))
    assert row["tailwind"] == pytest.approx(1.0) and row["crosswind"] == pytest.approx(2.0)
    assert row["goal_sin"] == pytest.approx(np.sqrt(0.5)) and row["goal_log_km"] == pytest.approx(np.log10(np.sqrt(2)))
    assert row["thermal_dist"] == pytest.approx(500.0) and row["thermal_right"] == pytest.approx(300.0)
    mirrored = dict(zip(fx.FEATURES, fx.mirror(X)[0]))
    for name in fx.FEATURES:
        expected = -row[name] if name in fx.MIRRORED else row[name]
        assert mirrored[name] == pytest.approx(expected)


def test_far_or_unknown_thermal_is_reported_as_none():
    own = {k: np.zeros(1) for k in ("speed", "heading", "vz", "vz_5s", "turn", "turn_3s", "turn_10s", "agl")}
    atmosphere = {"solar_hour": np.ones(1), "blh": np.ones(1) * 900, "wind_u": np.zeros(1), "wind_v": np.zeros(1)}
    terrain = {name: np.zeros(1) for name in fx.TERRAIN}
    social = neighbours((5000.0, 0.0, 0.0, 0.0))
    thermal = {"dx": np.array([8000.0]), "dy": np.array([0.0]), "age": np.array([10.0]), "valid": np.array([True])}
    row = dict(zip(fx.FEATURES, fx.feature_matrix(own, atmosphere, {"dx": np.ones(1), "dy": np.ones(1)}, terrain, social, thermal)[0]))
    assert row["thermal_dist"] == fx.NO_THERMAL_M and row["thermal_age"] == fx.THERMAL_AGE_MAX_S and row["thermal_fwd"] == 0


def tilted(latitude, longitude):
    return (longitude - 0.0) * dem_module.METERS_PER_DEG * np.cos(np.radians(43.0)) * 0.1 + 500.0


def hill(latitude, longitude):
    x = longitude * dem_module.METERS_PER_DEG * np.cos(np.radians(43.0))
    y = (latitude - 43.0) * dem_module.METERS_PER_DEG
    return 300.0 + 400.0 * np.exp(-(x ** 2 + y ** 2) / (2 * 1200.0 ** 2))


def test_terrain_features_on_a_slope_and_a_hill():
    lat, lon = np.array([43.0, 43.0]), np.array([0.0, 0.0])
    east = dem_module.terrain_features(FlatDem(tilted), lat, lon, np.array([90.0, 0.0]), np.array([5.0, 5.0]), np.zeros(2))
    assert east["slope_fwd"][0] == pytest.approx(0.1, rel=1e-3) and east["slope_right"][0] == pytest.approx(0.0, abs=1e-6)
    assert east["slope_fwd"][1] == pytest.approx(0.0, abs=1e-6) and east["slope_right"][1] == pytest.approx(0.1, rel=1e-3)
    assert east["rise_1km"][0] == pytest.approx(100.0, rel=1e-3) and east["rise_3km"][0] == pytest.approx(300.0, rel=1e-3)
    assert east["orographic"] == pytest.approx([0.5, 0.5], rel=1e-3)
    top = dem_module.terrain_features(FlatDem(hill), lat[:1], lon[:1], np.zeros(1), np.zeros(1), np.zeros(1))
    valley = dem_module.terrain_features(FlatDem(lambda la, lo: 1000.0 - hill(la, lo)), lat[:1], lon[:1], np.zeros(1), np.zeros(1), np.zeros(1))
    assert top["prominence"][0] > 100.0 and valley["prominence"][0] < -100.0
    assert top["rise_1km"][0] < 0.0


def test_tile_dem_samples_each_tile_once(monkeypatch, tmp_path):
    from movingbirds.sources import terraintiles

    loaded = []

    def fake_tile(session, zoom, x, y, cache_dir=None):
        loaded.append((x, y))
        return np.full((256, 256), float(x % 7))

    monkeypatch.setattr(terraintiles, "load_tile", fake_tile)
    tiles = dem_module.TileDem(None, tmp_path)
    lat = np.linspace(43.0, 43.5, 1000)
    heights = tiles.heights(lat, np.full_like(lat, 0.3))
    assert heights.shape == (1000,) and len(loaded) == len(set(loaded))
    tiles.heights(lat, np.full_like(lat, 0.3))
    assert len(loaded) == len(set(loaded))
