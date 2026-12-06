import numpy as np
import pytest

from movingbirds.ml import simulate
from tests.ml_fakes import SteerToGoal, flat_environment


def make_flock(count=6, policy=None, seed=0, **environment):
    rng = np.random.default_rng(seed)
    thermals = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0), rng)
    return simulate.Flock(policy or SteerToGoal(), flat_environment(**environment), thermals, count, rng)


def test_birds_take_off_fly_to_the_goal_and_land_near_it():
    flock = make_flock()
    flock.place_ground(np.arange(6) * 3.0, np.zeros(6), np.zeros(6))
    flock.set_goal((2500.0, 1500.0), depart_now=True)
    phases_seen = set()
    for _ in range(1500):
        _, pose = flock.step()
        phases_seen |= set(flock.phase.tolist())
        if (flock.phase == simulate.LANDED).all():
            break
    assert (flock.phase == simulate.LANDED).all()
    assert {simulate.TAKEOFF, simulate.AIR, simulate.LANDING} <= phases_seen
    assert np.hypot(flock.x - 2500.0, flock.y - 1500.0).max() < simulate.LANDING_SPREAD_M + simulate.TOUCHDOWN_M[0]
    assert np.allclose(flock.z, 0.0) and (flock.speed == 0).all()


def test_a_split_flock_rejoins_its_main_group_not_the_empty_point_between_the_groups():
    flock = make_flock(count=8)
    x = np.r_[np.arange(4) * 20.0, 2000.0 + np.arange(4) * 20.0]
    flock.place_air(x, np.zeros(8), np.full(8, 300.0), np.full(8, 10.0), np.zeros(8), np.zeros(8))
    flock.set_goal((5000.0, 5000.0))
    flock.step()
    assert flock.guards.counts["cohesion"] == 4
    assert (flock.heading[:4] == pytest.approx(simulate.COHESION_TURN))
    flock = make_flock(count=8)
    x = np.r_[np.arange(5) * 20.0, 2000.0 + np.arange(3) * 20.0]
    flock.place_air(x, np.zeros(8), np.full(8, 300.0), np.full(8, 10.0), np.zeros(8), np.zeros(8))
    flock.set_goal((5000.0, 5000.0))
    flock.step()
    assert flock.guards.counts["cohesion"] == 3
    assert (flock.heading[5:] == pytest.approx(360.0 - simulate.COHESION_TURN))


def test_departures_are_staggered_and_one_bird_leaves_at_once():
    flock = make_flock(count=20)
    flock.place_ground(np.arange(20) * 3.0, np.zeros(20), np.zeros(20))
    flock.set_goal((5000.0, 0.0), depart_now=True)
    delays = flock.depart - flock.second
    assert delays.min() == 0.0 and delays.max() <= simulate.DEPARTURE_MAX_S
    assert np.median(delays) > 1.0


def test_low_birds_climb_and_never_go_below_the_terrain():
    flock = make_flock(count=3, policy=SteerToGoal(climb=-3.0))
    flock.place_air([0, 100, 200], [0, 0, 0], [30, 30, 30], [10, 10, 10], [90, 90, 90], [0, 0, 0])
    flock.goal_points = np.array([[50000.0, 0.0]] * 3)
    for _ in range(30):
        flock.step()
    assert (flock.z >= simulate.TERRAIN_MIN_M).all()
    assert flock.guards.counts["low"] > 0


def test_no_climb_without_lift():
    flock = make_flock(count=2, policy=SteerToGoal(climb=3.0))
    flock.place_air([0, 50], [0, 0], [500, 500], [10, 10], [0, 0], [0, 0])
    flock.goal_points = np.array([[0.0, 50000.0]] * 2)
    for _ in range(20):
        flock.step()
    assert np.all(flock.z <= 500 + 1e-6)
    assert flock.guards.counts["no_lift"] == 40


def test_thermal_lift_adds_to_the_birds_own_sink():
    rng = np.random.default_rng(0)
    thermals = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0, lift_ms=1.2, lift_spread=0.0), rng)
    thermals.update(0, np.zeros(2), 0.0, 0.0)
    thermals.add_known(np.array([0.0]), np.array([0.0]), 0.0)
    flock = simulate.Flock(SteerToGoal(climb=-0.5), flat_environment(drift=0.0), thermals, 2, rng)
    flock.place_air([0.0, 3000.0], [0.0, 0.0], [500.0, 500.0], [5.0, 5.0], [0.0, 0.0], [0.0, 0.0])
    flock.goal_points = np.array([[0.0, 50000.0], [3000.0, 50000.0]])
    flock.step()
    centre = 1.0 / (1.0 - (simulate.THERMAL_CIRCLE_M / thermals.settings.core_m) ** 2)
    lift = 1.2 * centre * simulate.thermal_profile(simulate.thermal_height_ratio(500.0, 1000.0))
    sink = simulate.GLIDE_SINK_MS
    assert flock.vz[0] == pytest.approx(sink + lift) and flock.vz[1] == pytest.approx(sink)


def test_thermal_lift_is_strongest_in_the_middle_and_ends_at_the_edge():
    rng = np.random.default_rng(0)
    field = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0, core_m=100.0, lift_ms=1.5, lift_spread=0.0), rng)
    field.add_known(np.array([0.0]), np.array([0.0]), 0.0)
    distance = np.array([0.0, simulate.THERMAL_CIRCLE_M, 70.0, 99.0, 101.0, 500.0])
    lift = field.lift(distance, np.zeros(len(distance)))
    assert lift[1] == pytest.approx(1.5)
    assert lift[0] > lift[1] > lift[2] > lift[3] > 0.0 and lift[4] == 0.0 and lift[5] == 0.0


def test_thermal_profile_is_strongest_low_in_the_boundary_layer_and_ends_at_its_top():
    r = np.array([0.0, 0.05, 0.227, 0.5, 0.8, 0.95])
    profile = simulate.thermal_profile(r)
    assert profile[0] == 0.0 and profile[2] == pytest.approx(1.0, abs=1e-3) and profile[-1] == 0.0
    assert profile[1] < profile[2] and profile[3] > profile[4] > profile[5]


def test_wind_drifts_birds_with_the_air_mass():
    flock = make_flock(count=1, wind=(4.0, 0.0), drift=0.5)
    flock.place_air([0.0], [0.0], [500.0], [10.0], [0.0], [0.0])
    flock.goal_points = np.array([[0.0, 1e6]])
    flock.step()
    assert flock.x[0] == np.float64(2.0)
    assert abs(flock.y[0] - 10.0) < 1e-9


def test_a_new_goal_after_landing_starts_a_new_departure():
    flock = make_flock(count=4)
    flock.place_ground(np.arange(4) * 3.0, np.zeros(4), np.zeros(4))
    flock.set_goal((1500.0, 0.0), depart_now=True)
    while not (flock.phase == simulate.LANDED).all():
        flock.step()
        assert flock.second < 2000
    flock.set_goal((1500.0, 2000.0))
    assert (flock.phase == simulate.GROUND).all() and (flock.depart >= flock.second).all()
    for _ in range(80):
        flock.step()
    assert (flock.phase != simulate.GROUND).any()


def test_thermal_becomes_known_when_a_bird_flies_into_it():
    rng = np.random.default_rng(0)
    field = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0, core_m=200.0), rng)
    field.update(0, np.zeros(2), 0.0, 0.0)
    field.x, field.y = np.array([500.0]), np.array([0.0])
    field.dies, field.seen, field.strength = np.array([1000.0]), np.array([-np.inf]), np.array([1.0])
    assert not field.nearest_known(np.array([0.0]), np.array([0.0]), 5)["valid"].any()
    inside = field.mark(np.array([450.0, 0.0]), np.array([0.0, 0.0]), 10)
    assert inside.tolist() == [True, False]
    known = field.nearest_known(np.array([0.0]), np.array([0.0]), 25)
    assert known["valid"][0] and known["dx"][0] == 500.0 and known["age"][0] == 15


def test_thermals_drift_and_die():
    rng = np.random.default_rng(1)
    field = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=1.0, lifetime_s=100.0, area_m=3000.0), rng)
    field.update(0, np.zeros(2), 0.0, 0.0)
    assert len(field.x) > 5
    x_before = field.x.copy()
    field.update(1, np.zeros(2), 2.0, 0.0)
    survivors = min(len(x_before), len(field.x))
    assert survivors > 0
    for t in range(2, 400):
        field.update(t, np.zeros(2), 0.0, 0.0)
    assert (field.dies > 399).all()


def test_corrections_steer_back_to_the_real_track():
    from movingbirds.ml import dagger

    def state(x, y=0.0, z=500.0, heading=0.0, speed=10.0):
        return {"x": np.array([x]), "y": np.array([y]), "z": np.array([z]), "heading": np.array([heading]), "speed": np.array([speed])}

    real = {**state(0.0), "tx": np.array([0.0]), "ty": np.array([50.0]),
            "turn_next": np.array([3.0]), "vz_next": np.array([0.5]), "dspeed_next": np.array([0.1])}
    calm = (np.zeros(1), np.zeros(1))
    same = dagger.corrected_targets(state(0.0), real, calm)
    assert same["turn"][0] == 3.0 and same["vz"][0] == 0.5 and same["dspeed"][0] == 0.1
    close = dagger.corrected_targets(state(-20.0), real, calm)
    assert close["turn"][0] == 3.0
    left = dagger.corrected_targets(state(-120.0), real, calm)
    assert 3.0 < left["turn"][0] <= 3.0 + dagger.MAX_FIX["turn"]
    right = dagger.corrected_targets(state(120.0), real, calm)
    assert 3.0 - dagger.MAX_FIX["turn"] <= right["turn"][0] < 3.0
    low_behind = dagger.corrected_targets(state(0.0, y=-150.0, z=400.0), real, calm)
    assert 0.5 < low_behind["vz"][0] <= 0.5 + dagger.MAX_FIX["vz"] and 0.1 < low_behind["dspeed"][0] <= 0.1 + dagger.MAX_FIX["dspeed"]


def test_a_known_thermal_waits_near_the_roost_at_departure():
    flock = make_flock(count=5)
    flock.place_ground(np.arange(5) * 3.0, np.zeros(5), np.zeros(5))
    flock.set_goal((5000.0, 0.0), depart_now=True)
    known = np.isfinite(flock.thermals.seen)
    assert known.sum() == 1
    distance = np.hypot(flock.thermals.x[known] - 6.0, flock.thermals.y[known])[0]
    assert simulate.STARTING_THERMAL_M[0] - 10 <= distance <= simulate.STARTING_THERMAL_M[1] + 10


def test_taking_off_birds_circle_around_the_middle_of_the_starting_thermal():
    flock = make_flock(count=5)
    flock.place_ground(np.arange(5) * 3.0, np.zeros(5), np.zeros(5))
    flock.set_goal((5000.0, 0.0), depart_now=True)
    known = np.isfinite(flock.thermals.seen)
    distances = []
    for _ in range(400):
        flock.step()
        if (flock.phase == simulate.TAKEOFF).all() and flock.second > 150:
            tx, ty = flock.thermals.x[known][0], flock.thermals.y[known][0]
            distances.append(np.hypot(flock.x - tx, flock.y - ty))
    assert len(distances) > 30
    distances = np.array(distances)
    assert distances.max() < 60.0
    assert (flock.z > 100.0).all()


def wall_flock(wall_m, blh=1000.0, policy=None, seed=0):
    ground = lambda x, y: wall_m * np.clip((np.asarray(y, dtype=float) - 1000.0) / 1000.0, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    thermals = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0, lift_ms=3.0, lift_spread=0.0), rng)
    flock = simulate.Flock(policy or SteerToGoal(), flat_environment(drift=0.0, blh=blh, ground=ground), thermals, 1, rng)
    flock.goal_points = np.array([[0.0, 50000.0]])
    return flock, ground


def test_mountain_lift_is_strongest_close_to_a_sunlit_or_windward_slope():
    sun = (0.0, -0.6, 0.8)
    near, high = simulate.mountain_lift(0.0, 0.3, np.array([20.0, 600.0]), 0.0, 0.0, sun)
    shaded = simulate.mountain_lift(0.0, -0.3, 20.0, 0.0, 0.0, sun)
    assert near > 0.4 and high < 0.1 * near and 0.0 < shaded < near
    night = (0.0, -0.6, -0.1)
    assert simulate.mountain_lift(0.0, 0.3, 20.0, 0.0, 0.0, night) == 0.0
    assert simulate.mountain_lift(0.0, 0.0, 20.0, 5.0, 0.0, sun) == 0.0
    windward = simulate.mountain_lift(0.3, 0.0, 20.0, 5.0, 0.0, night)
    assert windward == pytest.approx(5.0 * 0.3 * np.exp(-20.0 / simulate.RIDGE_DEPTH_M))
    assert simulate.mountain_lift(-0.3, 0.0, 20.0, 5.0, 0.0, night) == 0.0


def test_thermals_are_born_more_often_on_ridges_than_in_valleys():
    ridge = lambda x, y: 400.0 * np.exp(-(np.asarray(x, dtype=float) / 1000.0) ** 2)
    shares = []
    for ground in (None, ridge):
        rng = np.random.default_rng(3)
        thermals = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=5.0), rng)
        simulate.Flock(SteerToGoal(), flat_environment(ground=ground), thermals, 2, rng)
        thermals.update(0, np.zeros(2), 0.0, 0.0)
        shares.append(np.mean(np.abs(thermals.x) < 700.0))
    assert shares[1] > 1.4 * shares[0]


def test_a_low_bird_turns_along_a_ridge_it_could_not_glide_over_instead_of_sliding_up_the_slope():
    flock, ground = wall_flock(600.0)
    flock.place_air([0.0], [0.0], [200.0], [10.0], [0.0], [0.0])
    for _ in range(300):
        flock.step()
        assert flock.y[0] < 1000.0
    assert flock.guards.counts["ahead_turn"] > 0 and flock.guards.counts["terrain"] == 0
    assert abs(flock.x[0]) > 2000.0


def test_a_bird_circles_up_in_a_thermal_before_crossing_a_ridge_and_keeps_its_distance_from_the_slope():
    flock, ground = wall_flock(600.0, blh=2000.0)
    flock.thermals.add_known(np.array([0.0]), np.array([300.0]), 0.0, dies=1e9)
    flock.place_air([0.0], [0.0], [300.0], [10.0], [0.0], [0.0])
    agl_over_slope = []
    for _ in range(1500):
        flock.step()
        if flock.y[0] > 1000.0:
            agl_over_slope.append(flock.z[0] - ground(flock.x[:1], flock.y[:1])[0])
        if flock.y[0] > 3000.0:
            break
    assert flock.y[0] > 3000.0 and flock.guards.counts["ahead_climb"] > 100
    assert min(agl_over_slope) > simulate.CLEARANCE_M


def test_a_bird_flaps_up_when_the_slope_ahead_comes_too_close():
    flock, _ = wall_flock(0.0)
    flock.env.ground = lambda x, y: np.clip((np.asarray(y, dtype=float) - 100.0) * 0.3, 0.0, None)
    flock.place_air([0.0], [0.0], [30.0], [10.0], [0.0], [0.0])
    vz = flock._terrain_guard(np.array([0]), np.zeros(1), np.array([simulate.GLIDE_SINK_MS]), np.zeros(1))
    assert vz[0] == pytest.approx(simulate.FLAP_CLIMB_MS) and flock.guards.counts["ahead_flap"] == 1


def test_a_low_bird_with_no_way_out_and_no_thermal_flaps_up_instead_of_skimming_the_slopes():
    bowl = lambda x, y: 600.0 * np.clip((np.hypot(x, y) - 500.0) / 1000.0, 0.0, 1.0)
    rng = np.random.default_rng(0)
    thermals = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0), rng)
    flock = simulate.Flock(SteerToGoal(), flat_environment(drift=0.0, ground=bowl), thermals, 1, rng)
    flock.goal_points = np.array([[0.0, 50000.0]])
    flock.place_air([0.0], [0.0], [40.0], [10.0], [0.0], [0.0])
    agl = []
    for _ in range(200):
        flock.step()
        agl.append(flock.z[0] - bowl(flock.x, flock.y)[0])
    assert flock.guards.counts["ahead_flap"] > 0 and max(agl) >= simulate.CLEARANCE_M - 5.0
    assert min(agl) > 30.0
