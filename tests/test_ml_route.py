import numpy as np
import pytest

from movingbirds.ml import route, simulate
from tests.ml_fakes import SteerToGoal, flat_environment

GLIDE_RATIO = 20.0


def flat(x, y):
    return np.zeros(np.shape(x))


def wall_with_pass(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    wall = 1500.0 * np.clip(1.0 - np.abs(y - 4000.0) / 1000.0, 0.0, 1.0)
    return wall * np.clip(np.abs(x + 4000.0) / 1000.0 - 1.0, 0.0, 1.0)


def gentle_ridge(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ridge = 600.0 * np.clip(1.0 - np.abs(y - 4000.0) / 3000.0, 0.0, 1.0)
    return ridge * np.clip(np.abs(x + 3500.0) / 1500.0, 0.0, 1.0)


def valley(x, y):
    return np.minimum(0.15 * np.abs(np.asarray(x, dtype=float)), 600.0) + 0.0 * np.asarray(y, dtype=float)


def sunny_east_side(x, y, t=0.0):
    x = np.asarray(x, dtype=float)
    return np.where(np.abs(x) < 700.0, 0.3, np.where(x > 0.0, 3.0, 1.0))


def crossing_x(points, y=4000.0):
    for a, b in zip(points[:-1], points[1:]):
        if (a[1] - y) * (b[1] - y) <= 0 and a[1] != b[1]:
            return a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])
    return None


def highest_ground(points, ground):
    t = np.linspace(0.0, 1.0, 200)[:, None]
    dense = np.concatenate([a + (b - a) * t for a, b in zip(points[:-1], points[1:])])
    return float(ground(dense[:, 0], dense[:, 1]).max())


def plan(ground, goal=(0.0, 8000.0), altitude=0.0, grade=0.16, start=(0.0, 0.0), site_weight=None):
    planner = route.RoutePlanner(ground, start, goal)
    thermal = None
    if site_weight is not None:
        weight = site_weight(planner.x.ravel(), planner.y.ravel(), 0.0).reshape(planner.x.shape)
        thermal = route.thermal_cost(weight, planner.cell)
    return planner.plan(np.asarray(start), altitude, grade, simulate.ROUTE_CLIMB_COST, GLIDE_RATIO, simulate.CLEARANCE_M,
                        thermal)


def test_on_flat_ground_the_route_is_a_straight_line_to_the_goal():
    points = plan(flat, goal=(9000.0, 4000.0))
    assert points.tolist() == [[0.0, 0.0], [9000.0, 4000.0]]
    even = plan(flat, goal=(9000.0, 4000.0), site_weight=lambda x, y, t: np.full(np.shape(x), 2.5))
    assert even.tolist() == [[0.0, 0.0], [9000.0, 4000.0]]


def test_metres_cost_more_only_where_thermals_are_rarer_than_average():
    x = np.arange(0.0, 20000.0, 200.0)[None, :].repeat(5, axis=0)
    assert route.thermal_cost(np.full(x.shape, 0.4), 200.0) == pytest.approx(np.ones(x.shape))
    price = route.thermal_cost(np.where(np.abs(x - 10000.0) < 2000.0, 0.25, 1.25), 200.0)
    assert price.min() == pytest.approx(1.0)
    assert price[:, 50].mean() == pytest.approx(1.0 / np.sqrt(0.25 / 1.05), rel=0.05)
    assert (price[:, :30] == 1.0).all() and (price[:, 70:] == 1.0).all()


def test_in_a_valley_the_route_runs_along_the_sunny_side_where_thermals_are_denser():
    plain = plan(valley, goal=(0.0, 12000.0))
    assert plain.tolist() == [[0.0, 0.0], [0.0, 12000.0]]
    sunny = plan(valley, goal=(0.0, 12000.0), site_weight=sunny_east_side)
    assert crossing_x(sunny, 6000.0) > 700.0
    assert route.Route(sunny).length < 1.2 * 12000.0


def test_on_a_straight_route_the_flock_heads_for_the_goal_itself_as_without_a_route():
    rng = np.random.default_rng(0)
    thermals = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0), rng)
    flock = simulate.Flock(SteerToGoal(), flat_environment(), thermals, 2, rng)
    flock.place_air([0.0, 30.0], [0.0, 0.0], [300.0, 300.0], [10.0, 10.0], [0.0, 0.0], [0.0, 0.0])
    flock.set_goal((6000.0, 9000.0))
    flock.step()
    assert len(flock.route.points) == 2
    assert flock.target.tolist() == [6000.0, 9000.0] and flock.target_rest == 0.0


def test_the_flock_plans_with_the_density_of_its_own_thermals():
    rng = np.random.default_rng(0)
    thermals = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0), rng, site_weight=sunny_east_side)
    flock = simulate.Flock(SteerToGoal(), flat_environment(), thermals, 2, rng)
    flock.place_air([0.0, 30.0], [0.0, 0.0], [300.0, 300.0], [10.0, 10.0], [0.0, 0.0], [0.0, 0.0])
    flock.set_goal((0.0, 12000.0))
    flock.step()
    assert crossing_x(flock.route.points, 6000.0) > 700.0


def test_the_route_goes_through_the_pass_unless_the_flock_is_high_enough_to_glide_over_the_wall():
    low = plan(wall_with_pass)
    assert -5000.0 <= crossing_x(low) <= -2500.0
    assert highest_ground(low, wall_with_pass) < 600.0
    assert route.Route(low).length < 1.5 * 8000.0
    high = plan(wall_with_pass, altitude=1500.0 + simulate.CLEARANCE_M + 8000.0 / GLIDE_RATIO + 100.0)
    assert len(high) == 2


def test_a_gentle_ridge_is_crossed_when_thermals_are_strong_but_avoided_when_they_are_weak():
    strong = plan(gentle_ridge, grade=0.16)
    weak = plan(gentle_ridge, grade=0.025)
    assert abs(crossing_x(strong, 4000.0)) < 500.0 and highest_ground(strong, gentle_ridge) > 550.0
    assert -5000.0 < crossing_x(weak, 4000.0) < -2000.0 and highest_ground(weak, gentle_ridge) < 300.0


def test_the_flock_follows_the_route_from_the_point_ahead_and_never_jumps_back():
    path = route.Route([[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0]])
    target, rest = path.follow(np.array([400.0, 50.0]), 500.0)
    assert path.progress == pytest.approx(400.0)
    assert target == pytest.approx([900.0, 0.0]) and rest == pytest.approx(1100.0)
    target, rest = path.follow(np.array([900.0, 50.0]), 500.0)
    assert target == pytest.approx([1000.0, 400.0]) and rest == pytest.approx(600.0)
    path.follow(np.array([0.0, 0.0]), 500.0)
    assert path.progress == pytest.approx(900.0)
    path.follow(np.array([1000.0, 900.0]), 500.0)
    assert path.progress == pytest.approx(1400.0)
    target, rest = path.follow(np.array([1000.0, 900.0]), 500.0)
    assert path.progress == pytest.approx(1900.0)
    assert target == pytest.approx([1000.0, 1000.0]) and rest == 0.0
    back = route.Route([[0.0, 0.0], [2000.0, 0.0], [2000.0, 100.0], [0.0, 100.0]])
    back.follow(np.array([100.0, 60.0]), 500.0)
    assert back.progress == pytest.approx(100.0)


def test_thermals_carry_the_flock_up_steeper_ground_in_a_deeper_boundary_layer():
    rng = np.random.default_rng(0)
    thermals = simulate.ThermalField(simulate.ThermalSettings(lift_ms=1.6), rng)
    flock = simulate.Flock(SteerToGoal(), flat_environment(), thermals, 1, rng)
    assert flock.climb_height(1000.0) == pytest.approx(960.0, abs=20.0)
    grades = [flock.sustainable_grade(blh) for blh in (300.0, 600.0, 1000.0, 1500.0)]
    assert grades == sorted(grades) and 0.0 < grades[0] < 0.05 and 0.14 < grades[2] < 0.18


def test_birds_fly_through_the_pass_to_a_goal_behind_a_wall():
    rng = np.random.default_rng(0)
    thermals = simulate.ThermalField(simulate.ThermalSettings(density_per_km2=0.0), rng)
    flock = simulate.Flock(SteerToGoal(), flat_environment(drift=0.0, ground=wall_with_pass), thermals, 3, rng)
    flock.place_ground(np.arange(3) * 3.0, np.zeros(3), np.zeros(3))
    flock.set_goal((0.0, 8000.0), depart_now=True)
    highest = 0.0
    for _ in range(5000):
        flock.step()
        flying = np.isin(flock.phase, (simulate.TAKEOFF, simulate.AIR, simulate.LANDING))
        if flying.any():
            highest = max(highest, float(wall_with_pass(flock.x[flying], flock.y[flying]).max()))
        if (flock.phase == simulate.LANDED).all():
            break
    assert (flock.phase == simulate.LANDED).all()
    assert np.hypot(flock.x, flock.y - 8000.0).max() < simulate.LANDING_SPREAD_M + simulate.TOUCHDOWN_M[0]
    assert highest < 300.0
