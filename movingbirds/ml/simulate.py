from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.sparse.csgraph import connected_components

from movingbirds.ml import dem as dem_module
from movingbirds.ml import features as fx
from movingbirds.ml import geo
from movingbirds.ml import route as route_module

GROUND, TAKEOFF, AIR, LANDING, LANDED = range(5)
PHASE_NAMES = ("ground", "takeoff", "air", "landing", "landed")

SPEED_RANGE = (5.0, 22.0)
TURN_LIMIT = 45.0
VZ_RANGE = (-4.0, 5.0)
MIN_AGL_M = 50.0
SEARCH_LIFT_MS = 0.2
SEARCH_TURN = 10.0
TERRAIN_LOOKAHEAD_M = 20.0
TERRAIN_MIN_M = 3.0
GLIDE_SINK_MS = -0.65
CEILING_ABOVE_BLH_M = 300.0
SEPARATION_M = 4.0
COHESION_M = 800.0
COHESION_TURN = 10.0
HISTORY_TURN_S = 10
HISTORY_VZ_S = 5
VIRTUAL_GOAL_EXTRA_M = 30000.0

TAKEOFF_S = 8
TAKEOFF_HANDOVER_AGL_M = 250.0
TAKEOFF_HANDOVER_SHARE = 0.35
TAKEOFF_MAX_S = 900
TAKEOFF_CIRCLE_TURN = 18.0
TAKEOFF_ORBIT_GAIN = 1.5
TAKEOFF_MIN_CLIMB_MS = 0.5
TAKEOFF_SPEED_MS = (2.0, 10.0)
TAKEOFF_CLIMB_MS = 1.5
TAKEOFF_TURN = 6.0
LANDING_START_M = 1000.0
LANDING_ABORT_M = 1500.0
LANDING_TURN = 12.0
LANDING_SPEED_MS = (10.0, 5.0)
LANDING_SLOW_M = 150.0
LANDING_SINK_MS = 3.5
TOUCHDOWN_M = (40.0, 3.0)
LANDING_SPREAD_M = 25.0
DEPARTURE_MEDIAN_S = 9.0
DEPARTURE_MAX_S = 60.0
STARTING_THERMAL_M = (150.0, 500.0)

SLOPE_STEP_M = 100.0
SLOPE_MAX = 0.7
RIDGE_DEPTH_M = 400.0
ANABATIC_MS = 2.0
ANABATIC_DEPTH_M = 150.0
SITE_RING_M = 1000.0
SITE_PROMINENCE_M = 200.0
SITE_WEIGHT_RANGE = (0.2, 6.0)
SITE_CANDIDATES = 8
AHEAD_DISTANCES_M = np.array([250.0, 500.0, 1000.0, 1500.0, 2000.0])
CLEARANCE_M = 150.0
CLEARANCE_GOAL_M = (1000.0, 0.3)
RISE_M = 50.0
RISE_GRADE = 0.05
DETOUR_OFFSETS = np.array([0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0, -90.0, 90.0, -120.0, 120.0, 180.0])
DETOUR_OPEN_PENALTY = 1.0
DETOUR_HOLD_S = 15
DETOUR_TURN = 15.0
CIRCLING_DEG_S = 5.0
CLIMB_MIN_MS = 0.1
CLIMB_MARGIN_M = 100.0
CLIMB_AHEAD_M = np.array([250.0, 500.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0])
THERMAL_REACH_M = 1500.0
CLIMB_COOLDOWN_S = 300
FLAP_AHEAD_M = 300.0
FLAP_CLEARANCE_M = 60.0
FLAP_CLIMB_MS = 1.5
ROUTE_REPLAN_S = 60
ROUTE_LOOKAHEAD_M = 1500.0
ROUTE_CLIMB_COST = 10.0
ROUTE_SUN_S = 900
THERMAL_SPACING_M = 3800.0
GLIDE_SPEED_MS = 12.9
CIRCLING_SPEED_MS = 10.0


@dataclass
class Environment:
    projection: geo.LocalProjection
    dem: dem_module.TileDem
    ground: Callable
    weather: Callable
    drift_factor: float
    start_utc: float
    extent: object = None


THERMAL_CIRCLE_M = 30.0
PROFILE_PEAK = 0.4578
PROFILE_END = 1.0 / 1.1


def own_sink(speed, turn, glide_sink=GLIDE_SINK_MS):
    bank = np.radians(np.clip(np.abs(geo.bank_angle_deg(speed, turn)), 0.0, 60.0))
    return glide_sink / np.cos(bank) ** 1.5


def thermal_height_ratio(agl, blh):
    top = np.maximum(np.asarray(blh, dtype=float), 100.0) + CEILING_ABOVE_BLH_M
    return PROFILE_END * np.asarray(agl, dtype=float) / top


def thermal_profile(height_ratio):
    r = np.clip(np.asarray(height_ratio, dtype=float), 0.0, None)
    return np.clip(np.cbrt(r) * (1.0 - 1.1 * r) / PROFILE_PEAK, 0.0, 1.0)


def _limited_slope(grad_east, grad_north):
    slope = np.hypot(grad_east, grad_north)
    scale = np.minimum(slope, SLOPE_MAX) / np.maximum(slope, 1e-9)
    return grad_east * scale, grad_north * scale


def slope_insolation(grad_east, grad_north, sun):
    ge, gn = _limited_slope(np.asarray(grad_east, dtype=float), np.asarray(grad_north, dtype=float))
    east, north, up = sun
    cosine = (-ge * east - gn * north + up) / np.sqrt(1.0 + ge ** 2 + gn ** 2)
    return np.where(np.asarray(up) > 0.0, np.clip(cosine, 0.0, 1.0), 0.0)


def mountain_lift(grad_east, grad_north, agl, wind_u, wind_v, sun):
    ge, gn = _limited_slope(np.asarray(grad_east, dtype=float), np.asarray(grad_north, dtype=float))
    height = np.clip(np.asarray(agl, dtype=float), 0.0, None)
    ridge = np.maximum(np.asarray(wind_u) * ge + np.asarray(wind_v) * gn, 0.0) * np.exp(-height / RIDGE_DEPTH_M)
    anabatic = ANABATIC_MS * slope_insolation(ge, gn, sun) * np.hypot(ge, gn) * np.exp(-height / ANABATIC_DEPTH_M)
    return ridge + anabatic


@dataclass
class ThermalSettings:
    density_per_km2: float = 0.3
    lifetime_s: float = 660.0
    core_m: float = 100.0
    area_m: float = 6000.0
    lift_ms: float = 1.0
    lift_spread: float = 0.35


class ThermalField:
    def __init__(self, settings, rng, site_weight=None):
        self.settings, self.rng, self.site_weight = settings, rng, site_weight
        self.x, self.y = np.empty(0), np.empty(0)
        self.dies, self.seen = np.empty(0), np.full(0, -np.inf)
        self.strength = np.empty(0)
        self.started = False

    def _positions(self, count, centre, t):
        s = self.settings
        tries = count * SITE_CANDIDATES if self.site_weight is not None else count
        radius = s.area_m * np.sqrt(self.rng.uniform(0.0, 1.0, tries))
        angle = self.rng.uniform(0.0, 2.0 * np.pi, tries)
        x, y = centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)
        if self.site_weight is None or count == 0:
            return x, y
        weight = np.clip(np.asarray(self.site_weight(x, y, t), dtype=float), 1e-6, None)
        pick = self.rng.choice(tries, count, replace=False, p=weight / weight.sum())
        return x[pick], y[pick]

    def _spawn(self, count, centre, t, random_age):
        s = self.settings
        x, y = self._positions(count, centre, t)
        life = self.rng.uniform(0.0, s.lifetime_s, count) if random_age else np.full(count, s.lifetime_s)
        self.x = np.r_[self.x, x]
        self.y = np.r_[self.y, y]
        self.dies = np.r_[self.dies, t + life]
        self.seen = np.r_[self.seen, np.full(count, -np.inf)]
        self.strength = np.r_[self.strength, self._strengths(count)]

    def _strengths(self, count):
        s = self.settings
        return s.lift_ms * np.exp(self.rng.normal(0.0, s.lift_spread, count))

    def add_known(self, x, y, seen, dies=None):
        seen = np.broadcast_to(np.asarray(seen, dtype=float), (len(x),))
        self.x, self.y = np.r_[self.x, x], np.r_[self.y, y]
        dies = seen + self.settings.lifetime_s / 2 if dies is None else np.broadcast_to(np.asarray(dies, dtype=float), (len(x),))
        self.dies = np.r_[self.dies, dies]
        self.seen = np.r_[self.seen, seen]
        self.strength = np.r_[self.strength, self._strengths(len(x))]

    def add_starting(self, centre, t):
        radius, angle = self.rng.uniform(*STARTING_THERMAL_M), self.rng.uniform(0.0, 2.0 * np.pi)
        self.add_known(np.array([centre[0] + radius * np.cos(angle)]), np.array([centre[1] + radius * np.sin(angle)]), t,
                       dies=t + TAKEOFF_MAX_S + self.settings.lifetime_s)

    def add_hidden(self, x, y, dies):
        dies = np.broadcast_to(np.asarray(dies, dtype=float), (len(x),))
        self.x, self.y = np.r_[self.x, x], np.r_[self.y, y]
        self.dies = np.r_[self.dies, dies]
        self.seen = np.r_[self.seen, np.full(len(x), -np.inf)]
        self.strength = np.r_[self.strength, self._strengths(len(x))]

    def update(self, t, centre, drift_u, drift_v):
        s = self.settings
        area_km2 = np.pi * (s.area_m / 1000.0) ** 2
        if not self.started:
            self._spawn(self.rng.poisson(s.density_per_km2 * area_km2), centre, t, True)
            self.started = True
        self.x, self.y = self.x + drift_u, self.y + drift_v
        alive = (self.dies > t) & (np.hypot(self.x - centre[0], self.y - centre[1]) < 1.5 * s.area_m)
        self.x, self.y, self.dies, self.seen = self.x[alive], self.y[alive], self.dies[alive], self.seen[alive]
        self.strength = self.strength[alive]
        births = self.rng.poisson(s.density_per_km2 * area_km2 / s.lifetime_s)
        if births:
            self._spawn(births, centre, t, False)

    def inside(self, x, y):
        if len(self.x) == 0:
            return np.zeros(len(x), dtype=bool), np.full(len(x), -1)
        distance = np.hypot(self.x[None, :] - x[:, None], self.y[None, :] - y[:, None])
        nearest = distance.argmin(axis=1)
        return distance[np.arange(len(x)), nearest] < self.settings.core_m, nearest

    def lift(self, x, y):
        if len(self.x) == 0:
            return np.zeros(len(x))
        distance = np.hypot(self.x[None, :] - x[:, None], self.y[None, :] - y[:, None])
        radius = self.settings.core_m
        shape = np.clip(1.0 - (distance / radius) ** 2, 0.0, None) / (1.0 - (THERMAL_CIRCLE_M / radius) ** 2)
        return (shape * self.strength[None, :]).max(axis=1)

    def mark(self, x, y, t):
        inside, which = self.inside(x, y)
        self.seen[which[inside]] = t
        return inside

    def nearest_known(self, x, y, t):
        known = np.isfinite(self.seen)
        n = len(x)
        if not known.any():
            return {"dx": np.zeros(n), "dy": np.zeros(n), "age": np.full(n, fx.THERMAL_AGE_MAX_S), "valid": np.zeros(n, bool),
                    "strength": np.zeros(n)}
        kx, ky, seen = self.x[known], self.y[known], self.seen[known]
        dx, dy = kx[None, :] - x[:, None], ky[None, :] - y[:, None]
        nearest = np.hypot(dx, dy).argmin(axis=1)
        rows = np.arange(n)
        return {"dx": dx[rows, nearest], "dy": dy[rows, nearest], "age": t - seen[nearest], "valid": np.ones(n, bool),
                "strength": self.strength[known][nearest]}

    @property
    def known_count(self):
        return int(np.isfinite(self.seen).sum())


@dataclass
class Guards:
    counts: dict = field(default_factory=lambda: {name: 0 for name in (
        "speed", "no_lift", "ceiling", "low", "search", "ahead_climb", "ahead_turn", "ahead_flap", "terrain",
        "separation", "cohesion")})
    bird_seconds: int = 0

    def add(self, name, mask):
        self.counts[name] += int(np.count_nonzero(mask))

    def shares(self):
        return {name: round(count / max(self.bird_seconds, 1), 4) for name, count in self.counts.items()}


class Flock:
    def __init__(self, policy, environment, thermals, count, rng, visible=None, temperature=None, glide_sink=GLIDE_SINK_MS,
                 plan_route=True):
        self.policy, self.env, self.thermals, self.rng = policy, environment, thermals, rng
        self.temperature, self.glide_sink, self.plan_route = temperature, glide_sink, plan_route
        self.n = count
        self.x, self.y, self.z = np.zeros(count), np.zeros(count), np.zeros(count)
        self.speed, self.heading, self.vz = np.zeros(count), np.zeros(count), np.zeros(count)
        self.turn_hist = np.zeros((count, HISTORY_TURN_S))
        self.vz_hist = np.zeros((count, HISTORY_VZ_S))
        self.phase = np.full(count, AIR)
        self.visible = np.ones(count, dtype=bool) if visible is None else np.asarray(visible, dtype=bool)
        self.noise = np.zeros((3, count))
        self.second = 0
        self.goal = None
        self.goal_points = np.zeros((count, 2))
        self.spots = np.zeros((count, 2))
        self.depart = np.zeros(count)
        self.takeoff_at = np.full(count, -1.0)
        self.landed_at = np.full(count, -1.0)
        self.last_turn = np.zeros(count)
        self.detour_until = np.full(count, -np.inf)
        self.ahead_climbing = np.zeros(count, dtype=bool)
        self.no_remote_climb_until = np.full(count, -np.inf)
        self.circle_sign = 1.0
        self.planner, self.route, self.route_at = None, None, -np.inf
        self.route_thermal, self.route_sun_at = None, -np.inf
        self.target, self.target_rest = None, 0.0
        self.guards = Guards()
        if self.thermals.site_weight is None:
            self.thermals.site_weight = self.thermal_site_weight

    def gradient(self, x, y):
        n, s = len(x), SLOPE_STEP_M
        h = self.env.ground(np.concatenate([x + s, x - s, x, x]), np.concatenate([y, y, y + s, y - s]))
        return (h[:n] - h[n:2 * n]) / (2 * s), (h[2 * n:3 * n] - h[3 * n:]) / (2 * s)

    def sun(self, x, y, t):
        lat, lon = self.env.projection.to_latlon(x, y)
        return geo.sun_direction(self.env.start_utc + t, lat, lon)

    def thermal_site_weight(self, x, y, t):
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        rx, ry = x[:, None] + SITE_RING_M * np.sin(angles), y[:, None] + SITE_RING_M * np.cos(angles)
        around = self.env.ground(rx.ravel(), ry.ravel()).reshape(rx.shape).mean(axis=1)
        prominence = self.env.ground(x, y) - around
        sun = self.sun(x, y, t)
        ge, gn = self.gradient(x, y)
        flat = np.maximum(np.asarray(sun[2], dtype=float), 0.2)
        exposure = np.where(sun[2] > 0.0, np.clip(slope_insolation(ge, gn, sun) / flat, 0.0, 2.0), 1.0)
        weight = np.exp(np.clip(prominence / SITE_PROMINENCE_M, -0.5, 1.5)) * exposure ** 2
        return np.clip(weight, *SITE_WEIGHT_RANGE)

    def place_air(self, x, y, z, speed, heading, vz, turn_hist=None, vz_hist=None):
        self.x, self.y, self.z = (np.asarray(a, dtype=float).copy() for a in (x, y, z))
        self.speed, self.heading, self.vz = (np.asarray(a, dtype=float).copy() for a in (speed, heading, vz))
        if turn_hist is not None:
            self.turn_hist = np.asarray(turn_hist, dtype=float).copy()
        if vz_hist is not None:
            self.vz_hist = np.asarray(vz_hist, dtype=float).copy()
        self.phase[:] = AIR

    def place_ground(self, x, y, yaw):
        self.x, self.y = np.asarray(x, dtype=float).copy(), np.asarray(y, dtype=float).copy()
        self.z = self.env.ground(self.x, self.y)
        self.heading = np.asarray(yaw, dtype=float).copy()
        self.speed[:], self.vz[:] = 0.0, 0.0
        self.turn_hist[:], self.vz_hist[:] = 0.0, 0.0
        self.phase[:] = GROUND

    def set_goal(self, goal, depart_now=False):
        self.goal = np.asarray(goal, dtype=float)
        self.planner, self.route, self.route_at = None, None, -np.inf
        self.route_thermal, self.route_sun_at = None, -np.inf
        self.target, self.target_rest = self.goal, 0.0
        angle = self.rng.uniform(0.0, 2.0 * np.pi, self.n)
        radius = LANDING_SPREAD_M * np.sqrt(self.rng.uniform(0.05, 1.0, self.n))
        self.spots = self.goal[None, :] + np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
        self.phase[self.phase == LANDING] = AIR
        waiting = (self.phase == GROUND) | (self.phase == LANDED)
        if waiting.any() and (depart_now or (self.phase[waiting] == LANDED).all() or (self.phase == GROUND).any()):
            self.schedule_departure(waiting)

    def schedule_departure(self, which):
        index = np.flatnonzero(which)
        delays = np.minimum(self.rng.lognormal(np.log(DEPARTURE_MEDIAN_S), 1.0, len(index)), DEPARTURE_MAX_S)
        delays[self.rng.integers(len(index))] = 0.0
        self.depart[index] = self.second + delays
        self.phase[index] = GROUND
        self.thermals.add_starting((float(np.median(self.x[index])), float(np.median(self.y[index]))), self.second)
        self.circle_sign = float(self.rng.choice([-1.0, 1.0]))

    def centre(self):
        flying = np.isin(self.phase, (TAKEOFF, AIR, LANDING))
        pick = flying if flying.any() else np.ones(self.n, bool)
        return np.array([np.median(self.x[pick]), np.median(self.y[pick])])

    def weather_at(self, x, y):
        lat, lon = self.env.projection.to_latlon(x, y)
        u, v, blh = self.env.weather(lat, lon, self.env.start_utc + self.second)
        return lat, lon, np.broadcast_to(u, x.shape), np.broadcast_to(v, x.shape), np.broadcast_to(blh, x.shape)

    def step(self):
        t = self.second
        centre = self.centre()
        _, _, cu, cv, _ = self.weather_at(centre[:1], centre[1:])
        k = self.env.drift_factor
        self.thermals.update(t, centre, k * float(cu[0]), k * float(cv[0]))
        self._follow_route(centre)
        turn = np.zeros(self.n)
        vz = np.zeros(self.n)
        start = (self.phase == GROUND) & (self.goal is not None) & (self.depart <= t)
        if start.any():
            self._begin_takeoff(start)
        flying = np.isin(self.phase, (TAKEOFF, AIR, LANDING))
        self.thermals.mark(self.x[flying], self.y[flying], t)
        air = np.flatnonzero(self.phase == AIR)
        if len(air):
            turn[air], vz[air] = self._air_step(air)
        take = np.flatnonzero(self.phase == TAKEOFF)
        if len(take):
            turn[take], vz[take] = self._takeoff_step(take)
        land = np.flatnonzero(self.phase == LANDING)
        if len(land):
            turn[land], vz[land] = self._landing_step(land)
        self._integrate(np.isin(self.phase, (TAKEOFF, AIR, LANDING)), turn, vz)
        self._touchdown()
        self._start_landing()
        self.second += 1
        moving = np.isin(self.phase, (TAKEOFF, AIR, LANDING))
        self.guards.bird_seconds += int(moving.sum())
        bank = np.where(moving, geo.bank_angle_deg(self.speed, turn), 0.0)
        return bank, moving.astype(float)

    def _begin_takeoff(self, which):
        index = np.flatnonzero(which)
        _, _, u, v, _ = self.weather_at(self.x[index], self.y[index])
        into_wind = geo.compass_heading(-u, -v)
        to_goal = geo.compass_heading(self.target[0] - self.x[index], self.target[1] - self.y[index])
        windy = np.hypot(u, v) > 2.0
        self.heading[index] = np.where(windy, into_wind, to_goal) + self.rng.normal(0.0, 15.0, len(index))
        self.speed[index] = TAKEOFF_SPEED_MS[0]
        self.phase[index] = TAKEOFF
        self.takeoff_at[index] = self.second

    def _takeoff_step(self, index):
        elapsed = self.second - self.takeoff_at[index]
        low, high = TAKEOFF_SPEED_MS
        self.speed[index] = np.minimum(high, low + (high - low) * (elapsed + 1) / TAKEOFF_S)
        x, y, heading = self.x[index], self.y[index], self.heading[index]
        thermal = self.thermals.nearest_known(x, y, self.second)
        orbit_turn = self._orbit_turn(index, thermal)
        if self.goal is not None:
            to_goal = geo.compass_heading(self.target[0] - x, self.target[1] - y)
            steer = np.clip(geo.wrap_deg(to_goal - heading), -2 * TAKEOFF_TURN, 2 * TAKEOFF_TURN)
        else:
            steer = np.zeros(len(index))
        turn = np.where(thermal["valid"], orbit_turn, steer) * np.clip(elapsed / TAKEOFF_S, 0.0, 1.0)
        _, _, _, _, blh = self.weather_at(x, y)
        agl = self.z[index] - self.env.ground(x, y)
        lift = self.thermals.lift(x, y) * thermal_profile(thermal_height_ratio(agl, blh))
        climb = np.maximum(own_sink(self.speed[index], turn, self.glide_sink) + lift, TAKEOFF_MIN_CLIMB_MS)
        vz = np.where(elapsed < TAKEOFF_S, TAKEOFF_CLIMB_MS, climb)
        handover = np.maximum(TAKEOFF_HANDOVER_AGL_M, TAKEOFF_HANDOVER_SHARE * (blh + CEILING_ABOVE_BLH_M))
        done = (agl + vz >= handover) | (elapsed + 1 >= TAKEOFF_MAX_S)
        self.phase[index[done]] = AIR
        return turn, vz

    def _main_group(self, x, y):
        near = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]) < COHESION_M
        count, label = connected_components(near, directed=False)
        if count == 1:
            return np.ones(len(x), dtype=bool)
        sizes = np.bincount(label)
        best = np.flatnonzero(sizes == sizes.max())
        if len(best) > 1 and self.goal is not None:
            gap = [np.median(np.hypot(x[label == b] - self.goal[0], y[label == b] - self.goal[1])) for b in best]
            best = best[[int(np.argmin(gap))]]
        return label == best[0]

    def _orbit_turn(self, index, thermal):
        distance = np.hypot(thermal["dx"], thermal["dy"])
        orbit = self.speed[index] / np.radians(TAKEOFF_CIRCLE_TURN)
        angle = np.clip(90.0 - TAKEOFF_ORBIT_GAIN * (distance - orbit), 0.0, 150.0)
        around = geo.compass_heading(thermal["dx"], thermal["dy"]) - self.circle_sign * angle
        return np.clip(geo.wrap_deg(around - self.heading[index]), -1.5 * TAKEOFF_CIRCLE_TURN, 1.5 * TAKEOFF_CIRCLE_TURN)

    def _virtual_goal(self, index):
        target = self.goal if self.target is None else self.target
        dx, dy = target[0] - self.x[index], target[1] - self.y[index]
        distance = np.maximum(np.hypot(dx, dy), 1.0)
        scale = (distance + self.target_rest + VIRTUAL_GOAL_EXTRA_M) / distance
        return dx * scale, dy * scale

    @property
    def glide_ratio(self):
        return GLIDE_SPEED_MS / max(-self.glide_sink, 0.1)

    def climb_height(self, blh):
        agl = np.arange(0.0, max(blh, 100.0) + CEILING_ABOVE_BLH_M, 10.0)
        climb = (own_sink(CIRCLING_SPEED_MS, TAKEOFF_CIRCLE_TURN, self.glide_sink)
                 + self.thermals.settings.lift_ms * thermal_profile(thermal_height_ratio(agl, blh)))
        return float(agl[climb > CLIMB_MIN_MS].max(initial=0.0))

    def sustainable_grade(self, blh):
        return max(0.0, (self.climb_height(blh) - CLEARANCE_M) / THERMAL_SPACING_M - 1.0 / self.glide_ratio)

    def _follow_route(self, centre):
        if self.goal is None:
            return
        if not self.plan_route or (self.phase == LANDED).all():
            self.target, self.target_rest = self.goal, 0.0
            return
        if self.second >= self.route_at:
            if self.planner is None or not self.planner.covers(centre):
                self.planner = route_module.RoutePlanner(self.env.ground, centre, self.goal, self.env.extent)
                self.route_sun_at = -np.inf
            if self.second >= self.route_sun_at and self.thermals.site_weight is not None:
                grid = self.planner
                weight = self.thermals.site_weight(grid.x.ravel(), grid.y.ravel(), self.second)
                self.route_thermal = route_module.thermal_cost(np.reshape(weight, grid.x.shape), grid.cell)
                self.route_sun_at = self.second + ROUTE_SUN_S
            flying = np.isin(self.phase, (TAKEOFF, AIR, LANDING))
            altitude = float(np.median(self.z[flying])) if flying.any() else float(self.env.ground(centre[:1], centre[1:])[0])
            _, _, _, _, blh = self.weather_at(centre[:1], centre[1:])
            points = self.planner.plan(centre, altitude, self.sustainable_grade(float(blh[0])), ROUTE_CLIMB_COST,
                                       self.glide_ratio, CLEARANCE_M, self.route_thermal)
            self.route = route_module.Route(points)
            self.route_at = self.second + ROUTE_REPLAN_S
        self.target, self.target_rest = self.route.follow(centre, ROUTE_LOOKAHEAD_M)
        if len(self.route.along) < 3 or self.route.progress >= self.route.along[-2]:
            self.target, self.target_rest = self.goal, 0.0

    def _air_step(self, index):
        t = self.second
        x, y, z = self.x[index], self.y[index], self.z[index]
        heading = self.heading[index]
        lat, lon, u, v, blh = self.weather_at(x, y)
        terrain = dem_module.terrain_features(self.env.dem, lat, lon, heading, u, v)
        ground = self.env.ground(x, y)
        agl = z - ground
        vis = np.flatnonzero(self.visible)
        valid = vis[None, :] != index[:, None]
        social = fx.social_features(
            heading, self.x[vis][None, :] - x[:, None], self.y[vis][None, :] - y[:, None], self.z[vis][None, :] - z[:, None],
            np.broadcast_to(self.heading[vis], valid.shape), np.broadcast_to(self.vz[vis], valid.shape),
            np.broadcast_to(self.turn_hist[vis, -1], valid.shape), valid)
        thermal = self.thermals.nearest_known(x, y, t)
        if self.goal is not None:
            gx, gy = self._virtual_goal(index)
        else:
            gx, gy = self.goal_points[index, 0] - x, self.goal_points[index, 1] - y
        own = {"speed": self.speed[index], "heading": heading, "vz": self.vz[index], "vz_5s": self.vz_hist[index].mean(axis=1),
               "turn": self.turn_hist[index, -1], "turn_3s": self.turn_hist[index, -3:].mean(axis=1),
               "turn_10s": self.turn_hist[index].mean(axis=1), "agl": agl}
        atmosphere = {"solar_hour": geo.solar_hour_of(np.full(len(index), self.env.start_utc + t), lon),
                      "blh": blh, "wind_u": u, "wind_v": v}
        X = fx.feature_matrix(own, atmosphere, {"dx": gx, "dy": gy}, terrain, social, thermal)
        self.noise = self.policy.advance_noise(self.noise, self.rng)
        turn, vz, dspeed = self.policy.act(X, self.noise[:, index], self.temperature)

        g = self.guards
        flock = {"far": np.zeros(len(index), dtype=bool), "dx": np.zeros(len(index)), "dy": np.zeros(len(index))}
        if len(index) >= 3:
            main = self._main_group(x, y)
            cx, cy = np.median(x[main]), np.median(y[main])
            far = np.hypot(x - cx, y - cy) > COHESION_M
            flock = {"far": far, "dx": cx - x, "dy": cy - y}
            if far.any():
                back = geo.wrap_deg(geo.compass_heading(cx - x, cy - y) - heading)
                turn = np.where(far, np.clip(back, -COHESION_TURN, COHESION_TURN), turn)
                g.add("cohesion", far)
        turn = np.clip(turn, -TURN_LIMIT, TURN_LIMIT)
        new_speed = self.speed[index] + dspeed
        clipped = np.clip(new_speed, *SPEED_RANGE)
        g.add("speed", clipped != new_speed)
        self.speed[index] = clipped
        vz = np.clip(vz, *VZ_RANGE)
        grad_east, grad_north = self.gradient(x, y)
        mountain = mountain_lift(grad_east, grad_north, agl, u, v, self.sun(x, y, t))
        lift = self.thermals.lift(x, y) * thermal_profile(thermal_height_ratio(agl, blh)) + mountain
        searching = (agl < MIN_AGL_M) & (own_sink(self.speed[index], 0.0, self.glide_sink) + lift < SEARCH_LIFT_MS)
        if searching.any():
            desired = geo.compass_heading(gx, gy)
            turn = np.where(searching, np.clip(geo.wrap_deg(desired - heading), -SEARCH_TURN, SEARCH_TURN), turn)
            g.add("search", searching)
        goal_distance = np.hypot(*(self.goal[:, None] - np.vstack([x, y]))) if self.goal is not None else np.hypot(gx, gy)
        turn, climbing, flapping = self._look_ahead(index, turn, geo.compass_heading(gx, gy), goal_distance, thermal, flock,
                                                    ground, agl, blh, mountain)
        sink = own_sink(self.speed[index], turn, self.glide_sink)
        g.add("no_lift", ~climbing & (vz > sink + lift))
        vz = np.clip(np.where(climbing, sink, np.minimum(vz, sink)) + lift, *VZ_RANGE)
        high = agl > blh + CEILING_ABOVE_BLH_M
        g.add("ceiling", high & (vz > 0))
        vz = np.where(high, np.minimum(vz, 0.0), vz)
        low = agl < MIN_AGL_M
        g.add("low", low & (vz < 0.0))
        vz = np.where(low, np.maximum(vz, 0.0), vz)
        g.add("ahead_flap", flapping & (vz < FLAP_CLIMB_MS))
        vz = np.where(flapping, np.maximum(vz, FLAP_CLIMB_MS), vz)
        return turn, self._terrain_guard(index, turn, vz, ground)

    def _glide_margin(self, index, ground, headings, goal_distance, reach=None, distances=AHEAD_DISTANCES_M, free=False):
        x, y, z, speed = self.x[index], self.y[index], self.z[index], self.speed[index]
        _, _, u, v, _ = self.weather_at(x, y)
        k = self.env.drift_factor
        h = np.radians(headings)[..., None]
        seconds = distances[None, None, :] / speed[:, None, None]
        px = x[:, None, None] + (speed[:, None, None] * np.sin(h) + k * u[:, None, None]) * seconds
        py = y[:, None, None] + (speed[:, None, None] * np.cos(h) + k * v[:, None, None]) * seconds
        terrain = self.env.ground(px.ravel(), py.ravel()).reshape(px.shape)
        rate = np.where(z - ground < MIN_AGL_M, 0.0, own_sink(speed, 0.0, self.glide_sink))
        glide = z[:, None, None] + rate[:, None, None] * seconds
        rising = terrain - ground[:, None, None] > np.maximum(RISE_M, RISE_GRADE * distances)
        to_goal = np.asarray(goal_distance, dtype=float)[:, None, None]
        rising &= distances <= (to_goal if reach is None else np.asarray(reach)[..., None])
        taper, least = CLEARANCE_GOAL_M
        clearance = CLEARANCE_M * np.clip((to_goal - distances) / taper, least, 1.0)
        margin = np.where(rising, glide - terrain - clearance, np.inf)
        if not free:
            return margin.min(axis=2)
        short = margin < 0
        return margin.min(axis=2), np.where(short.any(axis=2), distances[short.argmax(axis=2)], np.inf)

    def _look_ahead(self, index, turn, goal_heading, goal_distance, thermal, flock, ground, agl, blh, mountain):
        t, g = self.second, self.guards
        climbing = np.zeros(len(index), dtype=bool)
        flapping = np.zeros(len(index), dtype=bool)
        ahead = self._glide_margin(index, ground, (self.heading[index] + turn)[:, None], goal_distance)[:, 0]
        circling = np.abs(self.turn_hist[index, -3:].mean(axis=1)) >= CIRCLING_DEG_S
        active = ((ahead < 0) & ~circling) | (self.detour_until[index] > t)
        if not active.any():
            self.ahead_climbing[index] = False
            return turn, climbing, flapping
        a = np.flatnonzero(active)
        bird = index[a]
        near = {name: values[a] for name, values in thermal.items()}
        heading, speed = self.heading[bird], self.speed[bird]
        distance = np.hypot(near["dx"], near["dy"])
        flock_dx, flock_dy = flock["dx"][a], flock["dy"][a]
        headings = np.column_stack([goal_heading[a, None] + DETOUR_OFFSETS[None, :], geo.compass_heading(near["dx"], near["dy"]),
                                    geo.compass_heading(flock_dx, flock_dy)])
        reach = np.repeat(goal_distance[a, None], headings.shape[1], axis=1)
        reach[:, -2] = np.minimum(distance, reach[:, -2])
        reach[:, -1] = np.minimum(np.hypot(flock_dx, flock_dy), reach[:, -1])
        margin, room = self._glide_margin(bird, ground[a], headings, goal_distance[a], reach, free=True)
        options, to_thermal, to_flock = margin[:, :-2], margin[:, -2], margin[:, -1]
        rejoin = flock["far"][a] & (to_flock >= 0)
        goal_margin = options[:, 0]
        goal_far = self._glide_margin(bird, ground[a], goal_heading[a, None], goal_distance[a], distances=CLIMB_AHEAD_M)[:, 0]
        expected = (own_sink(speed, TAKEOFF_CIRCLE_TURN, self.glide_sink)
                    + near["strength"] * thermal_profile(thermal_height_ratio(agl[a], blh[a])) + mountain[a])
        remote = (distance < THERMAL_REACH_M) & (to_thermal >= -CLEARANCE_M / 2) & (self.no_remote_climb_until[bird] <= t)
        reachable = (distance < self.thermals.settings.core_m) | remote
        climb = near["valid"] & reachable & (expected > CLIMB_MIN_MS) & (goal_far < CLIMB_MARGIN_M) & ~rejoin
        topped = self.ahead_climbing[bird] & (expected <= CLIMB_MIN_MS)
        self.no_remote_climb_until[bird[topped]] = t + CLIMB_COOLDOWN_S
        self.ahead_climbing[index] = False
        self.ahead_climbing[bird] = climb
        offsets = np.abs(DETOUR_OFFSETS)[None, :]
        swing = np.abs(geo.wrap_deg(headings[:, :-2] - heading[:, None]))
        open_ = options >= 0
        score = np.where(open_.any(axis=1)[:, None], np.where(open_, -offsets - 0.01 * swing, -np.inf),
                         np.minimum(room[:, :-2], 1e6) + 0.001 * np.minimum(options, 1e6) - DETOUR_OPEN_PENALTY * offsets
                         - 0.01 * swing)
        desired = headings[np.arange(len(a)), score.argmax(axis=1)]
        steer = np.clip(geo.wrap_deg(desired - heading), -DETOUR_TURN, DETOUR_TURN)
        back = np.clip(geo.wrap_deg(headings[:, -1] - heading), -COHESION_TURN, COHESION_TURN)
        turn = turn.copy()
        turn[a] = np.where(climb, self._orbit_turn(bird, near), np.where(rejoin, back, steer))
        climbing[a] = climb
        flapping[a] = ~climb & ~rejoin & ~open_.any(axis=1) & (agl[a] < CLEARANCE_M)
        g.add("ahead_climb", climb)
        g.add("ahead_turn", ~climb & ~rejoin)
        self.detour_until[bird[(goal_margin < 0) | climb]] = t + DETOUR_HOLD_S
        self.detour_until[bird[goal_far >= CLIMB_MARGIN_M]] = -np.inf
        return turn, climbing, flapping

    def _terrain_guard(self, index, turn, vz, ground):
        heading = np.radians(self.heading[index] + turn)
        speed, z = self.speed[index], self.z[index]
        _, _, u, v, _ = self.weather_at(self.x[index], self.y[index])
        k = self.env.drift_factor
        seconds = np.stack([np.ones(len(index)), FLAP_AHEAD_M / speed])
        nx = self.x[index] + (speed * np.sin(heading) + k * u) * seconds
        ny = self.y[index] + (speed * np.cos(heading) + k * v) * seconds
        next_ground, flap_ground = self.env.ground(nx.ravel(), ny.ravel()).reshape(nx.shape)
        needed = (flap_ground + FLAP_CLEARANCE_M - z) / seconds[1]
        flap = (flap_ground - ground > RISE_M / 2) & (needed > vz)
        self.guards.add("ahead_flap", flap)
        vz = np.where(flap, np.maximum(vz, np.minimum(needed, FLAP_CLIMB_MS)), vz)
        floor = next_ground + TERRAIN_LOOKAHEAD_M
        need = floor - (z + vz)
        raise_ = need > 0
        self.guards.add("terrain", raise_)
        vz = np.where(raise_, np.minimum(vz + need, VZ_RANGE[1]), vz)
        return vz

    def _landing_step(self, index):
        spot = self.spots[index]
        dx, dy = spot[:, 0] - self.x[index], spot[:, 1] - self.y[index]
        distance = np.hypot(dx, dy)
        desired = geo.compass_heading(dx, dy)
        turn = np.clip(geo.wrap_deg(desired - self.heading[index]), -LANDING_TURN, LANDING_TURN)
        fast, slow = LANDING_SPEED_MS
        target_speed = np.where(distance > LANDING_SLOW_M, fast, slow + (fast - slow) * distance / LANDING_SLOW_M)
        self.speed[index] += np.clip(target_speed - self.speed[index], -1.0, 1.0)
        height = self.z[index] - self.env.ground(spot[:, 0], spot[:, 1])
        time_left = np.maximum(distance / np.maximum(self.speed[index], 1.0), 5.0)
        vz = np.clip(-height / time_left, -LANDING_SINK_MS, 0.0)
        floor = self.env.ground(self.x[index], self.y[index]) + np.where(distance > TOUCHDOWN_M[0], 10.0, 0.5)
        vz = np.maximum(vz, floor - self.z[index])
        return turn, vz

    def _integrate(self, moving, turn, vz):
        index = np.flatnonzero(moving)
        if not len(index):
            return
        self.heading[index] = (self.heading[index] + turn[index]) % 360.0
        _, _, u, v, _ = self.weather_at(self.x[index], self.y[index])
        k = self.env.drift_factor
        heading = np.radians(self.heading[index])
        self.x[index] += self.speed[index] * np.sin(heading) + k * u
        self.y[index] += self.speed[index] * np.cos(heading) + k * v
        self.z[index] += vz[index]
        ground = self.env.ground(self.x[index], self.y[index])
        self.z[index] = np.maximum(self.z[index], ground + np.where(self.phase[index] == LANDING, 0.0, TERRAIN_MIN_M))
        self.vz[index] = vz[index]
        self.turn_hist[index] = np.roll(self.turn_hist[index], -1, axis=1)
        self.turn_hist[index, -1] = turn[index]
        self.vz_hist[index] = np.roll(self.vz_hist[index], -1, axis=1)
        self.vz_hist[index, -1] = vz[index]
        self._separate(index)

    def _separate(self, index):
        if len(index) < 2:
            return
        dx = self.x[index][None, :] - self.x[index][:, None]
        dy = self.y[index][None, :] - self.y[index][:, None]
        dz = self.z[index][None, :] - self.z[index][:, None]
        distance = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        np.fill_diagonal(distance, np.inf)
        close = distance < SEPARATION_M
        if not close.any():
            return
        i, j = np.nonzero(np.triu(close))
        self.guards.add("separation", np.ones(len(i)))
        for a, b in zip(index[i], index[j]):
            d = np.array([self.x[b] - self.x[a], self.y[b] - self.y[a]])
            norm = np.hypot(*d)
            d = d / norm if norm > 1e-6 else np.array([1.0, 0.0])
            push = (SEPARATION_M - min(norm, SEPARATION_M)) / 2.0 + 0.1
            self.x[a], self.y[a] = self.x[a] - push * d[0], self.y[a] - push * d[1]
            self.x[b], self.y[b] = self.x[b] + push * d[0], self.y[b] + push * d[1]

    def _start_landing(self):
        if self.goal is None:
            return
        air = self.phase == AIR
        distance = np.hypot(self.spots[:, 0] - self.x, self.spots[:, 1] - self.y)
        self.phase[air & (distance < LANDING_START_M)] = LANDING
        abort = (self.phase == LANDING) & (distance > LANDING_ABORT_M)
        self.phase[abort] = AIR

    def _touchdown(self):
        landing = np.flatnonzero(self.phase == LANDING)
        if not len(landing):
            return
        spot = self.spots[landing]
        distance = np.hypot(spot[:, 0] - self.x[landing], spot[:, 1] - self.y[landing])
        ground = self.env.ground(self.x[landing], self.y[landing])
        down = (distance < TOUCHDOWN_M[0]) & (self.z[landing] - ground < TOUCHDOWN_M[1])
        index = landing[down]
        self.z[index] = ground[down]
        self.speed[index], self.vz[index] = 0.0, 0.0
        self.turn_hist[index], self.vz_hist[index] = 0.0, 0.0
        self.phase[index] = LANDED
        self.landed_at[index] = self.second

    def phases(self):
        return {name: int((self.phase == number).sum()) for number, name in enumerate(PHASE_NAMES)}

    def agl(self):
        flying = np.isin(self.phase, (TAKEOFF, AIR, LANDING))
        if not flying.any():
            return 0.0
        return float(np.median(self.z[flying] - self.env.ground(self.x[flying], self.y[flying])))
