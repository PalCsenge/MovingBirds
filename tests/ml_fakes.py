import numpy as np

from movingbirds.ml import features as fx
from movingbirds.ml import geo, simulate


class FlatDem:
    def __init__(self, function=None):
        self.function = function

    def heights(self, latitude, longitude):
        latitude, longitude = np.broadcast_arrays(np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float))
        return np.zeros(latitude.shape) if self.function is None else self.function(latitude, longitude)

    def prefetch(self, latitude, longitude):
        pass


class SteerToGoal:
    temperature = 1.0

    def __init__(self, climb=0.0):
        self.climb = climb
        self.calls = 0

    def advance_noise(self, noise, rng):
        return noise

    def act(self, X, noise, temperature=None):
        self.calls += 1
        goal_sin = X[:, fx.FEATURES.index("goal_sin")]
        goal_cos = X[:, fx.FEATURES.index("goal_cos")]
        turn = np.clip(np.degrees(np.arctan2(goal_sin, goal_cos)), -10.0, 10.0)
        return turn, np.full(len(X), self.climb), np.zeros(len(X))


def flat_environment(drift=0.5, wind=(0.0, 0.0), blh=1000.0, dem=None, ground=None):
    projection = geo.LocalProjection(43.0, 0.0)

    def weather(lat, lon, t):
        shape = np.shape(lat)
        return np.full(shape, wind[0]), np.full(shape, wind[1]), np.full(shape, blh)

    return simulate.Environment(projection=projection, dem=dem or FlatDem(),
                                ground=ground or (lambda x, y: np.zeros(np.shape(x))),
                                weather=weather, drift_factor=drift, start_utc=1408870800.0)


def flight_stats():
    return {"thermal_density_per_km2": 0.5, "thermal_lifetime_s": 900.0, "thermal_core_m": 100.0, "tagged_neighbours_p90": 8.0}
