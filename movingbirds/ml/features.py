import numpy as np

from movingbirds.ml.geo import wrap_deg

NO_NEIGHBOUR_M = 1000.0
NO_THERMAL_M = 5000.0
THERMAL_AGE_MAX_S = 600.0
LOCAL_M = 300.0
FLOCK_M = 1000.0
AGL_MAX_M = 3000.0

OWN = ["speed", "vz", "vz_5s", "turn", "turn_3s", "turn_10s", "agl"]
ATMOSPHERE = ["solar_hour", "blh", "agl_over_blh", "tailwind", "crosswind"]
GOAL = ["goal_sin", "goal_cos", "goal_log_km"]
TERRAIN = ["slope_fwd", "slope_right", "prominence", "rise_1km", "rise_3km", "orographic"]
SOCIAL = ["n_50", "n_200", "n_1000",
          "nn_dist", "nn_fwd", "nn_right", "nn_dz", "nn_heading_sin", "nn_heading_cos", "nn_vz", "nn_turn",
          "local_n", "local_fwd", "local_right", "local_dz", "local_heading_sin", "local_heading_cos",
          "flock_fwd", "flock_right", "flock_turn", "flock_vz"]
THERMAL = ["thermal_fwd", "thermal_right", "thermal_dist", "thermal_age"]
FEATURES = OWN + ATMOSPHERE + GOAL + TERRAIN + SOCIAL + THERMAL

MIRRORED = ["turn", "turn_3s", "turn_10s", "crosswind", "goal_sin", "slope_right", "nn_right", "nn_heading_sin",
            "nn_turn", "local_right", "local_heading_sin", "flock_right", "flock_turn", "thermal_right"]
MIRROR_SIGN = np.array([-1.0 if name in MIRRORED else 1.0 for name in FEATURES], dtype=np.float32)


def frame(heading_deg):
    radians = np.radians(heading_deg)
    return np.sin(radians), np.cos(radians), np.cos(radians), -np.sin(radians)


def social_features(heading, nb_dx, nb_dy, nb_dz, nb_heading, nb_vz, nb_turn, nb_valid):
    n = len(heading)
    out = {name: np.zeros(n) for name in SOCIAL}
    out["nn_dist"][:] = NO_NEIGHBOUR_M
    out["nn_heading_cos"][:] = 1.0
    if nb_dx.shape[1] == 0:
        return out
    fx, fy, rx, ry = (a[:, None] for a in frame(heading))
    fwd, right = nb_dx * fx + nb_dy * fy, nb_dx * rx + nb_dy * ry
    distance = np.where(nb_valid, np.hypot(nb_dx, nb_dy), np.inf)
    relative = np.radians(wrap_deg(nb_heading - heading[:, None]))
    out["n_50"] = (distance < 50).sum(axis=1)
    out["n_200"] = (distance < 200).sum(axis=1)
    out["n_1000"] = (distance < FLOCK_M).sum(axis=1)

    nearest = np.argmin(distance, axis=1)
    rows = np.arange(n)
    has = np.isfinite(distance[rows, nearest]) & (distance[rows, nearest] < NO_NEIGHBOUR_M)
    pick = lambda values: np.where(has, values[rows, nearest], 0.0)
    out["nn_dist"] = np.where(has, distance[rows, nearest], NO_NEIGHBOUR_M)
    out["nn_fwd"], out["nn_right"] = pick(fwd), pick(right)
    out["nn_dz"] = np.clip(pick(nb_dz), -300, 300)
    out["nn_heading_sin"] = pick(np.sin(relative))
    out["nn_heading_cos"] = np.where(has, np.cos(relative)[rows, nearest], 1.0)
    out["nn_vz"], out["nn_turn"] = pick(nb_vz), pick(nb_turn)

    def mean_within(radius, values):
        mask = distance < radius
        count = mask.sum(axis=1)
        return np.where(count > 0, np.where(mask, values, 0.0).sum(axis=1) / np.maximum(count, 1), 0.0), count

    out["local_fwd"], out["local_n"] = mean_within(LOCAL_M, fwd)
    out["local_right"], _ = mean_within(LOCAL_M, right)
    out["local_dz"], _ = mean_within(LOCAL_M, np.clip(nb_dz, -300, 300))
    out["local_heading_sin"], _ = mean_within(LOCAL_M, np.sin(relative))
    out["local_heading_cos"], _ = mean_within(LOCAL_M, np.cos(relative))
    out["flock_fwd"], _ = mean_within(FLOCK_M, fwd)
    out["flock_right"], _ = mean_within(FLOCK_M, right)
    out["flock_turn"], _ = mean_within(FLOCK_M, nb_turn)
    out["flock_vz"], _ = mean_within(FLOCK_M, nb_vz)
    return out


def feature_matrix(own, atmosphere, goal, terrain, social, thermal):
    heading = np.asarray(own["heading"], dtype=float)
    fx, fy, rx, ry = frame(heading)
    agl = np.clip(own["agl"], -50.0, AGL_MAX_M)
    blh = np.maximum(np.asarray(atmosphere["blh"], dtype=float), 50.0)
    goal_distance = np.hypot(goal["dx"], goal["dy"])
    goal_fwd = (goal["dx"] * fx + goal["dy"] * fy) / np.maximum(goal_distance, 1e-6)
    goal_right = (goal["dx"] * rx + goal["dy"] * ry) / np.maximum(goal_distance, 1e-6)
    valid = np.asarray(thermal["valid"], dtype=bool)
    t_fwd = thermal["dx"] * fx + thermal["dy"] * fy
    t_right = thermal["dx"] * rx + thermal["dy"] * ry
    t_dist = np.hypot(thermal["dx"], thermal["dy"])
    near = valid & (t_dist < NO_THERMAL_M)
    columns = {
        "speed": own["speed"], "vz": own["vz"], "vz_5s": own["vz_5s"],
        "turn": own["turn"], "turn_3s": own["turn_3s"], "turn_10s": own["turn_10s"], "agl": agl,
        "solar_hour": atmosphere["solar_hour"], "blh": blh, "agl_over_blh": np.clip(agl / blh, -0.1, 3.0),
        "tailwind": atmosphere["wind_u"] * fx + atmosphere["wind_v"] * fy,
        "crosswind": atmosphere["wind_u"] * rx + atmosphere["wind_v"] * ry,
        "goal_sin": goal_right, "goal_cos": goal_fwd,
        "goal_log_km": np.log10(np.clip(goal_distance, 100.0, 2e6) / 1000.0),
        "slope_fwd": terrain["slope_fwd"], "slope_right": terrain["slope_right"], "prominence": terrain["prominence"],
        "rise_1km": terrain["rise_1km"], "rise_3km": terrain["rise_3km"], "orographic": terrain["orographic"],
        **social,
        "thermal_fwd": np.where(near, np.clip(t_fwd, -3000, 3000), 0.0),
        "thermal_right": np.where(near, np.clip(t_right, -3000, 3000), 0.0),
        "thermal_dist": np.where(near, t_dist, NO_THERMAL_M),
        "thermal_age": np.where(near, np.clip(thermal["age"], 0.0, THERMAL_AGE_MAX_S), THERMAL_AGE_MAX_S),
    }
    n = len(heading)
    return np.column_stack([np.broadcast_to(np.asarray(columns[name], dtype=np.float32), (n,)) for name in FEATURES])


def mirror(matrix):
    return matrix * MIRROR_SIGN
