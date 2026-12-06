import numpy as np
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingClassifier

HEADS = {
    "turn": np.array([-np.inf, -28, -18, -11, -6, -2.5, 2.5, 6, 11, 18, 28, np.inf]),
    "vz": np.array([-np.inf, -2.5, -1.5, -1.0, -0.6, -0.3, 0.0, 0.3, 0.7, 1.2, 2.0, np.inf]),
    "dspeed": np.array([-np.inf, -1.2, -0.6, -0.25, 0.25, 0.6, 1.2, np.inf]),
}
LIMITS = {"turn": (-45.0, 45.0), "vz": (-5.0, 6.0), "dspeed": (-4.0, 4.0)}
VALUES_PER_BIN = 4000
CLASSIFIER = dict(learning_rate=0.1, max_iter=250, max_leaf_nodes=31, min_samples_leaf=500, l2_regularization=1.0,
                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=10)


FAST_MAX_ROWS = 2048


def bin_of(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


class FastForest:
    def __init__(self, classifier):
        trees = [predictor for iteration in classifier._predictors for predictor in iteration]
        k = len(classifier._predictors[0])
        offsets = np.cumsum([0] + [len(tree.nodes) for tree in trees[:-1]])
        nodes = np.concatenate([tree.nodes for tree in trees])
        shift = np.repeat(offsets, [len(tree.nodes) for tree in trees])
        leaf = nodes["is_leaf"].astype(bool)
        own = np.arange(len(nodes), dtype=np.intp)
        self.feature = np.where(leaf, 0, nodes["feature_idx"]).astype(np.intp)
        self.threshold = nodes["num_threshold"].astype(np.float64)
        self.left = np.where(leaf, own, nodes["left"].astype(np.intp) + shift)
        self.right = np.where(leaf, own, nodes["right"].astype(np.intp) + shift)
        self.missing_left = nodes["missing_go_to_left"].astype(bool)
        self.is_leaf = leaf
        self.value = nodes["value"].astype(np.float64)
        self.depth = int(nodes["depth"].max())
        leaf_depth = nodes["depth"][leaf]
        self.full_steps = int(min(self.depth, np.percentile(leaf_depth, 75)))
        self.roots = offsets.astype(np.intp)
        self.classes = k
        self.iterations = len(classifier._predictors)
        self.baseline = np.asarray(classifier._baseline_prediction, dtype=np.float64).reshape(-1)

    def raw(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, width = X.shape
        flat = X.ravel()
        row = (np.arange(n, dtype=np.intp) * width)[None, :]
        node = np.repeat(self.roots[:, None], n, axis=1).ravel()
        row = np.broadcast_to(row, (len(self.roots), n)).ravel()
        missing = np.isnan(flat).any()

        def descend(node, row, steps):
            for _ in range(steps):
                x = flat[row + self.feature[node]]
                go_left = x <= self.threshold[node]
                if missing:
                    go_left = np.where(np.isnan(x), self.missing_left[node], go_left)
                node = np.where(go_left, self.left[node], self.right[node])
            return node

        node = descend(node, row, self.full_steps)
        open_ = np.flatnonzero(~self.is_leaf[node])
        if len(open_):
            node[open_] = descend(node[open_], row[open_], self.depth - self.full_steps)
        values = self.value[node].reshape(self.iterations, self.classes, n).sum(axis=0)
        return values.T + self.baseline

    def proba(self, X):
        raw = self.raw(X)
        if self.classes == 1:
            p = 1.0 / (1.0 + np.exp(-raw[:, 0]))
            return np.column_stack([1.0 - p, p])
        raw -= raw.max(axis=1, keepdims=True)
        e = np.exp(raw)
        return e / e.sum(axis=1, keepdims=True)


class Head:
    def __init__(self, name, edges):
        self.name, self.edges = name, edges
        self.classifier = None
        self.values = []
        self.classes = None

    def fit(self, X, y, weight=None, seed=0):
        low, high = LIMITS[self.name]
        y = np.clip(y, low, high)
        target = bin_of(y, self.edges)
        counts = np.bincount(target, minlength=len(self.edges) - 1)
        for rare in np.flatnonzero((counts > 0) & (counts < 2)):
            populated = np.flatnonzero(counts >= 2)
            target[target == rare] = populated[np.argmin(np.abs(populated - rare))]
        rng = np.random.default_rng(seed)
        self.values = []
        for k in range(len(self.edges) - 1):
            inside = y[target == k]
            if len(inside) > VALUES_PER_BIN:
                inside = rng.choice(inside, VALUES_PER_BIN, replace=False)
            if len(inside) == 0:
                lo, hi = max(self.edges[k], low), min(self.edges[k + 1], high)
                inside = np.array([(lo + hi) / 2.0])
            self.values.append(np.sort(inside).astype(np.float32))
        self.classifier = HistGradientBoostingClassifier(random_state=seed, **CLASSIFIER)
        self.classifier.fit(X, target, sample_weight=weight)
        self.classes = self.classifier.classes_
        self.fast = FastForest(self.classifier)
        return self

    def proba(self, X):
        if len(X) <= FAST_MAX_ROWS and getattr(self, "fast", None) is not None:
            p = self.fast.proba(X)
        else:
            p = self.classifier.predict_proba(X)
        out = np.zeros((len(X), len(self.edges) - 1))
        out[:, self.classes] = p
        return out

    def sample(self, proba, u, temperature=1.0):
        p = proba ** (1.0 / temperature) if temperature != 1.0 else proba
        p = p / p.sum(axis=1, keepdims=True)
        cdf = np.cumsum(p, axis=1)
        k = np.minimum((u[:, None] > cdf).sum(axis=1), p.shape[1] - 1)
        rows = np.arange(len(u))
        width = np.maximum(p[rows, k], 1e-12)
        within = np.clip((u - (cdf[rows, k] - p[rows, k])) / width, 0.0, 1.0)
        out = np.empty(len(u))
        for bin_index in np.unique(k):
            sel = k == bin_index
            values = self.values[bin_index]
            out[sel] = np.interp(within[sel] * (len(values) - 1), np.arange(len(values)), values)
        return out

    def log_loss(self, X, y):
        low, high = LIMITS[self.name]
        target = bin_of(np.clip(y, low, high), self.edges)
        p = self.proba(X)[np.arange(len(target)), target]
        return float(-np.mean(np.log(np.maximum(p, 1e-9))))


class FlightPolicy:
    def __init__(self, feature_names, temperature=1.0, rho=0.5, shared=0.2):
        self.feature_names = list(feature_names)
        self.heads = {name: Head(name, edges) for name, edges in HEADS.items()}
        self.temperature, self.rho, self.shared = temperature, rho, shared

    @staticmethod
    def chained(X, turn=None, vz=None):
        columns = [X]
        if turn is not None:
            columns.append(np.asarray(turn, dtype=np.float32)[:, None])
        if vz is not None:
            columns.append(np.asarray(vz, dtype=np.float32)[:, None])
        return np.hstack(columns) if len(columns) > 1 else X

    def fit(self, X, turn, vz, dspeed, weight=None, seed=0, log=None):
        for name, inputs, target in (("turn", X, turn), ("vz", self.chained(X, turn), vz),
                                     ("dspeed", self.chained(X, turn, vz), dspeed)):
            if log:
                log(f"tanítás: {name} ({len(target)} sor)")
            self.heads[name].fit(inputs, target, weight, seed)
        return self

    def log_losses(self, X, turn, vz, dspeed):
        return {
            "turn": self.heads["turn"].log_loss(X, turn),
            "vz": self.heads["vz"].log_loss(self.chained(X, turn), vz),
            "dspeed": self.heads["dspeed"].log_loss(self.chained(X, turn, vz), dspeed),
        }

    def new_noise(self, birds, rng):
        return np.zeros((3, birds))

    def advance_noise(self, noise, rng):
        own = rng.standard_normal(noise.shape)
        common = rng.standard_normal((noise.shape[0], 1))
        fresh = np.sqrt(1.0 - self.shared) * own + np.sqrt(self.shared) * common
        return self.rho * noise + np.sqrt(1.0 - self.rho ** 2) * fresh

    def temperatures(self, temperature=None):
        temperature = self.temperature if temperature is None else temperature
        if isinstance(temperature, dict):
            return {name: float(temperature.get(name, 1.0)) for name in HEADS}
        return {name: float(temperature) for name in HEADS}

    def act(self, X, noise, temperature=None):
        t = self.temperatures(temperature)
        u = np.clip(ndtr(noise), 1e-6, 1 - 1e-6)
        turn = self.heads["turn"].sample(self.heads["turn"].proba(X), u[0], t["turn"])
        Xv = self.chained(X, turn)
        vz = self.heads["vz"].sample(self.heads["vz"].proba(Xv), u[1], t["vz"])
        Xs = self.chained(X, turn, vz)
        dspeed = self.heads["dspeed"].sample(self.heads["dspeed"].proba(Xs), u[2], t["dspeed"])
        return turn, vz, dspeed
