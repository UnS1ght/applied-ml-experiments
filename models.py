from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.tree import DecisionTreeRegressor


@dataclass
class History:
    train: list[float] = field(default_factory=list)
    val: list[float] = field(default_factory=list)


def rmse(y, pred):
    return float(np.sqrt(np.mean(np.square(y - pred))))


class Ensemble:
    def __init__(self, n_estimators, tree_params=None, seed=42):
        if n_estimators < 1:
            raise ValueError("Expected at least one tree")
        self.n_estimators = n_estimators
        self.tree_params = dict(tree_params or {})
        self.seed = seed
        self.forest = []

    def fit(self, X, y, X_val=None, y_val=None, trace=None, patience=None):
        if (X_val is None) != (y_val is None):
            raise ValueError("Supply both validation features and targets")
        if patience is not None and patience < 1:
            raise ValueError("Patience must be positive")
        X, y = np.asarray(X), np.asarray(y, dtype=float)
        if y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("Expected one target per training row")
        rng = np.random.default_rng(self.seed)
        self.forest = []
        self.base = self.initial(y)
        train_pred = np.full(len(X), self.base)
        if X_val is not None:
            val_pred = np.full(len(X_val), self.base)
        history = History()
        best, keep = np.inf, 0
        for n in range(1, self.n_estimators + 1):
            params = dict(self.tree_params)
            params.setdefault("random_state", int(rng.integers(2**31)))
            tree = DecisionTreeRegressor(**params)
            self.fit_tree(tree, X, y, train_pred, rng)
            self.forest.append(tree)
            train_pred = self.update(train_pred, tree.predict(X), n)
            loss = rmse(y, train_pred)
            history.train.append(loss)
            if X_val is not None:
                val_pred = self.update(val_pred, tree.predict(X_val), n)
                loss = rmse(y_val, val_pred)
                history.val.append(loss)
            if loss < best:
                best, keep = loss, n
            elif patience and n - keep >= patience:
                break
        if patience:
            self.forest = self.forest[:keep]
            history.train, history.val = history.train[:keep], history.val[:keep]
        if trace or X_val is not None:
            return history

    def predict(self, X):
        if not self.forest:
            raise ValueError("Fit the model before predicting")
        pred = np.full(len(X), self.base)
        for n, tree in enumerate(self.forest, 1):
            pred = self.update(pred, tree.predict(X), n)
        return pred

    def dump(self, dirpath):
        path = Path(dirpath)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib", compress=3)

    @classmethod
    def load(cls, dirpath):
        model = joblib.load(Path(dirpath) / "model.joblib")
        if not isinstance(model, cls):
            raise ValueError("Unexpected model type")
        return model


class RandomForestMSE(Ensemble):
    def initial(self, y):
        return 0.0

    def fit_tree(self, tree, X, y, pred, rng):
        sample = rng.choice(len(X), size=len(X), replace=True)
        tree.fit(X[sample], y[sample])

    def update(self, pred, step, n):
        return pred + (step - pred) / n


class GradientBoostingMSE(Ensemble):
    def __init__(self, n_estimators, tree_params=None, learning_rate=0.1, seed=42):
        super().__init__(n_estimators, tree_params, seed)
        if not 0 < learning_rate <= 1:
            raise ValueError("Learning rate must be in (0, 1]")
        self.learning_rate = learning_rate

    def initial(self, y):
        return float(y.mean())

    def fit_tree(self, tree, X, y, pred, rng):
        tree.fit(X, y - pred)

    def update(self, pred, step, n):
        return pred + self.learning_rate * step
