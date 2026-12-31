import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import api as app
from client import Client, plot_learning_curves
from models import GradientBoostingMSE, RandomForestMSE
from schemas import ExperimentConfig

TRAIN = b"id,x,price\n1,1,10\n2,2,20\n3,3,30\n4,4,40\n5,5,50\n6,6,60\n"


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = patch.object(app, "ROOT", Path(tmp.name))
        store.start()
        self.addCleanup(store.stop)
        self.api = TestClient(app.app)
        self.client = Client("http://testserver")
        self.client.session = self.api

    def test_roundtrip(self):
        history = {}
        for name, kind in [("rf", "Random Forest"), ("gb", "Gradient Boosting")]:
            config = ExperimentConfig(
                name=name,
                ml_model=kind,
                n_estimators=12,
                max_depth=3,
                target_column="price",
            )
            self.client.register_experiment(config, io.BytesIO(TRAIN))
            self.assertEqual(self.client.load_experiment_config(name).features, ["x"])
            self.assertTrue(self.client.is_training_needed(name))
            self.assertEqual(
                self.api.post(
                    "/predict", params={"experiment_name": name}, files={"file": TRAIN}
                ).status_code,
                409,
            )
            self.client.train_model(name)
            self.assertFalse(self.client.is_training_needed(name))
            history[name] = self.client.get_convergence_history(name)
            self.assertEqual(len(history[name].val), 12)
            pred = self.client.predict(name, io.BytesIO(b"x\n1\n6\n"))
            self.assertLess(pred[0], pred[1])
            self.assertEqual(
                self.api.post(
                    "/predict",
                    params={"experiment_name": name},
                    files={"file": b"z\n1\n"},
                ).status_code,
                422,
            )
        self.assertEqual(self.client.get_names(), ["gb", "rf"])
        self.assertEqual(len(plot_learning_curves(history).data), 4)

    def test_invalid(self):
        def register(name="demo", data=TRAIN, **kwargs):
            return self.api.post(
                "/experiments",
                data={
                    "config": app.json.dumps(
                        dict(
                            name=name,
                            ml_model="Random Forest",
                            n_estimators=10,
                            target_column="price",
                            **kwargs,
                        )
                    )
                },
                files={"file": data},
            ).status_code

        self.assertEqual(register("../other"), 422)
        self.assertEqual(register(features=["price"]), 422)
        self.assertEqual(register(max_features=12), 422)
        self.assertEqual(register(data=TRAIN + b"7,,70\n"), 422)
        self.assertEqual(register(), 201)
        self.assertEqual(register(), 409)

    def test_fit(self):
        X = np.arange(30).reshape(-1, 1)
        for cls in (RandomForestMSE, GradientBoostingMSE):
            model = cls(30)
            model.fit(X, X.ravel())
            self.assertLess(np.mean((model.predict(X) - X.ravel()) ** 2), 3)
            h = model.fit(X, np.ones(30), trace=True, patience=2)
            self.assertEqual(len(h.train), 1)
            np.testing.assert_allclose(model.predict(X), 1)
