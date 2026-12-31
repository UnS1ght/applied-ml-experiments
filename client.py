import numpy as np
import plotly.graph_objects as go
import requests

from models import History
from schemas import ExperimentConfig


class Client:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def request(self, method, path, name=None, **kwargs):
        query = {} if name is None else {"experiment_name": name}
        response = self.session.request(
            method, self.base_url + path, params=query, timeout=600, **kwargs
        )
        response.raise_for_status()
        return response.json()

    def get_names(self):
        return self.request("GET", "/existing_experiments/")["experiment_names"]

    def register_experiment(self, experiment_config, train_file):
        self.request(
            "POST",
            "/experiments",
            data={"config": experiment_config.model_dump_json()},
            files={"file": ("train.csv", train_file.getvalue(), "text/csv")},
        )

    def load_experiment_config(self, experiment_name):
        return ExperimentConfig(**self.request("GET", "/config", experiment_name))

    def is_training_needed(self, experiment_name):
        return self.request("GET", "/needs_training", experiment_name)["response"]

    def train_model(self, experiment_name):
        self.request("POST", "/train", experiment_name)

    def get_convergence_history(self, experiment_name):
        return History(**self.request("GET", "/history", experiment_name))

    def predict(self, experiment_name, test_file):
        return np.array(
            self.request(
                "POST",
                "/predict",
                experiment_name,
                files={"file": ("input.csv", test_file.getvalue(), "text/csv")},
            )
        )


def plot_learning_curves(curves):
    fig = go.Figure()
    for name, curve in curves.items():
        for split, values in vars(curve).items():
            fig.add_scatter(
                x=list(range(1, len(values) + 1)),
                y=values,
                mode="lines+markers" if len(values) < 4 else "lines",
                name=f"{name} / {split}",
                line=dict(dash="dot" if split == "train" else "solid"),
            )
    fig.update_layout(
        xaxis_title="Trees", yaxis_title="RMSE", legend=dict(orientation="h")
    )
    return fig
