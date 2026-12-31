import json
import os
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import pandas as pd
from fastapi import FastAPI, Form, HTTPException, UploadFile
from pydantic import ValidationError

from models import GradientBoostingMSE, History, RandomForestMSE
from schemas import ExperimentConfig

app = FastAPI(title="Regression experiments")
ROOT = Path(os.getenv("MODEL_STORE", "results/models"))
lock = Lock()
LIMIT = 16 * 1024 * 1024


def folder(name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", name):
        raise HTTPException(422, "Invalid experiment name")
    path = ROOT / name
    if not (path / "config.json").is_file():
        raise HTTPException(404, "Unknown experiment")
    return path


def read_csv(file: UploadFile) -> pd.DataFrame:
    raw = file.file.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise HTTPException(413, "CSV exceeds 16 MiB")
    try:
        df = pd.read_csv(BytesIO(raw), nrows=100001)
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422, "Cannot parse CSV") from exc
    if not 1 <= len(df) <= 100000 or len(df.columns) > 150:
        raise HTTPException(422, "Expected 1-100000 rows and at most 150 columns")
    return df


def matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    if not columns or not set(columns) <= set(df.columns):
        raise HTTPException(422, "Missing required columns")
    try:
        values = df[columns].to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, "Select numeric columns only") from exc
    if not np.isfinite(values).all() or np.abs(values).max() > 1e30:
        raise HTTPException(422, "Missing, infinite or out-of-range value")
    return values


@app.get("/existing_experiments/")
def names() -> dict[str, list[str]]:
    return {
        "experiment_names": sorted(
            p.parent.name
            for p in ROOT.glob("*/config.json")
            if not p.parent.name.startswith(".")
        )
    }


@app.post("/experiments", status_code=201)
def register(file: UploadFile, config: str = Form(...)) -> ExperimentConfig:
    try:
        cfg = ExperimentConfig.model_validate_json(config)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid model parameters") from exc
    df = read_csv(file)
    if len(df) < 5:
        raise HTTPException(422, "Supply at least five rows and a valid name")
    if cfg.features is None:
        cfg.features = [
            k
            for k in df.select_dtypes(include="number")
            if k not in (cfg.target_column, "id")
        ]
    if cfg.target_column in cfg.features or len(set(cfg.features)) != len(cfg.features):
        raise HTTPException(422, "Duplicate features or target leakage")
    X = matrix(df, cfg.features)
    y = matrix(df, [cfg.target_column])[:, 0]
    mf = cfg.max_features
    if (isinstance(mf, int) and not 1 <= mf <= X.shape[1]) or (
        isinstance(mf, float) and not 0 < mf <= 1
    ):
        raise HTTPException(422, "Invalid feature count or fraction")
    groups = df.id.astype(str).to_numpy(dtype=str) if "id" in df else np.arange(len(df))
    if len(np.unique(groups)) < 2:
        raise HTTPException(422, "At least two distinct groups are required")
    ROOT.mkdir(parents=True, exist_ok=True)
    with lock, TemporaryDirectory(dir=ROOT, prefix=".register-") as temp:
        if (ROOT / cfg.name).exists():
            raise HTTPException(409, "Name already exists")
        path = Path(temp) / "entry"
        path.mkdir()
        np.savez(path / "training.npz", X=X, y=y, groups=groups)
        (path / "config.json").write_text(cfg.model_dump_json())
        path.rename(ROOT / cfg.name)
    return cfg


@app.get("/config")
def config(experiment_name: str) -> ExperimentConfig:
    return ExperimentConfig.model_validate_json(
        (folder(experiment_name) / "config.json").read_text()
    )


@app.get("/needs_training")
def needs_training(experiment_name: str) -> dict[str, bool]:
    return {"response": not (folder(experiment_name) / "trained").exists()}


def estimator(cfg: ExperimentConfig) -> type:
    return RandomForestMSE if cfg.ml_model == "Random Forest" else GradientBoostingMSE


@app.post("/train")
def train(experiment_name: str) -> History:
    path = folder(experiment_name)
    cfg = config(experiment_name)
    with lock:
        if (path / "trained").exists():
            return history(experiment_name)
        with np.load(path / "training.npz", allow_pickle=False) as data:
            X, y, g = data["X"], data["y"], data["groups"]
        keys = np.random.default_rng(42).permutation(np.unique(g))
        val = np.isin(g, keys[: max(1, len(keys) // 5)])
        params = dict(
            max_depth=cfg.max_depth,
            max_features=None if cfg.max_features == "all" else cfg.max_features,
        )
        opts = (
            {}
            if cfg.ml_model == "Random Forest"
            else {"learning_rate": cfg.learning_rate}
        )
        model = estimator(cfg)(cfg.n_estimators, params, **opts)
        curves = model.fit(X[~val], y[~val], X[val], y[val], patience=cfg.patience)
        with TemporaryDirectory(dir=path) as tmp:
            staging = Path(tmp) / "trained"
            model.dump(staging)
            (staging / "history.json").write_text(json.dumps(vars(curves)))
            staging.rename(path / "trained")
        return curves


@app.get("/history")
def history(experiment_name: str) -> History:
    file = folder(experiment_name) / "trained/history.json"
    if not file.exists():
        raise HTTPException(409, "Train the model first")
    return History(**json.loads(file.read_text()))


@app.post("/predict")
def predict(experiment_name: str, file: UploadFile) -> list[float]:
    cfg = config(experiment_name)
    if needs_training(experiment_name)["response"]:
        raise HTTPException(409, "Train the model first")
    X = matrix(read_csv(file), cfg.features)
    model = estimator(cfg).load(folder(experiment_name) / "trained")
    return model.predict(X).tolist()
