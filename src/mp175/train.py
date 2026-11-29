"""Train v1 models with MLflow tracking and model registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mp175.clean import load_clean_train, select_features


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: str | Path) -> str:
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_regressor(model_type: str, model_params: dict[str, Any]):
    if model_type == "ridge":
        return Ridge(**model_params)
    if model_type == "random_forest":
        return RandomForestRegressor(**model_params)
    if model_type == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**model_params)
    if model_type == "gradient_boosting":
        return GradientBoostingRegressor(**model_params)
    raise ValueError(f"Unsupported model_type: {model_type}")


def build_pipeline(
    model_type: str,
    model_params: dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Build a pure scikit-learn Pipeline with no custom classes."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    regressor = build_regressor(model_type, model_params)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def log_sklearn_model(pipeline: Pipeline, artifact_name: str = "model") -> None:
    try:
        mlflow.sklearn.log_model(pipeline, name=artifact_name)
    except Exception:
        mlflow.sklearn.log_model(
            pipeline,
            name=artifact_name,
            serialization_format="cloudpickle",
        )


def train_and_register_v1(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    params = load_params(params_path)
    data_cfg = params["data"]
    mlflow_cfg = params["mlflow"]
    runs_cfg = params["training"]["runs"]

    X_train, y_train, _ = load_clean_train(params_path)
    later_df = pd.read_csv(data_cfg["later_path"])
    X_later = select_features(later_df, params)
    y_later = later_df[data_cfg["target"]].astype(float)

    data_sha256 = compute_sha256(data_cfg["train_path"])

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    experiment_name = mlflow_cfg["experiment_name"]
    mlflow.set_experiment(experiment_name)

    run_results: list[dict[str, Any]] = []
    for run_spec in runs_cfg:
        run_name = run_spec["name"]
        model_type = run_spec["model_type"]
        model_params = dict(run_spec.get("params", {}))

        pipeline = build_pipeline(
            model_type=model_type,
            model_params=model_params,
            numeric_features=data_cfg["numeric_features"],
            categorical_features=data_cfg["categorical_features"],
        )
        pipeline.fit(X_train, y_train)

        train_preds = pipeline.predict(X_train)
        later_preds = pipeline.predict(X_later)
        mae_train = float(mean_absolute_error(y_train, train_preds))
        mae_later = float(mean_absolute_error(y_later, later_preds))

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("stage", "v1")
            for k, v in model_params.items():
                mlflow.log_param(k, v)
            mlflow.log_metric("mae_train", mae_train)
            mlflow.log_metric("mae_later", mae_later)
            log_sklearn_model(pipeline, artifact_name="model")

            run_results.append(
                {
                    "run_name": run_name,
                    "model_type": model_type,
                    "params": model_params,
                    "run_id": run.info.run_id,
                    "mae_train": round(mae_train, 4),
                    "mae_later": round(mae_later, 4),
                }
            )

    best = min(run_results, key=lambda r: r["mae_later"])
    reg_name = mlflow_cfg["registered_model_name"]
    alias_name = mlflow_cfg["champion_alias"]

    model_uri = f"runs:/{best['run_id']}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=reg_name)
    client = MlflowClient(tracking_uri=mlflow_cfg["tracking_uri"])
    client.set_registered_model_alias(reg_name, alias_name, str(mv.version))

    summary = {
        "experiment_name": experiment_name,
        "best_run_id": best["run_id"],
        "best_run_name": best["run_name"],
        "best_model_type": best["model_type"],
        "best_model_params": best["params"],
        "best_mae_later": best["mae_later"],
        "registered_model_name": reg_name,
        "registered_version": int(mv.version),
        "champion_alias": alias_name,
        "data_sha256": data_sha256,
        "runs": run_results,
    }
    return summary


if __name__ == "__main__":
    result = train_and_register_v1()
    print(json.dumps(result, indent=2))
