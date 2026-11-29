"""Monitoring, drift analysis, v2 retraining, and champion promotion for MP175."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from mp175.clean import load_clean_train, select_features
from mp175.train import build_pipeline, compute_sha256, log_sklearn_model


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    raw_edges = np.quantile(expected, quantiles)
    edges = np.unique(raw_edges)
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.where(exp_counts == 0, 1e-6, exp_counts / len(expected))
    act_pct = np.where(act_counts == 0, 1e-6, act_counts / len(actual))

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def run_monitoring_and_retrain(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    params = load_params(params_path)
    data_cfg = params["data"]
    mlflow_cfg = params["mlflow"]
    mon_cfg = params["monitoring"]

    X_train, y_train, _ = load_clean_train(params_path)
    later_df = pd.read_csv(data_cfg["later_path"])
    X_later = select_features(later_df, params)
    y_later = later_df[data_cfg["target"]].astype(float)

    psi_bins = int(mon_cfg["psi_bins"])
    psi_scores: dict[str, float] = {}
    for col in data_cfg["numeric_features"]:
        psi_val = compute_psi(
            X_train[col].to_numpy(dtype=float),
            X_later[col].to_numpy(dtype=float),
            bins=psi_bins,
        )
        psi_scores[col] = round(psi_val, 6)

    most_drifted_feature = max(psi_scores, key=lambda k: psi_scores[k])

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])
    client = MlflowClient(tracking_uri=mlflow_cfg["tracking_uri"])
    reg_name = mlflow_cfg["registered_model_name"]
    alias_name = mlflow_cfg["champion_alias"]

    v1_model = mlflow.sklearn.load_model(f"models:/{reg_name}/1")
    v1_later_preds = v1_model.predict(X_later)

    group_col = data_cfg["group_col"]
    mae_by_group: dict[str, float] = {}
    for grp in ["Highway", "City", "Industrial"]:
        mask = later_df[group_col].astype(str).str.strip() == grp
        grp_mae = float(mean_absolute_error(y_later[mask], v1_later_preds[mask]))
        mae_by_group[grp] = round(grp_mae, 4)

    worst_served_group = max(mae_by_group, key=lambda k: mae_by_group[k])

    # Sort later.csv by date and split 70% train / 30% check
    date_col = data_cfg["date_col"]
    later_sorted = later_df.sort_values(date_col).reset_index(drop=True)
    split_idx = int(len(later_sorted) * float(mon_cfg["retrain_later_split"]))
    later_retrain = later_sorted.iloc[:split_idx].reset_index(drop=True)
    later_check = later_sorted.iloc[split_idx:].reset_index(drop=True)

    X_retrain = pd.concat(
        [X_train, select_features(later_retrain, params)],
        ignore_index=True,
    )
    y_retrain = pd.concat(
        [y_train, later_retrain[data_cfg["target"]].astype(float)],
        ignore_index=True,
    )

    X_check = select_features(later_check, params)
    y_check = later_check[data_cfg["target"]].astype(float)

    # Identify v1's model configuration from version 1's MLflow run
    v1_meta = client.get_model_version(reg_name, "1")
    v1_run = client.get_run(v1_meta.run_id)
    v1_model_type = v1_run.data.params.get("model_type", "ridge")
    v1_run_spec = next(
        (r for r in params["training"]["runs"] if r["model_type"] == v1_model_type),
        params["training"]["runs"][0],
    )
    v2_params = dict(v1_run_spec.get("params", {}))

    v2_pipeline = build_pipeline(
        model_type=v1_model_type,
        model_params=v2_params,
        numeric_features=data_cfg["numeric_features"],
        categorical_features=data_cfg["categorical_features"],
    )
    v2_pipeline.fit(X_retrain, y_retrain)

    v1_check_preds = v1_model.predict(X_check)
    v2_check_preds = v2_pipeline.predict(X_check)
    mae_v1_on_check = float(mean_absolute_error(y_check, v1_check_preds))
    mae_v2_on_check = float(mean_absolute_error(y_check, v2_check_preds))

    rel_improvement = (mae_v1_on_check - mae_v2_on_check) / mae_v1_on_check
    min_improvement = float(mon_cfg["promotion_min_improvement"])
    decision = "promote" if rel_improvement >= min_improvement else "keep"

    data_sha256 = compute_sha256(data_cfg["train_path"])
    with mlflow.start_run(run_name=f"{v1_model_type}_v2_retrain") as v2_run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", v1_model_type)
        mlflow.log_param("stage", "v2")
        mlflow.log_param("retrain_rows", len(X_retrain))
        mlflow.log_param("check_rows", len(X_check))
        for k, v in v2_params.items():
            mlflow.log_param(k, v)
        mlflow.log_metric("mae_v1_on_check", mae_v1_on_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_on_check)
        mlflow.log_metric("mae_check", mae_v2_on_check)
        log_sklearn_model(v2_pipeline, artifact_name="model")
        v2_run_id = v2_run.info.run_id

    mv2 = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=reg_name)
    champion_version = 1
    if decision == "promote":
        client.set_registered_model_alias(reg_name, alias_name, str(mv2.version))
        champion_version = int(mv2.version)
    else:
        client.set_registered_model_alias(reg_name, alias_name, "1")

    return {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": round(mae_v1_on_check, 4),
        "mae_v2_on_check": round(mae_v2_on_check, 4),
        "relative_improvement": round(rel_improvement, 6),
        "decision": decision,
        "v2_run_id": v2_run_id,
        "v2_version": int(mv2.version),
        "champion_version": champion_version,
    }


def export_champion_and_predict(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    params = load_params(params_path)
    data_cfg = params["data"]
    mlflow_cfg = params["mlflow"]
    out_cfg = params["outputs"]

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    reg_name = mlflow_cfg["registered_model_name"]
    alias_name = mlflow_cfg["champion_alias"]

    champion_pipeline = mlflow.sklearn.load_model(f"models:/{reg_name}@{alias_name}")

    model_path = Path(out_cfg["champion_model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_pipeline, model_path)

    holdout_df = pd.read_csv(data_cfg["holdout_path"])
    X_holdout = select_features(holdout_df, params)
    preds = champion_pipeline.predict(X_holdout)

    pred_df = pd.DataFrame(
        {
            data_cfg["id_col"]: holdout_df[data_cfg["id_col"]],
            "prediction": np.round(preds, 4),
        }
    )
    pred_path = Path(out_cfg["holdout_predictions_path"])
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_path, index=False)

    return {
        "champion_model_path": str(model_path),
        "holdout_predictions_path": str(pred_path),
        "holdout_rows": int(len(pred_df)),
        "prediction_min": round(float(pred_df["prediction"].min()), 4),
        "prediction_median": round(float(pred_df["prediction"].median()), 4),
        "prediction_max": round(float(pred_df["prediction"].max()), 4),
    }


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "monitor"
    if mode == "monitor":
        res = run_monitoring_and_retrain()
    elif mode == "predict":
        res = export_champion_and_predict()
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print(json.dumps(res, indent=2))
