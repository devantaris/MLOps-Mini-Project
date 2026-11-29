"""Data cleaning utilities for MP175."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from mp175.data_checks import detect_sentinel_value, detect_stuck_sensor, detect_target_typos


OWNERSHIP_MAP = {
    "cooperative": "cooperative",
    "coo": "cooperative",
    "private": "private",
    "pri": "private",
    "public_sector": "public_sector",
    "public sector": "public_sector",
    "pub": "public_sector",
}


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_ownership(series: pd.Series) -> pd.Series:
    def _clean_val(val: Any) -> Any:
        if pd.isna(val):
            return val
        token = re.sub(r"\s+", " ", str(val).strip().lower()).rstrip(".")
        if token in OWNERSHIP_MAP:
            return OWNERSHIP_MAP[token]
        underscored = token.replace(" ", "_")
        if underscored in OWNERSHIP_MAP:
            return OWNERSHIP_MAP[underscored]
        return underscored

    return series.map(_clean_val)


def clean_train_dataframe(
    train_df: pd.DataFrame,
    params: dict[str, Any],
    later_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Clean raw train dataframe without modifying any file on disk."""
    df = train_df.copy()
    data_cfg = params["data"]
    clean_cfg = params.get("cleaning", {})

    target_col = data_cfg["target"]
    date_col = data_cfg["date_col"]
    numeric_cols = data_cfg["numeric_features"]

    if later_df is None and Path(data_cfg["later_path"]).exists():
        later_df = pd.read_csv(data_cfg["later_path"])

    if clean_cfg.get("drop_duplicates", True):
        df = df.drop_duplicates().reset_index(drop=True)

    if clean_cfg.get("fix_spelling_variants", True) and "ownership" in df.columns:
        df["ownership"] = normalize_ownership(df["ownership"])
    if "zone" in df.columns:
        df["zone"] = df["zone"].astype(str).str.strip()

    if clean_cfg.get("replace_sentinel_with_nan", True) and later_df is not None:
        sentinel_info = detect_sentinel_value(df, numeric_cols, later_df)
        if sentinel_info.get("present"):
            col = sentinel_info["column"]
            val = sentinel_info["value"]
            df.loc[df[col] == val, col] = np.nan

    if clean_cfg.get("fix_stuck_sensor", True) and date_col in df.columns:
        stuck_info = detect_stuck_sensor(df, numeric_cols, date_col)
        if stuck_info.get("present"):
            col = stuck_info["column"]
            start_dt = stuck_info["start_date"]
            end_dt = stuck_info["end_date"]
            mask = (df[date_col].astype(str) >= start_dt) & (df[date_col].astype(str) <= end_dt)
            df.loc[mask, col] = np.nan

    if clean_cfg.get("fix_target_typos", True) and target_col in df.columns:
        typo_info = detect_target_typos(df, target_col, later_df=later_df)
        if typo_info.get("present") and "gap_above" in typo_info:
            cutoff = float(typo_info["gap_above"])
            df.loc[df[target_col] >= cutoff, target_col] = (
                df.loc[df[target_col] >= cutoff, target_col] / 10.0
            )

    return df


def select_features(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Return strictly the 8 request feature columns in configured order."""
    feature_cols = list(params["data"]["features"])
    out = df[feature_cols].copy()
    if "ownership" in out.columns:
        out["ownership"] = normalize_ownership(out["ownership"])
    if "zone" in out.columns:
        out["zone"] = out["zone"].astype(str).str.strip()
    return out


def load_clean_train(params_path: str | Path = "params.yaml") -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    params = load_params(params_path)
    data_cfg = params["data"]
    raw_train = pd.read_csv(data_cfg["train_path"])
    later_df = pd.read_csv(data_cfg["later_path"])
    cleaned = clean_train_dataframe(raw_train, params, later_df=later_df)
    X = select_features(cleaned, params)
    y = cleaned[data_cfg["target"]].astype(float)
    return X, y, cleaned


if __name__ == "__main__":
    X_clean, y_clean, df_clean = load_clean_train()
    print(f"Cleaned rows: {len(df_clean)}, features: {list(X_clean.columns)}")
    print("Ownership levels:", sorted(X_clean["ownership"].dropna().unique().tolist()))
    print("Zone levels:", sorted(X_clean["zone"].dropna().unique().tolist()))
    print("Missing counts:\n" + X_clean.isna().sum().to_string())
    print(f"Target min={y_clean.min():.2f}, median={y_clean.median():.2f}, max={y_clean.max():.2f}")
