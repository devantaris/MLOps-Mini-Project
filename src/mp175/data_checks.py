"""Programmatic detection of the seven data quality issues in train.csv."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


STANDARD_FACTORS = [10, 12, 60, 100, 1000, 0.1, 0.01, 0.001]
KNOWN_SENTINELS = [-9999, -999, -99, -1, 999, 9999, 99999]


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def detect_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str,
    id_col: str,
    date_col: str,
) -> dict[str, Any]:
    extra_cols = [
        c
        for c in train_df.columns
        if c not in holdout_df.columns and c not in {target_col, id_col, date_col}
    ]
    best_col = None
    best_corr = 0.0
    for col in extra_cols:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            pair = train_df[[col, target_col]].dropna()
            if len(pair) > 10:
                corr = float(pair[col].corr(pair[target_col]))
                if abs(corr) > abs(best_corr):
                    best_corr = corr
                    best_col = col
    if best_col is not None and abs(best_corr) >= 0.9:
        return {
            "present": True,
            "column": best_col,
            "correlation_with_target": round(best_corr, 6),
        }
    return {"present": False, "column": None}


def _nearest_standard_factor(ratio: float) -> float | None:
    best_factor = None
    best_rel_err = float("inf")
    for factor in STANDARD_FACTORS:
        rel_err = abs(ratio - factor) / factor
        if rel_err < best_rel_err:
            best_rel_err = rel_err
            best_factor = factor
    if best_factor is not None and best_rel_err <= 0.25:
        return float(int(best_factor)) if best_factor >= 1 else float(best_factor)
    return None


def detect_unit_mixup(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    group_col: str,
    later_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    groups = train_df[group_col].dropna().astype(str).str.strip().unique()
    if len(groups) < 2:
        return {"present": False, "column": None, "group_value": None, "factor": None}

    # Normalize group labels temporarily when grouping so spelling noise does not obscure unit mixups.
    norm_group_series = train_df[group_col].astype(str).str.strip()
    if later_df is not None and group_col in later_df.columns:
        clean_levels = {
            re.sub(r"[^a-z0-9]", "", str(v).lower()): str(v).strip()
            for v in later_df[group_col].dropna().unique()
        }
        norm_group_series = norm_group_series.map(
            lambda x: clean_levels.get(re.sub(r"[^a-z0-9]", "", x.lower()), x)
        )

    best_hit: dict[str, Any] | None = None
    best_score = 0.0

    for col in numeric_cols:
        series = pd.to_numeric(train_df[col], errors="coerce")
        temp = pd.DataFrame({"group": norm_group_series, "val": series}).dropna()
        # Exclude negative sentinel values when checking positive scale ratios
        pos = temp[temp["val"] > 0]
        if pos["group"].nunique() < 2:
            continue
        medians = pos.groupby("group")["val"].median()
        if len(medians) < 2:
            continue

        overall_ref = medians.median()
        for grp, med in medians.items():
            other_meds = medians.drop(index=grp)
            ref_med = other_meds.median()
            if ref_med <= 0 or med <= 0:
                continue
            ratio = float(med / ref_med)
            factor = _nearest_standard_factor(ratio)
            if factor is not None:
                # Score how clearly this group stands out vs others
                other_spread = float(other_meds.max() / max(other_meds.min(), 1e-9))
                score = abs(np.log10(ratio)) / max(other_spread, 1.0)
                if score > best_score:
                    best_score = score
                    best_hit = {
                        "present": True,
                        "column": col,
                        "group_value": str(grp),
                        "factor": int(factor) if float(factor).is_integer() else float(factor),
                        "group_median": round(float(med), 4),
                        "other_groups_median": round(float(ref_med), 4),
                        "observed_ratio": round(ratio, 4),
                    }

    if best_hit is not None:
        return best_hit
    return {"present": False, "column": None, "group_value": None, "factor": None}


def detect_sentinel_value(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    later_df: pd.DataFrame,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for col in numeric_cols:
        s = pd.to_numeric(train_df[col], errors="coerce").dropna()
        if s.empty:
            continue
        later_s = pd.to_numeric(later_df[col], errors="coerce").dropna()
        later_min = float(later_s.min()) if not later_s.empty else 0.0
        later_max = float(later_s.max()) if not later_s.empty else float("inf")

        vc = s.value_counts()
        for val, cnt in vc.items():
            if cnt < 3:
                continue
            fval = float(val)
            is_known = any(abs(fval - sv) < 1e-9 for sv in KNOWN_SENTINELS)
            out_of_later_range = (fval < 0 and later_min >= 0) or (
                later_max > 0 and fval > later_max * 5
            )
            if is_known and (out_of_later_range or fval < 0):
                candidates.append(
                    {
                        "present": True,
                        "column": col,
                        "value": int(fval) if fval.is_integer() else fval,
                        "count": int(cnt),
                    }
                )
            elif fval < 0 and later_min >= 0 and cnt >= 5:
                candidates.append(
                    {
                        "present": True,
                        "column": col,
                        "value": int(fval) if fval.is_integer() else fval,
                        "count": int(cnt),
                    }
                )

    if candidates:
        candidates.sort(key=lambda x: x["count"], reverse=True)
        return candidates[0]
    return {"present": False, "column": None, "value": None, "count": None}


def detect_duplicate_rows(train_df: pd.DataFrame) -> dict[str, Any]:
    dup_count = int(train_df.duplicated().sum())
    return {"present": dup_count > 0, "count": dup_count if dup_count > 0 else None}


def detect_stuck_sensor(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    date_col: str,
) -> dict[str, Any]:
    if date_col not in train_df.columns:
        return {"present": False, "column": None, "start_date": None, "end_date": None}

    sorted_df = train_df.sort_values(date_col).reset_index(drop=True)
    best_run: dict[str, Any] | None = None
    best_len = 0

    for col in numeric_cols:
        vals = pd.to_numeric(sorted_df[col], errors="coerce")
        # Require continuous variables or repeated runs spanning at least 7 distinct days
        run_start = 0
        for i in range(1, len(sorted_df) + 1):
            same = (
                i < len(sorted_df)
                and pd.notna(vals.iloc[i])
                and pd.notna(vals.iloc[run_start])
                and vals.iloc[i] == vals.iloc[run_start]
            )
            if not same:
                run_end = i - 1
                run_len = run_end - run_start + 1
                if run_len >= 15 and pd.notna(vals.iloc[run_start]):
                    start_dt = str(sorted_df[date_col].iloc[run_start])
                    end_dt = str(sorted_df[date_col].iloc[run_end])
                    distinct_days = sorted_df[date_col].iloc[run_start : run_end + 1].nunique()
                    if distinct_days >= 7 and run_len > best_len:
                        best_len = run_len
                        best_run = {
                            "present": True,
                            "column": col,
                            "start_date": start_dt,
                            "end_date": end_dt,
                            "stuck_value": float(vals.iloc[run_start]),
                            "row_count": int(run_len),
                            "distinct_days": int(distinct_days),
                        }
                run_start = i

    if best_run is not None:
        return best_run
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def detect_target_typos(
    train_df: pd.DataFrame,
    target_col: str,
    later_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    y = pd.to_numeric(train_df[target_col], errors="coerce").dropna().sort_values().to_numpy()
    if len(y) < 20:
        return {"present": False, "count": None}

    # Find largest relative jump in upper 20% of sorted target values
    start_idx = int(len(y) * 0.8)
    ratios = y[start_idx + 1 :] / np.maximum(y[start_idx:-1], 1e-9)
    if len(ratios) == 0:
        return {"present": False, "count": None}

    max_rel_idx = int(np.argmax(ratios))
    max_ratio = float(ratios[max_rel_idx])
    cutoff_low = float(y[start_idx + max_rel_idx])
    cutoff_high = float(y[start_idx + max_rel_idx + 1])

    later_max = (
        float(pd.to_numeric(later_df[target_col], errors="coerce").max())
        if later_df is not None and target_col in later_df.columns
        else float(np.median(y)) * 3.0
    )

    if max_ratio >= 2.5 and cutoff_high > max(cutoff_low * 2.5, later_max * 2.0):
        outlier_count = int((train_df[target_col] >= cutoff_high).sum())
        return {
            "present": True,
            "count": outlier_count,
            "gap_below": round(cutoff_low, 4),
            "gap_above": round(cutoff_high, 4),
            "gap_ratio": round(max_ratio, 4),
        }
    return {"present": False, "count": None}


def _canonical_token(val: str) -> str:
    return re.sub(r"[^a-z0-9]", "", val.strip().lower())


def detect_spelling_variants(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    cat_cols: list[str],
) -> dict[str, Any]:
    hits: list[dict[str, Any]] = []
    for col in cat_cols:
        train_raw = train_df[col].dropna().astype(str)
        later_raw = later_df[col].dropna().astype(str)
        later_clean_levels = sorted(later_raw.str.strip().unique().tolist())
        later_map = {_canonical_token(v): v for v in later_clean_levels}

        raw_unique = sorted(train_raw.unique().tolist())
        unseen_raw = [v for v in raw_unique if v not in later_clean_levels]
        if unseen_raw:
            mapped_canon = {_canonical_token(v) for v in raw_unique}
            matched = mapped_canon.issubset(set(later_map.keys()))
            hits.append(
                {
                    "present": True,
                    "column": col,
                    "true_levels": len(later_clean_levels),
                    "raw_unique_count": len(raw_unique),
                    "clean_levels": later_clean_levels,
                    "variants_seen": unseen_raw,
                    "all_mapped_to_later": matched,
                }
            )

    if hits:
        hits.sort(key=lambda x: x["raw_unique_count"], reverse=True)
        return hits[0]
    return {"present": False, "column": None, "true_levels": None}


def run_all_checks(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    params = load_params(params_path)
    data_cfg = params["data"]
    train_df = pd.read_csv(data_cfg["train_path"])
    later_df = pd.read_csv(data_cfg["later_path"])
    holdout_df = pd.read_csv(data_cfg["holdout_path"])

    target_col = data_cfg["target"]
    id_col = data_cfg["id_col"]
    date_col = data_cfg["date_col"]
    group_col = data_cfg["group_col"]
    numeric_cols = data_cfg["numeric_features"]
    cat_cols = data_cfg["categorical_features"]

    # Include any extra numeric columns from train.csv except id/date/target when checking leaking column
    results = {
        "train_rows": int(len(train_df)),
        "later_rows": int(len(later_df)),
        "holdout_rows": int(len(holdout_df)),
        "data_issues": {
            "leaking_column": detect_leaking_column(
                train_df, holdout_df, target_col, id_col, date_col
            ),
            "unit_mixup": detect_unit_mixup(
                train_df, numeric_cols, group_col, later_df=later_df
            ),
            "sentinel_value": detect_sentinel_value(train_df, numeric_cols, later_df),
            "duplicate_rows": detect_duplicate_rows(train_df),
            "stuck_sensor": detect_stuck_sensor(train_df, numeric_cols, date_col),
            "target_typos": detect_target_typos(train_df, target_col, later_df=later_df),
            "spelling_variants": detect_spelling_variants(train_df, later_df, cat_cols),
        },
    }

    out_path = Path(params["reports"]["data_checks_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    report = run_all_checks()
    print(json.dumps(report, indent=2))
