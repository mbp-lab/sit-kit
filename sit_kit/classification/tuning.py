from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
from xgboost import XGBClassifier

from sit_kit.classification.trainer import CVResult


@dataclass
class TuningFoldResult:
    outer_fold: int
    test_idx: int
    best_inner_score: float
    inner_splits: int
    n_trials_requested: int
    n_trials_completed: int
    best_params: dict[str, Any]


def _score_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_pos: np.ndarray,
    metric: str,
) -> float:
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    if metric == "roc_auc":
        if len(np.unique(y_true)) < 2:
            return 0.5
        return float(roc_auc_score(y_true, y_prob_pos))
    raise ValueError(f"Unsupported tuning metric '{metric}'.")


def _suggest_xgb_params(trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1e-2, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _make_xgb(params: dict[str, Any], *, random_state: int, n_jobs: int) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=0,
        **params,
    )


def nested_loo_optuna_xgb(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    scale: bool = False,
    n_trials: int = 20,
    inner_splits: int = 5,
    metric: str = "balanced_accuracy",
    timeout_sec: Optional[int] = None,
    random_state: int = 42,
    n_jobs: int = 1,
    show_progress: bool = True,
) -> tuple[CVResult, list[TuningFoldResult]]:
    """
    Leak-safe nested tuning for XGB:
      - outer loop: LOO evaluation
      - inner loop: StratifiedKFold + Optuna on outer-train only
    """
    import optuna

    if metric not in {"balanced_accuracy", "roc_auc"}:
        raise ValueError("metric must be one of: balanced_accuracy, roc_auc")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if inner_splits < 2:
        raise ValueError("inner_splits must be >= 2")

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True).astype(int)
    classes = np.array(sorted(y.unique().tolist()))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    loo = LeaveOneOut()
    preds: list[int] = []
    probs: list[np.ndarray] = []
    gts: list[int] = []
    idxs: list[int] = []
    fold_results: list[TuningFoldResult] = []

    outer_iter = loo.split(X)
    if show_progress:
        outer_iter = tqdm(outer_iter, total=len(X), desc="LOO (nested tune)")

    for outer_fold, (tr_idx, va_idx) in enumerate(outer_iter):
        Xtr_raw = X.iloc[tr_idx]
        Xva_raw = X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        yva = y.iloc[va_idx]

        min_class_count = int(ytr.value_counts().min())
        effective_inner_splits = min(inner_splits, min_class_count)
        if effective_inner_splits < 2:
            raise ValueError(
                f"Outer fold {outer_fold}: not enough minority samples ({min_class_count}) "
                f"for inner CV. Need at least 2."
            )

        if scale:
            scaler = StandardScaler()
            Xtr_arr = scaler.fit_transform(Xtr_raw)
            Xva_arr = scaler.transform(Xva_raw)
        else:
            Xtr_arr = Xtr_raw.to_numpy()
            Xva_arr = Xva_raw.to_numpy()
        ytr_arr = ytr.to_numpy()

        def objective(trial) -> float:
            params = _suggest_xgb_params(trial)
            inner_cv = StratifiedKFold(
                n_splits=effective_inner_splits,
                shuffle=True,
                random_state=random_state + outer_fold,
            )
            scores: list[float] = []

            for inner_tr_idx, inner_va_idx in inner_cv.split(Xtr_arr, ytr_arr):
                Xin_tr = Xtr_arr[inner_tr_idx]
                Xin_va = Xtr_arr[inner_va_idx]
                yin_tr = ytr_arr[inner_tr_idx]
                yin_va = ytr_arr[inner_va_idx]

                model = _make_xgb(params, random_state=random_state, n_jobs=n_jobs)
                model.fit(Xin_tr, yin_tr)
                y_pred = model.predict(Xin_va)
                y_prob_pos = model.predict_proba(Xin_va)[:, 1]
                score = _score_metric(yin_va, y_pred, y_prob_pos, metric=metric)
                scores.append(score)

            return float(np.mean(scores)) if scores else 0.0

        sampler = optuna.samplers.TPESampler(seed=random_state + outer_fold)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout_sec,
            show_progress_bar=False,
        )

        best_params = study.best_params
        tuned_model = _make_xgb(best_params, random_state=random_state, n_jobs=n_jobs)
        tuned_model.fit(Xtr_arr, ytr_arr)
        y_pred_outer = tuned_model.predict(Xva_arr)
        y_prob_outer_raw = tuned_model.predict_proba(Xva_arr)[0]
        fold_classes = np.array(getattr(tuned_model, "classes_", classes))
        y_prob_outer = np.zeros(len(classes), dtype=float)
        for j, cls_label in enumerate(fold_classes):
            if cls_label in class_to_idx:
                y_prob_outer[class_to_idx[cls_label]] = float(y_prob_outer_raw[j])
        s = y_prob_outer.sum()
        if s > 0:
            y_prob_outer = y_prob_outer / s

        preds.append(int(y_pred_outer[0]))
        probs.append(y_prob_outer)
        gts.append(int(yva.iloc[0]))
        idxs.append(int(va_idx[0]))
        completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        fold_results.append(
            TuningFoldResult(
                outer_fold=outer_fold,
                test_idx=int(va_idx[0]),
                best_inner_score=float(study.best_value),
                inner_splits=int(effective_inner_splits),
                n_trials_requested=int(n_trials),
                n_trials_completed=int(completed),
                best_params=best_params,
            )
        )

    cv = CVResult(
        preds=np.array(preds),
        probs=np.vstack(probs),
        gts=np.array(gts),
        idx=np.array(idxs),
        classes=classes,
    )
    return cv, fold_results


def tuning_records_to_frame(records: list[TuningFoldResult]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rec in records:
        row: dict[str, Any] = {
            "outer_fold": rec.outer_fold,
            "test_idx": rec.test_idx,
            "best_inner_score": rec.best_inner_score,
            "inner_splits": rec.inner_splits,
            "n_trials_requested": rec.n_trials_requested,
            "n_trials_completed": rec.n_trials_completed,
            "best_params_json": json.dumps(rec.best_params, sort_keys=True),
        }
        for key, value in rec.best_params.items():
            row[f"param__{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_tuning_records(records: list[TuningFoldResult]) -> str:
    df = tuning_records_to_frame(records)
    if df.empty:
        return "No tuning records."

    lines = [
        f"outer_folds={len(df)}",
        (
            "best_inner_score "
            f"mean={df['best_inner_score'].mean():.4f}, "
            f"std={df['best_inner_score'].std(ddof=0):.4f}, "
            f"min={df['best_inner_score'].min():.4f}, "
            f"max={df['best_inner_score'].max():.4f}"
        ),
    ]

    param_cols = sorted([c for c in df.columns if c.startswith("param__")])
    for col in param_cols:
        vals = df[col].dropna()
        if vals.empty:
            continue
        key = col.replace("param__", "")
        if pd.api.types.is_numeric_dtype(vals):
            lines.append(
                f"{key}: median={vals.median():.6g}, min={vals.min():.6g}, max={vals.max():.6g}"
            )
        else:
            mode = vals.mode(dropna=True)
            mode_val = mode.iloc[0] if not mode.empty else vals.iloc[0]
            freq = int((vals == mode_val).sum())
            lines.append(f"{key}: mode={mode_val} ({freq}/{len(vals)})")

    return "\n".join(lines)
