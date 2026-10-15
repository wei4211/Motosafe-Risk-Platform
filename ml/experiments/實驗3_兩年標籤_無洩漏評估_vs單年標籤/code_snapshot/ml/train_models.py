from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import ParameterSampler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from ml.risk_model import (
    check_label_overlap,
    CATEGORICAL_FEATURE_COLUMNS,
    CONTEXT_HISTORY_FEATURE_COLUMNS,
    CONTINUOUS_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    ID_COLUMN,
    LABEL_YEAR_COLUMN,
    RISK_LABELS,
    TARGET_COLUMN,
    EnsembleRiskClassifier,
    FeaturePreprocessor,
    HierarchicalRiskClassifier,
    OrdinalRiskClassifier,
    compute_shap_matrix,
    get_xy,
    load_joblib,
    load_training_table,
    make_prediction_frame,
    save_joblib,
    split_feature_table,
    transform_for_model,
    validate_feature_columns,
)


RISK_LABELS_EN = {0: "Low", 1: "Medium", 2: "High", 3: "Extreme"}
DEFAULT_SEEDS = [42, 52, 62]
CUSTOM_CLASS_WEIGHTS = {
    "custom_weight_1": {0: 1.0, 1: 1.5, 2: 1.0, 3: 1.5},
    "custom_weight_2": {0: 1.0, 1: 2.0, 2: 1.2, 3: 2.0},
    "custom_weight_3": {0: 1.0, 1: 2.5, 2: 1.5, 3: 2.5},
}
IMBALANCE_STRATEGIES = [
    "none",
    "balanced",
    *CUSTOM_CLASS_WEIGHTS,
    "random_over",
    "smotenc",
]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    factory: Callable[[dict[str, Any], int, str | dict[int, float] | None], Any]
    param_space: dict[str, list[Any]]
    base_params: dict[str, Any]
    supports_class_weight: bool = False
    supports_sample_weight: bool = False
    experimental: bool = False


def make_model_specs() -> list[ModelSpec]:
    return [
        ModelSpec(
            key="logistic_regression",
            display_name="Logistic Regression",
            supports_class_weight=True,
            factory=lambda p, seed, cw: LogisticRegression(
                C=p["C"],
                class_weight=cw,
                max_iter=5000,
                random_state=seed,
            ),
            param_space={"C": [0.1, 0.3, 1.0, 3.0, 10.0]},
            base_params={"C": 1.0},
        ),
        ModelSpec(
            key="random_forest",
            display_name="Random Forest",
            supports_class_weight=True,
            factory=lambda p, seed, cw: RandomForestClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                min_samples_split=p["min_samples_split"],
                max_features=p["max_features"],
                class_weight=cw,
                random_state=seed,
                n_jobs=-1,
            ),
            param_space={
                "n_estimators": [300, 500, 700, 1000],
                # max_depth=None (unbounded) is intentionally excluded: paired with
                # min_samples_leaf=1 it grows near-fully-memorized trees whose SHAP
                # TreeExplainer cost (roughly trees x leaves x depth^2) becomes
                # intractable on the full development-holdout explain step. 20 is a
                # generous cap that still lets trees fit deep interactions.
                "max_depth": [8, 12, 16, 20],
                "min_samples_leaf": [1, 2, 3, 5, 8],
                "min_samples_split": [2, 5, 10],
                "max_features": ["sqrt", "log2", 0.5, 0.8],
            },
            base_params={
                "n_estimators": 500,
                "max_depth": 12,
                "min_samples_leaf": 3,
                "min_samples_split": 5,
                "max_features": "sqrt",
            },
        ),
        ModelSpec(
            key="extra_trees",
            display_name="Extra Trees",
            supports_class_weight=True,
            factory=lambda p, seed, cw: ExtraTreesClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                max_features=p["max_features"],
                class_weight=cw,
                random_state=seed,
                n_jobs=-1,
            ),
            param_space={
                "n_estimators": [300, 500, 700, 1000],
                # See random_forest's param_space comment: None is excluded for the
                # same SHAP-tractability reason.
                "max_depth": [8, 12, 16, 20],
                "min_samples_leaf": [1, 2, 3, 5],
                "max_features": ["sqrt", "log2", 0.5, 0.8],
            },
            base_params={
                "n_estimators": 500,
                "max_depth": 12,
                "min_samples_leaf": 3,
                "max_features": "sqrt",
            },
        ),
        ModelSpec(
            key="xgboost",
            display_name="XGBoost",
            supports_sample_weight=True,
            factory=lambda p, seed, cw: XGBClassifier(
                objective="multi:softprob",
                num_class=4,
                eval_metric="mlogloss",
                tree_method="hist",
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                learning_rate=p["learning_rate"],
                min_child_weight=p["min_child_weight"],
                gamma=p["gamma"],
                subsample=p["subsample"],
                colsample_bytree=p["colsample_bytree"],
                reg_alpha=p["reg_alpha"],
                reg_lambda=p["reg_lambda"],
                random_state=seed,
                n_jobs=-1,
                verbosity=0,
            ),
            param_space={
                "n_estimators": [200, 400, 700, 1000],
                "max_depth": [2, 3, 4, 5, 6],
                "learning_rate": [0.02, 0.05, 0.1],
                "min_child_weight": [1, 3, 5, 8],
                "gamma": [0.0, 0.1, 0.3, 0.5],
                "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "reg_alpha": [0.0, 0.1, 0.5, 1.0],
                "reg_lambda": [1.0, 3.0, 5.0, 10.0],
            },
            base_params={
                "n_estimators": 400,
                "max_depth": 3,
                "learning_rate": 0.05,
                "min_child_weight": 3,
                "gamma": 0.1,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_alpha": 0.1,
                "reg_lambda": 3.0,
            },
        ),
    ]


def class_weight_for_strategy(strategy: str) -> str | dict[int, float] | None:
    if strategy == "balanced":
        return "balanced"
    return CUSTOM_CLASS_WEIGHTS.get(strategy)


def sanitize_resampled_categories(x: np.ndarray, preprocessor: FeaturePreprocessor) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    for idx in preprocessor.categorical_indices:
        x[:, idx] = np.rint(x[:, idx]).astype(int)
    return x


def resample_training_data(
    x_model: np.ndarray,
    y: np.ndarray,
    *,
    preprocessor: FeaturePreprocessor,
    strategy: str,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if strategy not in {"random_over", "smotenc"}:
        return x_model, y
    if strategy == "random_over":
        sampler = RandomOverSampler(random_state=random_state, sampling_strategy="not majority")
    else:
        sampler = SMOTENC(
            categorical_features=preprocessor.categorical_indices,
            random_state=random_state,
            k_neighbors=5,
            sampling_strategy="not majority",
        )
    x_res, y_res = sampler.fit_resample(x_model, y)
    return sanitize_resampled_categories(x_res, preprocessor), y_res


def fit_candidate(
    spec: ModelSpec,
    params: dict[str, Any],
    imbalance_strategy: str,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_columns: list[str],
    *,
    random_state: int,
) -> tuple[Any, FeaturePreprocessor]:
    validate_feature_columns(feature_columns)
    continuous = [c for c in CONTINUOUS_FEATURE_COLUMNS if c in feature_columns]
    categorical = [c for c in CATEGORICAL_FEATURE_COLUMNS if c in feature_columns]
    preprocessor = FeaturePreprocessor(feature_columns, continuous, categorical).fit(x_train)
    x_model = preprocessor.transform(x_train)
    x_model, y_model = resample_training_data(
        x_model,
        y_train,
        preprocessor=preprocessor,
        strategy=imbalance_strategy,
        random_state=random_state,
    )

    requested_weight = class_weight_for_strategy(imbalance_strategy)
    estimator_weight = requested_weight if spec.supports_class_weight else None
    sample_weight = None
    if requested_weight is not None and spec.supports_sample_weight:
        sample_weight = compute_sample_weight(class_weight=requested_weight, y=y_model)

    model = spec.factory(params, random_state, estimator_weight)
    if sample_weight is None:
        model.fit(x_model, y_model)
    else:
        model.fit(x_model, y_model, sample_weight=sample_weight)
    return model, preprocessor


def predict_proba_candidate(model: Any, preprocessor: FeaturePreprocessor, x_eval: pd.DataFrame) -> np.ndarray:
    raw = model.predict_proba(preprocessor.transform(x_eval))
    proba = np.zeros((len(x_eval), 4), dtype=float)
    for idx, cls in enumerate(getattr(model, "classes_", np.arange(4))):
        if 0 <= int(cls) <= 3:
            proba[:, int(cls)] = raw[:, idx]
    row_sum = proba.sum(axis=1, keepdims=True)
    return np.divide(proba, row_sum, out=np.full_like(proba, 0.25), where=row_sum > 0)


def temporal_folds(train_df: pd.DataFrame, *, strict: bool = True) -> list[dict[str, Any]]:
    if LABEL_YEAR_COLUMN not in train_df:
        raise ValueError("Formal training requires label_year for rolling temporal CV.")
    years = sorted(int(v) for v in train_df[LABEL_YEAR_COLUMN].unique())
    if len(years) < 2:
        raise ValueError("Need at least two training label years for temporal CV.")
    folds = []
    for pos in range(1, len(years)):
        fit_years = years[:pos]
        validation_year = years[pos]
        fit_index = train_df.index[train_df[LABEL_YEAR_COLUMN].isin(fit_years)].to_numpy()
        validation_index = train_df.index[train_df[LABEL_YEAR_COLUMN] == validation_year].to_numpy()
        if strict:
            check_label_overlap(
                train_df.loc[fit_index],
                train_df.loc[validation_index],
                context=f"CV fold fit {fit_years} -> validate {validation_year}",
            )
        folds.append(
            {
                "fold": f"fit_{'_'.join(map(str, fit_years))}_validate_{validation_year}",
                "fit_years": fit_years,
                "validation_year": validation_year,
                "fit_index": fit_index,
                "validation_index": validation_index,
            }
        )
    return folds


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    report = classification_report(y_true, y_pred, labels=[0, 1, 2, 3], output_dict=True, zero_division=0)
    high_true = np.isin(y_true, [2, 3])
    high_pred = np.isin(y_pred, [2, 3])
    metrics: dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_high_or_extreme_2_3": recall_score(high_true, high_pred, zero_division=0),
    }
    for cls in range(4):
        metrics[f"precision_level_{cls}"] = report[str(cls)]["precision"]
        metrics[f"recall_level_{cls}"] = report[str(cls)]["recall"]
        metrics[f"f1_level_{cls}"] = report[str(cls)]["f1-score"]
    return metrics


def policy_grid() -> list[list[float]]:
    class_1 = [0.9, 1.0, 1.2, 1.4, 1.7]
    class_2 = [0.9, 1.0, 1.2, 1.4, 1.7]
    class_3 = [0.9, 1.0, 1.2, 1.5, 1.8]
    return [[1.0, m1, m2, m3] for m1, m2, m3 in itertools.product(class_1, class_2, class_3)]


def fold_metric_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fold_ids: np.ndarray,
) -> tuple[float, float, float, float]:
    fold_macro = []
    fold_recall_3 = []
    for fold in pd.unique(fold_ids):
        mask = fold_ids == fold
        metrics = evaluate(y_true[mask], y_pred[mask])
        fold_macro.append(metrics["macro_f1"])
        fold_recall_3.append(metrics["recall_level_3"])
    return (
        float(np.mean(fold_macro)),
        float(np.std(fold_macro, ddof=0)),
        float(np.min(fold_macro)),
        float(np.min(fold_recall_3)),
    )


def tune_decision_policy(
    y_true: np.ndarray,
    proba: np.ndarray,
    fold_ids: np.ndarray,
    *,
    class_3_recall_target: float,
    per_fold_class_3_target: float,
    high_extreme_tolerance: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    raw_metrics = evaluate(y_true, proba.argmax(axis=1))
    required_high_extreme = max(0.0, raw_metrics["recall_high_or_extreme_2_3"] - high_extreme_tolerance)
    rows = []
    for multipliers in policy_grid():
        pred = (proba * np.asarray(multipliers, dtype=float)).argmax(axis=1)
        metrics = evaluate(y_true, pred)
        mean_macro, std_macro, min_macro, min_recall_3 = fold_metric_summary(y_true, pred, fold_ids)
        constraint_violation = (
            max(0.0, class_3_recall_target - metrics["recall_level_3"])
            + max(0.0, per_fold_class_3_target - min_recall_3)
            + max(0.0, required_high_extreme - metrics["recall_high_or_extreme_2_3"])
        )
        rows.append(
            {
                "class_multipliers_json": json.dumps(multipliers),
                "mean_fold_macro_f1": mean_macro,
                "std_fold_macro_f1": std_macro,
                "min_fold_macro_f1": min_macro,
                "pooled_macro_f1": metrics["macro_f1"],
                "class_3_recall": metrics["recall_level_3"],
                "class_3_precision": metrics["precision_level_3"],
                "high_or_extreme_2_3_recall": metrics["recall_high_or_extreme_2_3"],
                "min_fold_class_3_recall": min_recall_3,
                "required_high_or_extreme_recall": required_high_extreme,
                "constraints_met": constraint_violation <= 1e-12,
                "constraint_violation": constraint_violation,
            }
        )
    results = pd.DataFrame(rows)
    eligible = results[results["constraints_met"]]
    if eligible.empty:
        chosen = results.sort_values(
            ["constraint_violation", "mean_fold_macro_f1", "min_fold_macro_f1", "class_3_recall"],
            ascending=[True, False, False, False],
        ).iloc[0]
        selection_rule = "pareto_minimum_constraint_violation_then_mean_fold_macro_f1"
    else:
        chosen = eligible.sort_values(
            ["mean_fold_macro_f1", "min_fold_macro_f1", "std_fold_macro_f1", "class_3_recall"],
            ascending=[False, False, True, False],
        ).iloc[0]
        selection_rule = "maximize_mean_fold_macro_f1_subject_to_safety_constraints"
    results["selected"] = results.index == chosen.name
    results = results.sort_values(
        ["constraints_met", "mean_fold_macro_f1", "min_fold_macro_f1"],
        ascending=[False, False, False],
    )
    policy = {
        "name": "constrained_temporal_cv_policy",
        "target_class": 3,
        "class_multipliers": json.loads(chosen["class_multipliers_json"]),
        "selection_rule": selection_rule,
        "constraints_met": bool(chosen["constraints_met"]),
        "constraint_violation": float(chosen["constraint_violation"]),
        "cv_mean_fold_macro_f1": float(chosen["mean_fold_macro_f1"]),
        "cv_min_fold_macro_f1": float(chosen["min_fold_macro_f1"]),
        "cv_pooled_macro_f1": float(chosen["pooled_macro_f1"]),
        "cv_recall_level_3": float(chosen["class_3_recall"]),
        "cv_min_fold_recall_level_3": float(chosen["min_fold_class_3_recall"]),
        "cv_recall_high_or_extreme_2_3": float(chosen["high_or_extreme_2_3_recall"]),
    }
    return policy, results


def run_temporal_oof(
    spec: ModelSpec,
    params: dict[str, Any],
    imbalance_strategy: str,
    train_df: pd.DataFrame,
    feature_columns: list[str],
    *,
    random_state: int,
    strict: bool = True,
) -> dict[str, Any]:
    proba_parts = []
    y_parts = []
    index_parts = []
    fold_parts = []
    fold_definitions = temporal_folds(train_df, strict=strict)
    for fold_no, fold in enumerate(fold_definitions, start=1):
        fit_df = train_df.loc[fold["fit_index"]]
        validation_df = train_df.loc[fold["validation_index"]]
        x_fit, y_fit = get_xy(fit_df, feature_columns)
        x_validation, y_validation = get_xy(validation_df, feature_columns)
        model, preprocessor = fit_candidate(
            spec,
            params,
            imbalance_strategy,
            x_fit,
            y_fit,
            feature_columns,
            random_state=random_state + fold_no,
        )
        proba_parts.append(predict_proba_candidate(model, preprocessor, x_validation))
        y_parts.append(y_validation)
        index_parts.append(fold["validation_index"])
        fold_parts.append(np.repeat(fold["fold"], len(validation_df)))
    return {
        "oof_proba": np.vstack(proba_parts),
        "y_oof": np.concatenate(y_parts),
        "oof_index": np.concatenate(index_parts),
        "fold_ids": np.concatenate(fold_parts),
        "fold_definitions": fold_definitions,
    }


def make_fold_rows(oof: dict[str, Any], policy: dict[str, Any]) -> pd.DataFrame:
    rows = []
    raw_pred = oof["oof_proba"].argmax(axis=1)
    policy_pred = (
        oof["oof_proba"] * np.asarray(policy["class_multipliers"], dtype=float)
    ).argmax(axis=1)
    definitions = {fold["fold"]: fold for fold in oof["fold_definitions"]}
    for fold_name in pd.unique(oof["fold_ids"]):
        mask = oof["fold_ids"] == fold_name
        raw_metrics = evaluate(oof["y_oof"][mask], raw_pred[mask])
        policy_metrics = evaluate(oof["y_oof"][mask], policy_pred[mask])
        definition = definitions[fold_name]
        row: dict[str, Any] = {
            "fold": fold_name,
            "fit_years": ",".join(map(str, definition["fit_years"])),
            "validation_year": definition["validation_year"],
            "fit_rows": len(definition["fit_index"]),
            "validation_rows": int(mask.sum()),
            "raw_macro_f1": raw_metrics["macro_f1"],
            "policy_macro_f1": policy_metrics["macro_f1"],
            "balanced_accuracy": policy_metrics["balanced_accuracy"],
            "high_or_extreme_2_3_recall": policy_metrics["recall_high_or_extreme_2_3"],
            "raw_class_3_recall": raw_metrics["recall_level_3"],
            "confusion_matrix_json": json.dumps(
                confusion_matrix(oof["y_oof"][mask], policy_pred[mask], labels=[0, 1, 2, 3]).tolist()
            ),
        }
        for cls in range(4):
            row[f"class_{cls}_precision"] = policy_metrics[f"precision_level_{cls}"]
            row[f"class_{cls}_recall"] = policy_metrics[f"recall_level_{cls}"]
            row[f"class_{cls}_f1"] = policy_metrics[f"f1_level_{cls}"]
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_candidate_cv(
    spec: ModelSpec,
    params: dict[str, Any],
    imbalance_strategy: str,
    train_df: pd.DataFrame,
    feature_columns: list[str],
    *,
    random_state: int,
    class_3_recall_target: float,
    per_fold_class_3_target: float,
    high_extreme_tolerance: float,
) -> dict[str, Any]:
    oof = run_temporal_oof(
        spec,
        params,
        imbalance_strategy,
        train_df,
        feature_columns,
        random_state=random_state,
    )
    policy, policy_results = tune_decision_policy(
        oof["y_oof"],
        oof["oof_proba"],
        oof["fold_ids"],
        class_3_recall_target=class_3_recall_target,
        per_fold_class_3_target=per_fold_class_3_target,
        high_extreme_tolerance=high_extreme_tolerance,
    )
    raw_pred = oof["oof_proba"].argmax(axis=1)
    policy_pred = (
        oof["oof_proba"] * np.asarray(policy["class_multipliers"], dtype=float)
    ).argmax(axis=1)
    raw_metrics = evaluate(oof["y_oof"], raw_pred)
    policy_metrics = evaluate(oof["y_oof"], policy_pred)
    fold_rows = make_fold_rows(oof, policy)
    summary = {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "params_json": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "imbalance_strategy": imbalance_strategy,
        "raw_cv_pooled_macro_f1": raw_metrics["macro_f1"],
        "raw_cv_recall_level_3": raw_metrics["recall_level_3"],
        "policy_json": json.dumps(policy, ensure_ascii=False, sort_keys=True),
        "selection_cv_mean_macro_f1": fold_rows["policy_macro_f1"].mean(),
        "selection_cv_std_macro_f1": fold_rows["policy_macro_f1"].std(ddof=0),
        "selection_cv_min_fold_macro_f1": fold_rows["policy_macro_f1"].min(),
        "selection_cv_pooled_macro_f1": policy_metrics["macro_f1"],
        "selection_cv_balanced_accuracy": policy_metrics["balanced_accuracy"],
        "selection_cv_recall_level_3": policy_metrics["recall_level_3"],
        "selection_cv_min_fold_recall_level_3": fold_rows["class_3_recall"].min(),
        "selection_cv_recall_high_or_extreme_2_3": policy_metrics["recall_high_or_extreme_2_3"],
        "policy_constraints_met": policy["constraints_met"],
        "policy_constraint_violation": policy["constraint_violation"],
    }
    return {
        "summary": summary,
        "policy": policy,
        "policy_results": policy_results,
        "fold_rows": fold_rows,
        **oof,
    }


def payload_rank(payload: dict[str, Any]) -> tuple[Any, ...]:
    summary = payload["summary"]
    return (
        bool(summary["policy_constraints_met"]),
        -float(summary["policy_constraint_violation"]),
        float(summary["selection_cv_mean_macro_f1"]),
        float(summary["selection_cv_min_fold_macro_f1"]),
        -float(summary["selection_cv_std_macro_f1"]),
        float(summary["selection_cv_recall_level_3"]),
    )


def tune_one_model(
    spec: ModelSpec,
    train_df: pd.DataFrame,
    feature_columns: list[str],
    *,
    random_state: int,
    search_iterations: int,
    class_3_recall_target: float,
    per_fold_class_3_target: float,
    high_extreme_tolerance: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    payloads: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def evaluate_config(params: dict[str, Any], strategy: str, stage: str) -> None:
        signature = (json.dumps(params, sort_keys=True), strategy)
        if signature in seen:
            return
        seen.add(signature)
        payload = evaluate_candidate_cv(
            spec,
            params,
            strategy,
            train_df,
            feature_columns,
            random_state=random_state,
            class_3_recall_target=class_3_recall_target,
            per_fold_class_3_target=per_fold_class_3_target,
            high_extreme_tolerance=high_extreme_tolerance,
        )
        payload["summary"]["search_stage"] = stage
        payloads.append(payload)

    for strategy in IMBALANCE_STRATEGIES:
        if strategy == "smotenc" and not any(c in feature_columns for c in CATEGORICAL_FEATURE_COLUMNS):
            continue
        evaluate_config(spec.base_params, strategy, "imbalance_comparison")

    best_imbalance = max(payloads, key=payload_rank)["summary"]["imbalance_strategy"]
    sampled = list(
        ParameterSampler(
            spec.param_space,
            n_iter=min(search_iterations, int(np.prod([len(v) for v in spec.param_space.values()]))),
            random_state=random_state,
        )
    )
    for params in sampled:
        evaluate_config(params, str(best_imbalance), "randomized_parameter_search")

    best = max(payloads, key=payload_rank)
    results = pd.DataFrame([payload["summary"] for payload in payloads]).sort_values(
        [
            "policy_constraints_met",
            "policy_constraint_violation",
            "selection_cv_mean_macro_f1",
            "selection_cv_min_fold_macro_f1",
        ],
        ascending=[False, True, False, False],
    )
    return best, results


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5), dpi=160)
    image = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(4), [f"{i}\n{RISK_LABELS_EN[i]}" for i in range(4)])
    ax.set_yticks(range(4), [f"{i} {RISK_LABELS_EN[i]}" for i in range(4)])
    for row in range(4):
        for col in range(4):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_classification_outputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
    stem: str,
    title: str,
) -> None:
    report = classification_report(y_true, y_pred, labels=[0, 1, 2, 3], output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(output_dir / f"classification_report_{stem}.csv", encoding="utf-8-sig")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    pd.DataFrame(cm, index=[f"true_{i}" for i in range(4)], columns=[f"pred_{i}" for i in range(4)]).to_csv(
        output_dir / f"confusion_matrix_{stem}.csv",
        encoding="utf-8-sig",
    )
    plot_confusion(cm, output_dir / f"confusion_matrix_{stem}.png", title)


def write_fold_outputs(payload: dict[str, Any], output_dir: Path, model_key: str) -> None:
    fold_rows = payload["fold_rows"].copy()
    paths = []
    for _, row in fold_rows.iterrows():
        cm = np.asarray(json.loads(row["confusion_matrix_json"]), dtype=int)
        stem = f"confusion_matrix_{model_key}_validate_{int(row['validation_year'])}.csv"
        pd.DataFrame(
            cm,
            index=[f"true_{i}" for i in range(4)],
            columns=[f"pred_{i}" for i in range(4)],
        ).to_csv(output_dir / stem, encoding="utf-8-sig")
        paths.append(stem)
    fold_rows["confusion_matrix_path"] = paths
    fold_rows.to_csv(output_dir / f"fold_metrics_{model_key}.csv", index=False, encoding="utf-8-sig")

    policy_pred = (
        payload["oof_proba"] * np.asarray(payload["policy"]["class_multipliers"], dtype=float)
    ).argmax(axis=1)
    write_classification_outputs(
        payload["y_oof"],
        policy_pred,
        output_dir,
        f"{model_key}_cv",
        f"{payload['summary']['display_name']} rolling temporal CV",
    )


def make_experimental_specs(best_by_model: dict[str, dict[str, Any]]) -> list[ModelSpec]:
    rf_params = json.loads(best_by_model["random_forest"]["summary"]["params_json"])
    et_params = json.loads(best_by_model["extra_trees"]["summary"]["params_json"])

    def rf_estimator(params: dict[str, Any], seed: int) -> RandomForestClassifier:
        return RandomForestClassifier(
            **params,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )

    def et_estimator(params: dict[str, Any], seed: int) -> ExtraTreesClassifier:
        return ExtraTreesClassifier(
            **params,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )

    return [
        ModelSpec(
            key="hierarchical_random_forest",
            display_name="Hierarchical Random Forest",
            factory=lambda p, seed, cw: HierarchicalRiskClassifier(
                rf_estimator(p, seed),
                rf_estimator(p, seed + 1000),
            ),
            param_space={key: [value] for key, value in rf_params.items()},
            base_params=rf_params,
            experimental=True,
        ),
        ModelSpec(
            key="hierarchical_extra_trees",
            display_name="Hierarchical Extra Trees",
            factory=lambda p, seed, cw: HierarchicalRiskClassifier(
                et_estimator(p, seed),
                et_estimator(p, seed + 1000),
            ),
            param_space={key: [value] for key, value in et_params.items()},
            base_params=et_params,
            experimental=True,
        ),
        ModelSpec(
            key="ordinal_extra_trees",
            display_name="Cumulative Ordinal Extra Trees",
            factory=lambda p, seed, cw: OrdinalRiskClassifier(et_estimator(p, seed)),
            param_space={key: [value] for key, value in et_params.items()},
            base_params=et_params,
            experimental=True,
        ),
    ]


def evaluate_experiments(
    specs: list[ModelSpec],
    train_df: pd.DataFrame,
    feature_columns: list[str],
    output_dir: Path,
    *,
    random_state: int,
    class_3_recall_target: float,
    per_fold_class_3_target: float,
    high_extreme_tolerance: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    payloads = []
    rows = []
    for spec in specs:
        payload = evaluate_candidate_cv(
            spec,
            spec.base_params,
            "none",
            train_df,
            feature_columns,
            random_state=random_state,
            class_3_recall_target=class_3_recall_target,
            per_fold_class_3_target=per_fold_class_3_target,
            high_extreme_tolerance=high_extreme_tolerance,
        )
        payloads.append(payload)
        rows.append({**payload["summary"], "experiment_type": "experimental_composite"})
        write_fold_outputs(payload, output_dir, spec.key)
        payload["policy_results"].to_csv(
            output_dir / f"policy_search_results_{spec.key}.csv",
            index=False,
            encoding="utf-8-sig",
        )
    return payloads, rows


def ensemble_weight_grid() -> list[list[float]]:
    rows = []
    for rf_tenths in range(11):
        for et_tenths in range(11 - rf_tenths):
            xgb_tenths = 10 - rf_tenths - et_tenths
            rows.append([rf_tenths / 10, et_tenths / 10, xgb_tenths / 10])
    return rows


def evaluate_soft_voting(
    best_by_model: dict[str, dict[str, Any]],
    *,
    class_3_recall_target: float,
    per_fold_class_3_target: float,
    high_extreme_tolerance: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    keys = ["random_forest", "extra_trees", "xgboost"]
    reference = best_by_model[keys[0]]
    if not all(np.array_equal(reference["oof_index"], best_by_model[key]["oof_index"]) for key in keys[1:]):
        raise ValueError("Cannot ensemble OOF probabilities with different validation row order.")
    rows = []
    payload_by_weights: dict[str, dict[str, Any]] = {}
    for weights in ensemble_weight_grid():
        proba = sum(float(weight) * best_by_model[key]["oof_proba"] for key, weight in zip(keys, weights))
        policy, policy_results = tune_decision_policy(
            reference["y_oof"],
            proba,
            reference["fold_ids"],
            class_3_recall_target=class_3_recall_target,
            per_fold_class_3_target=per_fold_class_3_target,
            high_extreme_tolerance=high_extreme_tolerance,
        )
        pred = (proba * np.asarray(policy["class_multipliers"], dtype=float)).argmax(axis=1)
        metrics = evaluate(reference["y_oof"], pred)
        weight_json = json.dumps(weights)
        row = {
            "weights_json": weight_json,
            "rf_weight": weights[0],
            "extra_trees_weight": weights[1],
            "xgboost_weight": weights[2],
            "policy_json": json.dumps(policy, sort_keys=True),
            "selection_cv_mean_macro_f1": policy["cv_mean_fold_macro_f1"],
            "selection_cv_min_fold_macro_f1": policy["cv_min_fold_macro_f1"],
            "selection_cv_pooled_macro_f1": metrics["macro_f1"],
            "selection_cv_recall_level_3": metrics["recall_level_3"],
            "selection_cv_min_fold_recall_level_3": policy["cv_min_fold_recall_level_3"],
            "selection_cv_recall_high_or_extreme_2_3": metrics["recall_high_or_extreme_2_3"],
            "policy_constraints_met": policy["constraints_met"],
            "policy_constraint_violation": policy["constraint_violation"],
        }
        rows.append(row)
        payload_by_weights[weight_json] = {
            "summary": {
                "model_key": "soft_voting_ensemble",
                "display_name": "RF/Extra Trees/XGBoost Soft Voting",
                "params_json": weight_json,
                "imbalance_strategy": "member_specific",
                **{k: v for k, v in row.items() if k.startswith("selection_") or k.startswith("policy_")},
            },
            "policy": policy,
            "policy_results": policy_results,
            "oof_proba": proba,
            "y_oof": reference["y_oof"],
            "oof_index": reference["oof_index"],
            "fold_ids": reference["fold_ids"],
            "fold_definitions": reference["fold_definitions"],
        }
    results = pd.DataFrame(rows).sort_values(
        ["policy_constraints_met", "policy_constraint_violation", "selection_cv_mean_macro_f1"],
        ascending=[False, True, False],
    )
    best_row = results.iloc[0]
    best = payload_by_weights[best_row["weights_json"]]
    best["fold_rows"] = make_fold_rows(best, best["policy"])
    return best, results


def stability_analysis(
    top_keys: list[str],
    spec_by_key: dict[str, ModelSpec],
    best_by_model: dict[str, dict[str, Any]],
    train_df: pd.DataFrame,
    feature_columns: list[str],
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for key in top_keys:
        payload = best_by_model[key]
        spec = spec_by_key[key]
        params = json.loads(payload["summary"]["params_json"])
        strategy = payload["summary"]["imbalance_strategy"]
        multipliers = np.asarray(payload["policy"]["class_multipliers"], dtype=float)
        for seed in seeds:
            if seed == seeds[0]:
                oof = payload
            else:
                oof = run_temporal_oof(
                    spec,
                    params,
                    strategy,
                    train_df,
                    feature_columns,
                    random_state=seed,
                )
            pred = (oof["oof_proba"] * multipliers).argmax(axis=1)
            metrics = evaluate(oof["y_oof"], pred)
            mean_macro, std_macro, min_macro, min_recall_3 = fold_metric_summary(
                oof["y_oof"], pred, oof["fold_ids"]
            )
            rows.append(
                {
                    "model_key": key,
                    "display_name": spec.display_name,
                    "random_state": seed,
                    "mean_fold_macro_f1": mean_macro,
                    "within_seed_fold_macro_f1_std": std_macro,
                    "min_fold_macro_f1": min_macro,
                    "pooled_macro_f1": metrics["macro_f1"],
                    "class_3_recall": metrics["recall_level_3"],
                    "min_fold_class_3_recall": min_recall_3,
                }
            )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["model_key", "display_name"])
        .agg(
            stability_macro_f1_mean=("mean_fold_macro_f1", "mean"),
            stability_macro_f1_std=("mean_fold_macro_f1", "std"),
            stability_class_3_recall_mean=("class_3_recall", "mean"),
            stability_class_3_recall_std=("class_3_recall", "std"),
            stability_worst_fold_macro_f1=("min_fold_macro_f1", "min"),
            stability_worst_fold_class_3_recall=("min_fold_class_3_recall", "min"),
        )
        .reset_index()
    )
    return detail, summary


def choose_deployment_model(model_comparison: pd.DataFrame) -> str:
    candidates = model_comparison.copy()
    candidates["stable_constraints_met"] = (
        candidates["policy_constraints_met"].astype(bool)
        & (candidates["stability_class_3_recall_mean"].fillna(candidates["selection_cv_recall_level_3"]) >= 0.70)
    )
    eligible = candidates[candidates["stable_constraints_met"]]
    if eligible.empty:
        eligible = candidates.sort_values(
            ["policy_constraint_violation", "selection_cv_mean_macro_f1"],
            ascending=[True, False],
        ).head(3)
    score_col = "stability_macro_f1_mean"
    eligible = eligible.assign(
        deployment_score=eligible[score_col].fillna(eligible["selection_cv_mean_macro_f1"])
    )
    best_score = eligible["deployment_score"].max()
    near_ties = eligible[eligible["deployment_score"] >= best_score - 0.005].copy()
    simplicity = {"logistic_regression": 0, "random_forest": 1, "extra_trees": 2, "xgboost": 3}
    near_ties["simplicity_rank"] = near_ties["model_key"].map(simplicity).fillna(99)
    return str(
        near_ties.sort_values(
            ["simplicity_rank", "stability_worst_fold_macro_f1"],
            ascending=[True, False],
        ).iloc[0]["model_key"]
    )


def tune_extreme_alert_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    fold_ids: np.ndarray,
    *,
    recall_target: float,
) -> tuple[float, pd.DataFrame]:
    precision, recall, thresholds = precision_recall_curve(
        (y_true == 3).astype(int),
        scores,
        drop_intermediate=True,
    )
    rows = []
    for idx, threshold in enumerate(thresholds):
        alert = scores >= threshold
        p = precision_score(y_true == 3, alert, zero_division=0)
        r = recall_score(y_true == 3, alert, zero_division=0)
        f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
        fold_recalls = [
            recall_score((y_true[fold_ids == fold] == 3), alert[fold_ids == fold], zero_division=0)
            for fold in pd.unique(fold_ids)
        ]
        rows.append(
            {
                "threshold": float(threshold),
                "precision": p,
                "recall": r,
                "f1": f1,
                "min_fold_recall": float(min(fold_recalls)),
                "precision_recall_curve_precision": float(precision[idx]),
                "precision_recall_curve_recall": float(recall[idx]),
                "recall_constraint_met": r >= recall_target,
            }
        )
    results = pd.DataFrame(rows)
    eligible = results[results["recall_constraint_met"]]
    if eligible.empty:
        chosen = results.sort_values(["recall", "f1", "precision"], ascending=False).iloc[0]
    else:
        chosen = eligible.sort_values(["f1", "precision", "min_fold_recall"], ascending=False).iloc[0]
    results["selected"] = results.index == chosen.name
    return float(chosen["threshold"]), results.sort_values("threshold")


def run_ablation(
    spec: ModelSpec,
    train_df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    *,
    params: dict[str, Any],
    imbalance_strategy: str,
    random_state: int,
    class_3_recall_target: float,
    per_fold_class_3_target: float,
    high_extreme_tolerance: float,
) -> pd.DataFrame:
    rows = []
    for name, features in feature_sets.items():
        payload = evaluate_candidate_cv(
            spec,
            params,
            imbalance_strategy,
            train_df,
            features,
            random_state=random_state,
            class_3_recall_target=class_3_recall_target,
            per_fold_class_3_target=per_fold_class_3_target,
            high_extreme_tolerance=high_extreme_tolerance,
        )
        rows.append(
            {
                "experiment": name,
                "feature_count": len(features),
                "features_json": json.dumps(features),
                "selected_imbalance_strategy": imbalance_strategy,
                "selection_cv_mean_macro_f1": payload["summary"]["selection_cv_mean_macro_f1"],
                "selection_cv_min_fold_macro_f1": payload["summary"]["selection_cv_min_fold_macro_f1"],
                "selection_cv_recall_level_3": payload["summary"]["selection_cv_recall_level_3"],
                "selection_cv_min_fold_recall_level_3": payload["summary"][
                    "selection_cv_min_fold_recall_level_3"
                ],
                "policy_constraints_met": payload["summary"]["policy_constraints_met"],
                "policy_json": payload["summary"]["policy_json"],
                "params_json": payload["summary"]["params_json"],
            }
        )
    return pd.DataFrame(rows).sort_values("selection_cv_mean_macro_f1", ascending=False)


def make_shap_explainer(bundle: dict[str, Any], train_df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    x_train = train_df[bundle["feature_columns"]]
    x_model = transform_for_model(bundle, x_train)
    background = shap.sample(x_model, min(1000, len(x_model)), random_state=42)
    if bundle["model_name"] == "logistic_regression":
        explainer = shap.LinearExplainer(bundle["model"], background)
        explainer_type = "LinearExplainer"
    else:
        explainer = shap.TreeExplainer(bundle["model"])
        explainer_type = "TreeExplainer"
    explainer_bundle = {
        "kind": "shap",
        "explainer_type": explainer_type,
        "explainer": explainer,
        "feature_columns": bundle["feature_columns"],
        "feature_labels": FEATURE_LABELS,
        "target_class": 3,
        "target_label": RISK_LABELS[3],
        "target_output": "class_3_extreme_model_output_before_policy_multiplier",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    sample_df = train_df.sample(n=min(1000, len(train_df)), random_state=42)
    shap_matrix = compute_shap_matrix(bundle, explainer_bundle, sample_df)
    importance = pd.Series(np.abs(shap_matrix).mean(axis=0), index=bundle["feature_columns"])
    importance = importance / importance.sum() if importance.sum() > 0 else importance
    global_df = pd.DataFrame(
        {
            "feature": importance.index,
            "label": [FEATURE_LABELS.get(feature, feature) for feature in importance.index],
            "mean_abs_shap_class_3": importance.values,
        }
    ).sort_values("mean_abs_shap_class_3", ascending=False)
    global_df.to_csv(output_dir / "feature_importance_shap.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 7), dpi=160)
    plot_df = global_df.sort_values("mean_abs_shap_class_3")
    ax.barh(plot_df["feature"], plot_df["mean_abs_shap_class_3"], color="#2f6f9f")
    ax.set_xlabel("Mean |SHAP| for class 3")
    ax.set_title("Deployment model SHAP importance")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance_shap.png")
    plt.close(fig)
    return explainer_bundle


def merge_coordinates(pred: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    nodes_path = data_dir / "osm_intersections_real.csv"
    if not nodes_path.exists():
        return pred
    nodes = pd.read_csv(nodes_path)
    coord_cols = [col for col in [ID_COLUMN, "x", "y", "street_count"] if col in nodes.columns]
    return pred.merge(nodes[coord_cols], on=ID_COLUMN, how="left", suffixes=("", "_node"))


def runtime_versions() -> dict[str, str]:
    import imblearn
    import joblib
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "imbalanced_learn": imblearn.__version__,
        "xgboost": xgboost.__version__,
        "shap": shap.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    available = [col for col in columns if col in df]
    header = "| " + " | ".join(available) + " |"
    separator = "| " + " | ".join(["---"] * len(available)) + " |"
    rows = []
    for _, row in df[available].iterrows():
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.4f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *rows])


def load_legacy_baseline(artifact_root: Path) -> dict[str, Any] | None:
    metrics_path = artifact_root / "final_test_metrics.csv"
    comparison_path = artifact_root / "model_comparison.csv"
    if not metrics_path.exists() or not comparison_path.exists():
        return None
    metrics = pd.read_csv(metrics_path, encoding="utf-8-sig").iloc[0].to_dict()
    comparison = pd.read_csv(comparison_path, encoding="utf-8-sig")
    selected = comparison[comparison.get("selected_final", False).astype(bool)]
    if selected.empty:
        selected = comparison.head(1)
    row = selected.iloc[0].to_dict()
    return {"metrics": metrics, "model": row}


def write_report(
    output_dir: Path,
    *,
    data_path: Path,
    train_df: pd.DataFrame,
    development_df: pd.DataFrame,
    model_comparison: pd.DataFrame,
    experiment_comparison: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    development_metrics: dict[str, float],
    alert_metrics: dict[str, float],
    final_bundle: dict[str, Any],
    ablation: pd.DataFrame,
    legacy_baseline: dict[str, Any] | None,
    ensemble_improvement: float,
) -> None:
    cv_macro = float(final_bundle["cv_metrics"]["mean_fold_macro_f1"])
    cv_recall_3 = float(final_bundle["cv_metrics"]["recall_level_3"])
    macro_status = "達標" if cv_macro >= 0.65 else "未達標"
    recall_status = "達標" if cv_recall_3 >= 0.70 else "未達標"
    legacy_text = "無可用舊版 artifacts，未產生數值比較。"
    if legacy_baseline is not None:
        old_metrics = legacy_baseline["metrics"]
        old_model = legacy_baseline["model"]
        old_cv = old_model.get("selection_cv_macro_f1", old_model.get("selection_cv_mean_macro_f1", np.nan))
        legacy_text = (
            f"- 舊版模型：{old_model.get('display_name', old_model.get('model_key', 'unknown'))}\n"
            f"- 舊版 CV Macro F1（舊口徑）：{float(old_cv):.4f}\n"
            f"- 舊版 113 年 Macro F1：{float(old_metrics.get('macro_f1', np.nan)):.4f}\n"
            f"- 新版 rolling CV mean Macro F1：{cv_macro:.4f}\n"
            f"- 新版 113 年 development holdout Macro F1：{development_metrics['macro_f1']:.4f}"
        )
    report = f"""# ML 正式模型訓練報告

產生時間：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 研究設計與資料切分

- 輸入檔：`{data_path.as_posix()}`
- train label years：{sorted(train_df[LABEL_YEAR_COLUMN].unique().tolist())}
- temporal holdout / development holdout：{sorted(development_df[LABEL_YEAR_COLUMN].unique().tolist())}
- 選模依據：rolling temporal CV 的各 fold 平均 Macro F1；113 年未參與模型、特徵、參數、policy 或 alert threshold 選擇。
- primary label：零事故為 class 0；有事故路口依原始 danger score 三分位為 class 1/2/3，未修改 Label。
- 所有補值、標準化、重採樣與 class weight 均在各 temporal fold 的 fit years 內 fit。

## Rolling temporal CV 模型比較

{markdown_table(model_comparison, [
    "display_name",
    "imbalance_strategy",
    "selection_cv_mean_macro_f1",
    "selection_cv_min_fold_macro_f1",
    "selection_cv_recall_level_3",
    "selection_cv_min_fold_recall_level_3",
    "policy_constraints_met",
    "selected_final",
])}

## 正式部署模型

- 模型：{final_bundle["display_name"]}
- 參數：`{json.dumps(final_bundle["best_params"], ensure_ascii=False, sort_keys=True)}`
- 類別不平衡策略：{final_bundle["imbalance_strategy"]}
- policy multipliers：`{final_bundle["decision_policy"]["class_multipliers"]}`
- rolling CV mean Macro F1：{cv_macro:.4f}（目標 0.65，{macro_status}）
- rolling CV pooled class 3 Recall：{cv_recall_3:.4f}（目標 0.70，{recall_status}）
- rolling CV 最低 fold class 3 Recall：{final_bundle["cv_metrics"]["min_fold_recall_level_3"]:.4f}
- rolling CV high/extreme 合併 Recall：{final_bundle["cv_metrics"]["recall_high_or_extreme_2_3"]:.4f}

### 各年度 fold

{markdown_table(fold_metrics, [
    "fold",
    "fit_years",
    "validation_year",
    "raw_macro_f1",
    "policy_macro_f1",
    "class_3_recall",
    "high_or_extreme_2_3_recall",
])}

## 113 年 temporal holdout / development holdout

- 四分類 Macro F1：{development_metrics["macro_f1"]:.4f}
- Balanced accuracy：{development_metrics["balanced_accuracy"]:.4f}
- class 3 Recall：{development_metrics["recall_level_3"]:.4f}
- class 3 Precision：{development_metrics["precision_level_3"]:.4f}
- class 1 Recall：{development_metrics["recall_level_1"]:.4f}
- class 2 Recall：{development_metrics["recall_level_2"]:.4f}
- high/extreme 合併 Recall：{development_metrics["recall_high_or_extreme_2_3"]:.4f}
- 獨立 extreme alert Recall：{alert_metrics["recall"]:.4f}
- 獨立 extreme alert Precision：{alert_metrics["precision"]:.4f}
- alert threshold：{final_bundle["extreme_alert_threshold"]:.6f}（只由 rolling temporal OOF 選定）

113 年結果已在過去迭代中被查看，故本報告不稱其為一次性 final test，也不以該結果回頭選模。

## 實驗模型與 soft voting

{markdown_table(experiment_comparison, [
    "display_name",
    "experiment_type",
    "selection_cv_mean_macro_f1",
    "selection_cv_recall_level_3",
    "policy_constraints_met",
])}

- soft-voting 相對最佳單一模型 CV 改善：{ensemble_improvement:+.4f}
- 部署決策：複合模型保留為 experimental；正式部署保留可直接使用正確 SHAP explainer 的最佳單一模型。

## 消融實驗

`history_accident_only` 固定為 hist_acc_count、hist_death_ratio、hist_injury_mean、hist_recent_acc_count、hist_recent_risk_level 五個特徵。

{markdown_table(ablation, [
    "experiment",
    "feature_count",
    "selection_cv_mean_macro_f1",
    "selection_cv_recall_level_3",
    "policy_constraints_met",
])}

## 舊版與新版

{legacy_text}

## 結論與限制

Macro F1 {macro_status} 0.65；class 3 Recall {recall_status} 0.70。若 Macro F1 仍未達標，最可能限制是同一路口相鄰年度風險標籤波動、class 1/2 的 danger-score 分位邊界不穩定，以及現有道路靜態特徵對年度事故差異的辨識力有限。這些限制不能透過查看 113 年後調參、改 Label 或加入未來資訊規避。下一步應新增可驗證的交通流量、速限、路型衝突點與更長歷史序列，並以新增年度做真正前瞻驗證。

`model_risk_score_0_100` 是四類機率的期望風險等級縮放值，未經事故機率校準，不得稱為事故發生機率。
"""
    (output_dir / "ml_report.md").write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train leakage-safe temporal motorcycle-intersection risk models.")
    parser.add_argument("--data", default="ml/features/intersection_features_ml.csv")
    parser.add_argument("--artifact-root", default="ml/artifacts")
    parser.add_argument("--run-id")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--seeds", default="42,52,62")
    parser.add_argument("--search-iterations", type=int, default=8)
    parser.add_argument("--class-3-recall-target", type=float, default=0.70)
    parser.add_argument("--per-fold-class-3-target", type=float, default=0.65)
    parser.add_argument("--high-extreme-tolerance", type=float, default=0.02)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    artifact_root = Path(args.artifact_root)
    artifact_root.mkdir(parents=True, exist_ok=True)
    legacy_baseline = load_legacy_baseline(artifact_root)
    run_id = args.run_id or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = artifact_root / run_id
    if output_dir.exists():
        raise FileExistsError(f"Refusing to mix artifacts in existing run directory: {output_dir}")
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if seeds[0] != args.random_state:
        seeds.insert(0, args.random_state)

    df = load_training_table(data_path).reset_index(drop=True)
    feature_columns = [col for col in FEATURE_COLUMNS if col in df.columns]
    validate_feature_columns(feature_columns)
    train_df, development_df = split_feature_table(df)
    check_label_overlap(train_df, development_df, context="train vs development holdout")
    output_dir.mkdir(parents=True)  # 通過洩漏檢查後才建立，失敗時不留空資料夾
    print(f"Run ID: {run_id}")
    print(f"Loaded {len(train_df):,} train rows and {len(development_df):,} development-holdout rows.")
    print(f"Features ({len(feature_columns)}): {feature_columns}")

    specs = make_model_specs()
    spec_by_key = {spec.key: spec for spec in specs}
    best_by_model: dict[str, dict[str, Any]] = {}
    search_frames = []
    for spec in specs:
        print(f"\nTuning {spec.display_name} with rolling temporal CV...")
        best, search_results = tune_one_model(
            spec,
            train_df,
            feature_columns,
            random_state=args.random_state,
            search_iterations=args.search_iterations,
            class_3_recall_target=args.class_3_recall_target,
            per_fold_class_3_target=args.per_fold_class_3_target,
            high_extreme_tolerance=args.high_extreme_tolerance,
        )
        best_by_model[spec.key] = best
        search_results.to_csv(output_dir / f"cv_results_{spec.key}.csv", index=False, encoding="utf-8-sig")
        search_frames.append(search_results)
        best["policy_results"].to_csv(
            output_dir / f"policy_search_results_{spec.key}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        write_fold_outputs(best, output_dir, spec.key)
        print(
            f"  best strategy={best['summary']['imbalance_strategy']}, "
            f"mean-fold macro_f1={best['summary']['selection_cv_mean_macro_f1']:.4f}, "
            f"class-3 recall={best['summary']['selection_cv_recall_level_3']:.4f}"
        )
    pd.concat(search_frames, ignore_index=True).to_csv(
        output_dir / "cv_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    model_comparison = pd.DataFrame([payload["summary"] for payload in best_by_model.values()]).sort_values(
        ["policy_constraints_met", "policy_constraint_violation", "selection_cv_mean_macro_f1"],
        ascending=[False, True, False],
    )
    top_keys = model_comparison.head(3)["model_key"].tolist()
    stability_detail, stability_summary = stability_analysis(
        top_keys,
        spec_by_key,
        best_by_model,
        train_df,
        feature_columns,
        seeds,
    )
    stability_detail.to_csv(output_dir / "stability_results.csv", index=False, encoding="utf-8-sig")
    stability_summary.to_csv(output_dir / "stability_summary.csv", index=False, encoding="utf-8-sig")
    model_comparison = model_comparison.merge(stability_summary, on=["model_key", "display_name"], how="left")
    final_key = choose_deployment_model(model_comparison)
    model_comparison["selected_final"] = model_comparison["model_key"] == final_key
    model_comparison.to_csv(output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")

    experiment_specs = make_experimental_specs(best_by_model)
    _, experiment_rows = evaluate_experiments(
        experiment_specs,
        train_df,
        feature_columns,
        output_dir,
        random_state=args.random_state,
        class_3_recall_target=args.class_3_recall_target,
        per_fold_class_3_target=args.per_fold_class_3_target,
        high_extreme_tolerance=args.high_extreme_tolerance,
    )
    ensemble_payload, ensemble_results = evaluate_soft_voting(
        best_by_model,
        class_3_recall_target=args.class_3_recall_target,
        per_fold_class_3_target=args.per_fold_class_3_target,
        high_extreme_tolerance=args.high_extreme_tolerance,
    )
    ensemble_results.to_csv(output_dir / "ensemble_search_results.csv", index=False, encoding="utf-8-sig")
    ensemble_payload["policy_results"].to_csv(
        output_dir / "policy_search_results_soft_voting_ensemble.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_fold_outputs(ensemble_payload, output_dir, "soft_voting_ensemble")
    experiment_rows.append({**ensemble_payload["summary"], "experiment_type": "experimental_soft_voting"})
    standard_rows = [
        {**payload["summary"], "experiment_type": "primary_multiclass"} for payload in best_by_model.values()
    ]
    experiment_comparison = pd.DataFrame([*standard_rows, *experiment_rows])
    experiment_comparison.to_csv(output_dir / "experiment_comparison.csv", index=False, encoding="utf-8-sig")
    best_single_macro = model_comparison["selection_cv_mean_macro_f1"].max()
    ensemble_improvement = (
        ensemble_payload["summary"]["selection_cv_mean_macro_f1"] - best_single_macro
    )

    final_payload = best_by_model[final_key]
    final_spec = spec_by_key[final_key]
    final_payload["policy_results"].to_csv(
        output_dir / "policy_search_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    extreme_threshold, threshold_results = tune_extreme_alert_threshold(
        final_payload["y_oof"],
        final_payload["oof_proba"][:, 3],
        final_payload["fold_ids"],
        recall_target=args.class_3_recall_target,
    )
    threshold_results.to_csv(
        output_dir / "extreme_alert_threshold_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    params = json.loads(final_payload["summary"]["params_json"])
    strategy = final_payload["summary"]["imbalance_strategy"]
    x_train, y_train = get_xy(train_df, feature_columns)
    final_model, final_preprocessor = fit_candidate(
        final_spec,
        params,
        strategy,
        x_train,
        y_train,
        feature_columns,
        random_state=args.random_state,
    )
    final_bundle = {
        "model_name": final_key,
        "display_name": final_spec.display_name,
        "model": final_model,
        "preprocessor": final_preprocessor,
        "feature_columns": feature_columns,
        "target_column": TARGET_COLUMN,
        "id_column": ID_COLUMN,
        "risk_labels": RISK_LABELS,
        "feature_labels": FEATURE_LABELS,
        "best_params": params,
        "imbalance_strategy": strategy,
        "decision_policy": final_payload["policy"],
        "extreme_alert_threshold": extreme_threshold,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "selection_basis": "rolling_temporal_cv_only",
        "holdout_nomenclature": "temporal_holdout_development_holdout_113",
        "cv_metrics": {
            "mean_fold_macro_f1": final_payload["summary"]["selection_cv_mean_macro_f1"],
            "std_fold_macro_f1": final_payload["summary"]["selection_cv_std_macro_f1"],
            "min_fold_macro_f1": final_payload["summary"]["selection_cv_min_fold_macro_f1"],
            "pooled_macro_f1": final_payload["summary"]["selection_cv_pooled_macro_f1"],
            "recall_level_3": final_payload["summary"]["selection_cv_recall_level_3"],
            "min_fold_recall_level_3": final_payload["summary"]["selection_cv_min_fold_recall_level_3"],
            "recall_high_or_extreme_2_3": final_payload["summary"][
                "selection_cv_recall_high_or_extreme_2_3"
            ],
        },
    }

    x_development, y_development = get_xy(development_df, feature_columns)
    development_proba = predict_proba_candidate(final_model, final_preprocessor, x_development)
    development_pred = (
        development_proba * np.asarray(final_payload["policy"]["class_multipliers"], dtype=float)
    ).argmax(axis=1)
    development_metrics = evaluate(y_development, development_pred)
    development_alert = development_proba[:, 3] >= extreme_threshold
    alert_metrics = {
        "recall": recall_score(y_development == 3, development_alert, zero_division=0),
        "precision": precision_score(y_development == 3, development_alert, zero_division=0),
        "f1": f1_score(y_development == 3, development_alert, zero_division=0),
    }
    final_bundle["development_holdout_metrics"] = development_metrics
    final_bundle["development_holdout_extreme_alert_metrics"] = alert_metrics
    pd.DataFrame(
        [
            {
                "evaluation_split": "temporal_holdout_development_holdout_113",
                **development_metrics,
                "extreme_alert_recall": alert_metrics["recall"],
                "extreme_alert_precision": alert_metrics["precision"],
                "extreme_alert_f1": alert_metrics["f1"],
                "extreme_alert_threshold": extreme_threshold,
            }
        ]
    ).to_csv(output_dir / "final_test_metrics.csv", index=False, encoding="utf-8-sig")
    write_classification_outputs(
        y_development,
        development_pred,
        output_dir,
        "final_test",
        f"{final_spec.display_name} 113 development holdout",
    )

    annualized = {
        "hist_acc_rate_per_year",
        "hist_peak_acc_rate_per_year",
        "hist_rain_acc_rate_per_year",
    }
    recent = {
        "hist_recent_acc_count",
        "hist_previous_acc_count",
        "hist_recent_risk_level",
        "hist_weighted_recent_acc_count",
    }
    trend = {
        "hist_acc_mean_per_year",
        "hist_acc_std_per_year",
        "hist_acc_trend_slope",
        "hist_zero_accident_years",
        "hist_years_with_accident",
    }
    time_weather = {
        "hist_peak_ratio",
        "hist_night_ratio",
        "hist_weekend_ratio",
        "hist_rain_ratio",
        "hist_wet_road_ratio",
        "hist_dark_ratio",
        "hist_peak_acc_count",
        "hist_rain_acc_count",
        "hist_peak_acc_rate_per_year",
        "hist_rain_acc_rate_per_year",
    }
    feature_sets = {
        "all_features": feature_columns,
        "without_feature_year_count": [c for c in feature_columns if c != "feature_year_count"],
        "annualized_features_only": [c for c in feature_columns if c in annualized],
        "without_annualized_features": [c for c in feature_columns if c not in annualized],
        "without_recent_history": [c for c in feature_columns if c not in recent],
        "without_trend_features": [c for c in feature_columns if c not in trend],
        "without_time_weather": [c for c in feature_columns if c not in time_weather],
        "history_accident_only": [
            c
            for c in [
                "hist_acc_count",
                "hist_death_ratio",
                "hist_injury_mean",
                "hist_recent_acc_count",
                "hist_recent_risk_level",
            ]
            if c in feature_columns
        ],
        "road_geometry_only": [
            c
            for c in ["road_class_rank", "lanes_max", "edge_len_mean", "street_count", "is_signalized"]
            if c in feature_columns
        ],
    }
    ablation = run_ablation(
        final_spec,
        train_df,
        feature_sets,
        params=params,
        imbalance_strategy=strategy,
        random_state=args.random_state,
        class_3_recall_target=args.class_3_recall_target,
        per_fold_class_3_target=args.per_fold_class_3_target,
        high_extreme_tolerance=args.high_extreme_tolerance,
    )
    ablation.to_csv(output_dir / "ablation_results.csv", index=False, encoding="utf-8-sig")

    explainer_bundle = make_shap_explainer(final_bundle, train_df, output_dir)
    save_joblib(final_bundle, output_dir / "model_final.pkl")
    save_joblib(explainer_bundle, output_dir / "explainer.pkl")
    reloaded_bundle = load_joblib(output_dir / "model_final.pkl")
    reloaded_proba = reloaded_bundle["model"].predict_proba(
        reloaded_bundle["preprocessor"].transform(x_development)
    )
    if not np.allclose(reloaded_proba, final_model.predict_proba(final_preprocessor.transform(x_development))):
        raise RuntimeError("Reloaded model probabilities differ from in-memory model.")

    shap_matrix = compute_shap_matrix(final_bundle, explainer_bundle, development_df)
    pred = make_prediction_frame(
        final_bundle,
        development_df,
        explainer_bundle=explainer_bundle,
        shap_matrix=shap_matrix,
    )
    np.savez_compressed(
        output_dir / "shap_values_final_test_class_3.npz",
        shap_values=shap_matrix,
        osmid=development_df[ID_COLUMN].to_numpy(),
        feature_columns=np.asarray(feature_columns),
    )
    pred = merge_coordinates(pred, Path("data"))
    pred.to_csv(output_dir / "intersection_risk_predictions.csv", index=False, encoding="utf-8-sig")
    pred.sort_values(
        ["extreme_risk_score", "model_risk_score_0_100"],
        ascending=False,
    ).head(50).to_csv(
        output_dir / "top_50_high_risk_intersections.csv",
        index=False,
        encoding="utf-8-sig",
    )

    versions = runtime_versions()
    (output_dir / "runtime_versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    (output_dir / "feature_columns.json").write_text(
        json.dumps(feature_columns, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metadata = {k: v for k, v in final_bundle.items() if k not in {"model", "preprocessor"}}
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(
        output_dir,
        data_path=data_path,
        train_df=train_df,
        development_df=development_df,
        model_comparison=model_comparison,
        experiment_comparison=experiment_comparison,
        fold_metrics=final_payload["fold_rows"],
        development_metrics=development_metrics,
        alert_metrics=alert_metrics,
        final_bundle=final_bundle,
        ablation=ablation,
        legacy_baseline=legacy_baseline,
        ensemble_improvement=ensemble_improvement,
    )
    manifest = {
        "run_id": run_id,
        "run_directory": output_dir.as_posix(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "complete",
        "data_path": data_path.as_posix(),
        "selected_model": final_key,
        "reload_prediction_match": True,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (artifact_root / "latest_run.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nDone.")
    print(f"Deployment model selected only by temporal CV: {final_spec.display_name}")
    print(f"Rolling CV mean Macro F1: {final_bundle['cv_metrics']['mean_fold_macro_f1']:.4f}")
    print(f"Rolling CV class-3 Recall: {final_bundle['cv_metrics']['recall_level_3']:.4f}")
    print(f"113 development-holdout Macro F1: {development_metrics['macro_f1']:.4f}")
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
