from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from ml.build_ml_features import assign_risk_level, make_label
from ml.risk_model import (
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    ID_COLUMN,
    SPLIT_COLUMN,
    TARGET_COLUMN,
    apply_decision_policy,
    check_label_overlap,
    compute_shap_matrix,
    load_joblib,
    load_training_table,
    make_prediction_frame,
    predict_proba_bundle,
    split_feature_table,
)


REQUIRED_ARTIFACTS = [
    "model_final.pkl",
    "explainer.pkl",
    "feature_columns.json",
    "model_metadata.json",
    "runtime_versions.json",
    "model_comparison.csv",
    "experiment_comparison.csv",
    "cv_results.csv",
    "fold_metrics_logistic_regression.csv",
    "fold_metrics_random_forest.csv",
    "fold_metrics_extra_trees.csv",
    "fold_metrics_xgboost.csv",
    "policy_search_results.csv",
    "extreme_alert_threshold_results.csv",
    "final_test_metrics.csv",
    "classification_report_final_test.csv",
    "confusion_matrix_final_test.csv",
    "confusion_matrix_final_test.png",
    "ablation_results.csv",
    "feature_importance_shap.csv",
    "feature_importance_shap.png",
    "intersection_risk_predictions.csv",
    "top_50_high_risk_intersections.csv",
    "ml_report.md",
]


def assert_close(left: np.ndarray, right: np.ndarray, message: str, atol: float = 1e-9) -> None:
    if not np.allclose(left, right, atol=atol, equal_nan=True):
        difference = float(np.nanmax(np.abs(np.asarray(left) - np.asarray(right))))
        raise AssertionError(f"{message}; maximum absolute difference={difference}")


def test_data_contract(feature_path: Path, data_dir: Path) -> None:
    df = load_training_table(feature_path)
    train, development = split_feature_table(df)
    assert not train.empty and not development.empty, "train and test/development splits must both exist"
    assert set(df[SPLIT_COLUMN].unique()) == {"train", "test"}
    assert set(df[TARGET_COLUMN].unique()) == {0, 1, 2, 3}

    # 跨窗檢查：訓練窗標籤最後一年不得晚於評估窗特徵最後一年（單窗內「特徵早於標籤」不足以防洩漏）
    label_years = sorted(int(v) for v in train["label_year"].unique())
    for pos in range(1, len(label_years)):
        check_label_overlap(
            train[train["label_year"].isin(label_years[:pos])],
            train[train["label_year"] == label_years[pos]],
            context=f"rolling CV fit {label_years[:pos]} -> validate {label_years[pos]}",
        )
    check_label_overlap(train, development, context="train vs development holdout")

    expected_lengths = {"train_y110": 1, "train_y111": 2, "train_y112": 3, "test_y113": 3}
    for window, expected in expected_lengths.items():
        values = df.loc[df["window"] == window, "feature_year_count"].unique()
        assert values.tolist() == [expected], f"{window} feature_year_count must be exactly {expected}"

    feature_year_lists = df["feature_years"].astype(str).str.split(",")
    nonpast = [
        any(int(year) >= int(label_year) for year in years)
        for years, label_year in zip(feature_year_lists, df["label_year"])
    ]
    assert not any(nonpast), "Every feature year must be earlier than label_year"

    denominator = df["feature_year_count"].to_numpy(dtype=float)
    assert_close(
        df["hist_acc_rate_per_year"].to_numpy(),
        df["hist_acc_count"].to_numpy() / denominator,
        "hist_acc_rate_per_year formula mismatch",
    )
    assert_close(
        df["hist_peak_acc_rate_per_year"].to_numpy(),
        df["hist_peak_acc_count"].to_numpy() / denominator,
        "hist_peak_acc_rate_per_year formula mismatch",
    )
    assert_close(
        df["hist_rain_acc_rate_per_year"].to_numpy(),
        df["hist_rain_acc_count"].to_numpy() / denominator,
        "hist_rain_acc_rate_per_year formula mismatch",
    )

    acc = pd.read_csv(data_dir / "accidents_with_intersection.csv", encoding="utf-8-sig", low_memory=False)
    acc = acc[acc["matched"]].copy()
    nodes = pd.read_csv(data_dir / "osm_intersections_real.csv")
    for window, window_df in df.groupby("window"):
        label_year = int(window_df["label_year"].iloc[0])
        recent_year = label_year - 1
        declared_years = [int(value) for value in str(window_df["feature_years"].iloc[0]).split(",")]
        assert declared_years[-1] == recent_year

        recent_counts = (
            acc.loc[acc["發生年度"] == recent_year]
            .groupby("nearest_osmid")
            .size()
            .rename("expected_recent")
        )
        checked = window_df[[ID_COLUMN, "hist_recent_acc_count"]].merge(
            recent_counts,
            left_on=ID_COLUMN,
            right_index=True,
            how="left",
        )
        expected_recent = checked["expected_recent"].fillna(0).to_numpy(dtype=float)
        assert_close(
            checked["hist_recent_acc_count"].to_numpy(dtype=float),
            expected_recent,
            f"{window} hist_recent_acc_count must use only label_year - 1",
        )

        expected_risk = (
            nodes[[ID_COLUMN]]
            .merge(make_label(acc, [recent_year]), on=ID_COLUMN, how="left")
            .pipe(assign_risk_level)[[ID_COLUMN, "risk_level"]]
            .rename(columns={"risk_level": "expected_recent_risk"})
        )
        risk_checked = window_df[[ID_COLUMN, "hist_recent_risk_level"]].merge(
            expected_risk,
            on=ID_COLUMN,
            how="left",
        )
        assert_close(
            risk_checked["hist_recent_risk_level"].to_numpy(dtype=float),
            risk_checked["expected_recent_risk"].to_numpy(dtype=float),
            f"{window} hist_recent_risk_level must use only label_year - 1",
        )

    selected_features = [column for column in FEATURE_COLUMNS if column in df]
    leakage = sorted(set(selected_features) & FORBIDDEN_FEATURE_COLUMNS)
    assert not leakage, f"Forbidden columns entered model feature contract: {leakage}"
    assert not {"lab_count", "lab_death", "danger_score"} & set(selected_features)
    print("PASS data contract, temporal integrity, annualization, and leakage tests")


def resolve_run_dir(artifact_root: Path, run_dir: str | None) -> Path:
    if run_dir:
        return Path(run_dir)
    pointer_path = artifact_root / "latest_run.json"
    if not pointer_path.exists():
        raise FileNotFoundError(f"Missing latest-run pointer: {pointer_path}")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert pointer["status"] == "complete"
    return Path(pointer["run_directory"])


def test_full_pipeline(feature_path: Path, artifact_root: Path, run_dir_arg: str | None) -> None:
    run_dir = resolve_run_dir(artifact_root, run_dir_arg)
    missing = [name for name in REQUIRED_ARTIFACTS if not (run_dir / name).exists()]
    assert not missing, f"Missing required artifacts: {missing}"

    bundle = load_joblib(run_dir / "model_final.pkl")
    explainer_bundle = load_joblib(run_dir / "explainer.pkl")
    assert list(getattr(bundle["model"], "classes_", [])) == [0, 1, 2, 3]
    assert not (set(bundle["feature_columns"]) & FORBIDDEN_FEATURE_COLUMNS)

    df = load_training_table(feature_path)
    _, development = split_feature_table(df)
    proba = predict_proba_bundle(bundle, development)
    assert proba.shape == (len(development), 4)
    assert_close(proba.sum(axis=1), np.ones(len(development)), "predict_proba rows must sum to one")
    assert np.all((proba >= 0) & (proba <= 1))

    unlabeled = development.drop(columns=[TARGET_COLUMN, SPLIT_COLUMN, "window", "feature_years", "label_year"])
    unlabeled_pred = make_prediction_frame(
        bundle,
        unlabeled.head(20),
        explainer_bundle=explainer_bundle,
        include_truth=False,
    )
    assert len(unlabeled_pred) == 20 and "true_risk_level" not in unlabeled_pred

    shap_rows = development.head(32)
    shap_matrix = compute_shap_matrix(bundle, explainer_bundle, shap_rows)
    assert shap_matrix.shape == (len(shap_rows), len(bundle["feature_columns"]))

    prediction_path = run_dir / "intersection_risk_predictions.csv"
    pred = pd.read_csv(prediction_path, encoding="utf-8-sig")
    assert not pred.isna().any().any(), "prediction CSV must not contain missing values"
    batch_prediction_path = run_dir / "predictions_from_model.csv"
    if batch_prediction_path.exists():
        batch_pred = pd.read_csv(batch_prediction_path, encoding="utf-8-sig")
        pd.testing.assert_frame_equal(
            pred,
            batch_pred,
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )
    expected_policy = apply_decision_policy(bundle, proba)
    assert np.array_equal(pred["policy_risk_level"].to_numpy(dtype=int), expected_policy)
    assert_close(pred["proba_0_low"].to_numpy(), proba[:, 0], "class 0 probability mismatch")
    assert_close(pred["proba_1_mid"].to_numpy(), proba[:, 1], "class 1 probability mismatch")
    assert_close(pred["proba_2_high"].to_numpy(), proba[:, 2], "class 2 probability mismatch")
    assert_close(pred["proba_3_extreme"].to_numpy(), proba[:, 3], "class 3 probability mismatch")
    expected_alert = proba[:, 3] >= float(bundle["extreme_alert_threshold"])
    assert np.array_equal(pred["extreme_risk_alert"].astype(bool).to_numpy(), expected_alert)
    assert_close(
        pred["extreme_alert_threshold"].to_numpy(),
        np.repeat(float(bundle["extreme_alert_threshold"]), len(pred)),
        "extreme alert threshold mismatch",
    )

    reloaded_bundle = load_joblib(run_dir / "model_final.pkl")
    reloaded_explainer = load_joblib(run_dir / "explainer.pkl")
    reloaded_proba = predict_proba_bundle(reloaded_bundle, development)
    assert_close(reloaded_proba, proba, "Reloaded model prediction mismatch")
    reloaded_shap = compute_shap_matrix(reloaded_bundle, reloaded_explainer, shap_rows)
    assert_close(reloaded_shap, shap_matrix, "Reloaded explainer SHAP mismatch", atol=1e-7)
    print("PASS artifact, reload, inference, probability, SHAP, policy, and alert tests")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Executable ML data and artifact smoke tests.")
    parser.add_argument("--phase", choices=["data", "full"], default="full")
    parser.add_argument("--features", default="ml/features/intersection_features_ml.csv")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifact-root", default="ml/artifacts")
    parser.add_argument("--run-dir")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_path = Path(args.features)
    test_data_contract(feature_path, Path(args.data_dir))
    if args.phase == "full":
        test_full_pipeline(feature_path, Path(args.artifact_root), args.run_dir)
    print(f"ALL {args.phase.upper()} SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
