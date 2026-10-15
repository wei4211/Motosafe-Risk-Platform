from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from ml.risk_model import (
    ID_COLUMN,
    compute_shap_matrix,
    load_joblib,
    load_training_table,
    make_prediction_frame,
    predict_proba_bundle,
    split_feature_table,
)
from ml.train_models import (
    load_legacy_baseline,
    merge_coordinates,
    runtime_versions,
    write_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume deterministic post-processing for an interrupted ML run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data", default="ml/features/intersection_features_ml.csv")
    parser.add_argument("--artifact-root", default="ml/artifacts")
    return parser.parse_args()


def require_files(run_dir: Path, names: list[str]) -> None:
    missing = [name for name in names if not (run_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Cannot finalize {run_dir}; missing prerequisite artifacts: {missing}")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    artifact_root = Path(args.artifact_root)
    require_files(
        run_dir,
        [
            "model_final.pkl",
            "explainer.pkl",
            "model_comparison.csv",
            "experiment_comparison.csv",
            "ablation_results.csv",
            "final_test_metrics.csv",
        ],
    )
    bundle = load_joblib(run_dir / "model_final.pkl")
    explainer_bundle = load_joblib(run_dir / "explainer.pkl")
    df = load_training_table(args.data)
    train_df, development_df = split_feature_table(df)
    feature_columns = bundle["feature_columns"]

    print(f"Computing exact class-3 SHAP once for {len(development_df):,} development rows...")
    shap_matrix = compute_shap_matrix(bundle, explainer_bundle, development_df)
    if shap_matrix.shape != (len(development_df), len(feature_columns)):
        raise ValueError(f"Unexpected SHAP shape: {shap_matrix.shape}")
    pred = make_prediction_frame(
        bundle,
        development_df,
        explainer_bundle=explainer_bundle,
        shap_matrix=shap_matrix,
    )
    pred = merge_coordinates(pred, Path("data"))
    if pred.isna().any().any():
        missing_columns = pred.columns[pred.isna().any()].tolist()
        raise ValueError(f"Prediction frame contains missing values in: {missing_columns}")
    pred.to_csv(run_dir / "intersection_risk_predictions.csv", index=False, encoding="utf-8-sig")
    pred.sort_values(
        ["extreme_risk_score", "model_risk_score_0_100"],
        ascending=False,
    ).head(50).to_csv(
        run_dir / "top_50_high_risk_intersections.csv",
        index=False,
        encoding="utf-8-sig",
    )
    np.savez_compressed(
        run_dir / "shap_values_final_test_class_3.npz",
        shap_values=shap_matrix,
        osmid=development_df[ID_COLUMN].to_numpy(),
        feature_columns=np.asarray(feature_columns),
    )

    reloaded_bundle = load_joblib(run_dir / "model_final.pkl")
    original_proba = predict_proba_bundle(bundle, development_df)
    reloaded_proba = predict_proba_bundle(reloaded_bundle, development_df)
    if not np.allclose(original_proba, reloaded_proba):
        raise RuntimeError("Reloaded model predictions differ during finalization.")

    model_comparison = pd.read_csv(run_dir / "model_comparison.csv", encoding="utf-8-sig")
    experiment_comparison = pd.read_csv(run_dir / "experiment_comparison.csv", encoding="utf-8-sig")
    ablation = pd.read_csv(run_dir / "ablation_results.csv", encoding="utf-8-sig")
    fold_metrics = pd.read_csv(
        run_dir / f"fold_metrics_{bundle['model_name']}.csv",
        encoding="utf-8-sig",
    )
    primary = experiment_comparison[experiment_comparison["experiment_type"] == "primary_multiclass"]
    ensemble = experiment_comparison[
        experiment_comparison["experiment_type"] == "experimental_soft_voting"
    ]
    ensemble_improvement = (
        float(ensemble.iloc[0]["selection_cv_mean_macro_f1"])
        - float(primary["selection_cv_mean_macro_f1"].max())
        if not ensemble.empty
        else float("nan")
    )
    write_report(
        run_dir,
        data_path=Path(args.data),
        train_df=train_df,
        development_df=development_df,
        model_comparison=model_comparison,
        experiment_comparison=experiment_comparison,
        fold_metrics=fold_metrics,
        development_metrics=bundle["development_holdout_metrics"],
        alert_metrics=bundle["development_holdout_extreme_alert_metrics"],
        final_bundle=bundle,
        ablation=ablation,
        legacy_baseline=load_legacy_baseline(artifact_root),
        ensemble_improvement=ensemble_improvement,
    )
    (run_dir / "runtime_versions.json").write_text(
        json.dumps(runtime_versions(), indent=2),
        encoding="utf-8",
    )
    (run_dir / "feature_columns.json").write_text(
        json.dumps(feature_columns, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metadata = {key: value for key, value in bundle.items() if key not in {"model", "preprocessor"}}
    (run_dir / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "run_id": bundle["run_id"],
        "run_directory": run_dir.as_posix(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "complete",
        "data_path": Path(args.data).as_posix(),
        "selected_model": bundle["model_name"],
        "reload_prediction_match": True,
        "resumed_postprocessing": True,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (artifact_root / "latest_run.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Finalized complete run: {run_dir}")


if __name__ == "__main__":
    main()
