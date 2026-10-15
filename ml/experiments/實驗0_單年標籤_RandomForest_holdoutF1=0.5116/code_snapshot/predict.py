from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from ml.risk_model import ID_COLUMN, SPLIT_COLUMN, load_inference_table, load_joblib, make_prediction_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch risk prediction with model_final.pkl.")
    parser.add_argument("--artifact-root", default="ml/artifacts")
    parser.add_argument("--model")
    parser.add_argument("--explainer")
    parser.add_argument("--input", default="ml/features/intersection_features_ml.csv")
    parser.add_argument("--output")
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--nodes", default="data/osm_intersections_real.csv")
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP top-factor generation.")
    return parser.parse_args()


def resolve_artifact_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.model:
        model_path = Path(args.model)
        run_dir = model_path.parent
    else:
        pointer_path = Path(args.artifact_root) / "latest_run.json"
        if not pointer_path.exists():
            raise FileNotFoundError(
                f"Missing {pointer_path}; run ml/train_models.py or pass --model explicitly."
            )
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if pointer.get("status") != "complete":
            raise ValueError(f"Latest run is not complete: {pointer}")
        run_dir = Path(pointer["run_directory"])
        model_path = run_dir / "model_final.pkl"
    explainer_path = Path(args.explainer) if args.explainer else run_dir / "explainer.pkl"
    output_path = Path(args.output) if args.output else run_dir / "predictions_from_model.csv"
    return model_path, explainer_path, output_path


def main() -> None:
    args = parse_args()
    model_path, explainer_path, out_path = resolve_artifact_paths(args)
    bundle = load_joblib(model_path)
    df = load_inference_table(args.input, bundle["feature_columns"])
    if args.split != "all" and SPLIT_COLUMN in df.columns:
        df = df[df[SPLIT_COLUMN] == args.split].copy()

    explainer_bundle = None
    shap_matrix = None
    if not args.no_shap:
        if not explainer_path.exists():
            raise FileNotFoundError(f"Missing explainer artifact: {explainer_path}")
        explainer_bundle = load_joblib(explainer_path)
        cache_path = model_path.parent / "shap_values_final_test_class_3.npz"
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cached:
                cached_ids = cached["osmid"]
                cached_features = cached["feature_columns"].astype(str).tolist()
                if (
                    np.array_equal(cached_ids, df[ID_COLUMN].to_numpy())
                    and cached_features == list(bundle["feature_columns"])
                ):
                    shap_matrix = cached["shap_values"]

    pred = make_prediction_frame(
        bundle,
        df,
        explainer_bundle=explainer_bundle,
        include_truth="risk_level" in df.columns,
        include_shap=explainer_bundle is not None,
        shap_matrix=shap_matrix,
    )
    nodes_path = Path(args.nodes)
    if nodes_path.exists():
        nodes = pd.read_csv(nodes_path)
        coord_cols = [col for col in [ID_COLUMN, "x", "y", "street_count"] if col in nodes.columns]
        pred = pred.merge(nodes[coord_cols], on=ID_COLUMN, how="left", suffixes=("", "_node"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(pred):,} predictions to {out_path}")


if __name__ == "__main__":
    main()
