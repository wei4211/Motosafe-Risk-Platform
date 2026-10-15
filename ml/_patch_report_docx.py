from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from docx import Document


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "docs" / "構想書" / "修訂版v2.docx"
DEFAULT_OUTPUT = ROOT / "docs" / "構想書" / "修訂版v2_ML正式修正版.docx"
REQUIRED_RESULT_FILES = [
    "model_metadata.json",
    "final_test_metrics.csv",
    "model_comparison.csv",
    "ablation_results.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch the project report from completed ML artifacts.")
    parser.add_argument("--artifact-root", default=str(ROOT / "ml" / "artifacts"))
    parser.add_argument("--run-dir")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def resolve_run_dir(artifact_root: Path, explicit_run_dir: str | None) -> Path:
    if explicit_run_dir:
        run_dir = Path(explicit_run_dir)
    else:
        pointer_path = artifact_root / "latest_run.json"
        if not pointer_path.exists():
            raise FileNotFoundError(
                f"Missing {pointer_path}; a completed ml/train_models.py run is required."
            )
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if pointer.get("status") != "complete":
            raise RuntimeError(f"Latest ML run is not complete: {pointer}")
        run_dir = Path(pointer["run_directory"])
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
    missing = [name for name in REQUIRED_RESULT_FILES if not (run_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Refusing to patch the report because generated result files are missing in {run_dir}: {missing}"
        )
    return run_dir


def load_results(run_dir: Path) -> dict[str, object]:
    metadata = json.loads((run_dir / "model_metadata.json").read_text(encoding="utf-8"))
    holdout = pd.read_csv(run_dir / "final_test_metrics.csv", encoding="utf-8-sig").iloc[0].to_dict()
    comparison = pd.read_csv(run_dir / "model_comparison.csv", encoding="utf-8-sig")
    ablation = pd.read_csv(run_dir / "ablation_results.csv", encoding="utf-8-sig")
    selected = comparison[comparison["selected_final"].astype(bool)]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one selected_final model, found {len(selected)}.")
    return {
        "metadata": metadata,
        "holdout": holdout,
        "selected": selected.iloc[0].to_dict(),
        "comparison": comparison,
        "ablation": ablation,
    }


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(Path(args.artifact_root), args.run_dir)
    source = Path(args.source)
    output = Path(args.output)
    if not source.exists():
        raise FileNotFoundError(f"Missing report source document: {source}")

    results = load_results(run_dir)
    metadata = results["metadata"]
    holdout = results["holdout"]
    selected = results["selected"]
    comparison = results["comparison"]
    ablation = results["ablation"]
    model_name = str(metadata["display_name"])
    cv = metadata["cv_metrics"]
    policy = metadata["decision_policy"]
    alert = metadata["development_holdout_extreme_alert_metrics"]
    feature_count = len(metadata["feature_columns"])
    explainer_name = "LinearExplainer" if metadata["model_name"] == "logistic_regression" else "TreeExplainer"
    macro_status = "達標" if float(cv["mean_fold_macro_f1"]) >= 0.65 else "未達標"
    recall_status = "達標" if float(cv["recall_level_3"]) >= 0.70 else "未達標"
    best_ablation = ablation.sort_values("selection_cv_mean_macro_f1", ascending=False).iloc[0]
    compared_models = "、".join(comparison["display_name"].astype(str).tolist())

    doc = Document(str(source))
    replacements = {
        25: (
            "本專題提出「整合機器學習與地理資訊之機車路線風險評估平台」，整合臺北市道路交通事故開放資料、"
            f"OSM／GIS 路網與歷史時間天候特徵，以 rolling temporal CV 比較 {compared_models}。"
            f"正式部署模型由 CV 選為 {model_name}，使用 {explainer_name} 產生 class 3（極高風險）特徵貢獻；"
            "113 年僅作 temporal holdout／development holdout，不參與模型或門檻選擇。"
        ),
        46: (
            f"模型使用 {feature_count} 個僅來自標籤年度之前的特徵，包括歷史事故、年度化事故率、近期加權趨勢、"
            "道路幾何與歷史時間／天候情境。所有補值、標準化、重採樣與 class weight 均在各 temporal CV fold "
            "的 fit years 中估計，並以各 fold 平均 Macro F1 與極高風險 Recall 約束選擇模型、policy 及 alert threshold。"
        ),
        47: (
            f"正式 {model_name} 使用 {explainer_name} 解釋 policy multiplier 前的 class 3 模型輸出。"
            "逐筆解釋保留 feature、raw value、shap_value、effect 與 target_class；複合模型若無法可靠定義 class 3 "
            "SHAP，僅列為 experimental，不套用單一模型 explainer。"
        ),
        87: (
            "危險指數 Label 保留 primary experiment：下一年度零事故為 class 0；有事故路口依 "
            "danger_score = 0.7×z(事故數) + 0.3×z(死亡事故比例) 的三分位切為 class 1、2、3。"
            "模型排除 osmid、lab_count、lab_death、danger_score、label_year 與 split 等欄位，最近一年事故數與"
            "前一年度風險只取 label_year−1。"
            f"本次 rolling CV mean Macro F1 = {float(cv['mean_fold_macro_f1']):.4f}（0.65 目標：{macro_status}），"
            f"class 3 Recall = {float(cv['recall_level_3']):.4f}（0.70 目標：{recall_status}）。"
        ),
        94: (
            "評估以 rolling temporal CV 各 fold 平均 Macro F1 為主，並以 pooled class 3 Recall ≥ 0.70、"
            "最低 fold class 3 Recall 儘量 ≥ 0.65，以及 high/extreme 合併 Recall 不顯著低於 raw baseline 為安全約束。"
            f"正式 policy multipliers = {policy['class_multipliers']}；若無方案滿足全部條件，結果檔會明示 constraint violation。"
        ),
        101: (
            f"後端以 joblib 載入 {model_name} 的 model_final.pkl 與 explainer.pkl。推論同時回傳 raw/policy "
            "四分類結果、四類機率與獨立 extreme alert；model_risk_score_0_100 是期望風險等級縮放值，"
            "未經事故機率校準，不得稱為事故機率。"
        ),
        108: (
            f"路線風險層使用本次 CV 選定的 {model_name} 路口分數，後續再映射為路網邊權重。"
            "系統層仍需以獨立資料驗證風險路網、多目標成本函數與動態路徑求解效果，不能用離線分類分數直接宣稱路線事故率下降。"
        ),
        113: (
            "系統整合階段可比較 OSRM 最短時間路線與風險感知路線的模型風險分數，但在風險分數完成校準、"
            "外部驗證與實際騎乘評估前，Risk Reduction 僅能解讀為模型分數下降，不是事故機率下降。"
        ),
    }
    if max(replacements) >= len(doc.paragraphs):
        raise IndexError(
            f"Source report structure changed: expected paragraph index {max(replacements)}, "
            f"but document has only {len(doc.paragraphs)} paragraphs."
        )
    for index, text in replacements.items():
        doc.paragraphs[index].text = text

    if len(doc.tables) <= 8:
        raise IndexError(f"Source report structure changed: expected at least 9 tables, found {len(doc.tables)}.")
    model_table = doc.tables[4]
    model_table.cell(3, 1).text = "正式 ML 版部署模型"
    model_table.cell(3, 2).text = (
        f"rolling temporal CV 比較後由 {model_name} 勝出；"
        f"mean Macro F1={float(cv['mean_fold_macro_f1']):.4f}，"
        f"class 3 Recall={float(cv['recall_level_3']):.4f}，"
        f"SHAP 使用 {explainer_name}。"
    )

    acceptance = doc.tables[8]
    acceptance.cell(3, 2).text = "目前為歷史天候情境特徵；即時氣象與動態調整層仍需另行整合與測試"
    acceptance.cell(5, 1).text = (
        f"{model_name} 的 113 年 temporal/development holdout：Macro F1={float(holdout['macro_f1']):.4f}，"
        f"class 3 Recall={float(holdout['recall_level_3']):.4f}，"
        f"high/extreme Recall={float(holdout['recall_high_or_extreme_2_3']):.4f}；"
        f"獨立 extreme alert Recall={float(alert['recall']):.4f}、Precision={float(alert['precision']):.4f}。"
        f"消融最佳組為 {best_ablation['experiment']}，CV mean Macro F1="
        f"{float(best_ablation['selection_cv_mean_macro_f1']):.4f}。"
    )
    acceptance.cell(5, 2).text = f"Macro F1：{macro_status}；class 3 Recall：{recall_status}"

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output))
    print(f"Patched report from {run_dir}")
    print(output)


if __name__ == "__main__":
    main()
