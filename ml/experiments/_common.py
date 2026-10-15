"""各實驗「單一模型檔」共用的小工具（不是實驗，不用單獨執行）。

每個模型檔（random_forest.py 等）只負責三件事：說明這個模型、列出這個實驗用的參數、定義模型本體。
讀資料、按年份切分、訓練、評估、跟原始實驗的數字比對，都集中在這裡，避免四個檔案各抄一份。
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # 專案根目錄
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.risk_model import (  # noqa: E402
    FEATURE_COLUMNS,
    check_label_overlap,
    get_xy,
    load_training_table,
    split_feature_table,
)
from ml.train_models import (  # noqa: E402
    ModelSpec,
    evaluate,
    fit_candidate,
    fold_metric_summary,
    predict_proba_candidate,
    run_temporal_oof,
)

RANDOM_STATE = 42  # 與原始實驗的 --random-state 預設值相同
LEVELS = ["低風險(0)", "中風險(1)", "高風險(2)", "極高風險(3)"]


def _read_reference(reference_run: str, display_name: str) -> dict:
    """從原始實驗輸出讀出標準答案：該模型的 CV 分數，以及（若是當次部署模型）holdout 分數。"""
    run = ROOT / reference_run
    ref: dict = {}
    with open(run / "model_comparison.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["display_name"] == display_name:
                ref["cv_macro_f1"] = float(row["selection_cv_mean_macro_f1"])
                ref["was_deployed"] = row["selected_final"] == "True"
    if ref.get("was_deployed"):
        with open(run / "final_test_metrics.csv", encoding="utf-8-sig") as f:
            ref["holdout_macro_f1"] = float(next(csv.DictReader(f))["macro_f1"])
    return ref


def _check(label: str, got: float, expected: float | None) -> None:
    if expected is None:
        print(f"  {label}: {got:.4f}")
        return
    ok = abs(got - expected) < 1e-6
    mark = "✓ 與原始實驗完全一致" if ok else f"✗ 與原始實驗不同（原始 {expected:.6f}，差 {got - expected:+.6f}）"
    print(f"  {label}: {got:.4f}  {mark}")


def run_experiment(
    *,
    exp_dir: Path,
    spec: ModelSpec,
    params: dict,
    strategy: str,
    policy: list[float],
    features: str,
    reference_run: str,
    allow_label_overlap: bool = False,
) -> dict:
    """訓練這一個模型：先做滾動式交叉驗證，再用全部訓練資料訓練並在 113 年 holdout 評估。"""
    print(f"=== {spec.display_name} | 資料：{features}")
    print(f"    不平衡處理：{strategy} | 決策 policy：{policy}")
    print(f"    參數：{params}\n")

    df = load_training_table(ROOT / features).reset_index(drop=True)
    feature_columns = [c for c in FEATURE_COLUMNS if c in df.columns]
    train_df, dev_df = split_feature_table(df)
    if allow_label_overlap:
        print("⚠️ 此實驗的協定有『訓練/測試標籤時間重疊』洩漏（見 docs/ML實驗紀錄.md 最後一節），"
              "數字偏高，僅供歷史紀錄重現，不可當成乾淨結果引用。\n")
    else:
        check_label_overlap(train_df, dev_df, context="train vs development holdout")
    multipliers = np.asarray(policy, dtype=float)
    ref = _read_reference(reference_run, spec.display_name)

    # 1) 滾動式交叉驗證：只用較早年份訓練、預測下一年，確保沒有用到未來資訊
    oof = run_temporal_oof(spec, params, strategy, train_df, feature_columns, random_state=RANDOM_STATE,
                           strict=not allow_label_overlap)
    cv_pred = (oof["oof_proba"] * multipliers).argmax(axis=1)
    cv_mean, _, cv_min, _ = fold_metric_summary(oof["y_oof"], cv_pred, oof["fold_ids"])
    n_folds = len(oof["fold_definitions"])
    print(f"[交叉驗證] {n_folds} 個 fold")
    _check("CV 平均 Macro F1", cv_mean, ref.get("cv_macro_f1"))

    # 2) 用全部訓練資料訓練，在 113 年 development holdout 評估（僅報告，不拿來調參）
    x_train, y_train = get_xy(train_df, feature_columns)
    model, pre = fit_candidate(spec, params, strategy, x_train, y_train, feature_columns, random_state=RANDOM_STATE)
    x_dev, y_dev = get_xy(dev_df, feature_columns)
    proba = predict_proba_candidate(model, pre, x_dev)
    pred = (proba * multipliers).argmax(axis=1)
    m = evaluate(y_dev, pred)
    print("\n[113 年 holdout]")
    if "holdout_macro_f1" in ref:
        _check("Macro F1", m["macro_f1"], ref["holdout_macro_f1"])
    else:
        print(f"  Macro F1: {m['macro_f1']:.4f}  （此模型在原實驗落選，沒有存 holdout 成績，這是新數字）")
    print(f"  Balanced accuracy: {m['balanced_accuracy']:.4f}")
    for k, name in enumerate(LEVELS):
        print(f"  {name:10} Recall {m[f'recall_level_{k}']:.4f} | Precision {m[f'precision_level_{k}']:.4f}")

    result = {
        "model": spec.display_name,
        "features": features,
        "imbalance_strategy": strategy,
        "policy": policy,
        "params": params,
        "label_overlap_leakage": allow_label_overlap,
        "cv_folds": n_folds,
        "cv_mean_macro_f1": cv_mean,
        "holdout": {k: float(v) for k, v in m.items()},
        "reference_run": reference_run,
        "reference": ref,
        "ran_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_dir = exp_dir / "結果"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{spec.key}.json"
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n結果已存到 {out_file.relative_to(ROOT)}")
    return result


def run_purged_holdout(*, exp_dir: Path, spec: ModelSpec, params: dict, strategy: str,
                       settings: list[dict], seeds: tuple[int, ...] = (42, 52, 62)) -> dict:
    """乾淨協定的 holdout 評估：每個設定指定「哪張特徵表、用哪些訓練窗」，並自動檢查標籤時間重疊。

    不套 policy（policy 需要 CV 才能選，而兩年標籤沒有乾淨的 CV），一律用原始 argmax。
    每個設定用多個隨機種子重跑，回報平均與標準差，讓讀者判斷差距是否大於雜訊。
    """
    print(f"=== {spec.display_name} | 不平衡處理：{strategy}")
    print(f"    參數：{params}\n")
    out: dict = {"model": spec.display_name, "params": params, "imbalance_strategy": strategy,
                 "seeds": list(seeds), "settings": {}}
    for s in settings:
        df = load_training_table(ROOT / s["features"]).reset_index(drop=True)
        feats = [c for c in FEATURE_COLUMNS if c in df.columns]
        tr, te = df[df["window"].isin(s["train_windows"])], df[df["window"] == "test_y113"]
        check_label_overlap(tr, te, context=s["name"])
        x, y = get_xy(tr, feats)
        xd, yd = get_xy(te, feats)
        rows = []
        for seed in seeds:
            model, pre = fit_candidate(spec, params, strategy, x, y, feats, random_state=seed)
            rows.append(evaluate(yd, predict_proba_candidate(model, pre, xd).argmax(axis=1)))
        agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
        out["settings"][s["name"]] = {"features": s["features"], "train_windows": s["train_windows"],
                                      "train_rows": int(len(tr)), "metrics_mean_std": agg}
        f = agg
        print(f"[{s['name']}] 訓練 {len(tr):,} 列（窗：{', '.join(s['train_windows'])}）")
        print(f"  Macro F1 {f['macro_f1'][0]:.4f} ±{f['macro_f1'][1]:.4f} | 中風險Recall {f['recall_level_1'][0]:.4f} "
              f"| 高風險Recall {f['recall_level_2'][0]:.4f} | 極高風險Recall {f['recall_level_3'][0]:.4f}\n")
    out["ran_at"] = datetime.now().isoformat(timespec="seconds")
    d = exp_dir / "結果"
    d.mkdir(exist_ok=True)
    (d / f"{spec.key}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"結果已存到 {(d / f'{spec.key}.json').relative_to(ROOT)}")
    return out
