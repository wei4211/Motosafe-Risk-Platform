"""特徵組合比較共用工具（不是實驗，不用單獨執行）。實驗6 的每個模型檔都用它。

同一個模型、同一組超參數（沿用實驗3，不為新特徵重調），在四種特徵組合下比較：
  原特徵 ／ +路網位置 ／ +鄰居事故 ／ +兩者
每種組合都做：
  ① 單年標籤的乾淨滾動交叉驗證（CV）——用來判斷新特徵有沒有幫助（不碰 113 年）
  ② 113 年 holdout（單年標籤、兩年標籤各一次；兩年標籤只用不重疊的 train_y111）
全部不套 policy（原始 argmax），3 個隨機種子。程式自動檢查標籤時間重疊。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, check_label_overlap, evaluate, fit_candidate, fold_metric_summary, get_xy, load_training_table, predict_proba_candidate, run_temporal_oof, split_feature_table  # noqa: E402
from ml.risk_model import FEATURE_COLUMNS  # noqa: E402

SEEDS = (42, 52, 62)
CONDITIONS = [  # (代號, 顯示名稱, 檔名後綴)
    ("base", "原特徵", ""),
    ("net", "+路網位置", "_net"),
    ("nbr", "+鄰居事故", "_nbr"),
    ("net_nbr", "+兩者", "_net_nbr"),
]
EB_CONDITIONS = [  # 實驗7：經驗貝氏收縮
    ("base", "原特徵", ""),
    ("eb", "+經驗貝氏收縮", "_eb"),
    ("net", "+路網位置", "_net"),
    ("net_eb", "+路網位置+經驗貝氏", "_net_eb"),
]
POI_CONDITIONS = [  # 實驗10：周邊設施密度（OSM）
    ("base", "原特徵", ""),
    ("poi", "+周邊設施", "_poi"),
    ("net", "+路網位置", "_net"),
    ("net_poi", "+路網位置+周邊設施", "_net_poi"),
]
POP_CONDITIONS = [  # 實驗12：里人口特徵
    ("base", "原特徵", ""),
    ("pop", "+里人口", "_pop"),
    ("net_poi", "+路網+周邊設施", "_net_poi"),
    ("net_poi_pop", "+路網+周邊設施+里人口", "_net_poi_pop"),
]
LABELS = [  # (名稱, 基礎檔名(不含.csv), 訓練窗)
    ("單年標籤", "intersection_features_ml", ["train_y110", "train_y111", "train_y112"]),
    ("兩年標籤（只用不重疊的 train_y111）", "intersection_features_ml_2yr", ["train_y111"]),
]


def _table(stem: str, suffix: str):
    return load_training_table(ROOT / "ml" / "features" / f"{stem}{suffix}.csv").reset_index(drop=True)


def run_feature_comparison(*, exp_dir: Path, spec, params: dict, strategy: str, conditions=None) -> dict:
    conditions = conditions or CONDITIONS
    print(f"=== {spec.display_name} | 不平衡處理：{strategy}\n    參數（沿用實驗3，未重調）：{params}\n")
    out: dict = {"model": spec.display_name, "params": params, "imbalance_strategy": strategy, "seeds": list(SEEDS),
                 "conditions": {}}
    for code, cname, suffix in conditions:
        res: dict = {"display": cname}
        # ① 單年標籤的乾淨滾動 CV
        df = _table("intersection_features_ml", suffix)
        feats = [c for c in FEATURE_COLUMNS if c in df.columns]
        res["n_features"] = len(feats)
        train_df, _ = split_feature_table(df)
        cv = []
        for seed in SEEDS:
            oof = run_temporal_oof(spec, params, strategy, train_df, feats, random_state=seed, strict=True)
            pred = oof["oof_proba"].argmax(axis=1)
            cv.append(fold_metric_summary(oof["y_oof"], pred, oof["fold_ids"])[0])
        res["cv_single_year_macro_f1"] = (float(np.mean(cv)), float(np.std(cv)))
        print(f"[{cname}] 特徵 {len(feats)} 個 | 單年標籤 CV Macro F1 {np.mean(cv):.4f} ±{np.std(cv):.4f}")
        # ② holdout
        res["holdout"] = {}
        for lname, stem, windows in LABELS:
            d = _table(stem, suffix)
            tr, te = d[d["window"].isin(windows)], d[d["window"] == "test_y113"]
            check_label_overlap(tr, te, context=f"{cname}/{lname}")
            x, y = get_xy(tr, feats)
            xd, yd = get_xy(te, feats)
            rows = []
            for seed in SEEDS:
                model, pre = fit_candidate(spec, params, strategy, x, y, feats, random_state=seed)
                rows.append(evaluate(yd, predict_proba_candidate(model, pre, xd).argmax(axis=1)))
            agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
            res["holdout"][lname] = {"train_rows": int(len(tr)), "metrics_mean_std": agg}
            print(f"   {lname}: holdout Macro F1 {agg['macro_f1'][0]:.4f} ±{agg['macro_f1'][1]:.4f} | 中 {agg['recall_level_1'][0]:.4f}"
                  f" 高 {agg['recall_level_2'][0]:.4f} 極高 {agg['recall_level_3'][0]:.4f}")
        out["conditions"][code] = res
        print()
    base_cv = out["conditions"]["base"]["cv_single_year_macro_f1"][0]
    print("--- 相對『原特徵』的變化（Macro F1）---")
    for code, cname, _ in conditions[1:]:
        c = out["conditions"][code]
        parts = [f"CV {c['cv_single_year_macro_f1'][0] - base_cv:+.4f}"]
        for lname, _, _ in LABELS:
            b = out["conditions"]["base"]["holdout"][lname]["metrics_mean_std"]["macro_f1"][0]
            parts.append(f"{lname[:2]}holdout {c['holdout'][lname]['metrics_mean_std']['macro_f1'][0] - b:+.4f}")
        print(f"  {cname:8} " + " | ".join(parts))
    out["ran_at"] = datetime.now().isoformat(timespec="seconds")
    d = exp_dir / "結果"
    d.mkdir(exist_ok=True)
    (d / f"{spec.key}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n結果已存到 {(d / f'{spec.key}.json').relative_to(ROOT)}")
    return out
