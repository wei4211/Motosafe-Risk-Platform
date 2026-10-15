"""GNN 調參共用工具（不是實驗）。只用「單年標籤」的乾淨滾動交叉驗證選參數，絕不碰 113 年 holdout。

折 1：用 train_y110 訓練 → 評估 train_y111（110 年標籤 ≤ 111 年窗的最後特徵年 110 ✓）
折 2：用 train_y110+train_y111 訓練 → 評估 train_y112（標籤 ≤111 ≤ 特徵年 111 ✓）
分數 = 兩折 × 3 個種子 的 Macro F1 平均。MLP 與 GraphSAGE 用同一份格子、同樣的預算，才公平。
"""
from __future__ import annotations
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gnn_common as G
from _common import ROOT, evaluate

FEATURES = "ml/features/intersection_features_ml.csv"
FOLDS = [dict(name="折1", train_windows=["train_y110"], eval_window="train_y111"),
         dict(name="折2", train_windows=["train_y110", "train_y111"], eval_window="train_y112")]
SEEDS = (42, 52, 62)
_cache: dict = {}


def _fold(f):
    if f["name"] not in _cache:
        _cache[f["name"]] = G.prepare_setting(dict(name=f["name"], features=FEATURES, **{k: f[k] for k in ("train_windows", "eval_window")}))
    return _cache[f["name"]]


def cv_score(kind: str, hp: dict) -> tuple[float, float]:
    hp = {**G.HYPERPARAMS, **hp}
    scores = []
    for f in FOLDS:
        d = _fold(f)
        adj = G.make_adj(kind, d["n"], d["rows"], d["cols"])
        for seed in SEEDS:
            pred = G.train_predict(kind, adj, d["train_windows"], d["x_te"], seed, hp)
            scores.append(evaluate(d["y_te"].numpy(), pred)["macro_f1"])
    return float(np.mean(scores)), float(np.std(scores))


def run_grid(*, exp_dir: Path, key: str, title: str, base: dict, grid: list[dict]) -> list[dict]:
    print(f"=== {title}\n    其他參數固定為：{ {**G.HYPERPARAMS, **base} }\n    評估方式：單年標籤乾淨滾動CV（2折×3種子），未使用 113 年 holdout\n")
    rows = []
    for g in grid:
        r = {"params": g}
        for kind in ("mlp", "sage"):
            m, s = cv_score(kind, {**base, **g})
            r[kind] = {"cv_macro_f1": m, "std": s}
        rows.append(r)
        print(f"  {str(g):48} MLP {r['mlp']['cv_macro_f1']:.4f}   GraphSAGE {r['sage']['cv_macro_f1']:.4f}   (GraphSAGE−MLP {r['sage']['cv_macro_f1']-r['mlp']['cv_macro_f1']:+.4f})")
    for kind in ("mlp", "sage"):
        b = max(rows, key=lambda r: r[kind]["cv_macro_f1"])
        print(f"\n  {kind} 最佳：{b['params']}  CV Macro F1 {b[kind]['cv_macro_f1']:.4f}")
    d = exp_dir / "結果"; d.mkdir(exist_ok=True)
    (d / f"{key}.json").write_text(json.dumps({"title": title, "base": base, "ran_at": datetime.now().isoformat(timespec="seconds"), "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows
