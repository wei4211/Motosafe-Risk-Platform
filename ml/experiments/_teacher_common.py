"""老師建議系列（實驗15 之後）共用：資料、評估折、分級方法、新評估指標。

- 特徵：路網＋周邊設施（44 個，intersection_features_ml_net_poi.csv）
- 標籤：固定事故數分級（實驗14）：0 件低、1 件中、2–3 件高、有死亡或 ≥4 件極高
- 評估：交叉驗證兩折為主（110→111、110+111→112），113 年附上
- 新指標（老師建議六）：誤判成本（老師建議三的懲罰表）、平均等級誤差、極高風險被低估率、
  極高風險嚴重低估率、Top-K Recall、前 10% 路口事故涵蓋率、Spearman
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, mean_poisson_deviance, recall_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from ml.risk_model import (CATEGORICAL_FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS, FEATURE_COLUMNS,  # noqa: E402
                           FeaturePreprocessor, check_label_overlap, load_training_table)

_s = importlib.util.spec_from_file_location("rf3", HERE / "實驗3_兩年標籤_無洩漏評估_vs單年標籤" / "random_forest.py")
rf3 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rf3)

SEEDS = (42, 52, 62)
HGB_POISSON = dict(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
HGB_CLF = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
EVALS = [("CV 折1（110→111）", ["train_y110"], "train_y111"),
         ("CV 折2（110+111→112）", ["train_y110", "train_y111"], "train_y112"),
         ("113 年", ["train_y110", "train_y111", "train_y112"], "test_y113")]
CV_NAMES = [e[0] for e in EVALS[:2]]

# 老師建議三的誤判懲罰表：列＝真實等級（低、中、高、極高），欄＝預測等級。低估比高估罰得重。
COST = np.array([[0, 1, 2, 3],
                 [2, 0, 1, 2],
                 [5, 3, 0, 1],
                 [10, 6, 3, 0]], dtype=float)

acc = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False,
                  usecols=["發生年度", "accident_id", "nearest_osmid", "matched", "是否死亡事故"])
acc = acc[acc["matched"] == True]  # noqa: E712
STAT = acc.groupby(["發生年度", "nearest_osmid"]).agg(n=("accident_id", "nunique"), dead=("是否死亡事故", "sum"))


def year_stat(year: int, osmids: pd.Series) -> pd.DataFrame:
    return STAT.loc[year].reindex(osmids.to_numpy()).fillna(0)


def fixed_level(year: int, osmids: pd.Series) -> np.ndarray:
    s = year_stat(year, osmids)
    n, dead = s["n"].to_numpy(), s["dead"].to_numpy()
    return np.select([n == 0, (dead > 0) | (n >= 4), n == 1], [0, 3, 1], 2)


def load_data():
    """回傳 (df, FEATS, CONT, CAT)。df 已換成固定事故數分級，並加上 n_acc（標籤年事故數）、dead（標籤年有無死亡）、n_prev。"""
    df = load_training_table(ROOT / "ml/features/intersection_features_ml_net_poi.csv").reset_index(drop=True)
    orig_test = df[df["window"] == "test_y113"].copy()
    for _, g in df.groupby("window"):
        y = int(g["label_year"].iloc[0])
        st = year_stat(y, g["osmid"])
        df.loc[g.index, "risk_level"] = fixed_level(y, g["osmid"])
        df.loc[g.index, "hist_recent_risk_level"] = fixed_level(y - 1, g["osmid"])
        df.loc[g.index, "n_acc"] = st["n"].to_numpy()
        df.loc[g.index, "dead"] = (st["dead"].to_numpy() > 0).astype(int)
        df.loc[g.index, "n_prev"] = year_stat(y - 1, g["osmid"])["n"].to_numpy()
    df["risk_level"] = df["risk_level"].astype(int)
    assert df.loc[df["window"] == "test_y113", orig_test.columns].equals(orig_test), "113 年資料不應改變"
    assert ((df["n_acc"] == 0) == (df["risk_level"] == 0)).all()
    feats = [c for c in FEATURE_COLUMNS if c in df.columns]
    assert len(feats) == 44
    cont = [c for c in CONTINUOUS_FEATURE_COLUMNS if c in feats]
    cat = [c for c in CATEGORICAL_FEATURE_COLUMNS if c in feats]
    return df, feats, cont, cat


def split(df, trw, evw):
    tr, ev = df[df["window"].isin(trw)], df[df["window"] == evw]
    check_label_overlap(tr, ev, context=f"{trw}->{evw}")
    return tr, ev


def train_props(tr) -> np.ndarray:
    return np.bincount(tr["risk_level"], minlength=4) / len(tr)


def prop_cut(score: np.ndarray, props) -> np.ndarray:
    """依分數排名、照訓練資料各級比例切四級（同實驗11/14）。"""
    rank = score.argsort(kind="stable").argsort(kind="stable") / len(score)
    c = np.cumsum(props)
    return np.select([rank < c[0], rank < c[1], rank < c[2]], [0, 1, 2], 3)


def min_cost_pred(proba: np.ndarray) -> np.ndarray:
    """給定四級機率，選「期望誤判成本」最小的等級。"""
    return (proba @ COST).argmin(axis=1)


def metrics(y, n, pred, score=None, mu=None) -> dict:
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    r = {"macro_f1": float(f1_score(y, pred, average="macro")),
         **{f"recall_{k}": float(v) for k, v in enumerate(recall_score(y, pred, average=None, labels=[0, 1, 2, 3]))},
         "誤判成本": float(COST[y, pred].mean()),
         "平均等級誤差": float(np.abs(y - pred).mean()),
         "極高被低估率": float((pred[y == 3] < 3).mean()),
         "極高嚴重低估率": float((pred[y == 3] <= 1).mean()),
         "預測極高比例": float((pred == 3).mean())}
    if score is not None:
        score = np.asarray(score, float)
        order = np.argsort(-score, kind="stable")
        for pct in (10, 20):
            top = order[: int(round(pct / 100 * len(score)))]
            r[f"Top{pct}%_極高Recall"] = float((y[top] == 3).sum() / (y == 3).sum())
        r["Top10%_事故涵蓋率"] = float(n[order[: int(round(0.1 * len(score)))]].sum() / n.sum())
        r["spearman"] = float(spearmanr(score, n).statistic)
    if mu is not None:
        r["poisson_deviance"] = float(mean_poisson_deviance(n, np.clip(mu, 1e-6, None)))
    return r


def agg(rows: list[dict]) -> dict:
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}


def mean_of(v):
    return v[0] if isinstance(v, list) else v


def add_cv_average(results: dict) -> dict:
    """在 results 加上「CV 兩折平均」：對每個方法的每個數值指標取兩折平均。"""
    a, b = results[CV_NAMES[0]], results[CV_NAMES[1]]
    cv = {}
    for k, va in a.items():
        if isinstance(va, dict) and "macro_f1" in va and isinstance(b.get(k), dict):
            cv[k] = {m: float((mean_of(va[m]) + mean_of(b[k][m])) / 2) for m in va if m in b[k] and not isinstance(mean_of(va[m]), (str, bool))}
    results["CV 兩折平均"] = cv
    return cv


SHOW = ["macro_f1", "recall_3", "誤判成本", "極高被低估率", "Top10%_極高Recall", "poisson_deviance"]


def print_table(title: str, block: dict):
    print(f"\n== {title}")
    for k, v in block.items():
        if isinstance(v, dict) and "macro_f1" in v:
            print(f"  {k:34} " + " ".join(f"{m} {mean_of(v[m]):.4f}" for m in SHOW if m in v))
