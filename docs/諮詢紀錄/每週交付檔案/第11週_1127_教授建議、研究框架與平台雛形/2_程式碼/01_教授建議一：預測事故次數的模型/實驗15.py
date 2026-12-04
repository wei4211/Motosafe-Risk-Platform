"""實驗15：事故次數預測模型比較（老師建議一）

老師建議：事故次數是計數資料，先預測下一年度的期望事故次數，再轉成連續風險分數與風險等級。
可考慮 Poisson Regression、Negative Binomial Regression、XGBoost Poisson。

比較的模型（全部先預測「下一年事故次數」，再依期望次數排序、照訓練資料各級比例切成四級）
- GLM Poisson（statsmodels，線性）
- GLM Negative Binomial（statsmodels NB2，線性；允許變異數大於平均數）
- HGB-Poisson（實驗11 參數，非線性）
- XGBoost Poisson（objective=count:poisson，參數事先固定、不調）
- 對照：Random Forest 分類器（實驗0 參數）argmax、期望等級＋照比例切（老師說要保留的基準版本）
- 對照：直接用「前一年事故數」排序（不用模型）

設定
- 特徵：路網＋周邊設施（44 個，intersection_features_ml_net_poi.csv）
- 標籤：固定事故數分級（實驗14 已採用）：0 件低、1 件中、2–3 件高、死亡或 ≥4 件極高
- 評估以交叉驗證為主（老師提醒 113 年已被多次檢視）：折1 110→111、折2 110+111→112；113 年只附上
- 指標：Macro F1、極高風險 Recall、Poisson deviance（次數預測準不準，越小越好）、
  「風險最高的 10% 路口涵蓋多少比例的事故」（排序能力）
- 樹模型 3 個種子平均；GLM 無隨機性

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗15_事故次數預測模型比較_老師建議一/實驗15.py"
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.linalg import qr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import f1_score, mean_poisson_deviance, recall_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from ml.risk_model import (CATEGORICAL_FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS, FEATURE_COLUMNS,  # noqa: E402
                           FeaturePreprocessor, check_label_overlap, load_training_table)
from ml.train_models import fit_candidate, predict_proba_candidate  # noqa: E402

_s = importlib.util.spec_from_file_location("rf3", HERE.parent / "實驗3_兩年標籤_無洩漏評估_vs單年標籤" / "random_forest.py")
rf3 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rf3)

SEEDS = (42, 52, 62)
HGB = dict(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
EVALS = [("CV 折1（110→111）", ["train_y110"], "train_y111"),
         ("CV 折2（110+111→112）", ["train_y110", "train_y111"], "train_y112"),
         ("113 年", ["train_y110", "train_y111", "train_y112"], "test_y113")]

acc = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False,
                  usecols=["發生年度", "accident_id", "nearest_osmid", "matched", "是否死亡事故"])
acc = acc[acc["matched"] == True]  # noqa: E712
STAT = acc.groupby(["發生年度", "nearest_osmid"]).agg(n=("accident_id", "nunique"), dead=("是否死亡事故", "sum"))


def year_stat(year, osmids):
    return STAT.loc[year].reindex(osmids.to_numpy()).fillna(0)


def fixed_level(year, osmids):
    s = year_stat(year, osmids)
    n, dead = s["n"].to_numpy(), s["dead"].to_numpy()
    return np.select([n == 0, (dead > 0) | (n >= 4), n == 1], [0, 3, 1], 2)


# ---------- 資料：固定事故數分級（同實驗14） ----------
df = load_training_table(ROOT / "ml/features/intersection_features_ml_net_poi.csv").reset_index(drop=True)
orig_test = df[df["window"] == "test_y113"].copy()
for w, g in df.groupby("window"):
    y = int(g["label_year"].iloc[0])
    df.loc[g.index, "risk_level"] = fixed_level(y, g["osmid"])
    df.loc[g.index, "hist_recent_risk_level"] = fixed_level(y - 1, g["osmid"])
    df.loc[g.index, "n_acc"] = year_stat(y, g["osmid"])["n"].to_numpy()
    df.loc[g.index, "n_prev"] = year_stat(y - 1, g["osmid"])["n"].to_numpy()
df["risk_level"] = df["risk_level"].astype(int)
assert df.loc[df["window"] == "test_y113", orig_test.columns].equals(orig_test), "113 年資料不應改變"
assert ((df["n_acc"] == 0) == (df["risk_level"] == 0)).all()
FEATS = [c for c in FEATURE_COLUMNS if c in df.columns]
CONT = [c for c in CONTINUOUS_FEATURE_COLUMNS if c in FEATS]
CAT = [c for c in CATEGORICAL_FEATURE_COLUMNS if c in FEATS]
assert len(FEATS) == 44


def prop_cut(score, props):
    rank = score.argsort(kind="stable").argsort(kind="stable") / len(score)
    c = np.cumsum(props)
    return np.select([rank < c[0], rank < c[1], rank < c[2]], [0, 1, 2], 3)


def top10_share(score, n):
    k = int(round(0.10 * len(score)))
    idx = np.argsort(-score, kind="stable")[:k]
    return float(n[idx].sum() / n.sum())


def metrics(y, n, pred, score=None, mu=None):
    r = {"macro_f1": float(f1_score(y, pred, average="macro")),
         **{f"recall_{k}": float(v) for k, v in enumerate(recall_score(y, pred, average=None, labels=[0, 1, 2, 3]))}}
    if score is not None:
        r["top10_事故涵蓋率"] = top10_share(score, n)
    if mu is not None:
        r["poisson_deviance"] = float(mean_poisson_deviance(n, np.clip(mu, 1e-6, None)))
    return r


def glm_design(p, x, levels):
    """GLM 用：連續特徵標準化；類別特徵 one-hot（drop first）；加截距。"""
    z = pd.DataFrame(p.transform(x), columns=FEATS, index=x.index)
    parts = [z[CONT]]
    for c in CAT:
        d = pd.get_dummies(pd.Categorical(z[c].astype(int), categories=levels[c]), prefix=c, drop_first=True, dtype=float)
        d.index = z.index
        parts.append(d)
    return sm.add_constant(pd.concat(parts, axis=1), has_constant="add")


def independent_columns(X: pd.DataFrame, tol: float = 1e-8) -> list[str]:
    """用 pivoted QR 找出線性獨立的欄位（GLM 需要；樹模型不受影響、仍用全部 44 個特徵）。"""
    v = X.to_numpy(float)
    v = v / np.where(np.linalg.norm(v, axis=0) > 0, np.linalg.norm(v, axis=0), 1)
    _, r, piv = qr(v, mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(r)) > tol * np.abs(r[0, 0])).sum())
    chosen = set(piv[:rank])
    return [c for i, c in enumerate(X.columns) if i in chosen]


def agg(rows):
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}


results = {"protocol": {"features": "路網＋周邊設施（44）", "label": "固定事故數分級", "seeds": list(SEEDS),
                        "hgb": HGB, "xgb": XGB, "cut": "照訓練資料各級比例切"}}
for ename, trw, evw in EVALS:
    tr, ev = df[df["window"].isin(trw)], df[df["window"] == evw]
    check_label_overlap(tr, ev, context=f"{trw}->{evw}")
    props = np.bincount(tr["risk_level"], minlength=4) / len(tr)
    y, n = ev["risk_level"].to_numpy(int), ev["n_acc"].to_numpy(float)
    n_tr = tr["n_acc"].to_numpy(float)
    p = FeaturePreprocessor(FEATS, CONT, CAT).fit(tr[FEATS].astype(float))
    x_tr, x_ev = p.transform(tr[FEATS].astype(float)), p.transform(ev[FEATS].astype(float))
    out = {"訓練比例": [float(v) for v in props],
           "訓練資料 事故數 平均／變異數": [float(n_tr.mean()), float(n_tr.var())]}

    # 不用模型：前一年事故數（同分時以 osmid 順序，排名用 stable）
    s = ev["n_prev"].to_numpy(float)
    out["前一年事故數（不用模型）"] = metrics(y, n, prop_cut(s, props), score=s)

    # GLM
    levels = {c: sorted(df.loc[df["window"].isin(trw), c].dropna().round().astype(int).unique()) for c in CAT}
    Xg_tr, Xg_ev = glm_design(p, tr[FEATS].astype(float), levels), glm_design(p, ev[FEATS].astype(float), levels)
    keep = independent_columns(Xg_tr)
    out["GLM 因共線剔除的欄位"] = [c for c in Xg_tr.columns if c not in keep]
    Xg_tr, Xg_ev = Xg_tr[keep], Xg_ev[keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pois = sm.Poisson(n_tr, Xg_tr).fit(method="newton", maxiter=200, disp=0)
        nb = sm.NegativeBinomial(n_tr, Xg_tr, loglike_method="nb2").fit(method="bfgs", maxiter=2000, disp=0)
    for name, m in [("GLM Poisson", pois), ("GLM Negative Binomial", nb)]:
        mu = np.asarray(m.predict(Xg_ev))
        out[name] = metrics(y, n, prop_cut(mu, props), score=mu, mu=mu)
        out[name]["converged"] = bool(m.mle_retvals.get("converged", False))
        out[name]["AIC"] = float(m.aic)
    out["GLM Negative Binomial"]["alpha（過度離散參數）"] = float(nb.params.iloc[-1])

    rows = {"HGB-Poisson": [], "XGBoost Poisson": [], "RF 分類器 argmax": [], "RF 分類器 期望等級＋照比例切": []}
    for sd in SEEDS:
        mu = HistGradientBoostingRegressor(random_state=sd, **HGB).fit(x_tr, n_tr).predict(x_ev)
        rows["HGB-Poisson"].append(metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))
        mu = xgb.XGBRegressor(random_state=sd, **XGB).fit(x_tr, n_tr).predict(x_ev).astype(float)
        rows["XGBoost Poisson"].append(metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))
        model, pre = fit_candidate(rf3.SPEC, rf3.PARAMS, rf3.IMBALANCE_STRATEGY, tr[FEATS].astype(float), tr["risk_level"].to_numpy(int), FEATS, random_state=sd)
        pr = predict_proba_candidate(model, pre, ev[FEATS].astype(float))
        e = pr @ np.arange(4)
        rows["RF 分類器 argmax"].append(metrics(y, n, pr.argmax(axis=1), score=e))
        rows["RF 分類器 期望等級＋照比例切"].append(metrics(y, n, prop_cut(e, props), score=e))
    for k, v in rows.items():
        out[k] = agg(v)
    results[ename] = out
    print("  GLM 剔除欄位：", out["GLM 因共線剔除的欄位"])
    print(f"\n== {ename}  訓練事故數 平均 {n_tr.mean():.3f} 變異數 {n_tr.var():.3f}；NB alpha {out['GLM Negative Binomial']['alpha（過度離散參數）']:.3f}")
    for k, v in out.items():
        if isinstance(v, dict) and "macro_f1" in v:
            g = (lambda key: v[key][0] if isinstance(v[key], list) else v[key])
            dev = f" dev {g('poisson_deviance'):.4f}" if "poisson_deviance" in v else ""
            print(f"  {k:28} F1 {g('macro_f1'):.4f} 極高R {g('recall_3'):.3f} top10 {g('top10_事故涵蓋率'):.3f}{dev}")

# CV 兩折平均
cv = {}
for k in results["113 年"]:
    a, b = results["CV 折1（110→111）"].get(k), results["CV 折2（110+111→112）"].get(k)
    if isinstance(a, dict) and "macro_f1" in a:
        g = (lambda d, key: d[key][0] if isinstance(d[key], list) else d[key])
        cv[k] = {m: float((g(a, m) + g(b, m)) / 2) for m in ["macro_f1", "recall_3", "top10_事故涵蓋率"] + (["poisson_deviance"] if "poisson_deviance" in a else [])}
results["CV 兩折平均"] = cv
print("\n== CV 兩折平均")
for k, v in cv.items():
    print(f"  {k:28} F1 {v['macro_f1']:.4f} 極高R {v['recall_3']:.3f} top10 {v['top10_事故涵蓋率']:.3f}" + (f" dev {v['poisson_deviance']:.4f}" if "poisson_deviance" in v else ""))

results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗15結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", (HERE / "結果" / "實驗15結果.json").relative_to(ROOT))
