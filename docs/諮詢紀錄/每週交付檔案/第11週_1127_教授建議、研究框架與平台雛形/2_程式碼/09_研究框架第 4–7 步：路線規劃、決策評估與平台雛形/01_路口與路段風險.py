"""研究框架第 4 步：路口風險與路段風險整合（Node–Edge Risk Integration）

事故的分配（同一件事故只算一次，不重複）
- 路口：距離真正路口 100 m 內（官方 matched=True）→ 算在路口（沿用既有標籤與模型）
- 路段：距離路口超過 100 m 的機車事故（每年約 1,900–2,260 件，之前沒被使用）→ 配對到 30 m 內最近的路段

A. 路口風險（預測 113 年期望事故數；只用 110–112 年資料訓練，與實驗15–23 相同）
   - XGBoost Poisson＋64 特徵（實驗23 CV 最佳）
   - HGB-Poisson＋44 特徵
   - RF 分類器＋44 特徵：期望事故數 = Σ P(等級k) × 訓練資料中等級k 的平均事故數（老師要求保留的基準版本）
   - 歷史年均事故數（不用模型）
B. 路段風險（每條路段每年的事故數；與路口相同的時間窗）
   - 特徵：歷史年均事故數、長度、道路等級、車道數、單行道、路段周圍 300 m 內歷史機車事故密度
   - 模型：歷史年均（不用模型）、SPF（只用道路屬性的 NB 迴歸，長度取 log 當 offset）、EB（SPF＋歷史加權）、XGBoost Poisson
   - 以 CV（110→111、110+111→112）的 Poisson deviance 選模型，113 年附上

輸出（ml/route/輸出/）
- 路段.csv：路段編號、兩端點、長度、道路等級、車道、單行道、幾何
- 路段事故_逐年.csv、路口風險_113.csv、路段風險_113.csv、評估.json

用法（專案根目錄）：.venv/bin/python ml/route/01_路口與路段風險.py
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_poisson_deviance
from sklearn.neighbors import BallTree, KDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "輸出"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "ml/experiments"))
from _teacher_common import HGB_POISSON, SEEDS, FeaturePreprocessor, load_data, rf3, split  # noqa: E402

LAT0, LON0 = 25.05, 121.55
KX, KY = 111320 * np.cos(np.radians(LAT0)), 110540
XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
CLASS_RANK = {"motorway": 7, "trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3, "unclassified": 2, "residential": 1, "living_street": 0}
WINDOWS = {"train_y110": 110, "train_y111": 111, "train_y112": 112, "test_y113": 113}
EVALS = [("CV 折1（110→111）", ["train_y110"], "train_y111"), ("CV 折2（110+111→112）", ["train_y110", "train_y111"], "train_y112"),
         ("113 年", ["train_y110", "train_y111", "train_y112"], "test_y113")]


def xy(lon, lat):
    return np.column_stack([(np.asarray(lon) - LON0) * KX, (np.asarray(lat) - LAT0) * KY])


def first_class(h: str) -> str:
    m = re.findall(r"[a-z_]+", str(h))
    return m[0] if m else "unclassified"


# ---------------- 路段 ----------------
roads = pd.read_csv(ROOT / "data/osm_roads.csv", low_memory=False)
roads["a"], roads["b"] = roads[["u", "v"]].min(axis=1), roads[["u", "v"]].max(axis=1)
roads["len_r"] = roads["length"].round(1)
seg = roads.drop_duplicates(["a", "b", "len_r"]).reset_index(drop=True)
seg["seg_id"] = np.arange(len(seg))
seg["hw"] = seg["highway"].map(first_class)
seg["hw_base"] = seg["hw"].str.replace("_link", "", regex=False)
seg["class_rank"] = seg["hw_base"].map(CLASS_RANK).fillna(1)
seg["lanes_n"] = pd.to_numeric(seg["lanes"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
seg["oneway_b"] = seg["oneway"].astype(str).eq("True").astype(int)
seg_key = roads.merge(seg[["a", "b", "len_r", "seg_id"]], on=["a", "b", "len_r"], how="left")[["u", "v", "key", "seg_id"]]
seg_key.to_csv(OUT / "有向邊_對應路段.csv", index=False)

pts, owner = [], []
for i, g in enumerate(seg["geometry"].astype(str)):
    c = np.array([[float(a), float(b)] for a, b in re.findall(r"([\d.]+) ([\d.]+)", g)])
    p = xy(c[:, 0], c[:, 1])
    for s, e in zip(p[:-1], p[1:]):
        k = max(int(np.ceil(np.linalg.norm(e - s) / 5)), 1)
        t = np.linspace(0, 1, k + 1)[:, None]
        pts.append(s + t * (e - s)); owner.append(np.full(k + 1, i))
pts, owner = np.vstack(pts), np.concatenate(owner)
seg_tree = KDTree(pts)
seg[["seg_id", "u", "v", "length", "hw", "class_rank", "lanes_n", "oneway_b", "name", "geometry"]].to_csv(OUT / "路段.csv", index=False)
print(f"路段 {len(seg):,}（有向邊 {len(roads):,}），取樣點 {len(pts):,}")

# ---------------- 事故 → 路段 ----------------
acc = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False).drop_duplicates("accident_id")
acc = acc.dropna(subset=["座標-X", "座標-Y"])
acc["year"] = acc["發生年度"].astype(int)
far = acc[acc["matched"].astype(str) != "True"].copy()
d, j = seg_tree.query(xy(far["座標-X"], far["座標-Y"]), k=1)
far["seg_id"], far["seg_dist"] = owner[j.ravel()], d.ravel()
assign = far[far["seg_dist"] <= 30]
stat = {int(y): {"路口100m外事故": int((far["year"] == y).sum()), "配對到30m內路段": int((assign["year"] == y).sum())} for y in range(109, 114)}
print("路段事故配對：", stat)
edge_year = assign.groupby(["year", "seg_id"]).size().rename("n").reset_index()
edge_year.to_csv(OUT / "路段事故_逐年.csv", index=False)
EY = edge_year.set_index(["year", "seg_id"])["n"]

# 路段周圍事故密度（所有機車事故，含路口）
all_xy = xy(acc["座標-X"], acc["座標-Y"])
mid = seg["geometry"].astype(str).map(lambda g: np.array([[float(a), float(b)] for a, b in re.findall(r"([\d.]+) ([\d.]+)", g)]).mean(0))
mid_xy = xy(np.stack(mid)[:, 0], np.stack(mid)[:, 1])


def edge_table() -> pd.DataFrame:
    rows = []
    ids = seg["seg_id"].to_numpy()
    for w, L in WINDOWS.items():
        yrs = [y for y in range(L - 3, L) if y >= 109]
        K = sum(EY.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), y), ids])).fillna(0).to_numpy() for y in yrs)
        dens = KDTree(all_xy[acc["year"].isin(yrs).to_numpy()]).query_radius(mid_xy, r=300, count_only=True) / len(yrs)
        rows.append(pd.DataFrame({"seg_id": ids, "window": w, "T": len(yrs), "K": K, "hist_rate": K / len(yrs), "dens300": dens,
                                  "log_len": np.log(seg["length"].clip(lower=5)), "class_rank": seg["class_rank"],
                                  "lanes_n": seg["lanes_n"], "oneway_b": seg["oneway_b"],
                                  "n": EY.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), L), ids])).fillna(0).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


E = edge_table()
EF = ["hist_rate", "dens300", "log_len", "class_rank", "lanes_n", "oneway_b"]


def top10_share(score, n):
    k = int(round(0.1 * len(score)))
    return float(n[np.argsort(-score, kind="stable")[:k]].sum() / max(n.sum(), 1))


def ev_metrics(n, mu):
    return {"deviance": float(mean_poisson_deviance(n, np.clip(mu, 1e-6, None))), "top10%路段涵蓋事故": top10_share(mu, n)}


def nb_alpha(y, mu):
    from scipy.optimize import minimize_scalar
    from scipy.special import gammaln
    def nll(la):
        a = np.exp(la); r = 1 / a
        return -np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    return float(np.exp(minimize_scalar(nll, bounds=(-8, 4), method="bounded").x))


edge_eval, edge_pred_113 = {}, None
for ename, trw, evw in EVALS:
    tr, ev = E[E["window"].isin(trw)], E[E["window"] == evw]
    n_tr, n_ev = tr["n"].to_numpy(float), ev["n"].to_numpy(float)
    out = {"歷史年均（不用模型）": ev_metrics(n_ev, ev["hist_rate"].to_numpy())}
    Xs = lambda d: sm.add_constant(pd.get_dummies(d["class_rank"].astype(int).astype(str), prefix="c", drop_first=False, dtype=float)
                                   .reindex(columns=[f"c_{k}" for k in range(8)], fill_value=0.0)
                                   .assign(lanes=d["lanes_n"].fillna(tr["lanes_n"].median()).to_numpy(), oneway=d["oneway_b"].to_numpy()).iloc[:, 1:],
                                   has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spf = sm.GLM(n_tr, Xs(tr), family=sm.families.Poisson(), offset=tr["log_len"].to_numpy()).fit()
    mu_spf_tr, mu_spf = spf.predict(Xs(tr), offset=tr["log_len"].to_numpy()), spf.predict(Xs(ev), offset=ev["log_len"].to_numpy())
    a = nb_alpha(n_tr, np.clip(mu_spf_tr, 1e-6, None))
    w = 1 / (1 + a * ev["T"].to_numpy() * mu_spf)
    eb = w * mu_spf + (1 - w) * ev["hist_rate"].to_numpy()
    out["SPF（只用道路屬性）"] = ev_metrics(n_ev, mu_spf)
    out["EB（SPF＋歷史）"] = {**ev_metrics(n_ev, eb), "alpha": a}
    p = FeaturePreprocessor(EF, EF, []).fit(tr[EF].astype(float))
    xg = [xgb.XGBRegressor(random_state=s, **XGB).fit(p.transform(tr[EF].astype(float)), n_tr).predict(p.transform(ev[EF].astype(float))) for s in SEEDS]
    mu_x = np.mean(xg, axis=0).astype(float)
    out["XGBoost Poisson"] = ev_metrics(n_ev, mu_x)
    out["實際事故數"] = int(n_ev.sum())
    edge_eval[ename] = out
    print(ename, {k: (round(v["deviance"], 4), round(v["top10%路段涵蓋事故"], 3)) for k, v in out.items() if isinstance(v, dict)})
    if evw == "test_y113":
        edge_pred_113 = pd.DataFrame({"seg_id": ev["seg_id"].to_numpy(), "n_113": n_ev, "歷史年均": ev["hist_rate"].to_numpy(),
                                      "EB": eb, "XGB": mu_x})
cv_dev = {k: np.mean([edge_eval[e][k]["deviance"] for e, _, _ in EVALS[:2]]) for k in edge_eval["113 年"] if isinstance(edge_eval["113 年"][k], dict)}
best_edge = min(cv_dev, key=cv_dev.get)
print("路段：CV deviance", {k: round(v, 4) for k, v in cv_dev.items()}, "→ 選", best_edge)
edge_pred_113["選定"] = edge_pred_113[{"EB（SPF＋歷史）": "EB", "XGBoost Poisson": "XGB", "歷史年均（不用模型）": "歷史年均"}.get(best_edge, "EB")]
edge_pred_113.to_csv(OUT / "路段風險_113.csv", index=False)

# ---------------- 路口風險（113 年預測） ----------------
df, FEATS, CONT, CAT = load_data()
xp = pd.read_csv(ROOT / "ml/features/exposure_proxy_features.csv")
ad = pd.read_csv(ROOT / "ml/features/accident_detail_features.csv")
XP = ["xp_all_rate", "xp_car_rate", "xp_large_rate", "xp_ped_rate", "xp_bike_rate"]
ABC = ["rc_last6m_count", "rc_last3m_count", "rc_last6m_share", "dt_inside_share", "dt_core20_rate", "dt_mean_dist", "dt_multi_moto_share",
       "dt_type17_share", "dt_type16_share", "dt_type12_share", "dt_type13_share", "dt_type15_share", "sp_r150_rate", "sp_r300_rate", "sp_r300_minus_own"]
df = df.merge(xp[["osmid", "window"] + XP], on=["osmid", "window"]).merge(ad[["osmid", "window"] + ABC], on=["osmid", "window"])
F64 = FEATS + XP + ABC
tr, te = split(df, ["train_y110", "train_y111", "train_y112"], "test_y113")
node = pd.DataFrame({"osmid": te["osmid"].to_numpy(), "n_113": te["n_acc"].to_numpy(), "level_113": te["risk_level"].to_numpy(),
                     "歷史年均": te["hist_acc_rate_per_year"].to_numpy()})
p64 = FeaturePreprocessor(F64, CONT + XP + ABC, CAT).fit(tr[F64].astype(float))
node["XGB64"] = np.mean([xgb.XGBRegressor(random_state=s, **XGB).fit(p64.transform(tr[F64].astype(float)), tr["n_acc"]).predict(p64.transform(te[F64].astype(float))) for s in SEEDS], axis=0)
p44 = FeaturePreprocessor(FEATS, CONT, CAT).fit(tr[FEATS].astype(float))
node["HGB44"] = np.mean([HistGradientBoostingRegressor(random_state=s, **HGB_POISSON).fit(p44.transform(tr[FEATS].astype(float)), tr["n_acc"]).predict(p44.transform(te[FEATS].astype(float))) for s in SEEDS], axis=0)
cls_mean = tr.groupby("risk_level")["n_acc"].mean().reindex(range(4)).to_numpy()
pr = np.mean([RandomForestClassifier(n_estimators=rf3.PARAMS["n_estimators"], max_depth=rf3.PARAMS["max_depth"], min_samples_leaf=rf3.PARAMS["min_samples_leaf"],
                                     min_samples_split=rf3.PARAMS["min_samples_split"], max_features=rf3.PARAMS["max_features"], class_weight="balanced",
                                     random_state=s, n_jobs=-1).fit(p44.transform(tr[FEATS].astype(float)), tr["risk_level"]).predict_proba(p44.transform(te[FEATS].astype(float))) for s in SEEDS], axis=0)
node["RF44"] = pr @ cls_mean
node["RF44_level"] = pr.argmax(1)
node_eval = {k: ev_metrics(node["n_113"].to_numpy(float), node[k].to_numpy()) for k in ["歷史年均", "HGB44", "XGB64", "RF44"]}
print("路口 113：", {k: (round(v["deviance"], 4), round(v["top10%路段涵蓋事故"], 3)) for k, v in node_eval.items()})
node.to_csv(OUT / "路口風險_113.csv", index=False)

(OUT / "評估.json").write_text(json.dumps({"路段事故配對": stat, "路段模型評估": edge_eval, "路段 CV deviance": cv_dev, "路段選定模型": best_edge,
                                          "路口 113 評估（top10 欄位＝前10%路口涵蓋事故）": node_eval, "RF 各等級平均事故數": cls_mean.tolist()},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
print("輸出到", OUT)
