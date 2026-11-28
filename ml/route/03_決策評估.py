"""研究框架第 6 步：決策層面的評估（Decision-level Evaluation）

問題：用模型預測的風險規劃路線，騎士「實際」會少經過多少事故？要多花多少時間？
- 風險只用 110–112 年資料預測（模型沒看過 113 年）；用 113 年的實際事故評估 → 是對「未來」的檢驗
- 隨機 500 組起訖點（真實路網節點，直線距離 2–8 km，固定亂數種子 0）
- 每組起訖點、每種風險來源、每個 λ 各規劃一條路線，與「最快路線（λ=0）」比較：
    多花時間 % ＝ 路線時間 ÷ 最快路線時間 − 1
    實際事故減少 % ＝ 1 − 路線沿途 113 年實際事故數 ÷ 最快路線沿途 113 年實際事故數
風險來源（路口＋路段）
- XGB64：路口 XGBoost Poisson＋64 特徵；路段 XGBoost Poisson（目前最佳）
- HGB44：路口 HGB-Poisson＋44 特徵；路段同上
- RF44（基準版本）：路口 RF 分類器的期望事故數；路段同上
- 歷史年均：路口、路段都用過去年均事故數（不用模型）
- 113 實際（理想上限）：直接拿 113 年實際事故當風險（現實中不可能，只當天花板參考）
泛化能力：依起訖距離（2–4、4–6、6–8 km）與區域（起點在北半部／南半部）分組；λ=30 時用 bootstrap 算 95% 信賴區間。

用法（專案根目錄）：.venv/bin/python ml/route/03_決策評估.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from route_core import EARTH_R, RoadNetwork  # noqa: E402

OUT = HERE / "輸出"
LAMS = [0, 5, 10, 20, 30, 60, 120]
node = pd.read_csv(OUT / "路口風險_113.csv").set_index("osmid")
seg = pd.read_csv(OUT / "路段風險_113.csv").set_index("seg_id")
SOURCES = {"XGB64": (node["XGB64"], seg["XGB"]), "HGB44": (node["HGB44"], seg["XGB"]), "RF44（基準）": (node["RF44"], seg["XGB"]),
           "歷史年均": (node["歷史年均"], seg["歷史年均"]), "113 實際（理想上限）": (node["n_113"], seg["n_113"])}

net = RoadNetwork(*SOURCES["XGB64"], node["n_113"], seg["n_113"])
rng = np.random.default_rng(0)
coords = net.nodes.loc[net.keep_nodes, ["y", "x"]].to_numpy()
pairs = []
while len(pairs) < 500:
    a, b = rng.integers(len(coords), size=2)
    la1, lo1, la2, lo2 = np.radians([*coords[a], *coords[b]])
    dist = 2 * EARTH_R * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
    if 2000 <= dist <= 8000:
        pairs.append((tuple(coords[a]), tuple(coords[b]), dist))
lat_med = np.median([p[0][0] for p in pairs])

rows = []
for sname, (nr, sr) in SOURCES.items():
    net.set_risk(nr, sr)
    cache = {}
    for i, (o, d, dist) in enumerate(pairs):
        for lam in LAMS:
            r = net.route(o, d, lam, cache)
            if r is None:
                continue
            rows.append({"source": sname, "pair": i, "lam": lam, "dist_km": dist / 1000, "north": o[0] >= lat_med,
                         "time_s": r["time_s"], "true_risk": r["true_risk"], "length_m": r["length_m"]})
    print("完成", sname)
R = pd.DataFrame(rows)
base = R[R["lam"] == 0].groupby(["source", "pair"])[["time_s", "true_risk"]].first()
fast = base.xs("XGB64")  # λ=0 的路線與風險來源無關（只看時間），以任一來源為準
assert np.allclose(base.xs("歷史年均")["time_s"], fast["time_s"])
R = R.join(fast.rename(columns={"time_s": "t0", "true_risk": "r0"}), on="pair")
R = R[R["r0"] > 0]
R["多花時間%"] = (R["time_s"] / R["t0"] - 1) * 100
R["實際事故減少%"] = (1 - R["true_risk"] / R["r0"]) * 100
R.to_csv(OUT / "決策評估_逐路線.csv", index=False)

curve = R.groupby(["source", "lam"])[["多花時間%", "實際事故減少%"]].mean().round(2)
print("\n== 平均（500 組起訖點）")
print(curve.unstack(0).to_string())


def boot(x, n=2000):
    rs = np.random.default_rng(1)
    m = [rs.choice(x, len(x)).mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


at30 = {s: {"多花時間%": float(g["多花時間%"].mean()), "實際事故減少%": float(g["實際事故減少%"].mean()),
            "減少% 95%CI": boot(g["實際事故減少%"].to_numpy())} for s, g in R[R["lam"] == 30].groupby("source")}
print("\n== λ=30", json.dumps(at30, ensure_ascii=False, indent=1))
R["距離組"] = pd.cut(R["dist_km"], [2, 4, 6, 8], labels=["2–4 km", "4–6 km", "6–8 km"], include_lowest=True)
R["區域"] = np.where(R["north"], "起點在北半部", "起點在南半部")
gen = {}
for col in ["距離組", "區域"]:
    t = R[(R["lam"] == 30) & (R["source"].isin(["XGB64", "RF44（基準）", "歷史年均"]))].groupby([col, "source"], observed=True)[["多花時間%", "實際事故減少%"]].mean().round(2)
    print(f"\n== λ=30 依{col}"); print(t.unstack(1).to_string())
    gen[col] = {f"{a}｜{b}": v for (a, b), v in t.to_dict(orient="index").items()}

# 同樣多花時間下的比較：每個來源取「平均多花時間最接近 5% 與 10%」的 λ
same_budget = {}
for target in (5, 10):
    for s in SOURCES:
        c = curve.loc[s]
        lam = int((c["多花時間%"] - target).abs().idxmin())
        same_budget[f"約多花{target}%｜{s}"] = {"λ": lam, **c.loc[lam].to_dict()}
print("\n== 相近時間成本下", json.dumps(same_budget, ensure_ascii=False, indent=1))

(OUT / "決策評估.json").write_text(json.dumps({"lams": LAMS, "n_pairs": int(R["pair"].nunique()),
                                            "曲線": {f"{s}｜λ={l}": v for (s, l), v in curve.to_dict(orient="index").items()},
                                            "λ=30": at30, "泛化（λ=30）": gen, "相近時間成本": same_budget,
                                            "ran_at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=2), encoding="utf-8")
print("已存", OUT / "決策評估.json")
