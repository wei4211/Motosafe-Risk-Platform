"""經驗貝氏（Empirical Bayes）收縮特徵：把每個路口的事故率「往同類路口的平均拉一點」。

為什麼：一個路口只有 1 年資料、0 起事故，不代表它真的安全，可能只是運氣。資料越少，越應該相信『同類路口的平均』。
模型（Gamma–Poisson）：路口 i 在特徵年份共 t_i 年、事故 y_i 起；真實事故率 ~ Gamma(α, β)，由同類路口估計：
  m    = Σy / Σt                                 （同類路口的合併平均事故率）
  τ²   = max( (Σ t_i (r_i − m)² − n·m) / Σt , 0.01·m² )   （真實事故率的變異；Poisson 噪音 n·m 扣掉；下限避免退化）
  α, β = m²/τ² , m/τ²
  後驗平均事故率 = (α + y_i) / (β + t_i) = w·(y_i/t_i) + (1−w)·m，其中 w = t_i / (t_i + β)
同類路口 = 同一個時間窗內、相同（道路等級 × 是否有號誌）的路口；組內少於 50 個則退回只看道路等級；仍不足則用全體。

防洩漏：全部只用該時間窗『特徵年份』的事故數（hist_acc_count、feature_year_count）與靜態道路屬性，
完全不使用標籤。組別平均與變異也只由同一窗的特徵估計，不會看到答案年份。

輸出欄位：
  eb_rate        後驗事故率（每年）
  eb_rate_ratio  後驗事故率 ÷ 同類平均（>1 代表比同類路口更危險）
  eb_weight      相信自己資料的程度 w（資料越多越接近 1）

輸出：ml/features/eb_features.csv（單年標籤表）、ml/features/eb_features_2yr.csv（兩年標籤表）
用法（專案根目錄）：  python ml/build_eb_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "ml" / "features"
SOURCES = {"eb_features.csv": "intersection_features_ml.csv", "eb_features_2yr.csv": "intersection_features_ml_2yr.csv"}
MIN_GROUP = 50
TAU2_FLOOR_RATIO = 0.01


def gamma_poisson_prior(y: np.ndarray, t: np.ndarray) -> tuple[float, float, float]:
    """回傳 (m, alpha, beta)。"""
    m = y.sum() / t.sum()
    r = y / t
    tau2 = max((np.sum(t * (r - m) ** 2) - len(y) * m) / t.sum(), TAU2_FLOOR_RATIO * m * m)
    return m, m * m / tau2, m / tau2


def _apply(out, level, rows, y, t, lvl):
    """用 rows 這一組路口估計先驗，並寫入尚未被指派的路口。"""
    m, a, b = gamma_poisson_prior(y[rows], t[rows])
    todo = rows[level[rows] < 0]
    post = (a + y[todo]) / (b + t[todo])
    out[todo] = np.c_[post, post / m, t[todo] / (t[todo] + b)]
    level[todo] = lvl


def eb_for_window(g: pd.DataFrame) -> pd.DataFrame:
    """對『一個時間窗』的所有路口算收縮特徵。分組由細到粗：道路等級×號誌 → 道路等級 → 全體。"""
    y = g["hist_acc_count"].to_numpy(float)
    t = g["feature_year_count"].to_numpy(float)
    rank, sig = g["road_class_rank"].to_numpy(), g["is_signalized"].to_numpy()
    out = np.zeros((len(g), 3))
    level = np.full(len(g), -1)
    fine = pd.Series(list(zip(rank, sig)))
    for _, idx in fine.groupby(fine).groups.items():
        idx = np.asarray(list(idx))
        if len(idx) >= MIN_GROUP:
            _apply(out, level, idx, y, t, 0)
    for r_ in np.unique(rank):
        idx = np.where(rank == r_)[0]
        if len(idx) >= MIN_GROUP and (level[idx] < 0).any():
            _apply(out, level, idx, y, t, 1)
    if (level < 0).any():
        _apply(out, level, np.arange(len(g)), y, t, 2)
    res = pd.DataFrame(out, columns=["eb_rate", "eb_rate_ratio", "eb_weight"])
    res["_level"] = level
    return res


if __name__ == "__main__":
    for out_name, src in SOURCES.items():
        table = pd.read_csv(F / src, encoding="utf-8-sig")
        parts = []
        for window, g in table.groupby("window", sort=False):
            r = eb_for_window(g.reset_index(drop=True))
            r.insert(0, "window", window)
            r.insert(0, "osmid", g["osmid"].to_numpy())
            parts.append(r)
            lv = np.bincount(r["_level"], minlength=3)
            print(f"  {window}: 細組 {lv[0]:,} / 粗組 {lv[1]:,} / 全體 {lv[2]:,} 個路口")
        res = pd.concat(parts, ignore_index=True).drop(columns="_level")
        assert not res.isna().any().any() and (res["eb_rate"] >= 0).all()
        res.to_csv(F / out_name, index=False)
        print(f"已輸出 ml/features/{out_name}（{len(res):,} 列）\n"
              + res.drop(columns=["osmid", "window"]).describe().T[["min", "mean", "max"]].round(3).to_string() + "\n")
