"""實驗18：經驗貝氏估計（Empirical Bayes，老師建議五；交通安全領域標準的 Hauer 方法）

和實驗7 的差別：實驗7 是把「依同類路口分組收縮的事故率」當成新特徵丟進分類器；
本實驗是交通安全文獻的標準 EB：
  1. 先建「安全績效函數」SPF：只用道路／路網／周邊設施（不含任何歷史事故）預測「同類路口一年平均會有幾件事故」μ
  2. 再和該路口自己的歷史事故數加權平均：
       EB 年事故率 = w·μ + (1−w)·(K/T)，  w = 1 / (1 + α·T·μ)
     K＝歷史事故總數（hist_acc_count），T＝歷史年數（feature_year_count），α＝負二項的過度離散參數
     資料年數越多、μ 越大 → 越相信路口自己的紀錄；反之越往同類路口平均拉
  3. 用 EB 年事故率排序，照訓練比例切四級

SPF 兩種：
- NB GLM（statsmodels，文獻標準做法），α 由模型估計
- HGB-Poisson（非線性），α 以「給定 μ 的負二項最大概似」估計
對照：只用 SPF、只用歷史平均 K/T（不收縮）、HGB-Poisson 全部特徵（實驗15）

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗18_經驗貝氏估計_老師建議五/實驗18.py"
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _teacher_common import (EVALS, HGB_POISSON, SEEDS, FeaturePreprocessor, add_cv_average, agg,  # noqa: E402
                             load_data, metrics, print_table, prop_cut, split, train_props)

df, FEATS, CONT, CAT = load_data()
SPF_FEATS = [c for c in FEATS if not c.startswith("hist_") and c != "feature_year_count"]
SPF_CONT = [c for c in CONT if c in SPF_FEATS]
SPF_CAT = [c for c in CAT if c in SPF_FEATS]
assert len(SPF_FEATS) == 20, SPF_FEATS


def nb_alpha_mle(y, mu):
    """給定期望值 μ，求負二項（NB2）過度離散參數 α 的最大概似估計。"""
    def nll(log_a):
        a = np.exp(log_a); r = 1 / a
        return -np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    return float(np.exp(minimize_scalar(nll, bounds=(-8, 4), method="bounded").x))


def glm_design(p, x, levels):
    z = pd.DataFrame(p.transform(x), columns=SPF_FEATS, index=x.index)
    parts = [z[SPF_CONT]]
    for c in SPF_CAT:
        d = pd.get_dummies(pd.Categorical(z[c].astype(int), categories=levels[c]), prefix=c, drop_first=True, dtype=float)
        d.index = z.index
        parts.append(d)
    return sm.add_constant(pd.concat(parts, axis=1), has_constant="add")


def independent_columns(X, tol=1e-8):
    v = X.to_numpy(float)
    v = v / np.where(np.linalg.norm(v, axis=0) > 0, np.linalg.norm(v, axis=0), 1)
    _, r, piv = qr(v, mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(r)) > tol * np.abs(r[0, 0])).sum())
    return [c for i, c in enumerate(X.columns) if i in set(piv[:rank])]


def eb(mu, alpha, K, T):
    w = 1 / (1 + alpha * T * mu)
    return w * mu + (1 - w) * K / T, w


results = {"protocol": {"spf_features": SPF_FEATS, "seeds": list(SEEDS), "hgb": HGB_POISSON,
                        "公式": "EB = w·μ + (1−w)·K/T, w = 1/(1+α·T·μ)"}}
for ename, trw, evw in EVALS:
    tr, ev = split(df, trw, evw)
    props = train_props(tr)
    y, n = ev["risk_level"].to_numpy(int), ev["n_acc"].to_numpy(float)
    n_tr = tr["n_acc"].to_numpy(float)
    K, T = ev["hist_acc_count"].to_numpy(float), ev["feature_year_count"].to_numpy(float)
    out = {}

    # 只用歷史平均（不收縮）
    r_obs = K / T
    out["歷史年均事故數 K/T（不收縮）"] = metrics(y, n, prop_cut(r_obs, props), score=r_obs, mu=r_obs)

    # SPF 1：NB GLM
    ps = FeaturePreprocessor(SPF_FEATS, SPF_CONT, SPF_CAT).fit(tr[SPF_FEATS].astype(float))
    levels = {c: sorted(tr[c].dropna().round().astype(int).unique()) for c in SPF_CAT}
    Xt, Xe = glm_design(ps, tr[SPF_FEATS].astype(float), levels), glm_design(ps, ev[SPF_FEATS].astype(float), levels)
    keep = independent_columns(Xt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nb = sm.NegativeBinomial(n_tr, Xt[keep], loglike_method="nb2").fit(method="bfgs", maxiter=3000, disp=0)
    mu_nb, a_nb = np.asarray(nb.predict(Xe[keep])), float(nb.params.iloc[-1])
    out["SPF：NB GLM（只用道路／路網／設施）"] = metrics(y, n, prop_cut(mu_nb, props), score=mu_nb, mu=mu_nb)
    e_nb, w_nb = eb(mu_nb, a_nb, K, T)
    out["EB（SPF＝NB GLM）"] = metrics(y, n, prop_cut(e_nb, props), score=e_nb, mu=e_nb)
    out["EB（SPF＝NB GLM）"].update({"alpha": a_nb, "平均權重 w": float(w_nb.mean()), "NB 收斂": bool(nb.mle_retvals.get("converged", False))})

    # SPF 2：HGB-Poisson；全特徵 HGB-Poisson 對照
    rows = {"SPF：HGB-Poisson（只用道路／路網／設施）": [], "EB（SPF＝HGB-Poisson）": [], "HGB-Poisson 全部 44 特徵（對照）": []}
    a_list, w_list = [], []
    xs_tr, xs_ev = ps.transform(tr[SPF_FEATS].astype(float)), ps.transform(ev[SPF_FEATS].astype(float))
    pf = FeaturePreprocessor(FEATS, CONT, CAT).fit(tr[FEATS].astype(float))
    for sd in SEEDS:
        m = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(xs_tr, n_tr)
        mu_tr, mu = np.clip(m.predict(xs_tr), 1e-6, None), m.predict(xs_ev)
        a = nb_alpha_mle(n_tr, mu_tr)
        e, w = eb(mu, a, K, T)
        a_list.append(a); w_list.append(float(w.mean()))
        rows["SPF：HGB-Poisson（只用道路／路網／設施）"].append(metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))
        rows["EB（SPF＝HGB-Poisson）"].append(metrics(y, n, prop_cut(e, props), score=e, mu=e))
        full = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(pf.transform(tr[FEATS].astype(float)), n_tr).predict(pf.transform(ev[FEATS].astype(float)))
        rows["HGB-Poisson 全部 44 特徵（對照）"].append(metrics(y, n, prop_cut(full, props), score=full, mu=full))
    out.update({k: agg(v) for k, v in rows.items()})
    out["EB（SPF＝HGB-Poisson）"]["alpha"] = float(np.mean(a_list))
    out["EB（SPF＝HGB-Poisson）"]["平均權重 w"] = float(np.mean(w_list))
    results[ename] = out
    print_table(ename, out)
    print(f"  NB GLM α {a_nb:.3f} 平均 w {w_nb.mean():.3f}｜HGB SPF α {np.mean(a_list):.3f} 平均 w {np.mean(w_list):.3f}")

print_table("CV 兩折平均", add_cv_average(results))
results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗18結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", HERE / "結果" / "實驗18結果.json")
