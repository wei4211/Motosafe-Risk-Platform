"""實驗25：把原本（官方資料）與重跑（修正資料）的實驗15–23 結果逐項對照，輸出 結果/對照表.csv、對照表.json

只比較 CV 兩折平均 與 113 年；指標：Macro F1、極高 Recall、誤判成本。
注意：兩邊的答案不同（修正資料的 112、113 年答案有改），113 年差距同時包含「訓練資料修正」與「考卷修正」兩個效果；
考同一份官方答案的公平比較見實驗24。
用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗25_修正資料重跑實驗15到23/比較.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
M = ["macro_f1", "recall_3", "誤判成本"]
mv = lambda v: v[0] if isinstance(v, list) else v  # noqa: E731


def walk(d, path=()):
    if isinstance(d, dict):
        if "macro_f1" in d:
            yield path, d
        else:
            for k, v in d.items():
                yield from walk(v, path + (k,))


rows = []
for n in range(15, 24):
    name = next(EXP.glob(f"實驗{n}_*")).name
    old = json.loads(next((EXP / name / "結果").glob("*.json")).read_text(encoding="utf-8"))
    new = json.loads(next((HERE / name / "結果").glob("*.json")).read_text(encoding="utf-8"))
    newd = dict(walk(new))
    for path, a in walk(old):
        part = next((p for p in path if p in ("CV 兩折平均", "113 年")), None)
        if part is None or path not in newd or path[-1] != path[-1]:
            continue
        b = newd[path]
        r = {"實驗": n, "條件／方法": "｜".join(p for p in path if p not in ("CV 兩折平均", "113 年")), "評估": part}
        for m in M:
            if m in a and m in b:
                r[f"{m}_原本"], r[f"{m}_修正"] = round(float(mv(a[m])), 4), round(float(mv(b[m])), 4)
        rows.append(r)
t = pd.DataFrame(rows)
t["F1差"] = (t["macro_f1_修正"] - t["macro_f1_原本"]).round(4)
t["極高R差"] = (t["recall_3_修正"] - t["recall_3_原本"]).round(4)
t["成本差"] = (t["誤判成本_修正"] - t["誤判成本_原本"]).round(4)
(HERE / "結果").mkdir(exist_ok=True)
t.to_csv(HERE / "結果" / "對照表.csv", index=False, encoding="utf-8-sig")
summ = t.groupby("評估")[["F1差", "極高R差", "成本差"]].describe().round(4)
print(summ.T.to_string())
print("\n各評估：F1 上升比例", t.groupby("評估")["F1差"].apply(lambda s: round(float((s > 0).mean()), 3)).to_dict(),
      "極高R上升比例", t.groupby("評估")["極高R差"].apply(lambda s: round(float((s > 0).mean()), 3)).to_dict(),
      "成本下降比例", t.groupby("評估")["成本差"].apply(lambda s: round(float((s < 0).mean()), 3)).to_dict())
pd.set_option("display.width", 250)
print(t.to_string())
(HERE / "結果" / "對照摘要.json").write_text(json.dumps({"列數": len(t), "摘要": summ.reset_index().astype(str).to_dict(orient="records")}, ensure_ascii=False, indent=2), encoding="utf-8")
