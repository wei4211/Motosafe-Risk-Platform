"""產生 docs/各模型實驗數據.md —— 一個模型一節：設定 + 所有可引用實驗的結果。數字全由結果檔讀出。
不含有標籤重疊洩漏的實驗（實驗1、2）。用法（專案根目錄）：python ml/experiments/產生各模型實驗數據.py
"""
import csv, glob, json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "ml" / "experiments"
OFFICIAL = ROOT / "ml" / "artifacts" / "run_20260726_235652"
v = lambda x: x[0] if isinstance(x, list) else x
f4 = lambda x: f"{x:.4f}"
J = lambda p: json.load(open(p, encoding="utf-8"))
one = lambda pat: glob.glob(str(EXP / pat))

TRAD = [("Random Forest", "random_forest"), ("Extra Trees", "extra_trees"), ("XGBoost", "xgboost_model"), ("Logistic Regression", "logistic_regression")]
GNN = [("GraphSAGE（路網）", "graphsage", "sage", "GNN"), ("GCN（路網）", "gcn", "gcn", "GNN"),
       ("MLP（不看鄰居，控制組）", "mlp", "mlp", "控制組"), ("GraphSAGE（隨機圖控制）", "graphsage_random_graph", "sage_rand", "控制組")]
ROLE = {"graphsage": "GNN：自己的特徵＋鄰居平均", "gcn": "GNN：含自己的對稱正規化鄰居平均", "mlp": "控制組：同一套網路但完全不看鄰居",
        "graphsage_random_graph": "控制組：看鄰居，但鄰居關係被隨機打散"}
OUT = []; w = OUT.append

def metrics_row(label, m, std=True):
    sd = f" ±{f4(m['macro_f1'][1])}" if std and isinstance(m["macro_f1"], list) else ""
    return f"| {label} | {f4(v(m['macro_f1']))}{sd} | {f4(v(m['recall_level_1']))} | {f4(v(m['recall_level_2']))} | {f4(v(m['recall_level_3']))} |"
HEAD = "| 條件 | Macro F1 | 中風險Recall | 高風險Recall | 極高風險Recall |\n|---|---|---|---|---|"

w(f"# 各模型實驗數據（程式自動產生，{date.today()}）\n")
w("一個模型一節：先寫設定，再列它參加過的每個**可引用**實驗。數字由 `ml/experiments/產生各模型實驗數據.py` 從結果檔讀出，不要手改。\n")
w("不含有『訓練／測試標籤時間重疊』問題的實驗（實驗1、2）。評估一律在 113 年 holdout；實驗3、4、5 為原始預測、3 個種子平均，單年標籤訓練窗 110/111/112，兩年標籤只用 train_y111。\n")
w("> 實驗0 的「官方」成績有套用 policy，與實驗3/4/5 的原始預測不能直接比大小。\n")

off = {r["model_key"]: r for r in csv.DictReader(open(OFFICIAL / "model_comparison.csv", encoding="utf-8-sig"))}
offkey = {"random_forest": "random_forest", "extra_trees": "extra_trees", "xgboost_model": "xgboost", "logistic_regression": "logistic_regression"}
rep = {r[""]: r for r in csv.DictReader(open(OFFICIAL / "classification_report_final_test.csv", encoding="utf-8-sig"))}

for disp, key in TRAD:
    w(f"\n---\n\n## {disp}\n")
    r3 = J(one(f"實驗3*/結果/{key}.json")[0])
    w("**設定**\n")
    w(f"- 參數：`{r3['params']}`\n- 不平衡處理：{r3['imbalance_strategy']}\n- 種子：{r3['seeds']}")
    o = off[offkey[key]]
    w(f"- 實驗0 選出的 policy（低/中/高/極高）：{json.loads(o['policy_json'])['class_multipliers']}")
    w("\n**實驗0（單年標籤，官方 run；套用 policy）**\n")
    r0 = J(one(f"實驗0*/結果/{key}.json")[0])
    if o["selected_final"] == "True":
        w(f"- 官方 holdout（被選為最終模型）：Macro F1 **{float(rep['macro avg']['f1-score']):.4f}**，中風險 Recall {float(rep['1']['recall']):.4f}、高風險 Recall {float(rep['2']['recall']):.4f}、極高風險 Recall {float(rep['3']['recall']):.4f}")
    else:
        w("- 官方 run 中此模型落選，沒有存 holdout 成績。")
    w(f"- 官方 CV：選模型用的滾動交叉驗證平均 Macro F1 {float(o['selection_cv_mean_macro_f1']):.4f}")
    h = r0["holdout"]
    w(f"- 單模型檔重跑版（跨電腦重跑，與官方有 ≤0.003 差距，非官方數字）：CV {f4(r0['cv_mean_macro_f1'])}、holdout Macro F1 {f4(h['macro_f1'])}")
    w("\n**實驗3（乾淨協定：原始預測、3 種子）**\n")
    w(HEAD)
    for n, s in r3["settings"].items():
        w(metrics_row("單年標籤" if n.startswith("單年") else "兩年標籤（只用 train_y111）", s["metrics_mean_std"]))
    s1, s2 = (v(list(r3["settings"].values())[i]["metrics_mean_std"]["macro_f1"]) for i in (0, 1))
    w(f"\n兩年標籤相對單年標籤：Macro F1 {s2 - s1:+.4f}")

for disp, key, kind, role in GNN:
    w(f"\n---\n\n## {disp}\n")
    r4 = J(one(f"實驗4*/結果/{key}.json")[0])
    w("**設定**\n")
    w(f"- 角色：{ROLE[key]}\n- 超參數：`{r4['hyperparameters']}`\n- 圖：路網（10,393 個路口、16,491 條邊）；種子：{r4['seeds']}")
    w("\n**實驗4（乾淨協定：原始預測、3 種子）**\n")
    w(HEAD)
    for n, s in r4["settings"].items():
        w(metrics_row("單年標籤" if n.startswith("單年") else "兩年標籤（只用 train_y111）", s["metrics_mean_std"]))
    fin = one(f"實驗5*/結果/最終_{ {'graphsage':'GraphSAGE','gcn':'GCN','mlp':'MLP控制組','graphsage_random_graph':'GraphSAGE_隨機圖控制'}[key] }.json")
    if fin:
        rf = J(fin[0]); m = list(rf["settings"].values())[0]["metrics_mean_std"]
        w("\n**實驗5（調參後；單年標籤；選參數只用乾淨 CV，holdout 只跑一次）**\n")
        w(f"- 調參後超參數：`{rf['hyperparameters']}`\n")
        w(HEAD); w(metrics_row("單年標籤（調參後）", m))
        w(f"\n調參前後（單年 Macro F1）：{f4(v(list(r4['settings'].values())[0]['metrics_mean_std']['macro_f1']))} → {f4(v(m['macro_f1']))}")
    if key == "graphsage":
        w("\n**實驗4 驗證：考試時換掉鄰居（單年標籤、3 種子）**\n")
        txt = EXP.glob("實驗4*/結果/驗證_是否用到鄰居.txt")
        for t in txt:
            for line in open(t, encoding="utf-8"):
                if line.strip(): w(f"- {line.strip()}")

w("\n---\n\n## 實驗5 交叉驗證格子（單年標籤、2 折×3 種子，Macro F1；MLP 與 GraphSAGE）\n")
w("| 檔案 | 參數 | MLP | GraphSAGE |\n|---|---|---|---|")
for f in sorted(one("實驗5*/結果/調*.json")):
    r = J(f)
    for row in r["rows"]:
        w(f"| {r['title'].split('：')[0]} | `{ {**r['base'], **row['params']} if r['base'] and r['title'].startswith('調參5') else row['params']} ` | {f4(row['mlp']['cv_macro_f1'])} | {f4(row['sage']['cv_macro_f1'])} |")
(ROOT / "docs" / "各模型實驗數據.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
print("已寫入 docs/各模型實驗數據.md")
