"""產生 docs/模型總表.md —— 所有模型、設定與成績，全部由結果檔讀出，不手打任何數字。
用法（專案根目錄）：python ml/experiments/產生模型總表.py
"""
import csv, glob, json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "ml" / "experiments"
ART = ROOT / "ml" / "artifacts"
f4 = lambda x: f"{x:.4f}"
val = lambda v: v[0] if isinstance(v, list) else v
L = []
add = L.append

add(f"# 模型總表（程式自動產生，{date.today()}）\n")
add("所有數字由 `ml/experiments/產生模型總表.py` 從結果檔讀出。要更新請重新執行該程式，不要手改。\n")

# ---------- A. 實驗0 / 實驗2：原始 run 的設定（model_comparison.csv）----------
for title, run, note in [
    ("A1. 實驗0（單年標籤，官方 run）", "run_20260726_235652", "無洩漏。Holdout 為套用 CV 選出的 policy 後的結果。"),
    ("A2. 實驗2（兩年標籤，深度上限20）", "run_2yr_label_span_depth_capped_20260922_101254", "⚠️ 有標籤重疊洩漏，數字偏高，不可引用。"),
]:
    add(f"## {title}\n\n{note}  資料夾：`ml/artifacts/{run}`\n")
    rows = list(csv.DictReader(open(ART / run / "model_comparison.csv", encoding="utf-8-sig")))
    add("| 模型 | 參數 | 不平衡處理 | policy（低/中/高/極高） | 是否被選為最終 |\n|---|---|---|---|---|")
    for r in rows:
        pol = json.loads(r["policy_json"])["class_multipliers"]
        add(f"| {r['display_name']} | `{r['params_json']}` | {r['imbalance_strategy']} | {pol} | {'✅' if r['selected_final']=='True' else ''} |")
    rep = list(csv.DictReader(open(ART / run / "classification_report_final_test.csv", encoding="utf-8-sig")))
    macro = next(x for x in rep if x[""] == "macro avg")
    sel = next(r["display_name"] for r in rows if r["selected_final"] == "True")
    add(f"\n被選中的 **{sel}** 的 holdout Macro F1 = **{float(macro['f1-score']):.4f}**"
        f"（中風險 Recall {float(rep[1]['recall']):.4f}、高風險 Recall {float(rep[2]['recall']):.4f}、極高風險 Recall {float(rep[3]['recall']):.4f}）。\n")

# ---------- B. 實驗3 + 4：乾淨協定，可直接比較 ----------
add("## B. 乾淨協定下的可比較結果（實驗3 傳統模型 + 實驗4 GNN）\n")
add("共同條件：113 年 holdout、原始 argmax（不套 policy）、3 個隨機種子平均；單年標籤訓練窗 110/111/112，兩年標籤只用 train_y111。\n")
add("### B1. 設定\n")
add("| 模型 | 類型 | 設定 |\n|---|---|---|")
for fpath in sorted(glob.glob(str(EXP / "實驗3*/結果/*.json"))):
    r = json.load(open(fpath, encoding="utf-8"))
    add(f"| {r['model']} | 傳統 | 參數 `{r['params']}`；不平衡處理 {r['imbalance_strategy']}；種子 {r['seeds']} |")
for fpath in sorted(glob.glob(str(EXP / "實驗4*/結果/*.json"))):
    r = json.load(open(fpath, encoding="utf-8"))
    kind = {"sage": "GNN", "gcn": "GNN"}.get(r["kind"], "控制組") if not r["random_graph"] else "控制組"
    add(f"| {r['model']} | {kind} | 超參數 `{r['hyperparameters']}`；種子 {r['seeds']} |")

for lab in ("單年", "兩年"):
    add(f"\n### B2. {lab}標籤成績（依 Macro F1 排序）\n")
    add("| 模型 | 類型 | Macro F1 | ±標準差 | 中風險Recall | 高風險Recall | 極高風險Recall |\n|---|---|---|---|---|---|---|")
    out = []
    for fpath in glob.glob(str(EXP / "實驗3*/結果/*.json")) + glob.glob(str(EXP / "實驗4*/結果/*.json")):
        r = json.load(open(fpath, encoding="utf-8"))
        kind = "傳統" if "params" in r else ("控制組" if (r["random_graph"] or r["kind"] == "mlp") else "GNN")
        for n, s in r["settings"].items():
            if n.startswith(lab):
                m = s["metrics_mean_std"]
                out.append((val(m["macro_f1"]), r["model"], kind, m["macro_f1"][1], val(m["recall_level_1"]), val(m["recall_level_2"]), val(m["recall_level_3"])))
    for o in sorted(out, reverse=True):
        add(f"| {o[1]} | {o[2]} | {f4(o[0])} | {f4(o[3])} | {f4(o[4])} | {f4(o[5])} | {f4(o[6])} |")

# ---------- C. 實驗5 GNN 調參 ----------
add("\n## C. 實驗5：GNN 調參（單年標籤；選參數只用乾淨 CV，holdout 各跑一次）\n")
add("| 模型 | Macro F1 ±標準差 | 超參數 |\n|---|---|---|")
for fpath in sorted(glob.glob(str(EXP / "實驗5*/結果/最終_*.json"))):
    r = json.load(open(fpath, encoding="utf-8")); m = next(iter(r["settings"].values()))["metrics_mean_std"]["macro_f1"]
    add(f"| {r['model']} | {f4(m[0])} ±{f4(m[1])} | `{r['hyperparameters']}` |")
(ROOT / "docs" / "模型總表.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("已寫入 docs/模型總表.md")
