"""把 ml/experiments 底下的 .py 自動轉成 .ipynb（Colab / VSCode / Jupyter 都能開）。

單一來源原則：程式只維護 .py，notebook 由這支腳本產生，不要手改 .ipynb（會被覆蓋）。
新增實驗後，在專案根目錄執行：  python colab/make_notebooks.py

轉換規則
- 「各模型檔」（含 `# %%` 分格的 .py）：docstring → 說明、每個 `# %%` 區塊 → 一個程式格，前面加 Colab 設定格
- 「分析」檔：notebook 內用 runpy 執行同資料夾的 .py（沿用同一份程式）
- 全流程重現程式（動輒數小時）不轉換：不適合 Colab，請在本機執行
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "ml" / "experiments"

SETUP = '''# ===== 環境設定（本機與 Colab 通用）=====
import os, subprocess, sys, zipfile
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
EXP_REL = "{exp_rel}"

if IN_COLAB:
    # 1) 掛載雲端硬碟；請先把 colab_package.zip 上傳到 MyDrive 根目錄
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT = Path("/content/proj")
    if not (PROJECT / "ml" / "risk_model.py").exists():
        zipfile.ZipFile("/content/drive/MyDrive/colab_package.zip").extractall(PROJECT)
    # 2) 安裝缺少的套件（Colab 預設沒有 shap；若跳出「請重新啟動工作階段」，重啟後從頭再跑一次）
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shap", "imbalanced-learn", "xgboost"], check=True)
else:
    here = Path.cwd().resolve()
    PROJECT = next(p for p in [here, *here.parents] if (p / "ml" / "risk_model.py").exists())

os.chdir(PROJECT / EXP_REL)
print("專案根目錄:", PROJECT)
print("目前工作資料夾:", Path.cwd())
'''

VERSIONS = '''# ===== 套件版本檢查 =====
# 本專案的數字是在固定版本下產生的（見 ml/requirements.txt）。版本不同時，結果可能有很小的差距（通常 < 0.005），
# 與原始實驗「逐位一致」只有在版本相同時才會出現；這不代表程式有錯。
import importlib.metadata as md
pinned = dict(line.split("==") for line in (PROJECT / "ml" / "requirements.txt").read_text().split() if "==" in line)
for pkg in ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "shap"]:
    have = md.version(pkg)
    flag = "" if have == pinned.get(pkg) else f"   ← 與專案固定版本 {pinned.get(pkg)} 不同"
    print(f"{pkg:18} {have}{flag}")
'''

SAVE = '''# ===== 把結果存回雲端硬碟（Colab 的檔案在工作階段結束後會消失）=====
import shutil
if IN_COLAB:
    out = Path("/content/drive/MyDrive/colab_results") / Path.cwd().name
    out.parent.mkdir(exist_ok=True)
    if (Path.cwd() / "結果").exists():
        shutil.copytree(Path.cwd() / "結果", out / "結果", dirs_exist_ok=True)
        print("結果已複製到", out)
else:
    print("本機執行：結果已存在同資料夾的「結果/」")
'''


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells: list[dict], title: str) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": title, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def exp_rel(py: Path) -> str:
    return py.parent.relative_to(ROOT).as_posix()


def from_cell_script(py: Path) -> dict:
    src = py.read_text(encoding="utf-8")
    doc = ast.get_docstring(ast.parse(src)) or py.stem
    body = src.split("\n# %%", 1)[1] if "\n# %%" in src else src
    body = "# %%" + body
    parts = re.split(r"(?m)^# %%(.*)$", body)       # ['', title1, code1, title2, code2, ...]
    cells = [
        md(f"# {py.parent.name} ／ {py.name}\n\n```text\n{doc}\n```\n\n"
           "**Colab 使用方式**：① 把 `colab_package.zip` 上傳到 Google Drive 的 MyDrive 根目錄 ② 由上而下依序執行每一格。"
           "本機（VSCode / Jupyter）也可直接執行。\n"),
        code(SETUP.format(exp_rel=exp_rel(py))),
        code(VERSIONS),
    ]
    for title, chunk in zip(parts[1::2], parts[2::2]):
        if title.strip():
            cells.append(md(f"### {title.strip()}"))
        if chunk.strip():
            cells.append(code(chunk))
    cells.append(code(SAVE))
    return notebook(cells, py.stem)


def from_analysis(py: Path) -> dict:
    doc = ast.get_docstring(ast.parse(py.read_text(encoding="utf-8"))) or py.stem
    cells = [
        md(f"# {py.parent.name}\n\n```text\n{doc}\n```\n"),
        code(SETUP.format(exp_rel=exp_rel(py))),
        code(VERSIONS),
        md("### 執行分析（沿用同資料夾的 `分析.py`，約 3–5 分鐘）"),
        code(f'import runpy\nrunpy.run_path(str(Path.cwd() / "{py.name}"), run_name="__main__")'),
        md("輸出同時存到同資料夾的 `結果.txt`。"),
        code(SAVE.replace("結果\").exists()", "結果.txt\").exists()").replace('(Path.cwd() / "結果", out / "結果", dirs_exist_ok=True)',
                                                                      '(Path.cwd() / "結果.txt", out / "結果.txt")').replace("shutil.copytree", "shutil.copy")),
    ]
    return notebook(cells, py.parent.name)


def quick_start() -> dict:
    results = '''# ===== 目前所有實驗的結果（讀各資料夾「結果/」的 json）=====
import json
import pandas as pd

LEAKY = {"實驗1", "實驗2"}      # 這些實驗的協定有「訓練/測試標籤時間重疊」洩漏（見 docs/ML實驗紀錄.md 最後兩節）
rows = []
for f in sorted((PROJECT / "ml" / "experiments").glob("實驗*/結果/*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    exp = f.parent.parent.name.split("_")[0]
    if "settings" in r:                           # 實驗3：無洩漏協定，兩種標籤各一列
        for name, s in r["settings"].items():
            m = s["metrics_mean_std"]
            rows.append([exp, r["model"], name, "原始 argmax", round(m["macro_f1"][0], 4),
                         round(m["recall_level_1"][0], 4), round(m["recall_level_3"][0], 4), "✅ 無洩漏，可引用"])
    else:                                         # 實驗0/2：含 CV 與 policy
        h = r["holdout"]
        rows.append([exp, r["model"], "單年" if exp == "實驗0" else "兩年", "套用 CV 選的 policy", round(h["macro_f1"], 4),
                     round(h["recall_level_1"], 4), round(h["recall_level_3"], 4),
                     "⚠️ 標籤重疊洩漏，不可引用" if exp in LEAKY else "✅ 無洩漏"])
df = pd.DataFrame(rows, columns=["實驗", "模型", "標籤", "預測方式", "Holdout Macro F1", "中風險Recall", "極高風險Recall", "備註"])
print("注意：「預測方式」不同的列不能直接比較（實驗3 為原始 argmax，實驗0/2 套用了 policy）")
df
'''
    cells = [
        md("# 00 Colab 快速開始\n\n"
           "## 三步驟\n"
           "1. 在本機專案根目錄執行 `python colab/make_colab_package.py`，產生 `colab/colab_package.zip`\n"
           "2. 把 `colab_package.zip` 上傳到 Google Drive 的 **MyDrive 根目錄**\n"
           "3. 在 Colab 開啟任一個 `.ipynb`，由上而下執行\n\n"
           "## 該開哪一個\n"
           "- 想引用「兩年標籤到底有沒有幫助」→ `實驗3_…/` 底下四個模型的 notebook（無洩漏協定，**這是可以引用的結果**）\n"
           "- 想重現歷史實驗 → `實驗0_…/`（單年）、`實驗2_…/`（兩年，⚠️ 有標籤重疊洩漏，只供歷史重現）\n"
           "- 想看洩漏的證據 → `分析1_…/分析.ipynb`\n\n"
           "## 注意\n"
           "- 全流程重現（含參數搜尋與 SHAP，實驗2 約 6 小時）不適合 Colab，請在本機執行\n"
           "- Colab 預設 2 顆 CPU，比本機慢；Random Forest / Extra Trees 各模型 notebook 約數分鐘到十幾分鐘\n"
           "- 套件版本不同時數字會有很小的差距，見版本檢查那一格\n"),
        code(SETUP.format(exp_rel="ml/experiments")),
        code(VERSIONS),
        md("### 目前所有實驗的結果"),
        code(results),
    ]
    return notebook(cells, "00_Colab快速開始")


def main() -> None:
    made = []
    for py in sorted(EXPERIMENTS.glob("實驗*/*.py")):
        if py.name.startswith("全流程_") or py.name.startswith("_"):
            continue
        nb = from_cell_script(py)
        out = py.with_suffix(".ipynb")
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        made.append(out)
    for py in sorted(EXPERIMENTS.glob("分析*/分析.py")):
        out = py.with_suffix(".ipynb")
        out.write_text(json.dumps(from_analysis(py), ensure_ascii=False, indent=1), encoding="utf-8")
        made.append(out)
    qs = EXPERIMENTS / "00_Colab快速開始.ipynb"
    qs.write_text(json.dumps(quick_start(), ensure_ascii=False, indent=1), encoding="utf-8")
    made.append(qs)
    for m in made:
        print("產生", m.relative_to(ROOT))


if __name__ == "__main__":
    main()
