"""實驗0：單年標籤（基準，官方版）— 一鍵重現

一個實驗 = 這一支檔案。用「這個實驗當時的程式碼」（同資料夾 code_snapshot/ml/）重現整個實驗。

改了什麼（相對上一個實驗）：
  無（第一個實驗，作為基準）。單年標籤；樹模型 max_depth 搜尋範圍含 None。

原始結果位置：ml/artifacts/run_20260726_235652/（Holdout Macro F1 0.5116，Random Forest）
預估執行時間：約 1 小時 40 分

用法（在專案根目錄，先 source .venv/bin/activate）：
    python "ml/experiments/實驗0_單年標籤_RandomForest_holdoutF1=0.5116/全流程_實驗0_單年標籤_RandomForest.py"          # 預設只「印出」將執行的指令，不會真的跑
    python "ml/experiments/實驗0_單年標籤_RandomForest_holdoutF1=0.5116/全流程_實驗0_單年標籤_RandomForest.py" --run    # 真的執行
    python "ml/experiments/實驗0_單年標籤_RandomForest_holdoutF1=0.5116/全流程_實驗0_單年標籤_RandomForest.py" --run --run-id 自訂名稱   # 指定輸出資料夾名稱

安全設計：
  - 特徵表已存在就不會重做、不會覆蓋
  - 輸出的 run 資料夾預設叫 rerun_exp0_<時間>，不會蓋掉原本的實驗結果
  - train_models.py 本身遇到同名資料夾會直接拒絕執行
"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # 專案根目錄
SNAP = HERE / "code_snapshot" / "ml"        # 這個實驗當時的程式碼

LABEL_SPAN = 1
HAS_LABEL_SPAN_ARG = False   # 實驗0 的舊版腳本沒有 --label-span 參數
FEATURES = "ml/features/intersection_features_ml.csv"
TAG = "exp0"
HANG_RISK = False
LEAKY = False   # 實驗1/2 使用有標籤時間重疊洩漏的協定


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true", help="真的執行（不加則只印出指令）")
    ap.add_argument("--run-id", default=f"rerun_{TAG}_{datetime.now():%Y%m%d_%H%M%S}")
    ap.add_argument("--i-know-this-may-hang", action="store_true", help="確認要跑已知會卡住的設定")
    args = ap.parse_args()
    if LEAKY:
        print("⚠️ 此實驗的協定有『訓練/測試標籤時間重疊』洩漏（見 docs/ML實驗紀錄.md 最後一節），"
              "數字偏高，僅供歷史重現，不可當成乾淨結果引用。\n")

    if HANG_RISK and args.run and not args.i_know_this_may_hang:
        sys.exit("這個實驗的設定已知會在 SHAP 步驟卡住 6 小時以上（見 README）。"
                 "真的要重現請加 --i-know-this-may-hang。")

    steps = []
    if not (ROOT / FEATURES).exists():
        cmd = [sys.executable, str(SNAP / "build_ml_features.py"), "--output", FEATURES]
        if HAS_LABEL_SPAN_ARG:
            cmd += ["--label-span", str(LABEL_SPAN)]
        steps.append(cmd)
    steps.append([sys.executable, str(SNAP / "train_models.py"),
                  "--data", FEATURES, "--run-id", args.run_id])

    for i, cmd in enumerate(steps, 1):
        shown = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        print(f"[{i}/{len(steps)}] {shown}")
        if args.run:
            subprocess.run(cmd, cwd=ROOT, check=True)

    if args.run:
        print(f"\n完成。結果在 ml/artifacts/{args.run_id}/")
        print("（若訓練中途被中斷，可用 code_snapshot/ml/finalize_run.py --run-dir ... --data ... 續跑收尾）")
    else:
        print("\n以上只是預覽，沒有執行任何東西。要真的跑請加 --run")


if __name__ == "__main__":
    main()
