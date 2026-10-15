"""實驗2：兩年標籤，樹深度上限 20 ／ Logistic Regression（邏輯迴歸）

最基本的線性分類模型，作為基準：如果複雜的樹模型連它都贏不了，就代表複雜度沒有帶來價值。

這支檔案只訓練「這一個模型」，用 實驗2：兩年標籤，樹深度上限 20 當時選出的參數。
可以整支執行，也可以在 VSCode 裡一格一格（# %%）執行。

用法（在專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗2_兩年標籤_深度上限20_ExtraTrees_holdoutF1=0.5602/logistic_regression.py"

會做的事：① 滾動式交叉驗證 ② 用全部訓練資料訓練，在 113 年 holdout 評估
③ 跟原始實驗輸出（ml/artifacts/run_2yr_label_span_depth_capped_20260922_101254）的數字逐項比對，一致會顯示 ✓。
結果存到同資料夾的「結果/」。
"""

# %% 1. 設定：資料、不平衡處理、決策 policy、參數（皆取自該實驗輸出的 model_comparison.csv）
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))        # 讓 import _common 找得到 ml/experiments/_common.py
from sklearn.linear_model import LogisticRegression
from _common import ModelSpec, run_experiment

FEATURES = "ml/features/intersection_features_ml_2yr.csv"
IMBALANCE_STRATEGY = "none"   # none=不處理 / balanced=依類別數量加權 / random_over=過採樣少數類別
POLICY = [1.0, 1.2, 1.2, 0.9]   # 各風險等級機率的放大倍數，用 CV 選出來，調整「寧可多抓高風險」的傾向
PARAMS = {'C': 1.0}


# %% 2. 模型本體
def make_model(p, seed, class_weight):
    return LogisticRegression(
        C=p["C"],                      # 正則化強度的倒數：越小越保守
        class_weight=class_weight,
        max_iter=5000,
        random_state=seed,
    )


SPEC = ModelSpec(
    key="logistic_regression",
    display_name="Logistic Regression",
    factory=make_model,
    param_space={},
    base_params=PARAMS,
    supports_class_weight=True,
)

# %% 3. 訓練與評估
if __name__ == "__main__" or "__file__" not in globals():
    run_experiment(
        exp_dir=HERE,
        spec=SPEC,
        params=PARAMS,
        strategy=IMBALANCE_STRATEGY,
        policy=POLICY,
        features=FEATURES,
        reference_run="ml/artifacts/run_2yr_label_span_depth_capped_20260922_101254",
        allow_label_overlap=True,
    )
