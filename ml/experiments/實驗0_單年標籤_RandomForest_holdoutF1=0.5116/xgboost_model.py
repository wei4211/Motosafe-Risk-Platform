"""實驗0：單年標籤 ／ XGBoost（梯度提升樹）

樹是「一棵接一棵」訓練，每棵專門修正前面幾棵的錯誤。通常很強，但參數多、較容易過擬合。

這支檔案只訓練「這一個模型」，用 實驗0：單年標籤 當時選出的參數。
可以整支執行，也可以在 VSCode 裡一格一格（# %%）執行。

用法（在專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗0_單年標籤_RandomForest_holdoutF1=0.5116/xgboost_model.py"

會做的事：① 滾動式交叉驗證 ② 用全部訓練資料訓練，在 113 年 holdout 評估
③ 跟原始實驗輸出（ml/artifacts/run_20260726_235652）的數字逐項比對，一致會顯示 ✓。
結果存到同資料夾的「結果/」。
"""

# %% 1. 設定：資料、不平衡處理、決策 policy、參數（皆取自該實驗輸出的 model_comparison.csv）
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))        # 讓 import _common 找得到 ml/experiments/_common.py
from xgboost import XGBClassifier
from _common import ModelSpec, run_experiment

FEATURES = "ml/features/intersection_features_ml.csv"
IMBALANCE_STRATEGY = "random_over"   # none=不處理 / balanced=依類別數量加權 / random_over=過採樣少數類別
POLICY = [1.0, 0.9, 0.9, 1.0]   # 各風險等級機率的放大倍數，用 CV 選出來，調整「寧可多抓高風險」的傾向
PARAMS = {'colsample_bytree': 1.0, 'gamma': 0.3, 'learning_rate': 0.05, 'max_depth': 5, 'min_child_weight': 8, 'n_estimators': 200, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'subsample': 1.0}


# %% 2. 模型本體
def make_model(p, seed, class_weight):
    return XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        tree_method="hist",
        n_estimators=p["n_estimators"],        # 樹的數量（一棵接一棵）
        max_depth=p["max_depth"],
        learning_rate=p["learning_rate"],      # 每棵樹的修正幅度
        min_child_weight=p["min_child_weight"],
        gamma=p["gamma"],
        subsample=p["subsample"],
        colsample_bytree=p["colsample_bytree"],
        reg_alpha=p["reg_alpha"],
        reg_lambda=p["reg_lambda"],
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )


SPEC = ModelSpec(
    key="xgboost_model",
    display_name="XGBoost",
    factory=make_model,
    param_space={},
    base_params=PARAMS,
    supports_sample_weight=True,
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
        reference_run="ml/artifacts/run_20260726_235652",
        allow_label_overlap=False,
    )
