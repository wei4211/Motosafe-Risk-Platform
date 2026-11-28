"""實驗8 ／ XGBoost（梯度提升樹） ／ 兩年標籤 vs 單年標籤（無洩漏協定）

樹是「一棵接一棵」訓練，每棵專門修正前面幾棵的錯誤。通常很強，但參數多、較容易過擬合。

這支檔案只訓練「這一個模型」，同一組超參數（取自單年標籤的乾淨 CV）在兩種標籤下各跑 3 個隨機種子：
  ① 單年標籤：用全部訓練窗（標籤 110/111/112）訓練 → 113 年 holdout
  ② 兩年標籤：用 train_y111＋train_y112（標籤 110–112）訓練 → 同一份 113 年單年考卷
兩者都不套 policy（原始 argmax）。程式會自動檢查「訓練標籤是否晚於測試特徵」，有洩漏會直接報錯。

用法（專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗8_兩年標籤訓練_考113單年_vs單年標籤/xgboost_model.py"
"""

# %% 1. 設定
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from xgboost import XGBClassifier
from _common import ModelSpec, run_purged_holdout

IMBALANCE_STRATEGY = "random_over"   # 取自單年標籤的 CV 選擇，兩種標籤共用，避免任一邊用到被污染的調參
PARAMS = {'colsample_bytree': 1.0, 'gamma': 0.3, 'learning_rate': 0.05, 'max_depth': 5, 'min_child_weight': 8, 'n_estimators': 200, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'subsample': 1.0}
SETTINGS = [
    dict(name="單年標籤", features="ml/features/intersection_features_ml.csv",
         train_windows=["train_y110", "train_y111", "train_y112"]),
    dict(name="兩年標籤訓練→考113單年", features="ml/features/intersection_features_ml_2yr_train_1yr_test.csv",
         train_windows=["train_y111", "train_y112"]),
]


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
    run_purged_holdout(exp_dir=HERE, spec=SPEC, params=PARAMS, strategy=IMBALANCE_STRATEGY, settings=SETTINGS)
