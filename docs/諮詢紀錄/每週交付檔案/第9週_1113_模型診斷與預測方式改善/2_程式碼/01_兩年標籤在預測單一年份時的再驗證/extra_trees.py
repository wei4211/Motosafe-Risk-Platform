"""實驗8 ／ Extra Trees（極限隨機樹） ／ 兩年標籤 vs 單年標籤（無洩漏協定）

跟 Random Forest 很像，但切分點是「隨機挑」而不是找最佳，且通常不做有放回抽樣；樹之間差異更大，有時更不易過擬合。

這支檔案只訓練「這一個模型」，同一組超參數（取自單年標籤的乾淨 CV）在兩種標籤下各跑 3 個隨機種子：
  ① 單年標籤：用全部訓練窗（標籤 110/111/112）訓練 → 113 年 holdout
  ② 兩年標籤：用 train_y111＋train_y112（標籤 110–112）訓練 → 同一份 113 年單年考卷
兩者都不套 policy（原始 argmax）。程式會自動檢查「訓練標籤是否晚於測試特徵」，有洩漏會直接報錯。

用法（專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗8_兩年標籤訓練_考113單年_vs單年標籤/extra_trees.py"
"""

# %% 1. 設定
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from sklearn.ensemble import ExtraTreesClassifier
from _common import ModelSpec, run_purged_holdout

IMBALANCE_STRATEGY = "balanced"   # 取自單年標籤的 CV 選擇，兩種標籤共用，避免任一邊用到被污染的調參
PARAMS = {'max_depth': 12, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 1000}
SETTINGS = [
    dict(name="單年標籤", features="ml/features/intersection_features_ml.csv",
         train_windows=["train_y110", "train_y111", "train_y112"]),
    dict(name="兩年標籤訓練→考113單年", features="ml/features/intersection_features_ml_2yr_train_1yr_test.csv",
         train_windows=["train_y111", "train_y112"]),
]


# %% 2. 模型本體
def make_model(p, seed, class_weight):
    return ExtraTreesClassifier(
        n_estimators=p["n_estimators"],        # 樹的數量
        max_depth=p["max_depth"],              # 每棵樹最多切幾層
        min_samples_leaf=p["min_samples_leaf"],    # 葉節點最少要有幾筆資料
        max_features=p["max_features"],        # 每次切分考慮多少比例的特徵
        class_weight=class_weight,
        random_state=seed,
        n_jobs=-1,
    )


SPEC = ModelSpec(
    key="extra_trees",
    display_name="Extra Trees",
    factory=make_model,
    param_space={},
    base_params=PARAMS,
    supports_class_weight=True,
)

# %% 3. 訓練與評估
if __name__ == "__main__" or "__file__" not in globals():
    run_purged_holdout(exp_dir=HERE, spec=SPEC, params=PARAMS, strategy=IMBALANCE_STRATEGY, settings=SETTINGS)
