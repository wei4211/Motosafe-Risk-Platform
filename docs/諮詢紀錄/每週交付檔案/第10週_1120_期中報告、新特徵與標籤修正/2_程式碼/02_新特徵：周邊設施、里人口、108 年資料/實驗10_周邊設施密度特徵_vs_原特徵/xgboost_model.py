"""實驗10 ／ XGBoost（梯度提升樹） ／ 周邊設施密度特徵 vs 原特徵

樹是「一棵接一棵」訓練，每棵專門修正前面幾棵的錯誤。通常很強，但參數多、較容易過擬合。

這支檔案只訓練「這一個模型」，同一組超參數（沿用實驗3，不為新特徵重調）在四種特徵組合下比較：
  原特徵 ／ +周邊設施（9欄，OSM）／ +路網位置（6欄，實驗6 的對照）／ +路網位置+周邊設施（15欄）
每種組合：① 單年標籤的乾淨滾動交叉驗證（判斷有沒有幫助，不碰 113 年）② 113 年 holdout（單年、兩年標籤各一次）。
全部不套 policy（原始 argmax），3 個隨機種子。

用法（專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗10_周邊設施密度特徵_vs_原特徵/xgboost_model.py"
"""

# %% 1. 設定
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from xgboost import XGBClassifier
from _common import ModelSpec
from _feature_compare import POI_CONDITIONS, run_feature_comparison

IMBALANCE_STRATEGY = "random_over"   # 取自單年標籤的 CV 選擇，兩種標籤共用，避免任一邊用到被污染的調參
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
    run_feature_comparison(exp_dir=HERE, spec=SPEC, params=PARAMS, strategy=IMBALANCE_STRATEGY, conditions=POI_CONDITIONS)
