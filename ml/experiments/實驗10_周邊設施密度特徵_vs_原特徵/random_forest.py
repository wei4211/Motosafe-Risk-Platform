"""實驗10 ／ Random Forest（隨機森林） ／ 周邊設施密度特徵 vs 原特徵

很多棵決策樹各自訓練（資料有放回抽樣、每次切分只看部分特徵）後投票。穩健、不易過擬合。

這支檔案只訓練「這一個模型」，同一組超參數（沿用實驗3，不為新特徵重調）在四種特徵組合下比較：
  原特徵 ／ +周邊設施（9欄，OSM）／ +路網位置（6欄，實驗6 的對照）／ +路網位置+周邊設施（15欄）
每種組合：① 單年標籤的乾淨滾動交叉驗證（判斷有沒有幫助，不碰 113 年）② 113 年 holdout（單年、兩年標籤各一次）。
全部不套 policy（原始 argmax），3 個隨機種子。

用法（專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗10_周邊設施密度特徵_vs_原特徵/random_forest.py"
"""

# %% 1. 設定
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from sklearn.ensemble import RandomForestClassifier
from _common import ModelSpec
from _feature_compare import POI_CONDITIONS, run_feature_comparison

IMBALANCE_STRATEGY = "balanced"   # 取自單年標籤的 CV 選擇，兩種標籤共用，避免任一邊用到被污染的調參
PARAMS = {'max_depth': 12, 'max_features': 'sqrt', 'min_samples_leaf': 3, 'min_samples_split': 5, 'n_estimators': 700}


# %% 2. 模型本體
def make_model(p, seed, class_weight):
    return RandomForestClassifier(
        n_estimators=p["n_estimators"],        # 樹的數量
        max_depth=p["max_depth"],              # 每棵樹最多切幾層
        min_samples_leaf=p["min_samples_leaf"],    # 葉節點最少要有幾筆資料
        min_samples_split=p["min_samples_split"],  # 節點至少幾筆才允許再切
        max_features=p["max_features"],        # 每次切分考慮多少比例的特徵
        class_weight=class_weight,
        random_state=seed,
        n_jobs=-1,
    )


SPEC = ModelSpec(
    key="random_forest",
    display_name="Random Forest",
    factory=make_model,
    param_space={},
    base_params=PARAMS,
    supports_class_weight=True,
)

# %% 3. 訓練與評估
if __name__ == "__main__" or "__file__" not in globals():
    run_feature_comparison(exp_dir=HERE, spec=SPEC, params=PARAMS, strategy=IMBALANCE_STRATEGY, conditions=POI_CONDITIONS)
