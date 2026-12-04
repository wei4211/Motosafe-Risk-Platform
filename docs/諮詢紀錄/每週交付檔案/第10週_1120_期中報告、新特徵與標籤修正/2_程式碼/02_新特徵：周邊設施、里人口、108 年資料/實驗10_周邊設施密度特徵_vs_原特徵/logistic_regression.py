"""實驗10 ／ Logistic Regression（邏輯迴歸） ／ 周邊設施密度特徵 vs 原特徵

最基本的線性分類模型，作為基準：如果複雜的樹模型連它都贏不了，就代表複雜度沒有帶來價值。

這支檔案只訓練「這一個模型」，同一組超參數（沿用實驗3，不為新特徵重調）在四種特徵組合下比較：
  原特徵 ／ +周邊設施（9欄，OSM）／ +路網位置（6欄，實驗6 的對照）／ +路網位置+周邊設施（15欄）
每種組合：① 單年標籤的乾淨滾動交叉驗證（判斷有沒有幫助，不碰 113 年）② 113 年 holdout（單年、兩年標籤各一次）。
全部不套 policy（原始 argmax），3 個隨機種子。

用法（專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗10_周邊設施密度特徵_vs_原特徵/logistic_regression.py"
"""

# %% 1. 設定
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from sklearn.linear_model import LogisticRegression
from _common import ModelSpec
from _feature_compare import POI_CONDITIONS, run_feature_comparison

IMBALANCE_STRATEGY = "random_over"   # 取自單年標籤的 CV 選擇，兩種標籤共用，避免任一邊用到被污染的調參
PARAMS = {'C': 0.1}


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
    run_feature_comparison(exp_dir=HERE, spec=SPEC, params=PARAMS, strategy=IMBALANCE_STRATEGY, conditions=POI_CONDITIONS)
