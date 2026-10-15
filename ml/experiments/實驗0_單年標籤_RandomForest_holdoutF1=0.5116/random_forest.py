"""實驗0：單年標籤 ／ Random Forest（隨機森林）

很多棵決策樹各自訓練（資料有放回抽樣、每次切分只看部分特徵）後投票。穩健、不易過擬合。

這支檔案只訓練「這一個模型」，用 實驗0：單年標籤 當時選出的參數。
可以整支執行，也可以在 VSCode 裡一格一格（# %%）執行。

用法（在專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗0_單年標籤_RandomForest_holdoutF1=0.5116/random_forest.py"

會做的事：① 滾動式交叉驗證 ② 用全部訓練資料訓練，在 113 年 holdout 評估
③ 跟原始實驗輸出（ml/artifacts/run_20260726_235652）的數字逐項比對，一致會顯示 ✓。
結果存到同資料夾的「結果/」。
"""

# %% 1. 設定：資料、不平衡處理、決策 policy、參數（皆取自該實驗輸出的 model_comparison.csv）
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))        # 讓 import _common 找得到 ml/experiments/_common.py
from sklearn.ensemble import RandomForestClassifier
from _common import ModelSpec, run_experiment

FEATURES = "ml/features/intersection_features_ml.csv"
IMBALANCE_STRATEGY = "balanced"   # none=不處理 / balanced=依類別數量加權 / random_over=過採樣少數類別
POLICY = [1.0, 0.9, 0.9, 0.9]   # 各風險等級機率的放大倍數，用 CV 選出來，調整「寧可多抓高風險」的傾向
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
