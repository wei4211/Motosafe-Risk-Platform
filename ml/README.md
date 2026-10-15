# ML 路口年度風險模型

本模組使用臺北市歷史機車事故、OSM 路口與道路特徵，預測路口下一年度的四級風險。正式選模只使用 rolling temporal CV；113 年因過去迭代已查看，統一稱為 `temporal holdout / development holdout`，不得再稱為完全未見的一次性 final test。

## 執行環境

```powershell
python -m pip install -r ml/requirements.txt
```

`xgboost`、`shap` 與 `imbalanced-learn` 是正式依賴。所有隨機搜尋、重採樣與模型皆使用明確的 random state。

## 正式執行順序

在專案根目錄執行：

```powershell
python ml/build_ml_features.py
python ml/smoke_tests.py --phase data
python ml/train_models.py
python ml/predict.py
python ml/smoke_tests.py --phase full
```

可用 `--search-iterations` 控制每個模型在不平衡策略比較後額外抽樣的參數組數。預設會比較三個 seed：42、52、62。

每次訓練輸出到獨立目錄：

```text
ml/artifacts/run_YYYYMMDD_HHMMSS/
```

`ml/artifacts/latest_run.json` 只在整個訓練流程成功後更新，`predict.py` 會依此載入最新完整 run。程式不會清空或混用既有 run，也不依賴 `.pyc`。

## 時間切分

| window | 可用特徵年度 | Label 年度 | 用途 |
| --- | --- | --- | --- |
| train_y110 | 109 | 110 | 最早 train year |
| train_y111 | 109–110 | 111 | rolling temporal CV |
| train_y112 | 109–111 | 112 | rolling temporal CV / final fit |
| test_y113 | 110–112 | 113 | development holdout |

rolling CV folds 為：

- fit 110 label-year rows，validate 111。
- fit 110–111 label-year rows，validate 112。

所有補值、標準化、重採樣、class weight 都只在各 fold 的 fit 部分估計。模型、參數、特徵、policy 與 extreme alert threshold 均不使用 113 年結果選擇。

## Label 與 leakage 防護

primary experiment 保留原始 Label：

- 下一年度零事故：class 0。
- 有事故路口以 `danger_score = 0.7 × z(事故數) + 0.3 × z(死亡事故比例)` 的三分位切為 class 1、2、3。

`osmid`、`risk_level`、`lab_count`、`lab_death`、`danger_score`、`label_year`、`split`、`window` 與 `feature_years` 不得進入模型。`smoke_tests.py` 會從事故原表重算 `hist_recent_acc_count` 與 `hist_recent_risk_level`，確認兩者只來自 `label_year - 1`。

## 跨窗標籤重疊防線（2026-10-15 新增）

只檢查「每個窗內特徵早於標籤」**不足以**防洩漏。多年標籤下，訓練窗標籤可能晚於測試窗特徵，並與測試標籤共用事故年度，模型可靠靜態特徵（例如 `edge_len_mean`，近乎路口識別碼）背下重疊的標籤。

規則（`ml/risk_model.py` 的 `check_label_overlap`）：**訓練窗標籤的最後一年，不得晚於評估窗特徵的最後一年**。已接入 `train_models.py`（CV 與 holdout）、`smoke_tests.py`。單年標籤自然滿足；兩年標籤在 109–113 年資料下只剩 `train_y111` 一個窗能訓練，無法做乾淨的時間 CV。

詳見 `docs/ML實驗紀錄.md` 最後兩節與 `ml/experiments/分析1_*`、`實驗3_*`。

## 特徵

道路與歷史聚合特徵包含：

```text
hist_acc_count
hist_death_ratio
hist_injury_mean
road_class_rank
lanes_max
edge_len_mean
street_count
is_signalized
feature_year_count
hist_recent_acc_count
hist_previous_acc_count
hist_recent_risk_level
hist_acc_rate_per_year
hist_peak_acc_rate_per_year
hist_rain_acc_rate_per_year
hist_acc_mean_per_year
hist_acc_std_per_year
hist_acc_trend_slope
hist_zero_accident_years
hist_years_with_accident
hist_weighted_recent_acc_count
hist_peak_ratio
hist_night_ratio
hist_weekend_ratio
hist_rain_ratio
hist_wet_road_ratio
hist_dark_ratio
hist_peak_acc_count
hist_rain_acc_count
```

一至三年窗口的 `hist_weighted_recent_acc_count` 使用最近至最遠的 0.6、0.3、0.1 權重，並只對實際存在的年度重新正規化。道路缺值不在 feature builder 以全資料補值，而是在每個 CV fit fold 的 `FeaturePreprocessor` 中估計。

`history_accident_only` 在程式、CSV 與報告固定為：

```text
hist_acc_count
hist_death_ratio
hist_injury_mean
hist_recent_acc_count
hist_recent_risk_level
```

## 模型與選擇規則

primary multiclass 比較 Logistic Regression、Random Forest、Extra Trees、XGBoost。每個模型先以相同基準參數比較：

- none
- balanced class weight
- 三組 custom class weight
- RandomOverSampler
- SMOTENC

之後以固定 seed 的 `ParameterSampler` 在 README 對應程式中的完整參數範圍做受控搜尋。另保留 Hierarchical Random Forest、Hierarchical Extra Trees、cumulative ordinal Extra Trees 與 RF/Extra Trees/XGBoost soft voting 為 experimental comparison。

policy 以 rolling OOF 選擇，排序目標是最大化各 fold 平均 Macro F1，同時檢查：

- pooled class 3 Recall ≥ 0.70。
- 最低 fold class 3 Recall 儘量 ≥ 0.65。
- high/extreme 合併 Recall 不低於該候選 raw argmax 超過容許差。

若無候選符合全部條件，輸出會標記 constraint violation，並選擇違反量最小的 Pareto 方案，不會偽造達標結果。

前 3 個單一模型會以 random state 42、52、62 重跑。若表現差距小於 0.005，正式部署優先選較簡單且可直接正確解釋的模型。複合模型保留為實驗結果，避免套用錯誤 SHAP explainer。

## 推論輸出

`make_prediction_frame()` 與 `predict.py` 會輸出：

- `raw_predicted_risk_level`
- `policy_risk_level`
- `extreme_risk_score`
- `extreme_risk_alert`
- `extreme_alert_threshold`
- `proba_0_low`
- `proba_1_mid`
- `proba_2_high`
- `proba_3_extreme`
- `model_risk_score_0_100`
- `top_shap_factors`

`extreme_alert_threshold` 只由 rolling temporal OOF 選擇，在 Recall ≥ 0.70 的候選中最大化 class 3 F1，再以 Precision 與最低 fold Recall 排序。

`model_risk_score_0_100` 是四類機率的期望風險等級縮放值，未經事故機率校準，不能稱為事故發生機率。

## 正式 artifacts

每個完整 run 至少包含模型、explainer、版本、模型與實驗比較、逐 fold 指標、policy 搜尋、extreme alert precision-recall 資料、113 年 development holdout 指標、混淆矩陣、消融、SHAP、逐路口預測、前 50 高風險路口、run manifest 與 `ml_report.md`。

`explainer.pkl` 使用：

- Logistic Regression：`shap.LinearExplainer`。
- Random Forest / Extra Trees / XGBoost：`shap.TreeExplainer`。

SHAP 目標固定為 policy multiplier 前的 class 3 模型輸出；逐筆 `top_shap_factors` 保留 feature、raw value、shap value、effect 與 target class。

## 已知限制

- 114 年原始資料結構異常，未可靠修復前不加入訓練或測試。
- 事故歸戶延續 100m BallTree 半徑與未匹配樣本排除。
- class 1/2 分位標籤跨年度可能波動，交通流量與衝突點等重要曝險特徵目前不足。
- 若 Macro F1 未達 0.65，報告必須明確標示未達標，不可使用 113 年回頭調參或更改 Label。
