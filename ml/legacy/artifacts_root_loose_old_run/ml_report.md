# ML 組正式模型訓練報告

產生時間：2026-07-26 01:10:36

## 資料與切分

- 輸入檔：`ml/features/intersection_features_ml.csv`
- train windows：[110, 111, 112]
- final test window：[113]
- 選模方式：rolling temporal CV，只用 train windows 選模型、重採樣策略與 high-risk policy
- final test：模型選定後才對 `split=test` 評估一次
- 特徵數：19
- 目標：`risk_level`，0=低、1=中、2=高、3=極高

## 模型比較（CV，不使用 final test 選模型）

| display_name | resampling | selection_cv_macro_f1 | selection_cv_recall_level_3 | selected_final |
| --- | --- | --- | --- | --- |
| Random Forest | class_weight | 0.4983 | 0.7210 | True |
| Extra Trees | class_weight | 0.4971 | 0.7080 | False |
| XGBoost | none | 0.4937 | 0.7027 | False |
| Logistic Regression | class_weight | 0.4634 | 0.7058 | False |

## 最終模型與 final test

- 最終模型：Random Forest
- 重採樣策略：class_weight
- high-risk policy：`[1.0, 1.2, 1.2, 0.9]`
- SHAP 目標：class 3（極高風險）模型輸出，policy multiplier 前
- Macro F1：0.5235（計畫門檻 0.65，未達標）
- 極高風險 Recall：0.5907
- 高/極高合併 Recall：0.8094
- 中風險 Recall：0.3050
- 高風險 Recall：0.5031

解讀：高/極高合併召回表現較好，但極高風險單類 recall 與中風險辨識仍偏弱，四類別整體辨識未達 0.65。報告與簡報不可寫「量化指標已完全達標」。

## 消融實驗（固定正式模型設定，CV 重新選 policy）

| experiment | feature_count | selected_resampling | selection_cv_macro_f1 | selection_cv_recall_level_3 |
| --- | --- | --- | --- | --- |
| history_accident_only | 5 | class_weight | 0.5013 | 0.7061 |
| all_features | 19 | class_weight | 0.4983 | 0.7210 |
| without_hist_acc_count | 18 | class_weight | 0.4972 | 0.7150 |
| without_recent_history | 17 | class_weight | 0.4746 | 0.7352 |
| without_time_weather | 8 | class_weight | 0.4672 | 0.7825 |
| road_geometry_only | 5 | class_weight | 0.4262 | 0.7068 |

## 時間與天氣特徵狀態

本版已加入歷史尖峰、夜間、週末、雨天、濕滑路面、低光線事故比例與事故數，避免模型只剩 8 個靜態特徵。這些仍屬「歷史情境特徵」，尚不是中央氣象署即時 API 的動態天氣模型。若前後端要讓晴天/雨天即時切換後改變風險，下一步應在 API 層加入情境調整，或由資料組產生路口 × 情境的監督式資料列。

## 交接檔案

- `model_final.pkl`：模型、前處理器、特徵順序、policy 與 metadata
- `explainer.pkl`：真正 SHAP explainer bundle
- `intersection_risk_predictions.csv`：final test 預測、raw/policy 結果、SHAP top factors、座標
- `feature_importance_shap.csv/png`：class 3 SHAP 全域重要性
- `runtime_versions.json`：重現與部署版本
