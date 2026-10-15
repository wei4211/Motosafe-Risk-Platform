# ML 正式模型訓練報告

產生時間：2026-09-23 04:23:37

## 研究設計與資料切分

- 輸入檔：`ml/features/intersection_features_ml_2yr.csv`
- train label years：[111, 112]
- temporal holdout / development holdout：[113]
- 選模依據：rolling temporal CV 的各 fold 平均 Macro F1；113 年未參與模型、特徵、參數、policy 或 alert threshold 選擇。
- primary label：零事故為 class 0；有事故路口依原始 danger score 三分位為 class 1/2/3，未修改 Label。
- 所有補值、標準化、重採樣與 class weight 均在各 temporal fold 的 fit years 內 fit。

## Rolling temporal CV 模型比較

| display_name | imbalance_strategy | selection_cv_mean_macro_f1 | selection_cv_min_fold_macro_f1 | selection_cv_recall_level_3 | selection_cv_min_fold_recall_level_3 | policy_constraints_met | selected_final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Extra Trees | none | 0.6228 | 0.6228 | 0.7202 | 0.7202 | True | True |
| Random Forest | none | 0.6042 | 0.6042 | 0.7411 | 0.7411 | True | False |
| XGBoost | none | 0.5790 | 0.5790 | 0.7696 | 0.7696 | True | False |
| Logistic Regression | none | 0.5722 | 0.5722 | 0.7017 | 0.7017 | True | False |

## 正式部署模型

- 模型：Extra Trees
- 參數：`{"max_depth": 20, "max_features": 0.8, "min_samples_leaf": 1, "n_estimators": 700}`
- 類別不平衡策略：none
- policy multipliers：`[1.0, 1.7, 1.7, 1.5]`
- rolling CV mean Macro F1：0.6228（目標 0.65，未達標）
- rolling CV pooled class 3 Recall：0.7202（目標 0.70，達標）
- rolling CV 最低 fold class 3 Recall：0.7202
- rolling CV high/extreme 合併 Recall：0.8472

### 各年度 fold

| fold | fit_years | validation_year | raw_macro_f1 | policy_macro_f1 | class_3_recall | high_or_extreme_2_3_recall |
| --- | --- | --- | --- | --- | --- | --- |
| fit_111_validate_112 | 111 | 112 | 0.6120 | 0.6228 | 0.7202 | 0.8472 |

## 113 年 temporal holdout / development holdout

- 四分類 Macro F1：0.5602
- Balanced accuracy：0.5569
- class 3 Recall：0.5926
- class 3 Precision：0.7428
- class 1 Recall：0.4247
- class 2 Recall：0.5028
- high/extreme 合併 Recall：0.8087
- 獨立 extreme alert Recall：0.6228
- 獨立 extreme alert Precision：0.7517
- alert threshold：0.426952（只由 rolling temporal OOF 選定）

113 年結果已在過去迭代中被查看，故本報告不稱其為一次性 final test，也不以該結果回頭選模。

## 實驗模型與 soft voting

| display_name | experiment_type | selection_cv_mean_macro_f1 | selection_cv_recall_level_3 | policy_constraints_met |
| --- | --- | --- | --- | --- |
| Logistic Regression | primary_multiclass | 0.5722 | 0.7017 | True |
| Random Forest | primary_multiclass | 0.6042 | 0.7411 | True |
| Extra Trees | primary_multiclass | 0.6228 | 0.7202 | True |
| XGBoost | primary_multiclass | 0.5790 | 0.7696 | True |
| Hierarchical Random Forest | experimental_composite | 0.6007 | 0.7107 | True |
| Hierarchical Extra Trees | experimental_composite | 0.6218 | 0.7172 | True |
| Cumulative Ordinal Extra Trees | experimental_composite | 0.6107 | 0.7451 | True |
| RF/Extra Trees/XGBoost Soft Voting | experimental_soft_voting | 0.6312 | 0.7127 | True |

- soft-voting 相對最佳單一模型 CV 改善：+0.0084
- 部署決策：複合模型保留為 experimental；正式部署保留可直接使用正確 SHAP explainer 的最佳單一模型。

## 消融實驗

`history_accident_only` 固定為 hist_acc_count、hist_death_ratio、hist_injury_mean、hist_recent_acc_count、hist_recent_risk_level 五個特徵。

| experiment | feature_count | selection_cv_mean_macro_f1 | selection_cv_recall_level_3 | policy_constraints_met |
| --- | --- | --- | --- | --- |
| road_geometry_only | 5 | 0.6878 | 0.8050 | True |
| without_recent_history | 25 | 0.6405 | 0.7107 | True |
| without_feature_year_count | 28 | 0.6280 | 0.7287 | True |
| all_features | 29 | 0.6228 | 0.7202 | True |
| without_annualized_features | 26 | 0.6218 | 0.7202 | True |
| without_time_weather | 19 | 0.6132 | 0.7227 | True |
| without_trend_features | 24 | 0.6119 | 0.7312 | True |
| annualized_features_only | 3 | 0.5764 | 0.7082 | True |
| history_accident_only | 5 | 0.5321 | 0.7835 | True |

## 舊版與新版

- 舊版模型：Random Forest
- 舊版 CV Macro F1（舊口徑）：0.4983
- 舊版 113 年 Macro F1：0.5235
- 新版 rolling CV mean Macro F1：0.6228
- 新版 113 年 development holdout Macro F1：0.5602

## 結論與限制

Macro F1 未達標 0.65；class 3 Recall 達標 0.70。若 Macro F1 仍未達標，最可能限制是同一路口相鄰年度風險標籤波動、class 1/2 的 danger-score 分位邊界不穩定，以及現有道路靜態特徵對年度事故差異的辨識力有限。這些限制不能透過查看 113 年後調參、改 Label 或加入未來資訊規避。下一步應新增可驗證的交通流量、速限、路型衝突點與更長歷史序列，並以新增年度做真正前瞻驗證。

`model_risk_score_0_100` 是四類機率的期望風險等級縮放值，未經事故機率校準，不得稱為事故發生機率。
