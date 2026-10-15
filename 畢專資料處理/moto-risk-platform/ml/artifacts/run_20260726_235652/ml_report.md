# ML 正式模型訓練報告

產生時間：2026-07-27 01:40:17

## 研究設計與資料切分

- 輸入檔：`ml/features/intersection_features_ml.csv`
- train label years：[110, 111, 112]
- temporal holdout / development holdout：[113]
- 選模依據：rolling temporal CV 的各 fold 平均 Macro F1；113 年未參與模型、特徵、參數、policy 或 alert threshold 選擇。
- primary label：零事故為 class 0；有事故路口依原始 danger score 三分位為 class 1/2/3，未修改 Label。
- 所有補值、標準化、重採樣與 class weight 均在各 temporal fold 的 fit years 內 fit。

## Rolling temporal CV 模型比較

| display_name | imbalance_strategy | selection_cv_mean_macro_f1 | selection_cv_min_fold_macro_f1 | selection_cv_recall_level_3 | selection_cv_min_fold_recall_level_3 | policy_constraints_met | selected_final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | balanced | 0.5061 | 0.4953 | 0.7266 | 0.6638 | True | True |
| Extra Trees | balanced | 0.5038 | 0.4952 | 0.7099 | 0.6510 | True | False |
| XGBoost | random_over | 0.4689 | 0.4285 | 0.7724 | 0.6516 | True | False |
| Logistic Regression | random_over | 0.4044 | 0.3833 | 0.7734 | 0.6167 | False | False |

## 正式部署模型

- 模型：Random Forest
- 參數：`{"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 3, "min_samples_split": 5, "n_estimators": 700}`
- 類別不平衡策略：balanced
- policy multipliers：`[1.0, 0.9, 0.9, 0.9]`
- rolling CV mean Macro F1：0.5061（目標 0.65，未達標）
- rolling CV pooled class 3 Recall：0.7266（目標 0.70，達標）
- rolling CV 最低 fold class 3 Recall：0.6638
- rolling CV high/extreme 合併 Recall：0.7554

### 各年度 fold

| fold | fit_years | validation_year | raw_macro_f1 | policy_macro_f1 | class_3_recall | high_or_extreme_2_3_recall |
| --- | --- | --- | --- | --- | --- | --- |
| fit_110_validate_111 | 110 | 111 | 0.4979 | 0.4953 | 0.8015 | 0.9082 |
| fit_110_111_validate_112 | 110,111 | 112 | 0.5129 | 0.5169 | 0.6638 | 0.6390 |

## 113 年 temporal holdout / development holdout

- 四分類 Macro F1：0.5116
- Balanced accuracy：0.5235
- class 3 Recall：0.6402
- class 3 Precision：0.6501
- class 1 Recall：0.1589
- class 2 Recall：0.4964
- high/extreme 合併 Recall：0.8226
- 獨立 extreme alert Recall：0.6566
- 獨立 extreme alert Precision：0.6479
- alert threshold：0.390332（只由 rolling temporal OOF 選定）

113 年結果已在過去迭代中被查看，故本報告不稱其為一次性 final test，也不以該結果回頭選模。

## 實驗模型與 soft voting

| display_name | experiment_type | selection_cv_mean_macro_f1 | selection_cv_recall_level_3 | policy_constraints_met |
| --- | --- | --- | --- | --- |
| Logistic Regression | primary_multiclass | 0.4044 | 0.7734 | False |
| Random Forest | primary_multiclass | 0.5061 | 0.7266 | True |
| Extra Trees | primary_multiclass | 0.5038 | 0.7099 | True |
| XGBoost | primary_multiclass | 0.4689 | 0.7724 | True |
| Hierarchical Random Forest | experimental_composite | 0.4898 | 0.7396 | True |
| Hierarchical Extra Trees | experimental_composite | 0.4836 | 0.7547 | True |
| Cumulative Ordinal Extra Trees | experimental_composite | 0.3771 | 0.9242 | True |
| RF/Extra Trees/XGBoost Soft Voting | experimental_soft_voting | 0.5061 | 0.7266 | True |

- soft-voting 相對最佳單一模型 CV 改善：+0.0000
- 部署決策：複合模型保留為 experimental；正式部署保留可直接使用正確 SHAP explainer 的最佳單一模型。

## 消融實驗

`history_accident_only` 固定為 hist_acc_count、hist_death_ratio、hist_injury_mean、hist_recent_acc_count、hist_recent_risk_level 五個特徵。

| experiment | feature_count | selection_cv_mean_macro_f1 | selection_cv_recall_level_3 | policy_constraints_met |
| --- | --- | --- | --- | --- |
| all_features | 29 | 0.5061 | 0.7266 | True |
| without_feature_year_count | 28 | 0.5026 | 0.7333 | True |
| without_time_weather | 19 | 0.5002 | 0.7229 | True |
| without_annualized_features | 26 | 0.5002 | 0.7440 | True |
| without_trend_features | 24 | 0.4986 | 0.7434 | True |
| without_recent_history | 25 | 0.4966 | 0.7295 | True |
| annualized_features_only | 3 | 0.4943 | 0.7289 | True |
| history_accident_only | 5 | 0.4866 | 0.7055 | True |
| road_geometry_only | 5 | 0.4229 | 0.7194 | True |

## 舊版與新版

- 舊版模型：Random Forest
- 舊版 CV Macro F1（舊口徑）：0.4983
- 舊版 113 年 Macro F1：0.5235
- 新版 rolling CV mean Macro F1：0.5061
- 新版 113 年 development holdout Macro F1：0.5116

## 結論與限制

Macro F1 未達標 0.65；class 3 Recall 達標 0.70。若 Macro F1 仍未達標，最可能限制是同一路口相鄰年度風險標籤波動、class 1/2 的 danger-score 分位邊界不穩定，以及現有道路靜態特徵對年度事故差異的辨識力有限。這些限制不能透過查看 113 年後調參、改 Label 或加入未來資訊規避。下一步應新增可驗證的交通流量、速限、路型衝突點與更長歷史序列，並以新增年度做真正前瞻驗證。

`model_risk_score_0_100` 是四類機率的期望風險等級縮放值，未經事故機率校準，不得稱為事故發生機率。
