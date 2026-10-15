# 實驗2：兩年標籤，樹深度上限 20 層（完成）

## 這是什麼實驗
與實驗1 完全相同的資料與流程，只修正「樹深度不限導致 SHAP 算不完」的問題，並完整跑完。

## 相對上一個實驗（實驗1）改了什麼
`train_models.py` 中 Random Forest 與 Extra Trees 的 `max_depth` 搜尋範圍：`[8, 12, 16, None]` → `[8, 12, 16, 20]`。其餘不變。

## 資料
`ml/features/intersection_features_ml_2yr.csv`（與實驗1相同）

## 程式碼（`code_snapshot/`）
現行版本，為當時實際使用的檔案（非還原）。

## 指令
```
python ml/train_models.py --data ml/features/intersection_features_ml_2yr.csv --run-id run_2yr_label_span_depth_capped_20260922_101254
python ml/finalize_run.py --run-dir ml/artifacts/run_2yr_label_span_depth_capped_20260922_101254 --data ml/features/intersection_features_ml_2yr.csv
```
第一階段（訓練）跑約 2 小時 20 分後，在逐筆 SHAP 匯出步驟被手動中止；第二階段用 `finalize_run.py` 續跑，載入已存檔模型，只補算 SHAP 與產出報告（約 3 小時 40 分）。兩階段數字完全一致。

## 數據位置
`ml/artifacts/run_2yr_label_span_depth_capped_20260922_101254/`（含 `ml_report.md`、`run_manifest.json`）

## 關鍵數字（已對照 `ml_report.md`、`model_comparison.csv`）
| 項目 | 數值 |
|---|---|
| 最終模型 | Extra Trees（`max_depth=20, max_features=0.8, min_samples_leaf=1, n_estimators=700`，不平衡處理 none） |
| CV Macro F1 | 0.6228 ⚠️ 只有 1 個 fold，存疑 |
| Holdout（113 年）Macro F1 | 0.5602 |
| Holdout 中風險(1) Recall | 0.4247 |
| Holdout 極高風險(3) Recall | 0.5926 |
| 目標 Macro F1 0.65 | 未達標 |

## 與實驗0 對照
| | 實驗0（單年 RF） | 實驗2（兩年 ET） |
|---|---|---|
| Holdout Macro F1 | 0.5116 | 0.5602 |
| 中風險 Recall | 0.1589 | 0.4247 |
| 極高風險 Recall | 0.6402 | 0.5926（下降） |

## ⚠️ 紅旗
兩年標籤使 CV 只剩 1 個 fold；消融實驗中「只用 5 個道路幾何特徵」的 CV Macro F1（0.6878）竟高於全部特徵（0.6228），與實驗0（該組最差，0.4229）方向相反，高度疑似單一 fold 的統計雜訊。**CV 分數不建議引用，以 holdout 數字為準。** 預測語意也由「下一年風險」變成「未來兩年風險」。
