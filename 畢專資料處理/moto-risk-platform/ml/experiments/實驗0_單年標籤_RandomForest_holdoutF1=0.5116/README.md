# 實驗0：單年標籤（基準，官方版）

## 這是什麼實驗
用單一年份事故資料定義標籤，預測路口下一年度風險（低/中/高/極高）。比較 Logistic Regression、Random Forest、Extra Trees、XGBoost 四個模型，以 rolling temporal CV 選模，並做消融實驗與 SHAP 分析。

## 相對上一個實驗改了什麼
無（第一個實驗，作為基準）。

## 資料
- 特徵表：`ml/features/intersection_features_ml.csv`（41,572 列，29 個特徵）
- 標籤：單年（train 標籤年 110/111/112，holdout 標籤年 113）

## 程式碼（`code_snapshot/`）
- `build_ml_features.py`：舊版，時間窗寫死在 `WINDOWS` 常數，沒有 `--label-span`
- `train_models.py`：舊版，`max_depth` 搜尋範圍含 `None`（不限深度）
- `smoke_tests.py`：舊版（`make_label` 傳單一年份）
- ⚠️ **這三個檔是 2026-09-22 事後還原的**（我們當時直接在原檔上修改、沒有先備份），做法是把當天修改過的地方逐處反向還原。已驗證：還原的 `build_ml_features.py` 重新產生的特徵表與 `intersection_features_ml.csv` 逐列逐欄完全一致（41,572 列）。`train_models.py` 與現行版僅差 `max_depth` 兩處。但「它確實就是 7 月跑出 run_20260726_235652 的那份檔案」無法完全證明（訓練需 1 小時 43 分，未重跑驗證）。
- `risk_model.py`、`finalize_run.py`、`predict.py`、`requirements.txt`：從未修改過，與當時相同

## 指令
預設參數（`python ml/build_ml_features.py`、`python ml/train_models.py`）。該次 `run_manifest.json` 有 `resumed_postprocessing: true`，代表曾用 `finalize_run.py` 續跑收尾。當時實際輸入的完整指令無紀錄，無法核實。

## 數據位置
`ml/artifacts/run_20260726_235652/`

## 關鍵數字（已逐項對照 `ml_report.md`、`model_comparison.csv`、`run_manifest.json`）
| 項目 | 數值 |
|---|---|
| 最終模型 | Random Forest（`max_depth=12, max_features="sqrt", min_samples_leaf=3, min_samples_split=5, n_estimators=700`，balanced） |
| Rolling CV mean Macro F1 | 0.5061（2 個 fold） |
| Holdout（113 年）Macro F1 | 0.5116 |
| Holdout 中風險(1) Recall | 0.1589 |
| Holdout 極高風險(3) Recall | 0.6402 |
| 目標 Macro F1 0.65 | 未達標 |
