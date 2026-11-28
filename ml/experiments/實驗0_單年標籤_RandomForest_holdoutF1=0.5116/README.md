# 實驗0：單年標籤（基準，官方版）

## 這是什麼實驗
用單一年份事故資料定義標籤，預測路口下一年度風險（低/中/高/極高）。比較 Logistic Regression、Random Forest、Extra Trees、XGBoost 四個模型，以 rolling temporal CV 選模，並做消融實驗與 SHAP 分析。

## 相對上一個實驗改了什麼
無（第一個實驗，作為基準）。

## 資料
- 特徵表：`ml/features/intersection_features_ml.csv`（41,572 列，29 個特徵）
- 標籤：單年（train 標籤年 110/111/112，holdout 標籤年 113）

## 一鍵重現與程式碼
- **各模型單獨一支檔案**：`random_forest.py`、`extra_trees.py`、`xgboost_model.py`、`logistic_regression.py`。用本實驗選出的參數只訓練該模型（不含參數搜尋與 SHAP，幾分鐘到幾十分鐘），並與原始實驗輸出的數字逐項比對（一致會顯示 ✓），結果存在 `結果/`
- **全流程重現：`全流程_實驗0_單年標籤_RandomForest.py`**（完整重跑：4 模型參數搜尋＋消融＋SHAP，需數小時；預設只預覽指令，加 `--run` 才真的跑）
- 該實驗當時的程式碼凍結在 `code_snapshot/ml/`，主程式會呼叫它（匯入的是快照內自己的 `risk_model.py`，不是最新版）

### 快照內容（`code_snapshot/ml/`）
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

## ⚠️ 各模型檔與原始數字的差距
各模型檔重新執行的結果與原始官方數字有小差距（最大 0.003），2026-10-16 調查後確認：官方 run 是在另一台 Windows 電腦（Python 3.13.3）訓練的，詳見 `ml/experiments/README.md` 的「各模型對照表」。官方數字以 `ml_report.md` 為準。
