# 實驗1：兩年標籤，樹深度不限（失敗中止）

## 這是什麼實驗
把標籤時間窗從一年改成連續兩年（降低零事故路口比例、減少標籤隨年度跳動），其餘流程與實驗0 相同，用新標籤重跑完整訓練。

## 相對上一個實驗（實驗0）改了什麼
- `build_ml_features.py` 新增 `--label-span {1,2}`，產出兩年標籤特徵表
- `train_models.py` **沒有改**，超參數搜尋範圍仍含 `max_depth=None`

## 資料
- 特徵表：`ml/features/intersection_features_ml_2yr.csv`（31,179 列 = 3 個 window × 10,393 路口；holdout 零事故比例 33.8%）

## 一鍵重現與程式碼
- **本實驗沒有各模型檔**：當時只有 Extra Trees 的參數被記下，其他三個模型的參數與所有分數都隨資料夾刪除而遺失，無法重建
- **全流程重現：`全流程_實驗1_兩年標籤_樹深度不限_失敗中止.py`**（完整重跑：4 模型參數搜尋＋消融＋SHAP，需數小時；預設只預覽指令，加 `--run` 才真的跑）
- 該實驗當時的程式碼凍結在 `code_snapshot/ml/`，主程式會呼叫它（匯入的是快照內自己的 `risk_model.py`，不是最新版）

### 快照內容（`code_snapshot/ml/`）
- `build_ml_features.py`、`smoke_tests.py`：新版（支援兩年標籤）
- `train_models.py`：與實驗0 相同（搜尋範圍含 `None`），為事後還原，說明同實驗0
- 其餘檔案未修改

## 指令
```
python ml/build_ml_features.py --label-span 2
python ml/train_models.py --data ml/features/intersection_features_ml_2yr.csv --run-id run_2yr_label_span_<時間戳>
```

## 結果：失敗中止
模型比較階段選出 Extra Trees（`max_depth=None, max_features=0.8, min_samples_leaf=1, n_estimators=700`）。最後對 holdout 全部約 1 萬筆路口逐筆計算 SHAP 時卡住，超過 6 小時仍未完成，手動中止。

原因：不限深度配上 `min_samples_leaf=1`，樹極深、葉節點暴增；TreeSHAP 運算量約與（樹數 × 葉節點數 × 深度²）成正比，因此失控。

## 數據保留狀況（誠實紀錄）
- ✅ 已核實：勝出模型是 Extra Trees、參數如上
- ❌ 未核實／已遺失：各模型的實際 Macro F1 等分數。中止後清理時把 run 資料夾刪掉，沒有先把分數讀出來記錄，**無法補回**
- 當時同時有兩個重複的訓練進程在跑（一個是誤判已結束而殘留的孤兒進程），皆已終止

## 後續
→ 實驗2：把 `max_depth` 搜尋範圍的 `None` 拿掉，改上限 20。
