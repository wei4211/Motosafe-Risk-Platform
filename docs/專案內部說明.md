# 整合機器學習與地理資訊之機車路線風險評估平台

東吳大學資料科學系畢業專題。用台北市 109–113 年機車事故資料，預測路口風險等級（低／中／高／極高），再做成路線風險評估網站。

## 資料夾地圖（先看這張）

```
畢專資料處理_train/
├── README.md              ← 你現在看的這份
├── docs/                  文件（不是程式）
│   ├── 構想書/              原始計畫書 PDF / Word
│   ├── 諮詢紀錄/            14 週規劃（融合版＝現用；同學原版＝參考）
│   ├── 專案進度說明.md       目前做到哪、還沒做什麼（交給 GPT 看這份）
│   └── ML實驗紀錄.md        每個 ML 實驗的完整數據與過程
├── data/                  資料處理組：清洗 → 路口歸戶 → 特徵表
├── ml/                    ML 組：訓練模型
│   ├── *.py                 最新版程式碼
│   ├── features/            訓練用特徵表（單年 / 兩年標籤各一份）
│   ├── experiments/         ★ 每個實驗一個資料夾：說明 + 當時的程式碼快照
│   ├── route/               ★ 路線規劃、決策評估、平台雛形（網頁要用的資料在這裡）
│   ├── artifacts/           ★ 實驗輸出（報告、指標、模型）：run_* 資料夾 + latest_run.json
│   └── legacy/              更早的舊版輸出（隔離保存，平常不用看）
├── backend/               後端（還沒開始）
└── frontend/              前端（還沒開始）
```

## 我想要…… 該看哪裡

| 我想要 | 去這裡 |
|---|---|
| **接手做網頁** | **`docs/網頁組交接說明.md`** |
| 了解整個專案現況 | `docs/專案進度說明.md`（較舊，最新進度以 `ml/experiments/README.md` 為準） |
| 看每個實驗改了什麼、分數多少 | `ml/experiments/README.md`（總表）→ 點進各實驗 |
| 查某個實驗的完整原始數據 | `docs/ML實驗紀錄.md`，或 `ml/artifacts/<run>/ml_report.md` |
| 看某個實驗的某個模型 | `ml/experiments/實驗N_…/random_forest.py`（或 extra_trees / xgboost_model / logistic_regression），每個模型一支、幾分鐘跑完 |
| 完整重跑某個實驗 | `ml/experiments/實驗N_…/全流程_實驗N_….py`（加 `--run` 才執行，需數小時），當時的程式碼在 `code_snapshot/ml/` |
| 寫報告需要引用數字 | `docs/ML實驗紀錄.md`（已核對過原始檔） |
| 看所有模型與設定、成績（程式自動由結果檔產生） | `docs/模型總表.md`（重新產生：`python ml/experiments/產生模型總表.py`） |
| 在 Colab 執行 | `colab/README.md`（三步驟；notebook 在 `ml/experiments/` 各實驗資料夾，從 `00_Colab快速開始.ipynb` 開始） |
| 看資料處理怎麼做 | `data/README.md` |
| 對照原始計畫 | `docs/構想書/修訂版v2.pdf` |

## 目前的實驗（簡表）

> 這張簡表只到實驗7；實驗8–26 與分析1–4 見 `ml/experiments/README.md`。

| 實驗 | 改了什麼 | 模型 | Holdout Macro F1 | 備註 |
|---|---|---|---|---|
| 0 | 單年標籤（基準，官方版） | Random Forest | 0.5116（含 policy） | 乾淨 |
| 1 | 標籤改兩年（樹深度不限）→ 失敗中止 | — | — | 數據遺失 |
| 2 | 樹深度上限 20 層 | Extra Trees | 0.5602 | ⚠️ 訓練/測試標籤時間重疊，偏高，不可引用 |
| 3 | 無洩漏協定重新比較兩年 vs 單年 | 4 個模型 | 兩年 RF 0.562／單年 RF 0.517（原始 argmax） | ✅ 要引用兩年標籤的效果請用這個 |
| 4 | 路網 GNN（GraphSAGE／GCN）vs MLP、隨機圖控制組 | 2 個 GNN + 2 個控制組 | 單年 GraphSAGE 0.5234／兩年 0.5591（原始 argmax） | ✅ GNN 沒有明顯優於傳統模型 |
| 5 | GNN 調參（單年標籤乾淨 CV 選參數） | 同實驗4 | 單年 GraphSAGE 0.5168（調參後） | ✅ CV 進步但 holdout 無改善 |
| 6 | 新增特徵：路網位置（6欄）、鄰居事故（5欄） | 4 個傳統模型 | 例如 RF 兩年 0.5620→0.5687（+兩者） | ✅ 只有『路網位置』在 CV 一致小幅進步（+0.002～0.004），『鄰居事故』CV 反而下降；進步都很小 |
| 7 | 經驗貝氏收縮特徵（3欄，不新增資料集） | 4 個傳統模型 | 最高仍為 RF 兩年 0.5686（+路網位置） | ✅ 對 RF／ET／LR 的 CV 沒有幫助；XGBoost 例外但不可靠。與既有年均事故率相關 0.994，幾乎重複 |

`ml/artifacts/latest_run.json` 目前指向**實驗0**（單年標籤 Random Forest，無洩漏）。程式已加入防線：訓練窗標籤晚於評估窗特徵時會直接報錯。

## 怎麼跑（在這個根目錄執行）

```bash
source .venv/bin/activate          # 啟用專屬虛擬環境（VSCode 直譯器也選 .venv/bin/python）
python ml/build_ml_features.py                  # 單年標籤特徵表
python ml/build_ml_features.py --label-span 2   # 兩年標籤特徵表
python ml/train_models.py --data ml/features/intersection_features_ml_2yr.csv
```

## 兩個要知道的事
- **模型檔（`.pkl`）不在 git 裡**（單檔最大 1.4GB），只存在本機 `ml/artifacts/` 的 run 資料夾內，要自己備份。程式碼、數據、報告都有 git。
- `data/` 裡腳本和 csv 混放是刻意的：那些腳本用「同資料夾檔名」讀寫，拆開會壞，所以沒動。

## 版本控制規則
每個新實驗：**改程式碼前先 commit 一次 → 在 `ml/experiments/` 建新資料夾存快照 → 跑完寫 README 再 commit**。失敗的實驗也保留。
