# 在 Colab（或本機）執行 notebook

## 這是什麼
`ml/experiments/` 底下每個「單一模型檔」和「分析」都有對應的 `.ipynb`（共 14 個），由 `.py` 自動轉出。**程式只維護 `.py`，不要手改 `.ipynb`**（重新產生會覆蓋）。

| 想做什麼 | 開這個 |
|---|---|
| 總覽、看所有實驗結果表 | `ml/experiments/00_Colab快速開始.ipynb` |
| **引用兩年標籤到底有沒有幫助**（無洩漏，可引用） | `ml/experiments/實驗3_…/` 底下 4 個模型 |
| 重現歷史實驗 | `實驗0_…/`（單年）、`實驗2_…/`（⚠️ 兩年，有標籤重疊洩漏，只供歷史重現） |
| 看洩漏的證據 | `分析1_…/分析.ipynb` |

## 在 Colab 執行（三步驟）
1. 本機專案根目錄執行：`python colab/make_colab_package.py`，產生 `colab/colab_package.zip`（約 2.5MB，只含必要檔案）
2. 把 `colab_package.zip` 上傳到 Google Drive 的 **MyDrive 根目錄**（檔名不要改）
3. 在 Colab 開啟 notebook（Drive → 該 .ipynb 右鍵「開啟方式 → Google Colaboratory」），**由上而下依序執行**。第一格會掛載雲端硬碟、解壓縮、安裝 shap。

結果會自動複製到 Drive 的 `colab_results/`（Colab 的檔案在工作階段結束後會消失）。

## 在本機（VSCode / Jupyter）執行
把 Python 直譯器選成專案的 `.venv/bin/python` 後直接開 notebook 執行即可，第一格會自動偵測不在 Colab、找到專案根目錄。不用打包。

## 新增實驗後怎麼產生 notebook
```bash
python colab/make_notebooks.py         # 重新產生全部 notebook
python colab/make_colab_package.py     # 重新打包上傳用 zip
python colab/run_notebook_locally.py <notebook路徑>               # 上傳前在本機逐格執行驗證
python colab/run_notebook_locally.py <notebook路徑> --check-only  # 只檢查語法與環境設定
```

## 已驗證 / 未驗證（請看這段）
**已在本機驗證**
- 14 個 notebook 的 JSON 結構與語法
- 把上傳包解壓到全新資料夾（沒有 `.venv`、沒有模型檔），逐格執行 實驗3／實驗0／實驗2 的 Logistic Regression notebook 與快速開始 notebook，數字與本機原本的結果一致
- 其餘 notebook 只做了「結構＋語法＋環境設定格」檢查，沒有逐格跑完（與上面是同一份模板，差別只在模型）

**我沒有辦法驗證（沒有 Colab 可測）**
- 掛載 Google Drive、`pip install shap imbalanced-learn xgboost` 這兩段只在 Colab 分支執行
- 如果 `pip install` 後跳出「請重新啟動工作階段」，重啟後**從頭再跑一次**
- Colab 的套件版本與本專案固定的版本不同（見 notebook 的版本檢查格）。數字可能與本機有很小的差距（通常 <0.005），**逐位一致只有在版本相同時才會出現**，不代表程式有錯

## 不適合在 Colab 做的事
- `全流程_實驗N_….py`（含參數搜尋與 SHAP，實驗2 約 6 小時）沒有轉成 notebook，請在本機執行
- Colab 預設只有 2 顆 CPU，Random Forest / Extra Trees 各模型 notebook 會比本機慢；工作階段閒置會被斷線
