# data/with108（實驗13 用，原 data/ 檔案不動）

- `run_pipeline_with108.py`：沿用資料組的 build_clean.py、aggregate_accidents.py，年份改為 108–113，在本資料夾內輸出。
- `accidents_with_intersection_全部重跑.csv`：上面流程的完整輸出（108–113）。
- `accidents_with_intersection.csv`：**實驗13 實際使用**＝重跑得到的 108 年 ＋ 既有官方 `data/accidents_with_intersection.csv` 的 109–113 年（原封不動）。
- 108 年原始資料只有 20 欄，缺光線、路面狀況、2-30日死亡人數等；這些欄位在 108 年為空值。

**發現（需資料組確認）**：用目前的 build_clean.py＋raw 檔重跑 109–113 年，與既有的 accidents_with_intersection.csv 有 1,929 件事故內容不同（112 年 1,151 件最多），各年歸戶成功件數也差數件到十數件。既有檔無法由目前程式與原始檔完全重現，可能是原始檔或程式版本不同。為了公平比較，實驗13 的 109–113 年完全沿用既有檔。
