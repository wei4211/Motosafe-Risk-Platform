# 資料處理組 — 交接說明 (README)

> 專案：整合機器學習與地理資訊之機車路線風險評估平台
> 本文件說明**資料處理組做了什麼**、**每個重要檔案是什麼**、以及**對 ML 組的重要性**。

---

## 一、我們做了什麼（整體流程）

把政府開放的原始事故資料 + OpenStreetMap 路網，一路清洗、空間歸戶、特徵工程，
最後產出一張**以路口為單位、可直接訓練的特徵表** `intersection_features.csv` 交給 ML 組。

```
raw 原始事故(109-113)  ─┐
                        ├─→ 清洗(build_clean) ─→ 歸戶到路口(aggregate) ─→ 特徵工程(build_features)
OSM 路網(download_osm) ─┘                                                    ↓
                                                            intersection_features.csv  ← 交給 ML 組
```

### 過程中的 4 個關鍵決策（都影響資料正確性）
1. **機車事故定義**：以「該事故**任一當事人**是機車」認定，而非只看主要當事人。
   → 補回約 72% 被漏掉的「機車被撞」事故（機車常是第二當事人＝受害方）。
2. **排除 114 年**：114 年當事人序號全為 1、結構不完整、無法辨識多車事故，故排除。
3. **只用真正路口**：候選路口過濾 `street_count>=3`，排除死巷端點/退化節點（原始節點的 13%）。
4. **防洩漏時間窗口**：特徵與標籤的時間窗口刻意錯開，避免「用事故數預測事故數」的洩漏
   （前期原型曾因此 Macro F1 虛高到 1.0）。

---

## 二、檔案清單與說明

圖示：⭐=ML 組直接用　🔧=腳本　📦=中間產物　📊=分析

### ⭐ 交給 ML 組的檔案（最重要）
| 檔案 | 是什麼 | 對 ML 組的重要性 |
|---|---|---|
| `intersection_features.csv` | **最終特徵表**。10,393 路口 × (8 特徵 + `risk_level` + `split`)，train/test 各一份 | **這就是訓練資料**。`df[df.split=='train']` 即可開始訓練，目標欄位 `risk_level`(0-3) |
| `intersection_features_說明.md` | 上表的**欄位字典**：逐欄定義、Label 算法、必讀注意事項 | 用資料前**務必先讀**，尤其「用 split 分 train/test」「別把事故數當答案代理」「SMOTE」 |

### 🔧 腳本（可重現整條流程）
| 檔案 | 做什麼 |
|---|---|
| `build_clean.py` | ①raw → `cleaned/clean_moto_accidents.csv`（定義2、車種只留C、保留當事人序號） |
| `download_osm.py` | ②OSM → `osm_intersections.csv` / `osm_roads.csv` |
| `filter_intersections.py` | ③過濾真正路口 → `osm_intersections_real.csv` |
| `aggregate_accidents.py` | ④事故歸戶到路口 → `accidents_with_intersection.csv`（去重、真路口、100m） |
| `build_features.py` | ⑥特徵工程 → `intersection_features.csv` |

### 📦 中間產物
| 檔案 | 是什麼 | 對 ML 組的重要性 |
|---|---|---|
| `cleaned/clean_moto_accidents.csv` | 清洗後機車事故（當事人層級，150,871 列 / 104,810 事故） | 追溯原始事故、或想改 Label 定義時的來源 |
| `osm_intersections_real.csv` | 真正路口母體（10,393 個，含經緯度） | 特徵表每列的 `osmid` 對應到這裡；**推論時把預測結果貼回地圖**要用它的座標 |
| `osm_roads.csv` | 路網「邊」（道路等級、車道、長度） | 未來要做「路徑風險加權」(2.8 節) 時，routing 的邊屬性來源 |
| `accidents_with_intersection.csv` | 每件事故 + 歸到哪個路口 | 想看某路口有哪些事故、做 SHAP 個案解釋時可回查 |

### 📊 分析
| 檔案 | 是什麼 |
|---|---|
| `analysis/eda_overview.png` | 特徵表 EDA 總覽（分布、各風險等級特徵、相關性） |
| `analysis/unit_comparison.*` | 「路口 vs 路段」為單位的稀疏度對照（研究單位決策依據） |

---

## 三、如何重現（在 `data/` 資料夾）

```powershell
python build_clean.py            # ① 清洗
python download_osm.py           # ② 下載路網(已有檔可略過)
python filter_intersections.py   # ③ 過濾真正路口
python aggregate_accidents.py    # ④ 歸戶
python build_features.py         # ⑥ 特徵工程
```

---

## 四、給 ML 組的重點提醒

1. **切分**：用 `split` 欄分 train/test，**不要自己隨機切**（會破壞時間切分、造成洩漏）。
   - train：特徵 109–111 / Label 112
   - test ：特徵 110–112 / Label 113
2. **不平衡**：`risk_level=0` 約 45%，高風險少 → 建議 SMOTE，特別看高風險類別 Recall。
3. **無洩漏欄位**：交接檔已移除 `lab_count`/`danger_score` 等標籤窗中間量，可安心全欄當特徵
   （`osmid` 除外，那是主鍵）。
4. **待與教授確認**（見說明文件第五節）：Label 零膨脹處理、danger_score 權重、同路口 train/test。

## 五、尚未完成（v2 待補）
- **④ 周邊設施密度（POI）**：學校/夜市/商圈密度，需 Overpass API，尚未加入特徵。
- **GIS 深化**：Hot Spot Analysis (Getis-Ord Gi*)、KDE（構想書 2.2 承諾項）。
