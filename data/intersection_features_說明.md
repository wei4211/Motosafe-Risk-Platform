# `intersection_features.csv` 欄位說明文件

> 資料處理組 → ML 組 交接文件
> 產生腳本：`build_features.py`（可重跑）

## 一、這份檔案是什麼

以**路口**為單位的機器學習特徵表。每一列 = 一個台北市真正路口（street_count≥3）。
ML 組的任務：用這些特徵預測 `risk_level`（四類危險等級）。

- **母體**：10,393 個真正路口
- **列數**：20,786（train 10,393 + test 10,393，同一批路口、不同時間窗口）
- **目標欄位（Label）**：`risk_level`
- **切分欄位**：`split`（`train` / `test`）

## 二、⚠️ 使用前必讀（3 件事）

1. **特徵 vs 標籤，時間窗口是錯開的（防洩漏設計）**
   | split | 特徵時間窗口 | Label 時間窗口 |
   |---|---|---|
   | train | 109–111 年 | 112 年 |
   | test  | 110–112 年 | 113 年 |
   請**務必用 `split` 欄分開 train/test**，不要自己重新隨機切分，否則會破壞時間切分、造成資訊外洩。

2. **不要把任何「事故數」類特徵當成答案的代理**
   `hist_acc_count` 是**特徵窗**的事故數（合法特徵）；它和 Label 不同窗口，所以能用。
   本檔**已刻意移除** `lab_count` / `danger_score` 等標籤窗中間量，就是為了避免「用答案預測答案」（前期原型曾因此 Macro F1 虛高到 1.0）。

3. **類別不平衡**：`risk_level=0`（低風險）約佔 45%，高風險類別少。
   建議照構想書用 **SMOTE** 對高風險類別過採樣，並特別關注高風險類別的 **Recall**。

## 三、欄位定義

### 主鍵
| 欄位 | 型別 | 說明 |
|---|---|---|
| `osmid` | int | 路口唯一 ID（對應 `osm_intersections_real.csv`），**不是特徵**，勿投入模型 |

### 特徵（8 個，全部無缺值）
| 欄位 | 型別 | 維度 | 說明 |
|---|---|---|---|
| `hist_acc_count` | int | ①歷史事故 | 特徵窗內歸戶到此路口的機車事故數（**最強特徵**，ρ≈0.73） |
| `hist_death_ratio` | float | ①歷史事故 | 特徵窗內事故的死亡事故佔比（0–1）。死亡罕見（0.26%），訊號較弱 |
| `hist_injury_mean` | float | ①歷史事故 | 特徵窗內事故的平均受傷人數 |
| `road_class_rank` | int | ②道路 | 道路等級序數：0=service…1=residential…3=tertiary…5=primary…7=motorway（取路口連接道路的最高等級） |
| `lanes_max` | float | ②道路 | 連接道路最大車道數。**原始 OSM 約 50% 缺，已用「同道路等級中位數」補值** |
| `edge_len_mean` | float | ②道路 | 連接路段平均長度（公尺） |
| `street_count` | int | ③幾何 | 路口岔路數（≥3；3=T字、4=十字…） |
| `is_signalized` | int | ③幾何 | 是否有號誌（1=有紅綠燈，0=無）。註：正相關，因號誌多裝在繁忙大路口，非因果 |

### 目標
| 欄位 | 型別 | 說明 |
|---|---|---|
| `risk_level` | int | 危險等級：**0=低（標籤窗零事故）／1=中／2=高／3=極高** |
| `split` | str | `train` 或 `test` |

## 四、`risk_level` 是怎麼算出來的

1. 在**標籤窗**（train=112、test=113）統計每個路口的事故數 `lab_count` 與死亡率 `lab_death`。
2. `danger_score = 0.7 × z(lab_count) + 0.3 × z(lab_death)`（z = 標準化）。
3. 分四類（**零膨脹處理**）：
   - 標籤窗**零事故**的路口 → `risk_level = 0`（約 45%）
   - 其餘有事故的路口，按 `danger_score` **三分位**切 → 1 / 2 / 3

`risk_level` 分布（train）：`{0: 4845, 1: 1900, 2: 1926, 3: 1722}`

## 五、🔶 待與教授 / ML 組確認的設計選擇

1. **Label 零膨脹處理**：因約 45% 路口標籤年零事故，純四分位會退化，故改用「0 類 + 其餘三分位」。這偏離構想書寫的「純四分位」，**需教授確認**。
2. **danger_score 權重** 0.7 / 0.3 為暫定，ML 組可調整後重跑 `build_features.py`。
3. **同一路口同時在 train 與 test**：時間切分下屬正常（用過去預測未來），但與構想書「避免同路口同時出現」的敘述需對齊說明。

## 六、特徵與 risk_level 的相關性（EDA 參考，Spearman ρ）

| 特徵 | ρ | 特徵 | ρ |
|---|---|---|---|
| hist_acc_count | +0.73 | street_count | +0.27 |
| hist_injury_mean | +0.46 | edge_len_mean | +0.27 |
| road_class_rank | +0.38 | lanes_max | +0.21 |
| is_signalized | +0.37 | hist_death_ratio | +0.10 |

所有特徵皆與危險度正相關，方向合理。詳見 `analysis/eda_overview.png`。

## 七、尚未納入（v2 待補）
- **④ 周邊設施密度（POI）**：學校 / 夜市 / 商圈密度，需另用 Overpass API 查詢，目前尚未加入。
