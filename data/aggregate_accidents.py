"""
[Pipeline 步驟④] 事故 → 路口 空間歸戶 (BallTree 最近鄰)

前置檔案:
  cleaned/clean_moto_accidents.csv  ... 當事人層級 (定義2, 車種只留C, 保留當事人序號)
  osm_intersections_real.csv        ... 已過濾 street_count>=3 的「真正路口」(刪除死巷)

輸出:
  accidents_with_intersection.csv   ... 事故層級, 每件事故一列, 含 nearest_osmid/dist_m/matched

重點 (踩過的坑):
  1. clean 檔是「當事人層級」, 一件多機車事故有多列 → 必須先 drop_duplicates(accident_id)
     去重成「事故層級」, 否則事故數會被重複計算, Label 灌水。
  2. 用 osm_intersections_real.csv (真正路口, street_count>=3), 不是 osm_intersections.csv
     (後者含約 13% 死巷端點, 會把事故誤配到非路口)。
  3. haversine 需弧度, 順序 = (緯度, 經度) = (座標-Y, 座標-X), 別填反。
  4. 半徑固定 100m (文獻建議 75-100m; 已確認不做敏感度調整)。
"""
import pandas as pd
import numpy as np
from sklearn.neighbors import BallTree

EARTH_R = 6_371_000
RADIUS = 100  # 固定 100m

# --- 讀資料 ---
df = pd.read_csv('cleaned/clean_moto_accidents.csv', encoding='utf-8-sig', low_memory=False)
real = pd.read_csv('osm_intersections_real.csv')   # 真正路口 (已刪死巷)

# --- 當事人層級 → 事故層級 (每件事故取當事人序號最小那列; 座標=機車位置) ---
acc = df.sort_values('當事人序號').drop_duplicates('accident_id', keep='first').copy()
agg = df.groupby('accident_id').agg(
    機車當事人數=('當事人為機車', 'sum'),
    受傷人數=('受傷人數', 'max'),
).reset_index()
acc = acc.drop(columns=['受傷人數']).merge(agg, on='accident_id', how='left')

# --- 清掉沒座標 / 明顯錯誤座標 ---
acc = acc.dropna(subset=['座標-X', '座標-Y'])
acc = acc[(acc['座標-Y'].between(20, 27)) & (acc['座標-X'].between(118, 123))]

# --- BallTree (真正路口, 弧度, 順序 = 緯度,經度) ---
tree = BallTree(np.radians(real[['y', 'x']].values), metric='haversine')
dist, idx = tree.query(np.radians(acc[['座標-Y', '座標-X']].values), k=1)

acc['nearest_osmid'] = real.iloc[idx.flatten()]['osmid'].values
acc['dist_m'] = dist.flatten() * EARTH_R
acc['matched'] = acc['dist_m'] <= RADIUS

# --- 存檔 ---
acc.to_csv('accidents_with_intersection.csv', index=False, encoding='utf-8-sig')

print(f'事故總數(去重後)：{len(acc)}')
print(f'在 {RADIUS}m 內成功歸戶：{int(acc["matched"].sum())} 筆 '
      f'({acc["matched"].mean()*100:.1f}%)')
print(f'有事故的路口：{acc.loc[acc["matched"], "nearest_osmid"].nunique()} / {len(real)}')
print(f'距離統計(公尺)：中位數 {acc["dist_m"].median():.1f}, 平均 {acc["dist_m"].mean():.1f}')
print('已存 accidents_with_intersection.csv')
