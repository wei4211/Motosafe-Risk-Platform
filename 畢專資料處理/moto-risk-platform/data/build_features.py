"""
[Pipeline 步驟⑥] 特徵工程 → intersection_features.csv (交給 ML 組)

母體 = 全部真正路口 (osm_intersections_real.csv, 10,393 個)。
一個路口一列, 四維特徵 (v1: ①②③, POI④ 待補) + Label。

防洩漏時間窗口 (關鍵):
  特徵的時間窗口 與 Label 的時間窗口 必須錯開, 否則「用事故數預測事故數」→ F1 虛高。
  train: 特徵 109-111 / Label 112
  test : 特徵 110-112 / Label 113   (Label 年晚於 train, 驗證預測未來; 替代已排除的 114)

Label (risk_level, 0/1/2/3):
  danger_score = 0.7*z(標籤窗事故數) + 0.3*z(標籤窗死亡率)
  零膨脹處理: 標籤窗零事故 → class 0; 其餘按 danger_score 三分位 → 1/2/3
  (偏離「純四分位」, 因 ~45% 路口標籤年零事故會使四分位退化; 權重與切法待與 ML 組/教授確認)

輸入: accidents_with_intersection.csv, osm_intersections_real.csv, osm_roads.csv
輸出: intersection_features.csv (含 split 欄: train/test)
"""
import pandas as pd
import numpy as np

# 道路等級 → 序數 (越大路越主要)
ROAD_RANK = {'motorway': 7, 'trunk': 6, 'primary': 5, 'secondary': 4, 'tertiary': 3,
             'unclassified': 2, 'residential': 1, 'living_street': 1, 'service': 0}


def hrank(h):
    h = str(h).strip("[]'").split(',')[0].strip().strip("'").replace('_link', '')
    return ROAD_RANK.get(h, 1)


def build_road_features(roads):
    """把邊(edge)屬性聚合到節點(u,v)。"""
    roads = roads.copy()
    roads['rank'] = roads['highway'].apply(hrank)
    roads['lanes_n'] = pd.to_numeric(
        roads['lanes'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    roads['length'] = pd.to_numeric(roads['length'], errors='coerce')
    long = pd.concat([
        roads[['u', 'rank', 'lanes_n', 'length']].rename(columns={'u': 'osmid'}),
        roads[['v', 'rank', 'lanes_n', 'length']].rename(columns={'v': 'osmid'}),
    ])
    return long.groupby('osmid').agg(
        road_class_rank=('rank', 'max'),
        lanes_max=('lanes_n', 'max'),
        edge_len_mean=('length', 'mean'),
    ).reset_index()


def build_split(acc, nodes, roadf, geo, feat_years, label_year, split):
    fa = acc[acc['發生年度'].isin(feat_years)]
    la = acc[acc['發生年度'] == label_year]

    # ① 歷史事故特徵 (特徵窗)
    f1 = fa.groupby('nearest_osmid').agg(
        hist_acc_count=('accident_id', 'size'),
        hist_death_ratio=('是否死亡事故', 'mean'),
        hist_injury_mean=('受傷人數', 'mean'),
    ).reset_index().rename(columns={'nearest_osmid': 'osmid'})

    # Label 統計 (標籤窗)
    lab = la.groupby('nearest_osmid').agg(
        lab_count=('accident_id', 'size'),
        lab_death=('是否死亡事故', 'mean'),
    ).reset_index().rename(columns={'nearest_osmid': 'osmid'})

    # 母體 = 全部真路口
    df = (nodes[['osmid']]
          .merge(f1, on='osmid', how='left')
          .merge(roadf, on='osmid', how='left')
          .merge(geo, on='osmid', how='left')
          .merge(lab, on='osmid', how='left'))
    for c in ['hist_acc_count', 'hist_death_ratio', 'hist_injury_mean',
              'lab_count', 'lab_death']:
        df[c] = df[c].fillna(0)

    # ②道路特徵缺值處理: lanes_max 約 50% 缺(OSM 未標車道數), 用同道路等級的中位數補;
    #   road_class_rank / edge_len_mean 少數缺則用整體中位數。
    df['road_class_rank'] = df['road_class_rank'].fillna(df['road_class_rank'].median())
    df['edge_len_mean'] = df['edge_len_mean'].fillna(df['edge_len_mean'].median())
    df['lanes_max'] = df.groupby('road_class_rank')['lanes_max'].transform(lambda s: s.fillna(s.median()))
    df['lanes_max'] = df['lanes_max'].fillna(df['lanes_max'].median())

    # danger_score → risk_level
    def z(s):
        return (s - s.mean()) / s.std() if s.std() > 0 else s * 0
    df['danger_score'] = 0.7 * z(df['lab_count']) + 0.3 * z(df['lab_death'])
    has = df['lab_count'] > 0
    df['risk_level'] = 0
    q = df.loc[has, 'danger_score'].quantile([1/3, 2/3]).values
    df.loc[has, 'risk_level'] = (1
                                 + (df.loc[has, 'danger_score'] > q[0]).astype(int)
                                 + (df.loc[has, 'danger_score'] > q[1]).astype(int))
    df['split'] = split
    return df


def main():
    acc = pd.read_csv('accidents_with_intersection.csv', encoding='utf-8-sig', low_memory=False)
    acc = acc[acc['matched']].copy()          # 只用成功歸戶的事故
    nodes = pd.read_csv('osm_intersections_real.csv')
    roads = pd.read_csv('osm_roads.csv')

    roadf = build_road_features(roads)
    nodes['is_signalized'] = (nodes['highway'] == 'traffic_signals').astype(int)
    geo = nodes[['osmid', 'street_count', 'is_signalized']]

    train = build_split(acc, nodes, roadf, geo, [109, 110, 111], 112, 'train')
    test = build_split(acc, nodes, roadf, geo, [110, 111, 112], 113, 'test')
    out = pd.concat([train, test], ignore_index=True)

    # 交接給 ML 組: 只輸出 [主鍵 + 特徵 + 標籤 + split]。
    # 移除 lab_count / lab_death / danger_score —— 它們是「標籤窗」算出來的中間量,
    # 若被當特徵用 = Feature Leakage (用答案預測答案)。
    FEATURES = ['hist_acc_count', 'hist_death_ratio', 'hist_injury_mean',
                'road_class_rank', 'lanes_max', 'edge_len_mean',
                'street_count', 'is_signalized']
    out = out[['osmid'] + FEATURES + ['risk_level', 'split']]
    out.to_csv('intersection_features.csv', index=False, encoding='utf-8-sig')

    print('完成 → intersection_features.csv')
    for name, d in [('train (特徵109-111/Label112)', train), ('test (特徵110-112/Label113)', test)]:
        dist = d['risk_level'].value_counts().sort_index().to_dict()
        print(f'  {name}: {len(d)} 路口, risk_level 分布 {dist}')


if __name__ == '__main__':
    main()
