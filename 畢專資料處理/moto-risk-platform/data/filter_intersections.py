"""
[Pipeline 步驟③] 過濾出「真正路口」

download_osm.py 產出的 osm_intersections.csv 含約 13% 非路口節點:
  street_count==1 (死巷端點, 多為市界裁切的假端點)
  street_count==2 (路段中間的過渡點, 非交岔)
這些若留作歸戶目標, 事故會被誤配到非路口, 污染路口風險定義。

路口定義: street_count >= 3 (能往 3 個以上方向 = 交岔路口)。

輸入: osm_intersections.csv
輸出: osm_intersections_real.csv
"""
import pandas as pd

MIN_STREET_COUNT = 3


def main():
    inter = pd.read_csv('osm_intersections.csv')
    real = inter[inter['street_count'] >= MIN_STREET_COUNT].copy()
    real.to_csv('osm_intersections_real.csv', index=False)
    print(f'全部節點: {len(inter)}  →  真正路口(street_count>={MIN_STREET_COUNT}): {len(real)}')
    print(f'  移除非路口: {len(inter) - len(real)} '
          f'({(len(inter) - len(real)) / len(inter) * 100:.1f}%)')
    print('已存 osm_intersections_real.csv')


if __name__ == '__main__':
    main()
