"""把『周邊設施密度』特徵（實驗10）合併進特徵表，輸出 4 張新表（原表不動）。

  intersection_features_ml_poi.csv        單年標籤：原特徵 + 周邊設施
  intersection_features_ml_net_poi.csv    單年標籤：原特徵 + 路網位置 + 周邊設施
  intersection_features_ml_2yr_poi.csv     兩年標籤：原特徵 + 周邊設施
  intersection_features_ml_2yr_net_poi.csv 兩年標籤：原特徵 + 路網位置 + 周邊設施

列的順序與基礎表完全相同；合併後檢查列數不變、沒有缺值、基礎欄位的值完全沒被改動。
需先執行 ml/build_poi_features.py 與（實驗6 的）ml/merge_new_features.py。
用法（專案根目錄）：  python ml/merge_poi_features.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "ml" / "features"
POI = pd.read_csv(F / "poi_features.csv")
assert POI["osmid"].is_unique

for base_name, out_name in [
    ("intersection_features_ml.csv", "intersection_features_ml_poi.csv"),
    ("intersection_features_ml_net.csv", "intersection_features_ml_net_poi.csv"),
    ("intersection_features_ml_2yr.csv", "intersection_features_ml_2yr_poi.csv"),
    ("intersection_features_ml_2yr_net.csv", "intersection_features_ml_2yr_net_poi.csv"),
]:
    base = pd.read_csv(F / base_name, encoding="utf-8-sig")
    df = base.merge(POI, on="osmid", how="left", validate="m:1")
    assert len(df) == len(base), "列數改變"
    assert (df["osmid"].to_numpy() == base["osmid"].to_numpy()).all() and (df["window"].to_numpy() == base["window"].to_numpy()).all(), "列順序改變"
    assert df[base.columns].equals(base), "基礎欄位被改動"
    new_cols = [c for c in df.columns if c not in base.columns]
    assert new_cols == [c for c in POI.columns if c != "osmid"], new_cols
    assert not df[new_cols].isna().any().any(), "新欄位有缺值"
    df.to_csv(F / out_name, index=False, encoding="utf-8-sig")
    print(f"{out_name}: {len(df):,} 列，新增 {len(new_cols)} 欄（{base_name} 為基礎）")
