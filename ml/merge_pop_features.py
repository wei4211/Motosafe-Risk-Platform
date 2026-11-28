"""把『里人口特徵』（ml/build_pop_features.py）合併進特徵表，輸出新表（原表不動）。

  intersection_features_ml_pop.csv / _ml_net_poi_pop.csv
  intersection_features_ml_2yr_pop.csv / _ml_2yr_net_poi_pop.csv
需先執行 build_pop_features.py 與 merge_poi_features.py。合併後檢查列數、順序、原欄位、缺值。
用法（專案根目錄）：  python ml/merge_pop_features.py
"""
from pathlib import Path

import pandas as pd

F = Path(__file__).resolve().parents[1] / "ml" / "features"
POP = pd.read_csv(F / "pop_features.csv")
assert POP["osmid"].is_unique
for base_name, out_name in [
    ("intersection_features_ml.csv", "intersection_features_ml_pop.csv"),
    ("intersection_features_ml_net_poi.csv", "intersection_features_ml_net_poi_pop.csv"),
    ("intersection_features_ml_2yr.csv", "intersection_features_ml_2yr_pop.csv"),
    ("intersection_features_ml_2yr_net_poi.csv", "intersection_features_ml_2yr_net_poi_pop.csv"),
]:
    base = pd.read_csv(F / base_name, encoding="utf-8-sig")
    df = base.merge(POP, on="osmid", how="left", validate="m:1")
    assert len(df) == len(base) and (df["osmid"].to_numpy() == base["osmid"].to_numpy()).all() and (df["window"].to_numpy() == base["window"].to_numpy()).all()
    assert df[base.columns].equals(base), "基礎欄位被改動"
    new_cols = [c for c in df.columns if c not in base.columns]
    assert new_cols == [c for c in POP.columns if c != "osmid"] and not df[new_cols].isna().any().any()
    df.to_csv(F / out_name, index=False, encoding="utf-8-sig")
    print(f"{out_name}: {len(df):,} 列，新增 {len(new_cols)} 欄")
