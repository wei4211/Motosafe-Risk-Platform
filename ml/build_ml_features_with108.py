"""加入 108 年資料的單年標籤特徵表（實驗13），輸出 ml/features/intersection_features_ml_with108.csv。

沿用 ml/build_ml_features.py 的全部計算，只改兩件事（原程式不動）：
1. 時間窗：新增 train_y109，並讓 train_y110、train_y111 的歷史往前延伸到 108 年；
   每個窗最多 3 年歷史（與原本相同），所以 train_y112 與 test_y113 和原特徵表完全一樣。
     train_y109 [108]           → 109
     train_y110 [108,109]       → 110
     train_y111 [108,109,110]   → 111
     train_y112 [109,110,111]   → 112   （不變）
     test_y113  [110,111,112]   → 113   （不變）
2. 108 年原始資料沒有「光線」「路面狀況」欄位：原程式會把空白當成「非昏暗／非濕滑」，
   會讓含 108 年的窗比例偏低。這裡改成「未知」（NaN），比例只用有資料的年份計算；
   若某路口在該窗內全部事故都未知（例如只看 108 年的 train_y109），比例為空值，訓練時由前處理補值。
   108 年也沒有「2-30日死亡人數」，死亡只計 24 小時內（影響很小）。

資料：data/with108/accidents_with_intersection.csv（108 年為重跑結果，109–113 年與官方檔完全相同）。
用法（專案根目錄）：  python ml/build_ml_features_with108.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bmf", ROOT / "ml" / "build_ml_features.py")
bmf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bmf)
# build_ml_features 用 risk_model.FEATURE_COLUMNS 決定輸出欄位；實驗6 之後該清單多了只存在於合併表的欄位
# （路網、設施等），會讓原程式找不到欄位而失敗。這裡只輸出原本的 29 個基礎特徵（原程式不動）。
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from ml.risk_model import BASE_FEATURE_COLUMNS, CONTEXT_HISTORY_FEATURE_COLUMNS  # noqa: E402
bmf.FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + CONTEXT_HISTORY_FEATURE_COLUMNS
assert len(bmf.FEATURE_COLUMNS) == 29, "找不到原本 29 個特徵的清單"

WINDOWS = [
    ("train_y109", [108], [109], "train"),
    ("train_y110", [108, 109], [110], "train"),
    ("train_y111", [108, 109, 110], [111], "train"),
    ("train_y112", [109, 110, 111], [112], "train"),
    ("test_y113", [110, 111, 112], [113], "test"),
]
OUT = ROOT / "ml" / "features" / "intersection_features_ml_with108.csv"

_orig_flags = bmf.add_context_flags


def add_context_flags_with_unknown(acc: pd.DataFrame) -> pd.DataFrame:
    acc = _orig_flags(acc)
    is108 = acc["發生年度"].astype(int) == 108          # 只有 108 年整欄缺；109–112 維持原程式的處理，確保與原特徵表一致
    acc["is_dark"] = acc["is_dark"].astype(float).where(~is108, np.nan)
    acc["is_wet_road"] = acc["is_wet_road"].astype(float).where(~is108, np.nan)
    return acc


def main() -> pd.DataFrame:
    data_dir = ROOT / "data" / "with108"
    acc = pd.read_csv(data_dir / "accidents_with_intersection.csv", encoding="utf-8-sig", low_memory=False)
    acc = acc[acc["matched"]].copy()
    acc = add_context_flags_with_unknown(acc)
    nodes = pd.read_csv(data_dir / "osm_intersections_real.csv")
    roads = pd.read_csv(data_dir / "osm_roads.csv")
    road_features = bmf.build_road_features(roads)
    frames = []
    for w, f, l, s in WINDOWS:
        df = bmf.build_window(nodes, road_features, acc, window_name=w, feature_years=f, label_years=l, split=s)
        # 原程式在合併後把比例的空值補 0；若某路口在此窗的事故「全部」來自 108 年（光線、路面未知），
        # 昏暗／濕滑比例應為未知而不是 0。沒有事故的路口維持原規則（0）。
        known = acc[acc["發生年度"].isin([y for y in f if y != 108])].groupby("nearest_osmid").size()
        all_unknown = (df["hist_acc_count"] > 0) & (df[bmf.ID_COLUMN].map(known).fillna(0) == 0)
        df.loc[all_unknown, ["hist_dark_ratio", "hist_wet_road_ratio"]] = np.nan
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    bmf.validate_feature_window_lengths(out)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"寫出 {OUT.relative_to(ROOT)}：{len(out):,} 列")
    print(out.groupby("window")["risk_level"].value_counts().unstack().to_string())
    return out


if __name__ == "__main__":
    main()
