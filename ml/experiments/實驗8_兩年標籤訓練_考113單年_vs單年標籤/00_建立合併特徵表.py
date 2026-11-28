"""實驗8 前置：把「兩年標籤的訓練窗」和「單年標籤的 113 年考卷」拼成一張表。

訓練窗：取自兩年標籤特徵表  train_y111（特徵109→標籤110,111）、train_y112（特徵109,110→標籤111,112）
考卷　：取自單年標籤特徵表  test_y113（特徵110~112→標籤 113 年一年）
輸出　：ml/features/intersection_features_ml_2yr_train_1yr_test.csv（新檔，不動原本兩份）
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
F = ROOT / "ml" / "features"
a = pd.read_csv(F / "intersection_features_ml_2yr.csv")
b = pd.read_csv(F / "intersection_features_ml.csv")
assert list(a.columns) == list(b.columns)
tr = a[a["window"].isin(["train_y111", "train_y112"])]
te = b[b["window"] == "test_y113"]
assert set(tr["osmid"]) == set(te["osmid"])
out = pd.concat([tr, te], ignore_index=True)
out.to_csv(F / "intersection_features_ml_2yr_train_1yr_test.csv", index=False)
print(out.groupby("window").size().to_dict())
print("考卷各等級人數:", te["risk_level"].value_counts().sort_index().to_dict())
print("訓練標籤年:", tr.groupby("window")["label_year"].first().to_dict(), "| 考卷特徵年:", te["feature_years"].iloc[0])
