from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from ml.risk_model import CONTEXT_HISTORY_FEATURE_COLUMNS, FEATURE_COLUMNS, ID_COLUMN


ROAD_RANK = {
    "motorway": 7,
    "trunk": 6,
    "primary": 5,
    "secondary": 4,
    "tertiary": 3,
    "unclassified": 2,
    "residential": 1,
    "living_street": 1,
    "service": 0,
}

def make_windows(label_span: int) -> list[tuple[str, list[int], list[int], str]]:
    """Return (window_name, feature_years, label_years, split) tuples for the requested label span.

    label_span=1 (default) reproduces the original single-year label windows exactly.
    label_span=2 aggregates two consecutive label years per window to reduce the
    class-0 zero-inflation and year-to-year label noise described in
    多年標籤變更說明.md. Feature years always end strictly before the earliest
    label year in the window, so no window can leak future information.
    """
    if label_span == 1:
        return [
            ("train_y110", [109], [110], "train"),
            ("train_y111", [109, 110], [111], "train"),
            ("train_y112", [109, 110, 111], [112], "train"),
            ("test_y113", [110, 111, 112], [113], "test"),
        ]
    if label_span == 2:
        return [
            ("train_y111", [109], [110, 111], "train"),
            ("train_y112", [109, 110], [111, 112], "train"),
            ("test_y113", [110, 111], [112, 113], "test"),
        ]
    raise ValueError("label_span 只支援 1 或 2")


def hrank(highway: object) -> int:
    h = str(highway).strip("[]'").split(",")[0].strip().strip("'").replace("_link", "")
    return ROAD_RANK.get(h, 1)


def build_road_features(roads: pd.DataFrame) -> pd.DataFrame:
    roads = roads.copy()
    roads["rank"] = roads["highway"].apply(hrank)
    roads["lanes_n"] = pd.to_numeric(roads["lanes"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    roads["length"] = pd.to_numeric(roads["length"], errors="coerce")
    long = pd.concat(
        [
            roads[["u", "rank", "lanes_n", "length"]].rename(columns={"u": ID_COLUMN}),
            roads[["v", "rank", "lanes_n", "length"]].rename(columns={"v": ID_COLUMN}),
        ],
        ignore_index=True,
    )
    return (
        long.groupby(ID_COLUMN)
        .agg(
            road_class_rank=("rank", "max"),
            lanes_max=("lanes_n", "max"),
            edge_len_mean=("length", "mean"),
        )
        .reset_index()
    )


def add_context_flags(acc: pd.DataFrame) -> pd.DataFrame:
    acc = acc.copy()
    hour = pd.to_numeric(acc["發生時-Hours"], errors="coerce").fillna(-1).astype(int)
    acc["is_peak"] = hour.isin([7, 8, 9, 17, 18, 19]).astype(int)
    acc["is_night"] = ((hour >= 22) | (hour <= 5)).astype(int)

    year = pd.to_numeric(acc["發生年度"], errors="coerce") + 1911
    month = pd.to_numeric(acc["發生月"], errors="coerce")
    day = pd.to_numeric(acc["發生日"], errors="coerce")
    date = pd.to_datetime(
        {"year": year, "month": month, "day": day},
        errors="coerce",
    )
    acc["is_weekend"] = (date.dt.dayofweek >= 5).fillna(False).astype(int)

    weather = acc.get("天候_文字", pd.Series("", index=acc.index)).fillna("").astype(str)
    road_surface = acc.get("路面狀況2_文字", pd.Series("", index=acc.index)).fillna("").astype(str)
    light = acc.get("光線_文字", pd.Series("", index=acc.index)).fillna("").astype(str)
    acc["is_rainy"] = weather.str.contains("雨|暴風|雪|風沙", regex=True).astype(int)
    acc["is_wet_road"] = road_surface.str.contains("濕|滑|泥|冰|雪", regex=True).astype(int)
    acc["is_dark"] = light.str.contains("夜間|晨|暮", regex=True).astype(int)
    return acc


def aggregate_history(acc: pd.DataFrame, feature_years: list[int]) -> pd.DataFrame:
    fa = acc[acc["發生年度"].isin(feature_years)].copy()
    if fa.empty:
        return pd.DataFrame(columns=[ID_COLUMN, *CONTEXT_HISTORY_FEATURE_COLUMNS])

    grouped = (
        fa.groupby("nearest_osmid")
        .agg(
            hist_acc_count=("accident_id", "size"),
            hist_death_ratio=("是否死亡事故", "mean"),
            hist_injury_mean=("受傷人數", "mean"),
            hist_peak_ratio=("is_peak", "mean"),
            hist_night_ratio=("is_night", "mean"),
            hist_weekend_ratio=("is_weekend", "mean"),
            hist_rain_ratio=("is_rainy", "mean"),
            hist_wet_road_ratio=("is_wet_road", "mean"),
            hist_dark_ratio=("is_dark", "mean"),
            hist_peak_acc_count=("is_peak", "sum"),
            hist_rain_acc_count=("is_rainy", "sum"),
        )
        .reset_index()
        .rename(columns={"nearest_osmid": ID_COLUMN})
    )

    yearly = (
        fa.groupby(["nearest_osmid", "發生年度"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=feature_years, fill_value=0)
        .astype(float)
    )
    yearly_values = yearly.to_numpy(dtype=float)
    year_axis = np.asarray(feature_years, dtype=float)
    if len(feature_years) > 1:
        centered = year_axis - year_axis.mean()
        slope = (yearly_values @ centered) / float(centered @ centered)
    else:
        slope = np.zeros(len(yearly), dtype=float)

    recent_count = yearly_values[:, -1]
    previous_count = yearly_values[:, -2] if len(feature_years) >= 2 else np.zeros(len(yearly), dtype=float)
    available_recent = min(3, len(feature_years))
    recent_weights = np.array([0.6, 0.3, 0.1], dtype=float)[:available_recent]
    recent_weights /= recent_weights.sum()
    weighted_recent = yearly_values[:, -available_recent:][:, ::-1] @ recent_weights

    trend = pd.DataFrame(
        {
            ID_COLUMN: yearly.index.to_numpy(),
            "hist_recent_acc_count": recent_count,
            "hist_previous_acc_count": previous_count,
            "hist_acc_mean_per_year": yearly_values.mean(axis=1),
            "hist_acc_std_per_year": yearly_values.std(axis=1, ddof=0),
            "hist_acc_trend_slope": slope,
            "hist_zero_accident_years": (yearly_values == 0).sum(axis=1),
            "hist_years_with_accident": (yearly_values > 0).sum(axis=1),
            "hist_weighted_recent_acc_count": weighted_recent,
        }
    )
    return grouped.merge(trend, on=ID_COLUMN, how="left")


def make_label(acc: pd.DataFrame, label_years: list[int]) -> pd.DataFrame:
    la = acc[acc["發生年度"].isin(label_years)]
    lab = (
        la.groupby("nearest_osmid")
        .agg(
            lab_count=("accident_id", "size"),
            lab_death=("是否死亡事故", "mean"),
        )
        .reset_index()
        .rename(columns={"nearest_osmid": ID_COLUMN})
    )
    return lab


def assign_risk_level(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lab_count"] = df["lab_count"].fillna(0)
    df["lab_death"] = df["lab_death"].fillna(0)

    def z(series: pd.Series) -> pd.Series:
        std = series.std()
        if std == 0 or pd.isna(std):
            return series * 0
        return (series - series.mean()) / std

    df["danger_score"] = 0.7 * z(df["lab_count"]) + 0.3 * z(df["lab_death"])
    has_accident = df["lab_count"] > 0
    df["risk_level"] = 0
    if has_accident.any():
        q1, q2 = df.loc[has_accident, "danger_score"].quantile([1 / 3, 2 / 3]).to_numpy()
        df.loc[has_accident, "risk_level"] = (
            1
            + (df.loc[has_accident, "danger_score"] > q1).astype(int)
            + (df.loc[has_accident, "danger_score"] > q2).astype(int)
        )
    return df


def build_window(
    nodes: pd.DataFrame,
    road_features: pd.DataFrame,
    acc: pd.DataFrame,
    *,
    window_name: str,
    feature_years: list[int],
    label_years: list[int],
    split: str,
) -> pd.DataFrame:
    hist = aggregate_history(acc, feature_years)
    recent_risk = (
        nodes[[ID_COLUMN]]
        .merge(make_label(acc, [feature_years[-1]]), on=ID_COLUMN, how="left")
        .pipe(assign_risk_level)
        [[ID_COLUMN, "risk_level"]]
        .rename(columns={"risk_level": "hist_recent_risk_level"})
    )
    lab = make_label(acc, label_years)
    nodes_geo = nodes[[ID_COLUMN, "street_count", "highway"]].copy()
    nodes_geo["is_signalized"] = (nodes_geo["highway"] == "traffic_signals").astype(int)
    nodes_geo = nodes_geo.drop(columns=["highway"])

    df = (
        nodes[[ID_COLUMN]]
        .merge(hist, on=ID_COLUMN, how="left")
        .merge(recent_risk, on=ID_COLUMN, how="left")
        .merge(road_features, on=ID_COLUMN, how="left")
        .merge(nodes_geo, on=ID_COLUMN, how="left")
        .merge(lab, on=ID_COLUMN, how="left")
    )

    # The history-window length belongs to the window, not to an intersection's
    # accident history. Assign it after the left joins so intersections without
    # historical accidents receive the same value as every other intersection.
    df["feature_year_count"] = len(feature_years)
    if len(feature_years) <= 0:
        raise ValueError("feature_years must contain at least one past year.")

    for col in [
        "hist_acc_count",
        "hist_death_ratio",
        "hist_injury_mean",
        "hist_peak_ratio",
        "hist_night_ratio",
        "hist_weekend_ratio",
        "hist_rain_ratio",
        "hist_wet_road_ratio",
        "hist_dark_ratio",
        "hist_peak_acc_count",
        "hist_rain_acc_count",
        "hist_recent_acc_count",
        "hist_previous_acc_count",
        "hist_acc_mean_per_year",
        "hist_acc_std_per_year",
        "hist_acc_trend_slope",
        "hist_zero_accident_years",
        "hist_years_with_accident",
        "hist_weighted_recent_acc_count",
        "lab_count",
        "lab_death",
    ]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    denominator = df["feature_year_count"].clip(lower=1).astype(float)
    df["hist_acc_rate_per_year"] = df["hist_acc_count"] / denominator
    df["hist_peak_acc_rate_per_year"] = df["hist_peak_acc_count"] / denominator
    df["hist_rain_acc_rate_per_year"] = df["hist_rain_acc_count"] / denominator

    df = assign_risk_level(df)
    df["window"] = window_name
    df["feature_years"] = ",".join(str(y) for y in feature_years)
    df["label_year"] = max(label_years)
    df["split"] = split
    return df[[ID_COLUMN, *FEATURE_COLUMNS, "risk_level", "split", "window", "feature_years", "label_year"]]


def validate_feature_window_lengths(df: pd.DataFrame) -> None:
    """Reject feature tables whose declared history length disagrees with the window."""
    declared_lengths = df["feature_years"].astype(str).str.split(",").str.len()
    invalid = df["feature_year_count"].ne(declared_lengths)
    if invalid.any():
        examples = df.loc[invalid, [ID_COLUMN, "window", "feature_years", "feature_year_count"]].head()
        raise ValueError(
            "feature_year_count must equal the history-window length for every intersection. "
            f"Invalid examples:\n{examples.to_string(index=False)}"
        )

    inconsistent = df.groupby("window")["feature_year_count"].nunique().ne(1)
    if inconsistent.any():
        bad_windows = inconsistent[inconsistent].index.tolist()
        raise ValueError(f"feature_year_count is not constant within windows: {bad_windows}")

    nonpast = df.apply(
        lambda row: any(int(year) >= int(row["label_year"]) for year in str(row["feature_years"]).split(",")),
        axis=1,
    )
    if nonpast.any():
        examples = df.loc[nonpast, [ID_COLUMN, "window", "feature_years", "label_year"]].head()
        raise ValueError(f"All feature years must be earlier than label_year:\n{examples.to_string(index=False)}")


DEFAULT_OUTPUT_BY_LABEL_SPAN = {
    1: "ml/features/intersection_features_ml.csv",
    2: "ml/features/intersection_features_ml_2yr.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ML-ready features with temporal/weather history signals.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--label-span",
        type=int,
        default=1,
        choices=[1, 2],
        help="Number of consecutive label years per window (1=original, 2=zero-inflation/noise mitigation).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path. Defaults to ml/features/intersection_features_ml.csv for --label-span 1 and "
        "ml/features/intersection_features_ml_2yr.csv for --label-span 2, so the two label spans never "
        "overwrite each other.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output = Path(args.output or DEFAULT_OUTPUT_BY_LABEL_SPAN[args.label_span])
    output.parent.mkdir(parents=True, exist_ok=True)

    acc = pd.read_csv(data_dir / "accidents_with_intersection.csv", encoding="utf-8-sig", low_memory=False)
    acc = acc[acc["matched"]].copy()
    acc = add_context_flags(acc)
    nodes = pd.read_csv(data_dir / "osm_intersections_real.csv")
    roads = pd.read_csv(data_dir / "osm_roads.csv")
    road_features = build_road_features(roads)

    windows = make_windows(args.label_span)
    frames = [
        build_window(
            nodes,
            road_features,
            acc,
            window_name=window,
            feature_years=feature_years,
            label_years=label_years,
            split=split,
        )
        for window, feature_years, label_years, split in windows
    ]
    out = pd.concat(frames, ignore_index=True)
    validate_feature_window_lengths(out)
    out.to_csv(output, index=False, encoding="utf-8-sig")

    print(f"label_span={args.label_span}: wrote {len(out):,} rows to {output}")
    print(out.groupby(["split", "window", "label_year"])["risk_level"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
