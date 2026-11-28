from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone


ID_COLUMN = "osmid"
TARGET_COLUMN = "risk_level"
SPLIT_COLUMN = "split"
LABEL_YEAR_COLUMN = "label_year"

BASE_FEATURE_COLUMNS = [
    "hist_acc_count",
    "hist_death_ratio",
    "hist_injury_mean",
    "road_class_rank",
    "lanes_max",
    "edge_len_mean",
    "street_count",
    "is_signalized",
]

CONTEXT_HISTORY_FEATURE_COLUMNS = [
    "feature_year_count",
    "hist_recent_acc_count",
    "hist_previous_acc_count",
    "hist_recent_risk_level",
    "hist_acc_rate_per_year",
    "hist_peak_acc_rate_per_year",
    "hist_rain_acc_rate_per_year",
    "hist_acc_mean_per_year",
    "hist_acc_std_per_year",
    "hist_acc_trend_slope",
    "hist_zero_accident_years",
    "hist_years_with_accident",
    "hist_weighted_recent_acc_count",
    "hist_peak_ratio",
    "hist_night_ratio",
    "hist_weekend_ratio",
    "hist_rain_ratio",
    "hist_wet_road_ratio",
    "hist_dark_ratio",
    "hist_peak_acc_count",
    "hist_rain_acc_count",
]

# 實驗6 新增的兩組特徵（只有當特徵表含有這些欄位時才會被使用；既有特徵表沒有這些欄位，所以既有流程與結果不受影響）
# 路網位置：由 ml/build_network_features.py 產生（路網形狀，無事故資訊，所有年份相同）
NETWORK_FEATURE_COLUMNS = [
    "net_degree",
    "net_mean_neighbor_degree",
    "net_n_within_2hops",
    "net_n_within_3hops",
    "net_pagerank",
    "net_betweenness",
]
# 鄰居事故：由 ml/build_neighbor_accident_features.py 產生（相鄰路口在同一時間窗特徵年份內的事故情況）
NEIGHBOR_ACCIDENT_FEATURE_COLUMNS = [
    "nbr_mean_acc_count",
    "nbr_max_acc_count",
    "nbr_mean_acc_rate",
    "nbr_mean_recent_risk",
    "nbr_mean_weighted_recent",
]

# 實驗7 新增：經驗貝氏收縮（由 ml/build_eb_features.py 產生；只用該時間窗特徵年份的事故數，無標籤資訊）
EB_FEATURE_COLUMNS = [
    "eb_rate",
    "eb_rate_ratio",
    "eb_weight",
]

# 實驗10 新增：周邊設施密度（由 ml/build_poi_features.py 產生；OSM 設施點，無事故資訊，所有年份相同）
POI_FEATURE_COLUMNS = [
    "poi_subway_300",
    "poi_bus_stop_200",
    "poi_school_300",
    "poi_market_300",
    "poi_medical_300",
    "poi_shop_200",
    "poi_food_200",
    "poi_parking_200",
    "poi_total_200",
]

# 實驗12 新增：路口所在里的人口特徵（由 ml/build_pop_features.py 產生；110–112 年 12 月平均，所有年份相同）
POP_FEATURE_COLUMNS = [
    "pop_density_village",
    "pop_share_0_14",
    "pop_share_65plus",
]

FEATURE_COLUMNS = (
    BASE_FEATURE_COLUMNS
    + CONTEXT_HISTORY_FEATURE_COLUMNS
    + NETWORK_FEATURE_COLUMNS
    + NEIGHBOR_ACCIDENT_FEATURE_COLUMNS
    + EB_FEATURE_COLUMNS
    + POI_FEATURE_COLUMNS
    + POP_FEATURE_COLUMNS
)

FORBIDDEN_FEATURE_COLUMNS = {
    ID_COLUMN,
    TARGET_COLUMN,
    "lab_count",
    "lab_death",
    "danger_score",
    LABEL_YEAR_COLUMN,
    SPLIT_COLUMN,
    "window",
    "feature_years",
}

CATEGORICAL_FEATURE_COLUMNS = [
    "road_class_rank",
    "street_count",
    "is_signalized",
    "hist_recent_risk_level",
]

CONTINUOUS_FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURE_COLUMNS]

RISK_LABELS = {
    0: "低風險",
    1: "中風險",
    2: "高風險",
    3: "極高風險",
}

FEATURE_LABELS = {
    "hist_acc_count": "歷史事故數",
    "hist_death_ratio": "歷史死亡事故比例",
    "hist_injury_mean": "歷史平均受傷人數",
    "road_class_rank": "道路等級",
    "lanes_max": "最大車道數",
    "edge_len_mean": "連接路段平均長度",
    "street_count": "岔路數",
    "is_signalized": "是否有號誌",
    "feature_year_count": "歷史特徵年份數",
    "hist_recent_acc_count": "最近一年事故數",
    "hist_previous_acc_count": "前一個可用年度事故數",
    "hist_recent_risk_level": "前一年度風險等級",
    "hist_acc_rate_per_year": "歷史年均事故率",
    "hist_peak_acc_rate_per_year": "歷史年均尖峰事故率",
    "hist_rain_acc_rate_per_year": "歷史年均雨天事故率",
    "hist_acc_mean_per_year": "逐年事故數平均",
    "hist_acc_std_per_year": "逐年事故數標準差",
    "hist_acc_trend_slope": "逐年事故趨勢斜率",
    "hist_zero_accident_years": "零事故歷史年數",
    "hist_years_with_accident": "有事故歷史年數",
    "hist_weighted_recent_acc_count": "近期加權事故數",
    "hist_peak_ratio": "歷史尖峰事故比例",
    "hist_night_ratio": "歷史夜間事故比例",
    "hist_weekend_ratio": "歷史週末事故比例",
    "hist_rain_ratio": "歷史雨天事故比例",
    "hist_wet_road_ratio": "歷史濕滑路面事故比例",
    "hist_dark_ratio": "歷史夜間或低光線事故比例",
    "hist_peak_acc_count": "歷史尖峰事故數",
    "hist_rain_acc_count": "歷史雨天事故數",
    "net_degree": "路網連接數",
    "net_mean_neighbor_degree": "相鄰路口平均連接數",
    "net_n_within_2hops": "2步內可達路口數",
    "net_n_within_3hops": "3步內可達路口數",
    "net_pagerank": "路網PageRank",
    "net_betweenness": "路網介數中心性",
    "nbr_mean_acc_count": "鄰居歷史事故數平均",
    "nbr_max_acc_count": "鄰居歷史事故數最大值",
    "nbr_mean_acc_rate": "鄰居歷史年均事故率平均",
    "nbr_mean_recent_risk": "鄰居前一年度風險等級平均",
    "nbr_mean_weighted_recent": "鄰居近期加權事故數平均",
    "eb_rate": "經驗貝氏收縮後事故率",
    "eb_rate_ratio": "收縮後事故率÷同類平均",
    "eb_weight": "對自身資料的信任比重",
    "poi_subway_300": "300公尺內捷運出入口數",
    "poi_bus_stop_200": "200公尺內公車站數",
    "poi_school_300": "300公尺內學校數",
    "poi_market_300": "300公尺內市場數",
    "poi_medical_300": "300公尺內醫療院所數",
    "poi_shop_200": "200公尺內便利商店與賣場數",
    "poi_food_200": "200公尺內餐飲店數",
    "poi_parking_200": "200公尺內停車場與加油站數",
    "poi_total_200": "200公尺內設施總數",
    "pop_density_village": "所在里人口密度",
    "pop_share_0_14": "所在里0至14歲人口比例",
    "pop_share_65plus": "所在里65歲以上人口比例",
}


@dataclass
class FeaturePreprocessor:
    feature_columns: list[str]
    continuous_columns: list[str]
    categorical_columns: list[str]
    means_: dict[str, float] | None = None
    scales_: dict[str, float] | None = None
    fill_values_: dict[str, float] | None = None

    def fit(self, df: pd.DataFrame) -> "FeaturePreprocessor":
        x = df[self.feature_columns].astype(float)
        fill_values: dict[str, float] = {}
        for col in self.continuous_columns:
            value = x[col].median()
            fill_values[col] = 0.0 if pd.isna(value) else float(value)
        for col in self.categorical_columns:
            mode = x[col].mode(dropna=True)
            fill_values[col] = 0.0 if mode.empty else float(mode.iloc[0])
        filled = x.fillna(fill_values)
        means = filled[self.continuous_columns].mean()
        scales = filled[self.continuous_columns].std(ddof=0).replace(0, 1).fillna(1)
        self.fill_values_ = fill_values
        self.means_ = means.to_dict()
        self.scales_ = scales.to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.means_ is None or self.scales_ is None or self.fill_values_ is None:
            raise ValueError("FeaturePreprocessor must be fit before transform.")

        x = df[self.feature_columns].astype(float).copy().fillna(self.fill_values_)
        for col in self.continuous_columns:
            x[col] = (x[col] - self.means_[col]) / self.scales_[col]
        for col in self.categorical_columns:
            x[col] = x[col].round().astype(int)
        return x[self.feature_columns].to_numpy(dtype=float)

    @property
    def categorical_indices(self) -> list[int]:
        return [self.feature_columns.index(col) for col in self.categorical_columns if col in self.feature_columns]


class HierarchicalRiskClassifier:
    """Two-stage 0-vs-any then conditional 1/2/3 risk classifier."""

    def __init__(self, stage1_estimator: Any, stage2_estimator: Any):
        self.stage1_estimator = stage1_estimator
        self.stage2_estimator = stage2_estimator
        self.classes_ = np.array([0, 1, 2, 3], dtype=int)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "HierarchicalRiskClassifier":
        y = np.asarray(y, dtype=int)
        any_accident = (y > 0).astype(int)
        self.stage1_ = clone(self.stage1_estimator)
        self.stage2_ = clone(self.stage2_estimator)
        if sample_weight is None:
            self.stage1_.fit(x, any_accident)
            self.stage2_.fit(x[y > 0], y[y > 0])
        else:
            weights = np.asarray(sample_weight, dtype=float)
            self.stage1_.fit(x, any_accident, sample_weight=weights)
            self.stage2_.fit(x[y > 0], y[y > 0], sample_weight=weights[y > 0])
        return self

    @staticmethod
    def _class_probability(estimator: Any, x: np.ndarray, target_class: int) -> np.ndarray:
        raw = estimator.predict_proba(x)
        matches = np.flatnonzero(np.asarray(estimator.classes_, dtype=int) == target_class)
        return np.zeros(len(x), dtype=float) if len(matches) == 0 else raw[:, int(matches[0])]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not hasattr(self, "stage1_") or not hasattr(self, "stage2_"):
            raise ValueError("HierarchicalRiskClassifier must be fit before prediction.")
        p_any = self._class_probability(self.stage1_, x, 1)
        conditional = self.stage2_.predict_proba(x)
        proba = np.zeros((len(x), 4), dtype=float)
        proba[:, 0] = 1.0 - p_any
        for raw_idx, cls in enumerate(self.stage2_.classes_):
            if 1 <= int(cls) <= 3:
                proba[:, int(cls)] = p_any * conditional[:, raw_idx]
        row_sum = proba.sum(axis=1, keepdims=True)
        return np.divide(proba, row_sum, out=np.full_like(proba, 0.25), where=row_sum > 0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


class OrdinalRiskClassifier:
    """Cumulative ordinal model using P(y > 0), P(y > 1), and P(y > 2)."""

    def __init__(self, base_estimator: Any):
        self.base_estimator = base_estimator
        self.classes_ = np.array([0, 1, 2, 3], dtype=int)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "OrdinalRiskClassifier":
        y = np.asarray(y, dtype=int)
        self.estimators_ = []
        for threshold in range(3):
            estimator = clone(self.base_estimator)
            binary_target = (y > threshold).astype(int)
            if sample_weight is None:
                estimator.fit(x, binary_target)
            else:
                estimator.fit(x, binary_target, sample_weight=np.asarray(sample_weight, dtype=float))
            self.estimators_.append(estimator)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not hasattr(self, "estimators_"):
            raise ValueError("OrdinalRiskClassifier must be fit before prediction.")
        cumulative = []
        for estimator in self.estimators_:
            raw = estimator.predict_proba(x)
            matches = np.flatnonzero(np.asarray(estimator.classes_, dtype=int) == 1)
            cumulative.append(np.zeros(len(x), dtype=float) if len(matches) == 0 else raw[:, int(matches[0])])
        p_gt = np.column_stack(cumulative)
        p_gt = np.minimum.accumulate(np.clip(p_gt, 0.0, 1.0), axis=1)
        proba = np.column_stack(
            [
                1.0 - p_gt[:, 0],
                p_gt[:, 0] - p_gt[:, 1],
                p_gt[:, 1] - p_gt[:, 2],
                p_gt[:, 2],
            ]
        )
        proba = np.clip(proba, 0.0, 1.0)
        row_sum = proba.sum(axis=1, keepdims=True)
        return np.divide(proba, row_sum, out=np.full_like(proba, 0.25), where=row_sum > 0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


class EnsembleRiskClassifier:
    """Serializable soft-voting wrapper for already-fitted four-class estimators."""

    def __init__(self, estimators: list[Any], weights: list[float]):
        if len(estimators) != len(weights) or not estimators:
            raise ValueError("estimators and weights must be non-empty and have equal length.")
        weights_array = np.asarray(weights, dtype=float)
        if np.any(weights_array < 0) or not np.isclose(weights_array.sum(), 1.0):
            raise ValueError("Ensemble weights must be non-negative and sum to 1.")
        self.estimators = estimators
        self.weights = weights_array
        self.classes_ = np.array([0, 1, 2, 3], dtype=int)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        combined = np.zeros((len(x), 4), dtype=float)
        for estimator, weight in zip(self.estimators, self.weights):
            raw = estimator.predict_proba(x)
            aligned = np.zeros_like(combined)
            for idx, cls in enumerate(getattr(estimator, "classes_", self.classes_)):
                if 0 <= int(cls) <= 3:
                    aligned[:, int(cls)] = raw[:, idx]
            combined += float(weight) * aligned
        row_sum = combined.sum(axis=1, keepdims=True)
        return np.divide(combined, row_sum, out=np.full_like(combined, 0.25), where=row_sum > 0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


def available_feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in FEATURE_COLUMNS if col in df.columns]


def validate_feature_columns(feature_columns: list[str]) -> None:
    forbidden = sorted(set(feature_columns) & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise ValueError(f"Forbidden leakage columns requested as model features: {forbidden}")
    unknown = sorted(set(feature_columns) - set(FEATURE_COLUMNS))
    if unknown:
        raise ValueError(f"Unknown model feature columns: {unknown}")


def apply_decision_policy(bundle: dict[str, Any], proba: np.ndarray) -> np.ndarray:
    policy = bundle.get("decision_policy", {})
    multipliers = np.array(policy.get("class_multipliers", [1.0, 1.0, 1.0, 1.0]), dtype=float)
    if multipliers.shape != (4,):
        raise ValueError("decision_policy.class_multipliers must have four values.")
    return (proba * multipliers).argmax(axis=1)


def load_training_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    feature_columns = available_feature_columns(df)
    required = [ID_COLUMN, *feature_columns, TARGET_COLUMN, SPLIT_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    if not feature_columns:
        raise ValueError(f"No known ML feature columns found in {path}.")
    validate_feature_columns(feature_columns)

    df = df.copy()
    df[feature_columns] = df[feature_columns].apply(pd.to_numeric, errors="raise")
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype(int)
    df[SPLIT_COLUMN] = df[SPLIT_COLUMN].astype(str)
    if LABEL_YEAR_COLUMN in df.columns:
        df[LABEL_YEAR_COLUMN] = pd.to_numeric(df[LABEL_YEAR_COLUMN], errors="raise").astype(int)
    return df


def load_inference_table(path: str | Path, feature_columns: list[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    cols = feature_columns or available_feature_columns(df)
    validate_feature_columns(cols)
    required = [ID_COLUMN, *cols]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required inference columns in {path}: {missing}")

    df = df.copy()
    df[cols] = df[cols].apply(pd.to_numeric, errors="raise")
    return df


def split_feature_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df[SPLIT_COLUMN] == "train"].copy()
    test = df[df[SPLIT_COLUMN] == "test"].copy()
    if train.empty or test.empty:
        raise ValueError("Expected both train and test rows in split column.")
    return train, test


FEATURE_YEARS_COLUMN = "feature_years"


def check_label_overlap(fit_df: pd.DataFrame, eval_df: pd.DataFrame, *, context: str = "") -> None:
    """Reject a train/evaluation pair whose training labels reach past the evaluation features.

    Standing at the last feature year of the evaluation window, nothing after that year has
    happened yet. If any fit window's label year is later than that, the model was trained on
    the future, and with a multi-year label it also shares events with the evaluation label.
    The rule: max(label_year of fit rows) <= min(last feature year of evaluation rows).
    Single-year windows satisfy it by construction; overlapping multi-year windows do not.
    """
    if LABEL_YEAR_COLUMN not in fit_df or FEATURE_YEARS_COLUMN not in eval_df:
        return
    fit_last_label = int(fit_df[LABEL_YEAR_COLUMN].max())
    eval_last_feature = int(
        eval_df[FEATURE_YEARS_COLUMN].astype(str).map(lambda s: max(int(y) for y in s.split(","))).min()
    )
    if fit_last_label > eval_last_feature:
        raise ValueError(
            f"Temporal label leakage{' (' + context + ')' if context else ''}: training labels extend to year "
            f"{fit_last_label}, but the evaluation window's features end at {eval_last_feature}, so the model "
            f"would be trained on events after the prediction time (and, for multi-year labels, on events that "
            f"also appear in the evaluation label). Use training windows whose label years are all <= "
            f"{eval_last_feature}."
        )


def get_xy(df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    return df[feature_columns].astype(float), df[TARGET_COLUMN].to_numpy(dtype=int)


def transform_for_model(bundle: dict[str, Any], x_df: pd.DataFrame) -> np.ndarray:
    feature_columns = bundle["feature_columns"]
    preprocessor = bundle.get("preprocessor")
    if preprocessor is None:
        return x_df[feature_columns].astype(float).to_numpy()
    return preprocessor.transform(x_df)


def predict_proba_bundle(bundle: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    model = bundle["model"]
    x_model = transform_for_model(bundle, df)
    if not hasattr(model, "predict_proba"):
        raise ValueError(f"{bundle.get('model_name', 'model')} does not support predict_proba.")

    raw_proba = model.predict_proba(x_model)
    proba = np.zeros((len(df), 4), dtype=float)
    classes = getattr(model, "classes_", np.array([0, 1, 2, 3]))
    for raw_idx, cls in enumerate(classes):
        if 0 <= int(cls) <= 3:
            proba[:, int(cls)] = raw_proba[:, raw_idx]
    row_sum = proba.sum(axis=1, keepdims=True)
    return np.divide(proba, row_sum, out=np.full_like(proba, 0.25), where=row_sum > 0)


def select_shap_matrix(values: Any, target_class: int, feature_count: int) -> np.ndarray:
    if isinstance(values, list):
        return np.asarray(values[target_class])

    arr = np.asarray(values)
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        raise ValueError(f"Unsupported SHAP value shape: {arr.shape}")

    if arr.shape[1] == feature_count and arr.shape[2] > target_class:
        return arr[:, :, target_class]
    if arr.shape[0] > target_class and arr.shape[2] == feature_count:
        return arr[target_class, :, :]
    raise ValueError(f"Cannot locate target class {target_class} in SHAP shape {arr.shape}")


def compute_shap_matrix(
    bundle: dict[str, Any],
    explainer_bundle: dict[str, Any],
    df: pd.DataFrame,
) -> np.ndarray:
    explainer = explainer_bundle["explainer"]
    target_class = int(explainer_bundle.get("target_class", 3))
    feature_columns = bundle["feature_columns"]
    x_model = transform_for_model(bundle, df)
    if explainer_bundle.get("explainer_type") == "TreeExplainer":
        explanation = explainer(x_model, check_additivity=False)
    else:
        explanation = explainer(x_model)
    values = getattr(explanation, "values", explanation)
    return select_shap_matrix(values, target_class, len(feature_columns))


def shap_factor_json(
    bundle: dict[str, Any],
    explainer_bundle: dict[str, Any],
    df: pd.DataFrame,
    *,
    top_n: int = 3,
    shap_matrix: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray]:
    if shap_matrix is None:
        shap_matrix = compute_shap_matrix(bundle, explainer_bundle, df)
    if shap_matrix.shape != (len(df), len(bundle["feature_columns"])):
        raise ValueError(
            "Provided SHAP matrix shape does not match rows and feature columns: "
            f"{shap_matrix.shape} vs {(len(df), len(bundle['feature_columns']))}"
        )
    feature_columns = bundle["feature_columns"]
    target_class = int(explainer_bundle.get("target_class", 3))
    target_label = RISK_LABELS[target_class]
    rows: list[str] = []

    raw_values = df[feature_columns].astype(float).reset_index(drop=True)
    for row_idx in range(len(df)):
        values = shap_matrix[row_idx]
        order = np.argsort(np.abs(values))[::-1][:top_n]
        factors = []
        for feature_idx in order:
            feature = feature_columns[feature_idx]
            shap_value = float(values[feature_idx])
            factors.append(
                {
                    "feature": feature,
                    "label": FEATURE_LABELS.get(feature, feature),
                    "value": float(raw_values.iloc[row_idx, feature_idx]),
                    "shap_value": shap_value,
                    "effect": f"{'提高' if shap_value >= 0 else '降低'}{target_label}模型輸出",
                    "target_class": target_class,
                    "target_label": target_label,
                }
            )
        rows.append(json.dumps(factors, ensure_ascii=False))
    return rows, shap_matrix


def make_prediction_frame(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    *,
    explainer_bundle: dict[str, Any] | None = None,
    include_truth: bool = True,
    include_shap: bool = True,
    top_n: int = 3,
    shap_matrix: np.ndarray | None = None,
) -> pd.DataFrame:
    proba = predict_proba_bundle(bundle, df)
    raw_pred = proba.argmax(axis=1)
    policy_pred = apply_decision_policy(bundle, proba)
    expected_level = proba @ np.array([0, 1, 2, 3], dtype=float)
    extreme_threshold = float(bundle.get("extreme_alert_threshold", 0.5))
    extreme_score = proba[:, 3]

    out = pd.DataFrame(
        {
            ID_COLUMN: df[ID_COLUMN].to_numpy(),
            "raw_predicted_risk_level": raw_pred,
            "policy_risk_level": policy_pred,
            "policy_risk_label": [RISK_LABELS[int(v)] for v in policy_pred],
            "expected_risk_level": expected_level,
            "model_risk_score_0_100": expected_level / 3 * 100,
            "extreme_risk_score": extreme_score,
            "extreme_risk_alert": extreme_score >= extreme_threshold,
            "extreme_alert_threshold": extreme_threshold,
            "proba_0_low": proba[:, 0],
            "proba_1_mid": proba[:, 1],
            "proba_2_high": proba[:, 2],
            "proba_3_extreme": proba[:, 3],
        }
    )

    if include_truth and TARGET_COLUMN in df.columns:
        out.insert(1, "true_risk_level", df[TARGET_COLUMN].to_numpy(dtype=int))

    if include_shap and explainer_bundle is not None:
        factors, _ = shap_factor_json(
            bundle,
            explainer_bundle,
            df,
            top_n=top_n,
            shap_matrix=shap_matrix,
        )
        out["shap_target_class"] = int(explainer_bundle.get("target_class", 3))
        out["top_shap_factors"] = factors

    return out


def save_joblib(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: str | Path) -> Any:
    return joblib.load(Path(path))
