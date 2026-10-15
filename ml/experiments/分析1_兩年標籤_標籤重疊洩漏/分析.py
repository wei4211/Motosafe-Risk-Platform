"""分析1：兩年標籤的「訓練窗標籤」與「測試窗標籤」重疊，是否造成洩漏？

背景：兩年標籤的時間窗為
    train_y111：特徵 109      標籤 110–111
    train_y112：特徵 109–110  標籤 111–112
    test_y113 ：特徵 110–111  標籤 112–113
訓練窗 train_y112 的標籤含 112 年事故，而測試窗的特徵只到 111 年、標籤也含 112 年。
模型於是在「測試特徵截止時間之後」的事件上訓練過，且與測試標籤共用 112 年事故。
單年標籤沒有這個問題（訓練標籤 <=112、測試標籤 113）。

做法：不改任何模型，只改「用哪些訓練窗」，看 113 年 holdout 的變化。
  A. 持續性基準：直接複製別的窗的標籤當預測（不訓練模型）
  B. Extra Trees（實驗2 參數）：全部特徵 vs 只用 5 個靜態道路特徵，搭配不同訓練窗
  C. 各風險等級 Recall：單年 RF（無洩漏）／兩年 ET（現行）／兩年 ET（只用不重疊訓練窗）
全部使用原始 argmax（不套 policy，因為 policy 是在重疊的 CV 上調出來的，本身也被污染）。

用法（專案根目錄，先 source .venv/bin/activate）：python "ml/experiments/分析1_兩年標籤_標籤重疊洩漏/分析.py"
約 3–5 分鐘。輸出同時存到同資料夾 結果.txt。
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from _common import ROOT, ModelSpec, evaluate, fit_candidate, predict_proba_candidate  # noqa: E402
from ml.risk_model import FEATURE_COLUMNS, get_xy, load_training_table  # noqa: E402

T2 = "ml/features/intersection_features_ml_2yr.csv"
T1 = "ml/features/intersection_features_ml.csv"
ET = dict(max_depth=20, max_features=0.8, min_samples_leaf=1, n_estimators=700)
RF = dict(max_depth=12, max_features="sqrt", min_samples_leaf=3, min_samples_split=5, n_estimators=700)
ROAD = ["road_class_rank", "lanes_max", "edge_len_mean", "street_count", "is_signalized"]


def spec_of(cls, params):
    return ModelSpec(key="m", display_name="m", param_space={}, base_params=params, supports_class_weight=True,
                     factory=lambda p, s, cw: cls(**p, class_weight=cw, random_state=s, n_jobs=-1))


def holdout(df, cls, params, strategy, train_windows, feats):
    spec = spec_of(cls, params)
    tr, te = df[df.window.isin(train_windows)], df[df.window == "test_y113"]
    x, y = get_xy(tr, feats)
    model, pre = fit_candidate(spec, params, strategy, x, y, feats, random_state=42)
    xd, yd = get_xy(te, feats)
    return evaluate(yd, predict_proba_candidate(model, pre, xd).argmax(1))


def main():
    df2 = load_training_table(ROOT / T2)
    df1 = load_training_table(ROOT / T1)
    all2 = [c for c in FEATURE_COLUMNS if c in df2.columns]
    all1 = [c for c in FEATURE_COLUMNS if c in df1.columns]

    W = {k: g.set_index("osmid") for k, g in df2.groupby("window")}
    test = W["test_y113"]
    print("== A. 持續性基準：直接把別的訓練窗的標籤當成測試窗預測（不訓練模型）==")
    for name, src in [("train_y112（標籤111–112，與測試標籤共用112年）", W["train_y112"]),
                      ("train_y111（標籤110–111，與測試標籤不重疊）   ", W["train_y111"])]:
        f1 = f1_score(test.risk_level, src.loc[test.index, "risk_level"], average="macro")
        print(f"  {name}: Macro F1 = {f1:.4f}")

    print("\n== B. Extra Trees（實驗2參數），113年 holdout Macro F1（原始 argmax）==")
    print(f"  {'訓練資料':36} {'全部29特徵':>10} {'只用5個道路幾何':>14}")
    for label, wins in [("兩個訓練窗（現行，標籤與測試重疊）", ["train_y111", "train_y112"]),
                        ("只用 train_y111（標籤與測試不重疊）", ["train_y111"]),
                        ("只用 train_y112（標籤共用112年）", ["train_y112"])]:
        a = holdout(df2, ExtraTreesClassifier, ET, "none", wins, all2)["macro_f1"]
        r = holdout(df2, ExtraTreesClassifier, ET, "none", wins, ROAD)["macro_f1"]
        print(f"  {label:36} {a:>10.4f} {r:>14.4f}")
    print("  （單年標籤對照：靜態道路特徵在單年標籤是表現最差的組合，約 0.42；此處高很多代表在背重疊的標籤）")

    print("\n== C. 各風險等級 Recall，113年 holdout（原始 argmax）==")
    rows = [
        ("單年標籤 RF（無洩漏）", df1, RandomForestClassifier, RF, "balanced",
         ["train_y110", "train_y111", "train_y112"], all1),
        ("兩年標籤 ET，兩個訓練窗（現行，重疊）", df2, ExtraTreesClassifier, ET, "none", ["train_y111", "train_y112"], all2),
        ("兩年標籤 ET，只用 train_y111（不重疊）", df2, ExtraTreesClassifier, ET, "none", ["train_y111"], all2),
    ]
    for label, df, cls, p, strat, wins, feats in rows:
        r = holdout(df, cls, p, strat, wins, feats)
        print(f"  {label:38} Macro F1={r['macro_f1']:.4f} | 中風險Recall={r['recall_level_1']:.4f} "
              f"| 高風險Recall={r['recall_level_2']:.4f} | 極高風險Recall={r['recall_level_3']:.4f}")
    print("  ⚠️ 「只用 train_y111」本身有缺點：只剩一半資料，且訓練特徵只含1年歷史、測試特徵含2年歷史（分布不同），")
    print("     所以它是『偏保守』的估計，真實的乾淨表現介於它與現行重疊版之間。")


if __name__ == "__main__":
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with redirect_stdout(Tee()):
        main()
    (HERE / "結果.txt").write_text(buf.getvalue(), encoding="utf-8")
