"""打包「在 Colab 執行 notebook 所需的最小檔案」成 colab/colab_package.zip。

只包含：ml/ 的程式、特徵表、ml/experiments 全部（含 notebook）、以及各 run 的兩個小 csv（供數字比對）。
不包含：.venv、.git、模型檔(.pkl)、其餘 artifacts、legacy、data/（notebook 不需要）。
用法（專案根目錄）：  python colab/make_colab_package.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "colab_package.zip"


def files():
    yield from (ROOT / "ml").glob("*.py")
    yield ROOT / "ml" / "requirements.txt"
    yield from (ROOT / "ml" / "features").glob("*.csv")
    for p in (ROOT / "ml" / "experiments").rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            yield p
    for run in (ROOT / "ml" / "artifacts").glob("run_*"):
        for name in ("model_comparison.csv", "final_test_metrics.csv"):
            if (run / name).exists():
                yield run / name


with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    n = 0
    for f in sorted(set(files())):
        z.write(f, f.relative_to(ROOT).as_posix())
        n += 1
print(f"已打包 {n} 個檔案 → {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1e6:.1f} MB）")
