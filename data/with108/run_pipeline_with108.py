"""加入 108 年資料的資料處理流程（實驗13 用）。在 data/with108/ 內執行，不會覆蓋 data/ 下的任何檔案。

做法：直接沿用資料組的 data/build_clean.py 與 data/aggregate_accidents.py，只把年份改成 108–113；
兩支程式都用「目前資料夾」的相對路徑讀寫，所以在本資料夾執行時：
  讀 raw/（連結到 data/raw）、osm_intersections_real.csv（連結）
  寫 cleaned/clean_moto_accidents.csv、accidents_with_intersection.csv（都在 data/with108/ 內）
108 年缺「光線、路面狀況、2-30日死亡人數」等欄位，build_clean.py 本來就會把缺的欄位設為 NaN。
用法：cd data/with108 && python run_pipeline_with108.py
"""
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
assert Path.cwd().resolve() == HERE, "請在 data/with108/ 內執行"
DATA = HERE.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, DATA / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    return spec, m


spec, clean = load("build_clean")
spec.loader.exec_module(clean)
clean.YEARS = [108, 109, 110, 111, 112, 113]
clean.main()

spec, _ = load("aggregate_accidents")       # 這支程式在 import 時就會執行
spec.loader.exec_module(_)
print("完成：", sorted(os.listdir(HERE)))
