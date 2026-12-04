"""產生第 9–14 週要繳交的檔案（諮詢表「本週產出」的實際檔案）：每週一個資料夾，依產出類型分
- 1_文件：結果說明.pdf（各項成果的重點），以及當週的報告（例如期中報告、交接說明）
- 2_程式碼：各項成果的程式與 README
- 3_實驗結果：結果檔（json／csv／png／log）
- 4_系統功能：當週完成的平台雛形
- 5_其他：資料等
- 第N週_全部檔案.zip：以上全部，方便上傳
諮詢表本身的文字（目標、問題、檢討等）不放在這裡，自己上平台填。
用法（專案根目錄）：.venv/bin/python "docs/諮詢紀錄/每週交付檔案/產生每週交付檔案.py"
需要 Google Chrome（把 HTML 轉成 PDF）。
"""
from __future__ import annotations

import html
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PLAN = HERE.parent / "14週規劃_第9週起修正版.md"
EXP = ROOT / "ml/experiments"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SKIP_PARTS = {"__pycache__", ".DS_Store", "輸出_正式版114", "平台雛形_正式版114"}


def exp(prefix):
    m = sorted(EXP.glob(prefix + "_*"))
    assert len(m) == 1, prefix
    return m[0]


# 每週成果：（標題、重點、對應的資料夾或檔案）。文字寫給沒看過內部資料夾的人看，不用實驗編號。
R = ROOT
WEEKS = {
    9: [
        ("兩年標籤在預測單一年份時的再驗證", ["用連續兩年的標籤訓練、預測 113 年單一年份：樹模型下降、神經網路與邏輯迴歸上升，方向不一致，不採用。"], [exp("實驗8")]),
        ("改成先預測事故次數，再分級", ["比較基準「直接沿用去年等級」的四級 Macro F1 為 0.4847。",
                                     "先預測事故次數（Poisson）再分四級：0.532，比直接分類的 0.517 高；預測的事故數也比歷史平均準。",
                                     "所有模型的排名能力都和「歷史年均事故率」差不多，要再進步需要新的資訊。"], [exp("實驗9")]),
    ],
    10: [
        ("期中報告", ["修正構想書中前後矛盾的地方，補上實際使用的 29 個特徵與標籤定義。"], [R / "docs/期中報告_整合機器學習與地理資訊之機車路線風險評估平台.pdf"]),
        ("新特徵：周邊設施、里人口、108 年資料", ["周邊設施（OpenStreetMap 的捷運、公車站、學校、商店等）在交叉驗證上 4 個模型都進步（+0.002～0.010），採用。",
                                              "里人口在已有周邊設施時沒有一致的幫助；108 年資料只有一半模型進步，兩者都不採用。"], [exp("實驗10"), exp("實驗12"), exp("實驗13")]),
        ("合併有效做法、比較分級切法", ["事故次數模型＋路網＋周邊設施：四級 Macro F1 0.5346。",
                                     "進步主要來自「依風險分數排名、照比例分級」的切法，而不是模型本身。"], [exp("實驗11")]),
        ("修正標籤：固定事故件數分級", ["原本「平分三等份」讓 111 年有 1,736 個路口的等級標準不一致。",
                                     "改成低＝0 件、中＝1 件、高＝2–3 件、極高＝4 件以上或有死亡：Macro F1 0.534，極高風險辨識率 0.64 → 0.686，採用。"], [exp("實驗14")]),
    ],
    11: [
        ("教授建議一：預測事故次數的模型", ["非線性的次數模型和隨機森林成績相當（交叉驗證 0.529–0.531）；線性模型明顯較差。",
                                         "XGBoost Poisson 預測的事故數最準，用來當作路線規劃的風險分數。"], [exp("實驗15")]),
        ("教授建議二：兩階段模型＋死亡事故預警", ["和一階段模型幾乎相同，沒有額外幫助。",
                                               "死亡事故只占約 0.4% 的路口，目前無法可靠地單獨預測。"], [exp("實驗16")]),
        ("教授建議三：考慮等級順序的分類＋誤判懲罰表", ["用懲罰表做決策：誤判成本少約 8%，極高風險辨識率升到 0.78–0.88，但 Macro F1 會下降。"], [exp("實驗17")]),
        ("教授建議五：經驗貝氏估計", ["成績和最佳方法只差約 0.001–0.004，但只用一條公式，容易解釋。"], [exp("實驗18")]),
        ("教授建議六：新評估指標與風險等級轉移矩陣", ["換成新指標後各方法排名不變；所有模型都明顯優於「沿用去年等級」（誤判成本 1.05 → 0.89）。"], [exp("實驗19")]),
        ("交通暴露量與事故細節特徵", ["全車種事故（車流量的替代指標）：小幅但一致的幫助。",
                                    "免費的 VD 車流量快照：沒有一致的幫助，不採用。",
                                    "周圍 150–300 公尺的事故密度最有用；兩者合併後交叉驗證 0.5358，事故數預測誤差也明顯下降。"], [exp(f"實驗{i}") for i in (20, 21, 22, 23)]),
        ("研究框架第 1 步：歷史事故資料品質稽核", ["列出 8 個資料問題，最嚴重的是 112 年大量事故只剩 1 個當事人（下一週查出原因）。"], [exp("分析2")]),
        ("四級分類的分數上限估計", ["就算完全知道每個路口的真實風險，四級 Macro F1 也只能到約 0.52–0.56；目前成績已在這個範圍內。"], [exp("分析3")]),
        ("研究框架第 4–7 步：路線規劃、決策評估與平台雛形", ["整合路口與路段風險；路線成本＝時間＋λ×沿途期望事故，起終點各取附近 3 個節點。",
                                                       "500 組起訖點、用模型沒看過的 113 年事故檢驗：多花約 5% 時間，沿途實際事故少約 22%，達理想上限的 85–90%。",
                                                       "可操作的雛形網頁：選起終點、調整最快／平衡／最安全，點路口看風險與原因。"], [R / "ml/route"]),
    ],
    12: [
        ("查出 112 年資料問題的原因並修正", ["原因是資料處理程式合併當事人的方式有錯：112 年有 9,890 筆當事人順序不是 1、2、3。",
                                         "改用「發生時間與地點相同就是同一件事故」後，112 年機車事故從 19,670 件變成 21,490 件；原始資料保留不動。"], [exp("分析4")]),
        ("用修正後的資料重新評估", ["所有方法的交叉驗證平均上升約 0.006，極高風險辨識率平均上升約 0.02，各項結論都沒有改變。",
                                   "最佳組合（XGBoost Poisson＋全車種事故＋事故細節）交叉驗證 0.5414；路線效果幾乎不變。平台改用修正後的資料。"], [exp("實驗24"), exp("實驗25")]),
        ("SHAP 特徵重要性（平台使用的模型）", ["最重要的是路口過去的事故量：全車種事故 28%、機車歷史年均事故率 16%，歷史事故合計約 60%。",
                                            "道路長度、道路等級、路網位置合計約 28%。SHAP 說明的是模型怎麼使用特徵，不是因果關係。"], [exp("分析5")]),
        ("網頁組交接", ["說明網頁要用的資料檔、格式與路線演算法，交給網頁組開始正式開發。"], [R / "docs/網頁組交接說明.md"]),
    ],
    13: [],
    14: [],
}
FIGS = {12: [exp("分析5") / "結果/SHAP重要性.png"]}
# 當週額外要交的檔案：（類別資料夾, 來源, 放進去的名稱）
EXTRA = {
    10: [("1_文件", R / "docs/期中報告_整合機器學習與地理資訊之機車路線風險評估平台.pdf", "期中報告.pdf"),
         ("1_文件", R / "docs/期中報告_整合機器學習與地理資訊之機車路線風險評估平台.docx", "期中報告.docx")],
    11: [("4_系統功能", R / "ml/route/平台雛形", "平台雛形"),
         ("3_實驗結果", R / "ml/route/輸出", "09_路線規劃、決策評估與平台雛形")],
    12: [("4_系統功能", R / "ml/route/平台雛形_修正資料", "平台雛形_修正資料版"),
         ("3_實驗結果", R / "ml/route/輸出_修正分組", "02_用修正後的資料重新評估/路線（修正資料）"),
         ("5_其他", R / "data/修正分組/accidents_with_intersection_修正分組.csv", "修正後的事故資料_精簡版.csv")],
}
LINKS = {11: "實驗整理網頁：https://claude.ai/artifact/8Wf4KDtd9J1fVBG2wdMNqT\n平台雛形（線上版）：https://claude.ai/artifact/XHB9ctAwBhDCKwak2cmjZ2\n",
         12: "平台雛形（修正資料版，線上版）：https://claude.ai/artifact/49uANKz3NVPVL5iLJCNJjM\n"}
DOC_MD = {12: [(R / "docs/網頁組交接說明.md", "網頁組交接說明.pdf")]}
CODE = {".py", ".sh", ".ipynb", ".md", ".txt"}


# ---------- 簡易 Markdown → HTML ----------
def inline(t):
    t = html.escape(t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(https?://[^\s）)<]+)", r'<a href="\1">\1</a>', t)
    return t


def md(text, shift=0):
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip() or ln.strip() == "---":
            i += 1; continue
        if ln.startswith("```"):
            buf = []; i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(html.escape(lines[i])); i += 1
            i += 1
            out.append('<pre style="background:#f1f3f6;padding:8px 10px;border-radius:4px;font-size:8.5pt;white-space:pre-wrap">' + "\n".join(buf) + "</pre>"); continue
        if ln.startswith("#"):
            n = len(ln) - len(ln.lstrip("#")); lv = min(n + shift, 6)
            out.append(f"<h{lv}>{inline(ln[n:].strip())}</h{lv}>"); i += 1; continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            t = "<table>" + "".join("<tr>" + "".join(f"<{'th' if k == 0 else 'td'}>{inline(c)}</{'th' if k == 0 else 'td'}>" for c in r) + "</tr>" for k, r in enumerate(rows)) + "</table>"
            out.append(t); continue
        if ln.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(inline(lines[i].lstrip("> ").strip())); i += 1
            out.append("<blockquote>" + "<br>".join(buf) + "</blockquote>"); continue
        if re.match(r"\s*(- |\d+\. )", ln):
            buf = []
            while i < len(lines) and re.match(r"\s*(- |\d+\. )", lines[i]):
                ind = len(lines[i]) - len(lines[i].lstrip())
                buf.append((ind, inline(re.sub(r"^\s*(- |\d+\. )", "", lines[i])))); i += 1
            h = "<ul>"
            for k, (ind, t) in enumerate(buf):
                h += f'<li class="{"sub" if ind else ""}">{t}</li>'
            out.append(h + "</ul>"); continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||>|\s*- |\s*\d+\. |---)", lines[i]):
            buf.append(inline(lines[i].strip())); i += 1
        out.append("<p>" + "<br>".join(buf) + "</p>")
    return "\n".join(out)


def section(text, title):
    m = re.search(rf"^## {re.escape(title)}.*?$(.*?)(?=^## |\Z)", text, re.S | re.M)
    return m.group(1).strip() if m else ""


CSS = """
@page{size:A4;margin:16mm 15mm}
body{font-family:"PingFang TC","Heiti TC","Noto Sans TC",sans-serif;font-size:10.5pt;line-height:1.6;color:#1a2330}
h1{font-size:17pt;margin:0 0 4px;color:#1f5fa8} h2{font-size:13pt;border-bottom:1.5px solid #1f5fa8;padding-bottom:3px;margin-top:20px}
h3{font-size:11.5pt;margin:14px 0 4px;color:#1f5fa8} h4,h5{font-size:10.5pt;margin:10px 0 4px}
.meta{color:#5b6676;font-size:9.5pt;margin-bottom:10px}
table{border-collapse:collapse;width:100%;margin:6px 0 10px;font-size:9pt;page-break-inside:avoid}
th,td{border:1px solid #c9d2dc;padding:3px 6px;text-align:left;vertical-align:top} th{background:#eef3f9}
code{font-family:Menlo,monospace;font-size:8.5pt;background:#f1f3f6;padding:0 3px;border-radius:3px;word-break:break-all}
blockquote{margin:6px 0;padding:6px 10px;background:#f5f7fa;border-left:3px solid #9aa6b5;color:#3b4654}
ul{margin:4px 0;padding-left:20px} li.sub{margin-left:18px;list-style:circle}
.exp{page-break-inside:auto;border-top:1px dashed #c9d2dc;margin-top:12px;padding-top:4px}
img{max-width:100%} a{color:#1f5fa8}
.files{font-size:8.5pt;columns:2;column-gap:18px} .files div{break-inside:avoid;word-break:break-all}
"""


def files_of(p: Path):
    if p.is_file():
        return [p]
    return sorted(f for f in p.rglob("*") if f.is_file() and not (SKIP_PARTS & set(f.relative_to(ROOT).parts)) and f.suffix != ".pkl")


plan = PLAN.read_text(encoding="utf-8")
heads = re.findall(r"^## (第 (\d+) 週｜(\S+)\s+(.+))$", plan, re.M)
for full, n, date, topic in heads:
    n = int(n)
    body = section(plan, full)
    mm, dd = date.split("/")
    folder = HERE / f"第{n}週_{int(mm):02d}{int(dd):02d}_{topic}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    if not WEEKS[n]:
        shutil.rmtree(folder)  # 還沒進行的週次沒有成果
        continue
    parts = [f"<h1>第 {n} 週成果報告｜{html.escape(topic)}</h1>",
             f'<div class="meta">{date}（2026）　整合機器學習與地理資訊之機車路線風險評估平台</div>',
             f"<p>本週完成 {len(WEEKS[n])} 項工作，各項的重點結果如下。程式碼在「2_程式碼」，結果檔在「3_實驗結果」。</p>"]
    items = WEEKS[n]
    for k, (title, pts, paths) in enumerate(items, 1):
        parts.append(f'<div class="exp"><h3>{k}. {html.escape(title)}</h3><ul>' + "".join(f"<li>{inline(t)}</li>" for t in pts) + "</ul></div>")
    for fig in FIGS.get(n, []):
        parts.append(f'<h2>附圖</h2><img src="{fig.as_uri()}">')

    def put(src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # 2_程式碼、3_實驗結果（依副檔名分）；1_文件 的 PDF
    for k, (title, pts, paths) in enumerate(items, 1):
        name = f"{k:02d}_{title.replace('/', '／')}"
        for it in paths:
            base = it.parent if (it.is_file() or len(paths) > 1) else it
            for f in files_of(it):
                rel = f.relative_to(base)
                if f.suffix in {".pdf", ".docx"} and f.parent == ROOT / "docs":
                    continue  # 報告類放到 1_文件（見 EXTRA）
                cat = "2_程式碼" if f.suffix in CODE else "3_實驗結果"
                if "平台雛形" in rel.parts or "輸出" in rel.parts or "輸出_修正分組" in rel.parts:
                    continue  # 雛形與路線輸出另外放（見 EXTRA）
                put(f, folder / cat / name / rel)
    for cat, src, nm in EXTRA.get(n, []):
        for f in files_of(src):
            put(f, folder / cat / nm / f.relative_to(src) if src.is_dir() else folder / cat / nm)
    if n in LINKS:
        (folder / "4_系統功能").mkdir(exist_ok=True)
        (folder / "4_系統功能" / "線上網址.txt").write_text(LINKS[n], encoding="utf-8")

    def to_pdf(page_html: str, pdf: Path):
        pdf.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            h = Path(td) / "w.html"; h.write_text(page_html, encoding="utf-8")
            subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                            f"--print-to-pdf={pdf}", h.as_uri()], check=True, capture_output=True)

    wrap = lambda title, body: f'<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>{title}</title><style>{CSS}</style><body>{body}</body></html>'
    # 結果說明的最後列出本週繳交的檔案
    listing = "".join(f"<tr><td>{html.escape(str(d.relative_to(folder)))}</td><td>{sum(1 for x in d.rglob('*') if x.is_file())}</td></tr>"
                      for d in sorted(folder.glob("*/*")) if d.is_dir())
    singles = "".join(f"<tr><td>{html.escape(str(f.relative_to(folder)))}</td><td>1</td></tr>" for f in sorted(folder.glob("*/*")) if f.is_file())
    parts.append("<h2>本週繳交的檔案</h2><table><tr><th>位置</th><th>檔案數</th></tr>" + listing + singles
                 + '<tr><td>1_文件/結果說明.pdf（本文件）</td><td>1</td></tr></table>')
    to_pdf(wrap(f"第{n}週結果說明", "".join(parts)), folder / "1_文件" / "結果說明.pdf")
    for src, nm in DOC_MD.get(n, []):
        to_pdf(wrap(nm, md(src.read_text(encoding="utf-8"))), folder / "1_文件" / nm)
    zp = folder / f"第{n}週_全部檔案.zip"
    allf = sorted(f for f in folder.rglob("*") if f.is_file())
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in allf:
            z.write(f, f.relative_to(folder).as_posix())
    print(folder.name, {d.name: sum(1 for x in d.rglob("*") if x.is_file()) for d in sorted(folder.iterdir()) if d.is_dir()}, f"zip {zp.stat().st_size // 1024} KB")
