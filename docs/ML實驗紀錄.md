# ML 實驗紀錄

> 目的：完整保留每一次正式訓練實驗的設定與數據，供畢業專題報告引用。
> 規則：**只新增、不刪除**——即使某次實驗失敗或中止，也記錄下來並標註原因，不會事後抹除。所有數字都直接來自實際產出的檔案（`ml_report.md`、`model_comparison.csv`等），不會用推測或記憶中的數字頂替；若某個數字沒有實際核對過，會明確標註「未核實」而不是留白假裝沒發生過。
>
> **各實驗的程式碼快照與說明**：`ml/experiments/`（每個實驗一個資料夾，內有 `README.md` 與 `code_snapshot/`，總索引見該資料夾的 `README.md`）。
> ⚠️ 實驗0、實驗1 的程式碼快照是 2026-09-22 之後**事後還原**的：當時直接在原檔上修改、沒有先備份，專案也沒有 git。還原後已驗證舊版特徵腳本能重現原本的單年特徵表（41,572 列完全一致），但無法完全證明與 7 月實際執行的檔案逐位元組相同。實驗2 起的快照為當時實際使用的檔案。

---

## 總覽表（每加一個實驗就多加一列，數字來源見各實驗小節）

### 快速比較（一眼看版本差異）

| 版本 | 改了什麼 | 模型 | CV mean Macro F1 | Holdout Macro F1 | Holdout 中風險(1) Recall | Holdout 極高風險(3) Recall | 狀態 |
|---|---|---|---|---|---|---|---|
| 實驗0 | 單年標籤，官方版（基準） | Random Forest | 0.5061 | 0.5116 | 0.1589 | 0.6402 | ✅完成，已核實 |
| 實驗1 | 兩年標籤，樹深度不限 | Extra Trees | 未核實* | — | — | — | ❌卡住中止，資料夾已刪 |
| 實驗2 | 兩年標籤，樹深度上限20層 | Extra Trees | 0.6228 ⚠️見下方說明 | 0.5602 | 0.4247 | 0.5926 | ✅完成，已核實（分兩階段跑完） |

\* 實驗1只核對過「哪個模型勝出、用了什麼參數」，Macro F1實際分數在中止前沒有先讀出來記錄，run目錄後來被刪除，無法回頭補（詳見實驗1小節說明）。這就是為什麼實驗2之後每次都要求先核對數字再處理目錄。

### 完整數據表（含CV與holdout逐項指標，越詳細越好）

| 版本 | 資料檔 | 列數 | 不平衡處理策略 | CV mean Macro F1 | CV min-fold Macro F1 | CV pooled 極高風險Recall | CV min-fold 極高風險Recall | Holdout Macro F1 | Holdout Balanced Accuracy | Holdout 中風險(1) Recall | Holdout 高風險(2) Recall | Holdout 極高風險(3) Recall | Holdout 極高風險(3) Precision | Holdout 高+極高合併Recall | Extreme Alert Recall | Extreme Alert Precision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 實驗0 | intersection_features_ml.csv | 41,572 | balanced | 0.5061 | 0.4953 | 0.7266 | 0.6638 | 0.5116 | 0.5235 | 0.1589 | 0.4964 | 0.6402 | 0.6501 | 0.8226 | 0.6566 | 0.6479 |
| 實驗1 | intersection_features_ml_2yr.csv | 31,179 | balanced（模型比較階段確認，未核實完整搜尋結果） | 未核實 | 未核實 | 未核實 | 未核實 | 未產出 | 未產出 | 未產出 | 未產出 | 未產出 | 未產出 | 未產出 | 未產出 | 未產出 |
| 實驗2 | intersection_features_ml_2yr.csv | 31,179 | none（不做額外類別加權） | 0.6228 | 0.6228※只有1個fold | 0.7202 | 0.7202※同左 | 0.5602 | 0.5569 | 0.4247 | 0.5028 | 0.5926 | 0.7428 | 0.8087 | 0.6228 | 0.7517 |

**欄位名詞對照**（避免之後寫報告時忘記這些欄位在講什麼）：
- **CV mean Macro F1**：訓練階段內部滾動驗證（rolling temporal CV）的平均分數，用來選模型時看的分數，不是最終測試分數
- **CV min-fold Macro F1**：滾動驗證裡表現最差的那一個fold分數，用來確認模型沒有某一年特別差
- **Holdout**：113年development holdout（模型鎖定後才拿去測一次，但因113年資料過去已被看過，故不稱一次性final test）
- **Extreme Alert**：獨立於四分類之外，另外設一個「極高風險警示」二元判斷（有沒有超過門檻值），跟Recall/Precision是分開算的兩套指標

---

## 過程紀錄：程式碼變更與環境建置

> 這節記錄「怎麼做到的」，不是實驗數字本身，但寫報告的方法論／實作章節會用到，所以完整留著。

### 1. 兩年標籤功能實作（2026-09-22）

**背景**：資料處理組在《多年標籤變更說明.md》裡提出「把標籤時間窗從單一年份改成連續兩年」的改善方案，並聲稱已在他們自己的環境驗證過效果，但程式碼還沒合併進這個repo。

**做的事**：
1. 修改 `ml/build_ml_features.py`：
   - 把原本寫死的 `WINDOWS` 常數改成 `make_windows(label_span)` 函式，`label_span=1`回傳原本4個單年窗口，`label_span=2`回傳3個兩年窗口
   - `make_label()` 函式簽名從「接受單一年份」改成「接受年份清單」，篩選邏輯從 `== label_year` 改成 `.isin(label_years)`
   - `build_window()` 內部的 `label_year` 參數改成 `label_years`（清單），並取 `max(label_years)` 存進輸出的 `label_year` 欄位（維持跟下游`train_models.py`的相容性，這欄位下游是拿來做rolling CV分組用的）
   - 新增 `--label-span {1,2}` 命令列參數，預設值1
   - 輸出檔名依`label_span`自動分流：span 1 → `intersection_features_ml.csv`（沿用原檔名）；span 2 → `intersection_features_ml_2yr.csv`（新檔名），兩者不會互相覆蓋
2. 修改 `ml/smoke_tests.py`：裡面有一處呼叫 `make_label(acc, recent_year)` 傳入單一整數，因為上面改了簽名，這裡要跟著改成傳清單 `make_label(acc, [recent_year])`，否則連預設的單年模式都會壞掉

**回歸驗證（backward compatibility test）**：用改完的程式碼、`--label-span 1`（預設值）重新產生一次特徵表，輸出到暫存檔，跟原本的 `ml/features/intersection_features_ml.csv` 逐欄逐列比對（用`pandas.testing.assert_frame_equal`），確認兩者數值**完全一致**（41,572列全部相符，只有原始檔案的列順序不同，內容無差異）。這代表這次改動沒有動到既有單年標籤的行為，是純粹新增功能。

**產出**：`ml/features/intersection_features_ml_2yr.csv`（兩年標籤特徵表，31,179列 = 3個window × 10,393個路口）。已核對：class 0（零事故）佔比33.8%，跟《多年標籤變更說明.md》聲稱的數字一致，代表程式邏輯正確重現了對方的設計。

### 2. 虛擬環境建置（2026-09-22）

**背景**：一開始在使用者的Anaconda **base（全域）環境**直接安裝這個專題需要的`shap`、`xgboost`套件，結果pip解依賴時把base環境的`pandas`降級了，可能影響到使用者其他專案（pandas-ta、wfdb等）用到的套件版本。

**處理**：
1. 把誤裝進base環境的`shap`、`xgboost`解除安裝
2. 把base環境的`pandas`還原回2.3.3（能同時滿足其他工具的版本需求）
3. 在專案資料夾內建立獨立的虛擬環境 `.venv/`（專案根目錄），只在裡面安裝`ml/requirements.txt`指定的確切版本（numpy 2.3.1、pandas 2.3.3、scikit-learn 1.7.2、imbalanced-learn 0.14.2、xgboost 3.3.0、shap 0.52.0、joblib 1.5.2、matplotlib 3.10.3、python-docx 1.2.0）
4. 之後所有訓練都改用這個虛擬環境執行（`source .venv/bin/activate`），不會再影響使用者電腦上其他專案

**後續使用方式**：在VSCode裡把Python直譯器切換成 `.venv/bin/python`，就可以直接用VSCode執行/除錯這些`.py`檔案。

### 3. `max_depth` 搜尋範圍修正（2026-09-22）

詳見下方「實驗1」小節的完整技術說明。簡述：`RandomForestClassifier`／`ExtraTreesClassifier`的超參數搜尋範圍原本允許`max_depth=None`（不限深度），這個選項配合`min_samples_leaf=1`會讓樹長到極深、葉節點暴增，導致SHAP解釋計算耗時暴增（實測卡住超過6小時仍未算完）。已修改`ml/train_models.py`，把兩個模型的`max_depth`搜尋範圍從`[8, 12, 16, None]`改成`[8, 12, 16, 20]`。

---

## 實驗 0：單年標籤（官方版本，已完成）

- **狀態**：✅ 完成，是目前的正式交接版本
- **✅ 2026-09-22 重新核實**：逐項比對 `ml_report.md`、`model_comparison.csv`（未四捨五入的原始數字）、`feature_columns.json`、`run_manifest.json` 四份檔案，數字完全一致，無錯誤。`run_manifest.json` 裡的 `reload_prediction_match: true` 代表模型存檔後重新讀取，預測結果跟訓練當下完全一致，這個run的產出是可信的。

### 這是什麼實驗
資料處理組把109–113年台北市機車事故資料處理成「以路口為單位、下一年度風險等級」的訓練資料後，ML組做的**第一輪正式模型訓練**：用同一份資料，比較4種不同的機器學習模型，挑出表現最好的一個當作正式要部署（放進網站後端）的模型，同時做消融實驗（測試拿掉哪些特徵會讓表現變差，藉此知道哪些特徵真的有用）。

### 資料是什麼、規模多大
- **輸入檔**：`ml/features/intersection_features_ml.csv`，共41,572列
- **標籤定義**：每個路口在「單一一年」內，零事故＝低風險(class 0)；有事故的路口再依危險分數切成中/高/極高風險(class 1/2/3)三級
- **訓練/測試切分**：用109–112年的資料訓練並互相驗證，113年當「開發用保留測試集」（development holdout）——**不是傳統意義上完全沒看過的測試集**，因為113年的資料在過去試跑迭代中已經被看過，所以報告裡誠實用「development holdout」而非「final test」來稱呼，避免給人「這是完全獨立驗證」的錯誤印象
- **特徵數**：29個（已用`feature_columns.json`核對），涵蓋歷史事故統計、時間(尖峰/夜間/假日)、天氣(降雨/濕滑)、道路幾何(車道數/路口等級)四大類

### 在比較什麼
1. **模型比較**：Logistic Regression（邏輯迴歸，當基準）、Random Forest、Extra Trees、XGBoost 四個模型，每個模型還會搭配不同的「類別不平衡處理方式」（例如：不做任何處理、依類別數量加權、過採樣少數類別等）分別測試，選出每個模型底下表現最好的組合，再互相比較這4組最佳結果
2. **消融實驗**：固定用選出來的最佳模型，只改變「餵給模型看的特徵有哪些」（例如拿掉時間天氣特徵、只留歷史事故特徵、只留道路幾何特徵…），看Macro F1分數怎麼變化，藉此知道哪個特徵維度貢獻最大
3. **實驗性模型對照**：另外還測了幾個比較複雜的組合模型（階層式分類器、累積次序分類器、軟投票集成），跟前面4個標準模型放在一起比較，但這些複雜模型即使分數不錯，也**刻意不拿來部署**，原因是這類模型的SHAP可解釋性算法比較不可靠，怕正式上線後說明文字失真

### 比較結果（模型比較表，數字為 selection_cv_mean_macro_f1／selection_cv_recall_level_3）
| 模型 | 類別不平衡處理 | Macro F1 | 極高風險Recall | 有沒有被選中部署 |
|---|---|---|---|---|
| **Random Forest** | balanced（依類別數量加權） | **0.5061** | 0.7266 | ✅ 是 |
| Extra Trees | balanced | 0.5038 | 0.7099 | 否 |
| XGBoost | 過採樣少數類別 | 0.4689 | 0.7724 | 否 |
| Logistic Regression | 過採樣少數類別 | 0.4044 | 0.7734 | 否 |

Random Forest的Macro F1最高，而且極高風險Recall（0.7266）有達到「至少要抓到0.70」的安全門檻，所以被選為正式部署模型。

### 最終部署模型與結果代表什麼
- **模型**：Random Forest（`max_depth=12, max_features="sqrt", min_samples_leaf=3, min_samples_split=5, n_estimators=700`，class_weight="balanced"）
- **Rolling CV mean Macro F1**：0.5061 —— 這是「訓練階段內部滾動驗證」的分數，用109–112年資料自己切分驗證出來的，代表模型在挑選當下的表現。**目標門檻是0.65，這個分數沒有達標**
- **Rolling CV pooled 極高風險(class 3) Recall**：0.7266 —— 目標門檻0.70，這項有達標，代表模型抓極高風險路口的能力還可以，不會漏掉太多真正危險的路口
- **113年 development holdout Macro F1**：0.5116 —— 這是把訓練好、參數都鎖定的模型，實際拿113年資料去測出來的分數，跟上面CV分數相近（0.5061 vs 0.5116），代表模型沒有過度配適（overfitting），是誠實的分數而非虛假灌水
- **113年 development holdout 極高風險 Recall**：0.6402
- **113年 development holdout 中風險(class 1) Recall**：0.1589 —— 這是四個風險等級裡表現最差的一項，代表模型很難準確抓出「中等風險」的路口，容易跟其他等級搞混，這也是後續「兩年標籤」方案想要改善的主要目標
- **資料來源**：`ml/artifacts/run_20260726_235652/ml_report.md`、`model_comparison.csv`、`feature_columns.json`、`run_manifest.json`（2026-09-22已逐一核對過，數字一致）

---

## 實驗 1：兩年標籤，未限制樹深度（失敗，已中止）

- **狀態**：❌ 已中止，未產出完整結果
- **嘗試時間**：2026-09-22 約03:05–04:03（跑了近1小時後又額外卡住近7小時，共中止兩個重複的進程）
- **輸入資料**：`ml/features/intersection_features_ml_2yr.csv`（兩年標籤，31,179列）
- **程式版本**：`train_models.py` 修改 `--label-span` 支援後的原始版本（`max_depth` 搜尋範圍仍含 `None`）
- **問題**：模型比較階段選出 **Extra Trees**（`max_depth: null（不限深度）, max_features: 0.8, min_samples_leaf: 1, n_estimators: 700`）作為最佳候選，`selected_final=True`。但在對113年development holdout全部路口（約1萬多筆）計算SHAP值時，因樹深度不設限、葉節點暴增，運算量失控，卡住超過6小時仍未完成，最終判斷為不可行而手動中止（`kill -9`）。
- **中止前留下的部分產出**：模型比較（`model_comparison.csv`）、消融實驗、CV各項指標、SHAP全域重要性圖已產生；但development holdout逐筆SHAP、`ml_report.md`、`run_manifest.json`未產生（跑到一半被中止）。
- **⚠️ 已核實的數字**：僅有 `model_comparison.csv` 裡的 `model_key`、`display_name`、`params_json`、`selected_final` 欄位（用來確認Extra Trees勝出、且參數為不限深度）。
- **⚠️ 未核實的數字**：各模型的實際 Macro F1 分數、Recall等——**這些數字沒有被記下來就把run目錄清掉了，無法補回**，如果需要精確數字必須重新複現一次（用相同的未修改程式碼版本才可能重現，但因為已中止不建議刻意重跑同樣有問題的版本）。
- **後續處置**：因為卡住的run目錄不完整、不會被拿來當正式結果，已刪除該目錄本身（不是刪除這筆紀錄——這件事仍然完整記錄在這裡）。

### 問題原因詳解：為什麼「不限深度」會讓SHAP卡住

**什麼是樹的深度**：Random Forest、Extra Trees這類模型是由很多棵決策樹組成，每棵樹訓練時會不斷把資料切成更細的小組，每切一次就「深一層」。`max_depth` 這個參數，就是限制最多可以切幾層；如果設成 `None`，代表不限制，樹會一直切到每個葉節點只剩極少筆資料（配合這次選到的 `min_samples_leaf: 1`，代表甚至可以切到每片葉子只剩1筆資料才停）。

**為什麼這會讓樹長得又深又茂密**：樹不限深度、又允許切到只剩1筆資料，等於讓樹把訓練資料「一筆一筆背下來」，會產生極深的樹（實務上可能長到40層以上）、以及數量龐大的葉節點（可能上萬片，遠多於有限制深度時的幾百到一兩千片）。

**為什麼這會讓SHAP計算量爆炸**：SHAP（用來算「這個預測是因為哪些特徵造成的」）在解釋樹模型時，使用的TreeExplainer演算法，運算量大致跟「樹的數量 × 每棵樹的葉節點數 × 樹深度的平方」成正比。深度是**平方**關係，葉節點數是線性關係，兩者一起暴增，運算量就不是慢一點點，而是可能變成原本的幾百倍到上千倍。

**兩次實驗的具體對照**：

| | 實驗0（單年標籤，正常，全流程1小時43分跑完） | 實驗1（兩年標籤，卡住） |
|---|---|---|
| 選到的模型 | Random Forest | Extra Trees |
| 樹的深度上限 | 12層（有限制） | 不限（實務上長到40層以上） |
| 每片葉子最少樣本數 | 3筆 | 1筆 |
| 樹的數量 | 700棵 | 700棵 |
| 需要算SHAP的路口數 | 約1萬多筆(development holdout) | 約1萬多筆(development holdout)，相同規模 |
| 結果 | 正常跑完 | 卡住超過6小時仍未算完，手動中止 |

實驗0剛好選到有限制深度的設定，沒踩到這個坑；實驗1因為換了一批資料（兩年標籤），搜尋演算法單純依照Macro F1分數挑「表現最好」的參數組合，剛好挑中了不限深度這組，但完全沒考慮到「這組參數配SHAP會算多久」，才踩雷卡住。

### 為什麼決定「拿掉」而不是其他做法
這個專題的自然語言預警說明（跟騎士說「這個路口為什麼危險」）**必須依賴SHAP算出來的特徵貢獻度**，SHAP不是可有可無的評估工具，是核心交付物的一部分（見構想書2.6節說明文字生成設計），所以不能為了省時間乾脆不算SHAP、或只挑部分路口算。唯一合理的解法是從源頭避免選到「SHAP算不動」的模型設定。

具體修正：把 `ml/train_models.py` 裡 `RandomForestClassifier` 與 `ExtraTreesClassifier` 的 `max_depth` 搜尋範圍，從 `[8, 12, 16, None]` 改成 `[8, 12, 16, 20]`——也就是拿掉 `None`（不限深度）這個選項，改成「最深20層」當上限。20層已經是相當寬鬆的上限（原本表現最好的實驗0選到的是12層），既能保留模型學到複雜特徵組合的能力，又不會讓SHAP計算失控。這個改動不影響實驗0（單年標籤）已經記錄下來的官方數字，因為那次本來就沒選到`None`這個選項。

---

## 實驗 2：兩年標籤，樹深度上限20層（✅ 已完整跑完並核實）

- **狀態**：✅ **完整跑完**。原本第一次執行時（2026-09-22 10:12開始）跑了2小時20分鐘後，在最耗時的「逐筆SHAP匯出」步驟中途被手動中止（`kill -9`，因使用者要讓電腦睡眠），但模型訓練、CV比較、消融實驗、development holdout評估在中止前已經跑完並存檔。後續用repo內建的續跑工具 `ml/finalize_run.py`（載入已存檔的`model_final.pkl`/`explainer.pkl`，跳過重新搜尋模型，只補算全量SHAP並產出正式報告）於2026-09-23補完剩下步驟，**兩階段的所有數字完全一致**，且最終`run_manifest.json`裡`reload_prediction_match: true`、`resumed_postprocessing: true`，代表這是一個通過內建驗證、正式完整的run
- **執行時間**：第一階段 2026-09-22 10:12–12:32（模型訓練+CV+消融，2小時20分後中止）；第二階段（續跑補完SHAP匯出+報告） 2026-09-22深夜–2026-09-23 04:23完成，此階段單獨耗時約3小時40分鐘（純粹是對10,393筆development holdout逐筆算SHAP值，沒有重跑模型搜尋）
- **輸入資料**：`ml/features/intersection_features_ml_2yr.csv`（兩年標籤，31,179列，與實驗1相同）
- **程式版本**：`train_models.py` 修正後版本（`max_depth` 搜尋範圍改為 `[8, 12, 16, 20]`）+ `ml/finalize_run.py`（續跑，repo原本就有的工具，官方單年版本`run_20260726_235652`當初也是用同一支工具續跑完成的）
- **run 目錄**：`ml/artifacts/run_2yr_label_span_depth_capped_20260922_101254/`（完整，含`ml_report.md`、`run_manifest.json`、`intersection_risk_predictions.csv`、`top_50_high_risk_intersections.csv`）
- **⚠️ 效能提醒（供之後排時間參考）**：深度上限從12層改成20層後，雖然不再像實驗1那樣卡到6小時以上，但對約1萬筆development holdout逐筆算SHAP仍需要**3小時40分鐘左右**，遠比單年標籤官方版（12層，全流程含SHAP只需1小時43分）慢。如果之後還要做更多次兩年/三年標籤的完整訓練，建議提早開始、預留一個晚上的時間，不要臨時想跑完就去睡覺。

### 第一階段（中止前）完整跑完的部分（已存檔、已核實）
✅ 4個模型的CV比較（`model_comparison.csv`）
✅ 消融實驗（`ablation_results.csv`）
✅ 3個seed的穩定度分析（`stability_summary.csv`）
✅ **113年development holdout完整評估**（`final_test_metrics.csv`）——這是最重要的最終驗證數字，已經產出
✅ 全域SHAP特徵重要性（抽樣1000筆算的，`feature_importance_shap.csv`）
✅ 模型與SHAP explainer本體（`model_final.pkl`、`explainer.pkl`），且**重新讀取驗證通過**（程式碼裡有一段會把存檔的模型讀回來、跟訓練時的預測比對是否一致，這關過了才會繼續往下跑；沒過會直接報錯讓程式中斷，而它沒有中斷，所以這個模型是可信的）

### 第二階段（用`finalize_run.py`續跑）補完的部分（2026-09-23完成，已核實）
✅ 對development holdout全部10,393筆路口逐一算SHAP值，輸出`intersection_risk_predictions.csv`（含raw/policy預測結果、SHAP top factors、座標）
✅ `top_50_high_risk_intersections.csv`（前50高風險路口清單）
✅ 自動產生的`ml_report.md`正式報告、`run_manifest.json`、`runtime_versions.json`、`feature_columns.json`、`model_metadata.json`、`shap_values_final_test_class_3.npz`
✅ 續跑過程中再次通過重新讀取驗證（`reload_prediction_match: true`），且`ml_report.md`裡的所有數字跟第一階段中止前記錄的數字**逐項核對完全一致**，沒有落差

### 模型比較結果（4個模型的CV，只有1個fold——見下方紅旗提醒）
| 模型 | 不平衡處理策略 | CV Macro F1 | CV極高風險Recall | 3個seed平均Macro F1 | 3個seed標準差 | 有沒有選中部署 |
|---|---|---|---|---|---|---|
| **Extra Trees** | none | **0.6228** | 0.7202 | 0.6265 | 0.0034 | ✅ 是 |
| Random Forest | none | 0.6042 | 0.7411 | 0.6047 | 0.0010 | 否 |
| XGBoost | none | 0.5790 | 0.7696 | 0.5784 | 0.0008 | 否 |
| Logistic Regression | none | 0.5722 | 0.7017 | （未跑穩定度，非樹模型不受深度影響） | — | 否 |

最終部署模型：**Extra Trees**，參數 `max_depth=20, max_features=0.8, min_samples_leaf=1, n_estimators=700`，不平衡處理策略`none`（這次資料本身類別已經比單年平衡很多，程式判斷不需要額外加權）。

### 🚩 重要紅旗：這次的CV分數統計穩健度比實驗0差，需要謹慎解讀

**問題**：查 `fold_metrics_extra_trees.csv` 發現，這次CV只有**1個fold**（`fit_111_validate_112`：用111年當訓練窗，驗證112年），而實驗0（單年標籤）有**2個fold**可以互相驗證。這是《多年標籤變更說明.md》文件裡早就提到、但容易被忽略的限制（該文件7.3節：「CV折數變少（2→1），統計穩健度略降」）。

**這代表什麼**：實驗0的0.5061，是兩次獨立驗證的平均；實驗2的0.6228，只來自**單一一次**訓練/驗證切分的結果，樣本代表性比較弱，比較容易因為那一次切分剛好的資料分布而偏高或偏低，不能直接說「兩年標籤讓Macro F1從0.51進步到0.62」這麼簡單。

**具體證據支持這個疑慮**：消融實驗裡，`road_geometry_only`（只用道路等級、車道數、路段長度、岔路數、是否號誌這5個**純靜態**特徵，完全不含歷史事故資料）的CV Macro F1高達**0.6878**，甚至比用全部29個特徵的0.6228還高！這在邏輯上很奇怪——實驗0（單年標籤）裡，`road_geometry_only`是表現最差的組合（僅0.4229），兩次結果方向完全相反。靜態道路特徵不太可能比歷史事故資料更能預測風險，這種反常結果通常代表：在只有1個fold的情況下，某些特徵組合剛好跟這一次驗證窗口的資料分布對得上，屬於統計雜訊造成的巧合，而不是真的「路口幾何比事故歷史更重要」這種有意義的發現。

**結論**：實驗2的CV Macro F1（0.6228）本身可信度有疑慮，需要更多fold（例如改用三年標籤、或用不同的時間切分方式）才能確認是否為真實改善，不能直接拿去跟實驗0的0.5061比較並宣稱「兩年標籤讓CV進步了0.12」。

### Development holdout完整結果（這部分較可信，因為是獨立於CV折數問題的最終驗證）
- **四分類Macro F1**：0.5602（相較實驗0的0.5116，有進步，且這個數字不受上面「CV只有1 fold」的問題影響，是用固定模型對113年真實資料算出來的）
- **Balanced accuracy**：0.5569
- **class 1（中風險）Recall**：**0.4247**（相較實驗0的0.1589，**大幅改善**，這正是兩年標籤方案原本要解決的問題）
- **class 2（高風險）Recall**：0.5028
- **class 3（極高風險）Recall**：0.5926（相較實驗0的0.6402，略降）
- **class 3（極高風險）Precision**：0.7428
- **高+極高合併Recall**：0.8087
- **獨立extreme alert Recall**：0.6228，**Precision**：0.7517，門檻值：0.4270

**與實驗0對照**：Macro F1從0.5116進步到0.5602（+0.0486），中風險Recall從0.1589大幅進步到0.4247（+0.2658），這兩項改善方向跟《多年標籤變更說明.md》聲稱的一致（該文件說holdout Macro F1約0.52→0.57，這裡實測0.5116→0.5602，數量級吻合）；但極高風險Recall從0.6402略降到0.5926，是一個需要在報告裡誠實揭露的取捨（trade-off），不是純粹的進步。

### 全域SHAP特徵重要性前5名（抽樣1000筆，class 3極高風險）
1. 前一年度風險等級（`hist_recent_risk_level`）：0.1972
2. 逐年事故數平均（`hist_acc_mean_per_year`）：0.1053
3. 歷史年均事故率（`hist_acc_rate_per_year`）：0.0972
4. 近期加權事故數（`hist_weighted_recent_acc_count`）：0.0820
5. 道路等級（`road_class_rank`）：0.0587

### 後續待辦
- [x] ~~補齊完整的正式artifacts~~ 已完成（2026-09-23，用`ml/finalize_run.py`續跑補完，見上）
- [ ] 建議之後再做一次「三年標籤」或其他能增加CV fold數的版本，交叉驗證這次的0.6228是否穩定，而不是只看這一次的單一fold結果——**這是目前最需要優先處理的存疑點**，因為`road_geometry_only`反常勝出的紅旗還沒解除
- [x] `model_final.pkl`、`explainer.pkl`已通過兩次重新讀取驗證（中止前一次、續跑完成後一次），是完整可信的正式模型檔案，可以拿來做前後端串接或Demo

---

## 待辦：官方報告用數字

- [x] ~~實驗2完成後，把完整數字填入本檔案~~ 已完成——實驗2雖中途中止，但development holdout與CV數字皆已核實填入（見上）
- [x] ~~對照實驗0與實驗2的數字~~ 已對照：development holdout Macro F1由0.5116進步到0.5602、中風險Recall由0.1589大幅進步到0.4247，方向與《多年標籤變更說明.md》聲稱一致；但CV分數（0.6228）因為只有1個fold、且消融實驗出現`road_geometry_only`反常勝出的紅旗，可信度有疑慮，**不建議直接引用CV數字**，holdout數字相對可信
- [ ] 決定是否要重新完整跑一次（不中斷），把`intersection_risk_predictions.csv`、正式`ml_report.md`、`run_manifest.json`補齊
- [ ] 考慮做「三年標籤」版本增加CV fold數，驗證這次CV分數異常（road_geometry_only反常勝出）是否為單一fold的統計雜訊
- [ ] 若最終決定採用兩年標籤方案，更新畢業專題報告正式數字時，務必同時寫清楚：(1) CV分數統計穩健度較弱這個限制 (2) 極高風險Recall略降這個取捨 (3) 語意由「預測下一年風險」變成「預測未來兩年風險」

---

## 附註：2026-10-15 資料夾重整

- 移除重複的外層（原 `畢專資料處理/moto-risk-platform/`），專案內容提到 repo 根目錄；構想書與文件收進 `docs/`
- `ml/artifacts` 根目錄原本散落的 39 個舊檔（更早一版的輸出）與 `artifacts_legacy_backup_20260726_234219` 一併移到 `ml/legacy/` 隔離保存，**未刪除**。`ml/artifacts/` 現在只有 `latest_run.json` 與各 `run_*` 資料夾
- ⚠️ 副作用：`train_models.py` / `finalize_run.py` 產生報告時，「舊版與新版」段落是讀取 `ml/artifacts/` 根目錄的舊檔當比較基準。舊檔已移走，**之後新產生的報告該段會顯示「無可用舊版 artifacts」**。已產生的報告（實驗0、實驗2）內容不受影響
- 虛擬環境 `.venv/` 隨專案提升一層，內部寫死的絕對路徑已修正並驗證可用
- 2026-10-15：新增各實驗的「單一模型檔」與四模型對照表（含落選模型的 holdout 新數字），見 `ml/experiments/README.md`。實驗2 全數逐位核對一致；實驗0 為近似重現（差距 ≤0.003，原因未查明）。
