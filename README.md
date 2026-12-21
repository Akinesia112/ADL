# 多模態模型的選擇性神經元損傷

我們在 Qwen2.5-Omni-7B 的語言主幹（Thinker）裡關掉一小群 MLP gate 神經元，看能不能只弄壞一種能力，其他能力不受影響。靈感來自腦傷病人的選擇性缺損。

全部共 28 層 × 18,944 = 530,432 個神經元。影像和聲音編碼器都沒有動。

## 目前的結果

找到三組神經元。它們只在模型讀圖片、影片或聲音的 token 上關掉時，只傷自己的目標能力。

| 組 | 目標能力 | 關掉的數量 | 目標題的變化（測試集） | 其他八題 |
|---|---|---|---|---|
| A | 場景辨識 | 5%（26,522 個） | −6.4 點 [−9.4, −3.8] | 都在 ±1.5 點以內 |
| B | 從臉讀情緒 | 5%（26,522 個） | −20.8 點 [−23.8, −18.1] | 都在 ±2.2 點以內 |
| C | 從聲音讀情緒 | 1%（5,304 個） | −13.9 點 [−17.2, −10.6] | 都在 ±3.1 點以內 |

- 變化是「比隨機關掉同樣多神經元」多出的點數，負值代表變差。
- B 和 C 在 24 位新演員（RAVDESS）上也成立。B 1% 也一樣。
- 臉和聲音一起給時，關 B 後聲音沒有補上。只在影片那段關 B、聲音完好時也一樣（T29），所以是壞掉的臉壓過了聲音。
- C 的 1% 是次要結果，預先登記的主要結果是 5%，沒有通過。
- 挑神經元時的排除門檻從 10% 換成 5% 或 20%，B 仍然通過。C 換成 20% 通過，換成 5% 沒有通過（T27b）。
- 整段輸入都關時，只有 A 仍然通過（T27a）。B 換一種排除方式後，2% 的新遮罩也通過（T28，看過 T27a 才設計）。
- 在一般影音測驗 Daily-Omni 上，三組和隨機遮罩相差都在 1 點以內，沒有整體變笨（T27c）。後來補跑的 B 1% 也一樣。
- 要關多少：B 從 0.1% 起都通過，C 是 0.25% 到 2%，A 是 5% 到 20%（T27d）。
- 跨臉、聲音、文字的「情緒判斷」神經元還沒找到。候選 E 的效果大多是讓模型偏向回答「中性」（T26）。

**正負號要注意。** `docs/results-report.md` 和 `results/runs/*report*` 裡的 G 是正值代表變差。網頁、簡報和這份 README 把下降寫成負值。

## 查實驗數據

有兩個 Excel，下載後打開：

- **看正確率**：[`results/tables/ADL_正確率表.xlsx`](results/tables/ADL_正確率表.xlsx)。16 張小表，橫列是題目，直欄是關掉的條件，格子是正確率和原模型的差（負值代表變差）。從「目錄」點進去。
- **查細節**：[`results/tables/ADL_實驗總表.xlsx`](results/tables/ADL_實驗總表.xlsx)。全部結果，包括區間、AUROC、驗證集和檢查用的重跑，用篩選找。工作表如下：

| 工作表 | 一列是什麼 | 對應的 CSV |
|---|---|---|
| 總表 | 一個條件（哪組神經元 × 關多少 × 哪次實驗），各題的 G 並排，附判準、負責人和資料夾連結 | `conditions.csv` |
| 逐格明細 | 一個條件的一題：題數、正確率、G 和 95% 區間、AUROC、答中性比例 | `cells.csv` |
| 原始結果 | 一次評測的一題：正確率、顯卡、資料夾 | `runs.csv` |
| 文字與共用神經元 | T22 到 T26 的統計 | `text_and_shared.csv` |
| 實驗索引 | T0 到 T28 各問什麼、結論、負責人、重跑指令 | `experiments.csv` |
| 欄位說明 | 名詞、正負號、判準 | |

- 總表的 G 統一成**正值代表變差**，和 `docs/results-report.md` 相同，和這份 README 相反。
- 「可引用」是「否」的列，是檢查用的重跑、試跑或舊資料，同一條件另有正式紀錄。
- 數字都由程式從逐題結果重算。**不要直接改 Excel**，重跑會蓋掉。
- 加新實驗：在 `adl/results_table.py` 的 `RULES` 加一行，在 `results/tables/experiments.csv` 加一列，再執行下面的指令（不用 GPU，約 1 到 2 分鐘，需要 numpy、scipy、openpyxl）。沒有登記的結果資料夾會讓程式停下來並提示。

```bash
python -m adl.results_table     # 實驗總表和 CSV
python -m adl.accuracy_tables   # 正確率表，從上面的 CSV 產生。新條件要在 TABLES 加一欄
```

## 第一次接手，照這個順序看

1. `doc/handoff/handoff.pdf`：44 頁交接簡報，講稿在 `doc/handoff/講稿.md`。
2. `docs/site/local.html`：用瀏覽器直接開，有可播放的示範和所有結果圖表。
3. `docs/results-report.md`：全部結果和結論。
4. `docs/test-plan.md`：T0 到 T28 每個實驗事先寫下的預測和判準。
5. `docs/research-positioning.md`：臨床病例、前人研究、論文定位。

簡報和講稿有一處已經過時：它們說遮罩檔不在 git 裡。現在遮罩都在 `results/runs/masks/`。

## 資料夾

| 位置 | 內容 |
|---|---|
| `adl/` | 實驗程式。先看 `tasks.py`（題目）、`attribute.py`（算歸因分數）、`select.py`（挑神經元）、`lesion.py`（關神經元）、`evaluate.py`（評測） |
| `scripts/` | 安裝環境、下載資料和啟動各實驗的腳本 |
| `results/runs/` | 每次評測的逐題預測（`.jsonl`）和摘要（`.summary.json`），以及各實驗的報表 |
| `results/runs/masks/` | 每一組神經元的遮罩、隨機對照和挑選用的分數 |
| `results/runs/t11/attr/` | 七個任務歸因分數的題目清單。分數本身從 Release 下載，見下面「重新挑神經元」 |
| `docs/` | 測試計畫、結果報告、研究定位、結果網頁 |
| `doc/handoff/` | 交接簡報和產生它的腳本 |
| `doc/codex/` | T22 到 T25 的分析（AUROC、文字情緒題、E 和 D1 的挑選） |
| `external/VWFA-Localization/` | Git 子模組，方法的原始出處 |

## 遮罩檔怎麼讀

每個遮罩是 28 × 18,944 的真假值陣列，`True` 代表要關掉的神經元。

```python
import numpy as np
mask = np.load("results/runs/masks/B_media_excl/target_5.npy")
print(mask.shape, mask.sum())   # (28, 18944) 26522
```

| 檔名 | 意思 |
|---|---|
| `target_5.npy` | 目標神經元，5%。比例有 0.1、0.25、0.5、1、2、5、10。A、B、C 三組另有 0.01、20、50 |
| `random_5_s0.npy` | 每層數量相同的隨機對照，`s0` 到 `s2` 共三組 |
| `score.npy`、`t.npy` | 挑選時用的分數，每個神經元一個數字 |
| `masks.json` | 這組遮罩是怎麼產生的，以及每層挑了幾個 |

通過判準的三組：

- A：`results/runs/masks/A_media_spec/target_5.npy`
- B：`results/runs/masks/B_media_excl/target_5.npy`
- C：`results/runs/masks/C_media_excl2/target_1.npy`

`results/runs/masks/shared/` 是 T26 用的 E 和 D1。

## 不用 GPU 就能做的事

只需要 Python 和 NumPy，從 repo 根目錄執行。

```bash
python -m adl.report results/runs/baseline            # 原模型各題的正確率
python -m adl.t11_report results/runs test B16         # B 的測試集結果和判定
python -m adl.t26_report results/runs/t26              # T26 的結果
```

`adl/t11_report.py` 的 `STUDIES` 表列出所有實驗代號（例如 `B16`、`C19`、`R20`）。

## 重新挑神經元

挑神經元要用逐題的歸因分數。七個任務各一個檔案，共 10.5 GB，放在 GitHub Release `attr-t11`，不在 git 裡。每個檔案的形狀是（題數, 3, 28, 18944），第二維是媒體之前、媒體 token 上、媒體之後。

先下載到對應的資料夾。題目清單（`meta.json`）已經在 git 裡。

```bash
for t in face_emotion voice_emotion scene object voice_sex voice_age voice_age_answers; do
  gh release download attr-t11 -R Akinesia112/ADL -p "$t.loc.attr.npy" \
    -O results/runs/t11/attr/$t.loc/attr.npy
done
```

只做 B 的話，下載 `face_emotion` 和 `voice_emotion` 兩個就夠（各 1.9 GB）。

```bash
A=results/runs/t11/attr
# B：只看影片 token，排除對聽聲情緒最重要的前 10%
python -m adl.select attr --group media --attr $A/face_emotion.loc \
  --exclude $A/voice_emotion.loc --exclude-top 0.1 --out my_masks/B_media_excl
```

- 這個指令不需要 GPU，但要先裝好專案的 Python 環境，因為它會載入影片處理的套件。
- 把 `--exclude-top` 改成 0.05 或 0.2，就是「換排除門檻」的實驗（T27b）。
- A 和 C 的指令在 `scripts/run_t14.sh` 的 `masks_A` 和 `masks_C18`。

## 跑評測（需要 GPU）

先設定資料根目錄。所有腳本和 Python 指令都讀 `ADL_ROOT` 這個環境變數，它底下放 `data/`、`runs/`、`hf/` 和 `venv/`。沒設定時會直接停下來並提示。環境安裝和資料下載的步驟在 `AGENTS.md` 的 Development Commands。

```bash
export ADL_ROOT=<你的資料根目錄>
# 關掉 B 的 5%，只在影片 token 上關，測看臉情緒
python -m adl.evaluate \
  --tasks face_emotion --split test --where media \
  --masks results/runs/masks/B_media_excl/target_5.npy \
  --tag my_B_media_excl_5
```

- 一個工作大約用 17 到 21 GB 顯存。短影片每題約 1 秒，聲音約 0.3 秒。
- 上面的範例沒有固定每類的題數。要完整重現某個實驗（固定抽樣加三組隨機對照），用 `scripts/run_t14.sh`，各步驟的說明在檔案開頭。
- 評測可以續跑，已經做過的題目會跳過。所以**改了設定一定要換新的 `--tag`**，不然會混到舊結果。

## 哪些東西在哪裡

| 東西 | 位置 |
|---|---|
| 程式、文件、簡報 | git |
| 逐題預測和摘要 | git，`results/runs/` |
| 全部實驗的總表（Excel 和 CSV） | git，`results/tables/` |
| 遮罩和挑選用的分數 | git，`results/runs/masks/` |
| 逐題的歸因分數（七個檔案，共 10.5 GB） | GitHub Release `attr-t11` |
| 資料集、模型權重 | 不在 repo，用 `scripts/` 裡的腳本下載 |

## 還沒做、可以接手的實驗

依對論文的重要性排序。劃掉的四項已經在 T27 做完。

| 實驗 | 回答的問題 | 需要什麼 |
|---|---|---|
| ~~排除門檻改成 5%、20%~~ | 已做（T27b）：B 在 5%、10%、20% 都通過；C 1% 在 10%、20% 通過，5% 卡在 voice_age | `scripts/run_t27b.sh`，報告 `python -m adl.t27b_report results/runs` |
| ~~遮罩大小掃 0.1% 到 10%~~ | 已做（T27d，0.01% 到 50%）：B 從 0.1% 起都通過；C 在 0.25% 到 2% 通過；A 在 5% 到 20% 通過 | `docs/size-sweep.md`，報告 `python -m adl.size_sweep_report results/runs` |
| ~~整段輸入都關掉~~ | 已做（T27a）：只有 A 仍通過。B 改用三段分開排除的新遮罩後通過（T28） | 報告 `python -m adl.t11_report results/runs test T27a`（或 `T28`） |
| ~~影音綜合測驗（Daily-Omni）~~ | 已做（T27c）：三組都沒有整體變笨 | `scripts/run_t27c.sh`，報告 `python -m adl.t27c_report results/runs` |
| 加「近的」對照題 | 傷的是讀情緒還是讀臉、聽聲音 | 在 `adl/tasks.py` 加同一種輸入、不是滿分的題目 |
| 用平均值取代歸零 | 歸零是否讓模型進入沒見過的狀態 | 改 `adl/lesion.py` |
| 第二個模型 | 是不是這個模型的特例 | 最花時間，也最重要 |
| 關掉 B 後提示「注意看眼睛和嘴巴」 | 對應病人 SM 的案例 | 只改提示詞 |

## 已知的侷限

- **選擇性有一部分是挑出來的。** B 排除了對聽聲重要的神經元，C 排除了四項。27 格裡扣掉目標題、原本滿分的題和被排除的題，只剩 11 格；和目標題用同一種輸入的只有 1 格（B 的看臉年齡）。
- **B、C 的原遮罩只在讀媒體的 token 上關掉時成立。** 整段都關時只有 A 通過（T27a）。B 的新遮罩 2% 通過（T28），但它是看過 T27a 的測試集結果才設計的。
- **只有一個模型**，情緒資料都是演員演出的，題型都是選擇題。
- **原模型的情緒題不強。** 看臉 37.7%，聽聲 42.3%，機率水準是 16.7%。
- **和病人只有文字上的對照**，而且有不像的地方：關掉 B 後，開心的臉全部答錯。

細節和出處都在 `docs/results-report.md` 的「限制與還沒做的事」。
