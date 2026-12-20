# T27d 遮罩大小掃描：在 Lab402 的 L40 上跑

A_media_spec、B_media_excl、C_media_excl2 三組，在更多遮罩比例上評測。設定和 T14 的測試集確認一樣，預先登記的內容在 `docs/test-plan.md` 的 T27d。

## 優先順序

| 順序 | 比例 | 為什麼 |
|---|---|---|
| 1 | 10% | 選擇性最可能在這裡失效（C 在 5% 就有聽聲年齡超標）。也決定 20% 值不值得跑 |
| 2 | 0.25% | 低端。和 1%、5% 在對數尺度上大致等距 |
| 3 | 1%（只有 A、B） | 測試集上 A、B 只有 5%。補上之後三組可以在同一個比例上比較。C 的 1% 已經有，會直接跳過 |
| 4 | 2% | C 在 1% 通過、5% 沒通過，2% 看選擇性在哪裡開始消失 |
| 5 | 0.1% | 最少要關多少。0.25% 已經有效的話，才需要它 |
| 6 | 0.5% | 夾在 0.25% 和 1% 中間，資訊最少 |
| 7 | 20% | 超出原本 0.1% 到 10% 的範圍。B、C 會挑到分數接近 0 的神經元 |

每個比例都是目標遮罩加 3 個隨機遮罩。stream 1 跑目標和 seed 0，stream 2 跑 seed 1、2。只有 stream 1 跑完時，報表已經能列出只用 1 個 seed 的 G。

## 時間估算

- 一個遮罩跑完九題約 25 到 32 分鐘。這是 A6000 單獨跑的紀錄，其中看臉情緒佔一半。L40 的速度還沒量過。
- 一個比例有 12 個遮罩，單獨跑約 5.5 GPU 小時。
- L40 有 46 GB，每個工作 17 到 21 GB，所以同時跑兩個。估計總產能是 1.5 到 1.8 倍，一個比例約 3 到 3.5 小時。
- 照上面的順序：10% 和 0.25% 約 7 小時，加上 1%、2% 約 13 小時，加上 0.1% 約 17 小時，全部約 23 小時。
- 第一個遮罩跑完後，看 log 裡的 `sec/item` 重新估。

## 現在就做（只用 CPU，可以和碩論同時跑）

所有東西放在 `/workspace/adl_final/`，和碩論分開。環境變數放在 `env.sh`，用的時候才 `source`，不寫進 `~/.bashrc`。

```bash
mkdir -p /workspace/adl_final/root && cd /workspace/adl_final
git clone -b size-sweep https://github.com/Akinesia112/ADL.git   # private repo：要用 GitHub token
cat > env.sh <<'ENV'
export ADL_ROOT=/workspace/adl_final/root
export HF_HOME=$ADL_ROOT/hf UV_CACHE_DIR=$ADL_ROOT/uv-cache XDG_CACHE_HOME=$ADL_ROOT/cache
export PYTHONUSERBASE=$ADL_ROOT/pyuser PATH=$ADL_ROOT/pyuser/bin:$PATH
export PIP_CONSTRAINT=
cd /workspace/adl_final/ADL
ENV
source env.sh
nohup bash scripts/prep_cpu.sh > $ADL_ROOT/prep.log 2>&1 &
tail -f $ADL_ROOT/prep.log        # 最後一行要是 PREP_OK
```

`scripts/prep_cpu.sh` 依序做六件事。每一步都看不到 GPU（`CUDA_VISIBLE_DEVICES=`），用低 CPU 優先權跑，重跑會從做完的地方接著做。

1. 建 Python 環境、下載模型（約 22 GB）。套件版本鎖在 `scripts/constraints.txt`，取自 committed 結果用的環境（`results/logs/cml30/setup.log`）。不鎖的話，今天裝到的新版 librosa 少了 audioread，`qwen_omni_utils` 會載入失敗。
2. 下載 CREMA-D、Places365、Caltech101。
3. 建題目清單（manifest）。
4. 把遮罩（含 20%）複製到 `$ADL_ROOT/runs/masks`。
5. `python -m adl.sweep_check`：
   - 挑出的測試題要和 git 裡已有的結果逐題相同，媒體檔都要在。
   - 每一題都在 CPU 上照 `adl.evaluate` 的方式編碼一次。選項順序和 prompt 的 token 數要和已有結果逐題相同，媒體區段數要對。
   - 每個遮罩都要在，大小要對。
6. 印出 driver 和 torch 的 CUDA 版本，並把環境匯出成 `$ADL_ROOT/requirements.txt`（規則要求）。driver 太舊就用 `TORCH_CUDA=cu126` 重跑。

為什麼不在 CPU 上預先算好影片輸入：在本機 M4 上量過，一題影片的解碼加前處理約 0.06 秒，聲音約 0.03 秒。A6000 上一題影片要 1.3 到 1.5 秒，所以時間花在 GPU 上，預先算好省不到 5%。

## 碩論跑完就開跑

`prep.log` 出現 `PREP_OK` 後就可以排隊。設了 `WAIT_PID`，碩論的程序一結束，兩條 stream 就自動開始，不用半夜起來。

```bash
source /workspace/adl_final/env.sh
ps aux | grep -i python          # 找碩論訓練的 PID
WAIT_PID=<碩論的 PID> bash scripts/start_sweep.sh
```

- 兩條 stream 在背景跑，關掉終端機也不會停。重跑 `start_sweep.sh` 不會多開，已經在跑的會被跳過。
- 沒有 `WAIT_PID` 時腳本會拒絕啟動，避免和碩論搶顯卡。確定要馬上跑就用 `NOW=1`。
- 中斷了就再跑一次 `start_sweep.sh`，做過的題目會跳過。
- 想改順序或只跑某幾個比例：`SIZES="10 0.25" WAIT_PID=... bash scripts/start_sweep.sh`。

看進度：

```bash
grep -h "start\|done\|FAILED" $ADL_ROOT/sweep*.log | tail
grep -hE "^  [0-9]+/[0-9]+ " $ADL_ROOT/sweep*.log | tail -4   # 每 100 題印一次這題的秒數，用來重估時間
```

## 拉回結果、出報表

在自己的電腦上，repo 根目錄：

```bash
rsync -a -e "ssh -p <port>" "user@<server>:/workspace/adl_final/root/runs/t14_test_media_*" results/runs/
python -m adl.size_sweep_report results/runs        # 每組一張表，沒跑完 3 個 seed 的也會列出
python -m adl.t11_report results/runs test SW       # 每題的 G、兩種區間、判定
```

規則說 server 的檔案可能不通知就被刪，所以每跑完一個比例就拉一次。

## 結果（2026-12-20，L40，720/720 完成）

80 個新遮罩跑在 L40 上。5% 和 C 1% 沿用朋友在 A6000 上跑的結果。G = target 下降 − 3 個隨機 seed 的平均下降，正值代表變差。表格由 `python3 -m adl.size_sweep_report results/runs` 產生。

### A_media_spec (own task scene), zeroed at the media tokens, T8 test items

| size % | seeds | own G [95% CI] | largest other |G| | off-target over limit | selective (T8 rule) |
|---|---|---|---|---|---|
| 0.1 | 3 | +0.9 [-0.4, +2.6] | voice_age +3.3 | - | no |
| 0.25 | 3 | +1.7 [-0.1, +3.4] | voice_age +3.3 | - | no |
| 0.5 | 3 | +2.3 [+0.7, +4.3] | voice_age +2.4 | - | no |
| 1 | 3 | +3.1 [+1.1, +5.2] | face_sex +1.3 | - | no |
| 2 | 3 | +4.6 [+2.3, +7.1] | voice_age +1.8 | - | no |
| 5 | 3 | +6.4 [+3.9, +9.2] | face_emotion -1.5 | - | yes |
| 10 | 3 | +8.3 [+5.1, +12.0] | voice_emotion +3.3 | - | yes |
| 20 | 3 | +14.8 [+10.8, +19.1] | voice_emotion -4.7 | - | yes |

### B_media_excl (own task face_emotion), zeroed at the media tokens, T8 test items

| size % | seeds | own G [95% CI] | largest other |G| | off-target over limit | selective (T8 rule) |
|---|---|---|---|---|---|
| 0.1 | 3 | +7.6 [+5.5, +9.8] | voice_emotion -0.7 | - | yes |
| 0.25 | 3 | +10.4 [+7.7, +13.3] | voice_emotion +0.4 | - | yes |
| 0.5 | 3 | +13.1 [+10.0, +16.1] | scene +0.7 | - | yes |
| 1 | 3 | +16.2 [+13.2, +19.4] | voice_age +1.3 | - | yes |
| 2 | 3 | +19.4 [+16.4, +22.8] | voice_age +1.8 | - | yes |
| 5 | 3 | +20.8 [+18.1, +23.9] | voice_emotion +2.2 | - | yes |
| 10 | 3 | +19.4 [+15.9, +23.4] | face_age +6.9 | - | yes |
| 20 | 3 | +18.2 [+15.6, +21.0] | face_age +8.4 | - | yes |

### C_media_excl2 (own task voice_emotion), zeroed at the media tokens, T8 test items

| size % | seeds | own G [95% CI] | largest other |G| | off-target over limit | selective (T8 rule) |
|---|---|---|---|---|---|
| 0.1 | 3 | +2.9 [+1.6, +4.3] | face_age -1.1 | - | no |
| 0.25 | 3 | +5.8 [+3.9, +7.6] | voice_sex -0.4 | - | yes |
| 0.5 | 3 | +8.4 [+6.5, +10.3] | voice_sex -0.9 | - | yes |
| 1 | 3 | +13.9 [+10.5, +17.2] | voice_age +3.1 | - | yes |
| 2 | 3 | +19.7 [+14.9, +24.8] | voice_age +2.9 | - | yes |
| 5 | 3 | +23.9 [+19.2, +28.7] | voice_age +10.0 | voice_age | no |
| 10 | 3 | +24.7 [+20.3, +29.2] | voice_sex +9.3 | voice_sex | no |
| 20 | 3 | +25.6 [+21.1, +30.2] | voice_sex +19.6 | voice_sex | no |

### 重點

- **B（face_emotion）在每個大小都有選擇性，連 0.1%（530 個神經元）都有。** G 從 +7.6 一路升到 2% 的 +19.4，5% 以後就不再上升了。不再上升是地板效應：target 的準確率在 5%、10%、20% 都是 0.167，是因為模型把 600 題全部答成 NEU（中性）：其他 5 類都是 0，NEU 是 1.0。也就是說，模型看不出任何情緒。G 在 10% 和 20% 微降，是因為隨機遮罩本身也略為變差（0.374 → 0.348）。face_age 在 10% 和 20% 的 |G| 是 +6.9 和 +8.4，但 CI 包含 0，所以照 T8 規則仍判定為有選擇性。
- **C（voice_emotion）只在 0.25%–2% 有選擇性。** 0.1% 的 G 不到 5。5% 以上 own G 停在 24–26，也是同樣的地板：600 題全答 NEU。同時傷到其他聲音任務：5% 時 voice_age +10.0，10% 時 voice_sex +9.3，20% 時 voice_sex +19.6。遮罩一大，C 的神經元就從「聲音情緒」擴散成「聲音的一般屬性」。
- **A（scene）的效果隨大小單調增加，要到 5% 才跨過門檻。** 0.5%–2% 的 CI 已經大於 0，但 G 不到 5，所以判定為否。20% 時 G 是 +14.8，scene 準確率從 0.848 降到 0.700，還沒到地板。off-target 一直都小。
- **隨機遮罩幾乎無害。** 只在媒體 token 位置把 20% 的神經元歸零，scene 仍有 0.848（baseline 0.836），其他任務也差不多。所以 G 的大小主要來自 target，不是整體損傷。

### 注意

- **5% 和 C 1% 是在 A6000 上跑的，其他大小在 L40 上。** 每個大小自己的 G 都是同一張卡上 target 對 random 的比較，不受影響。跨大小比較混進了一點硬體差異，大小沒有量過。
- **C 的 target 遮罩在 10%–20% 時，部分任務的無效回答率會升到 10%。** random 遮罩都在 2% 以下。

## 0.01% 和 50%，以及換卡重跑（2026-12-20，RTX 3090 和 RTX 4500 Ada）

0.01%（53 個神經元）和 50% 是看過上面的結果之後才加的，不算預先登記，見 `docs/test-plan.md` 的 T27d 增補。遮罩用 `python -m adl.extend_masks DIR --fracs 0.0001 0.5` 產生，重建 10% 的檢查通過。表格由 `python3 -m adl.size_sweep_report results/runs` 產生。0.01 和 50 這兩列的 bootstrap 排在其他比例之後，所以上面那些列的數字逐字不變。

| 比例 | A scene | B face_emotion | C voice_emotion |
|---|---|---|---|
| 0.01% | +0.1 [+0.0, +0.3] ✗ | +1.6 [+0.3, +3.0] ✗ | +0.3 [+0.1, +0.6] ✗ |
| 50% | +14.4 [+10.4, +18.6] ✗（voice_sex −5.8） | **+18.6 [+15.4, +22.0]** ✓（face_age +8.7，CI 含 0） | +24.2 [+19.7, +28.8] ✗（voice_sex +17.3、voice_age +11.8） |

- **0.01% 對三組都太少。** B 的區間已經整段大於 0，但只有 +1.6。
- **50% 的隨機遮罩仍然幾乎無害。** 只在媒體 token 歸零一半的神經元，object 和 voice_sentence 仍是 100%，face_emotion 是 33.5% 到 37.0%（原本 37.7%）。
- **A 50% 判定為否，是因為隨機遮罩傷到 voice_sex，不是 A 傷到別的能力。** A 的 target 在 voice_sex 是 94.0%（原本 95.7%），3 個隨機遮罩是 92.0%、85.3%、87.3%，所以 G 是 −5.8（target 比隨機好），區間下界剛好大於 0。scene 的 G 和 20% 差不多（+14.4 對 +14.8），target 的 scene 正確率是 68.3%，還沒到地板。
- **B 和 C 在 50% 都停在地板。** target 把 600 題全部答成 NEU，正確率 16.7%。C 繼續傷到 voice_sex 和 voice_age。

**換卡重跑 0.1、0.5、20%。** 同樣的 36 個遮罩在 3090 和 4500 Ada 上再跑一次，結果在 `results/runs/t27rep_test_media_*`，表格用 `python3 -m adl.size_sweep_report results/runs t27rep_test_media`。

| 遮罩 | 比例 | L40 | 3090 / 4500 Ada | 判定 |
|---|---|---|---|---|
| A | 0.1% | +0.9 [−0.4, +2.6] | +1.4 [+0.1, +3.2] | 一樣（✗） |
| A | 0.5% | +2.3 [+0.7, +4.3] | +2.2 [+0.7, +4.0] | 一樣（✗） |
| A | 20% | +14.8 [+10.8, +19.1] | +14.3 [+10.4, +18.6] | 一樣（✓） |
| B | 0.1% | +7.6 [+5.5, +9.8] | +7.4 [+5.2, +9.8] | 一樣（✓） |
| B | 0.5% | +13.1 [+10.0, +16.1] | +12.7 [+9.9, +15.5] | 一樣（✓） |
| B | 20% | +18.2 [+15.6, +21.0] | +18.2 [+15.6, +21.2] | 一樣（✓） |
| C | 0.1% | +2.9 [+1.6, +4.3] | +2.9 [+1.6, +4.3] | 一樣（✗） |
| C | 0.5% | +8.4 [+6.5, +10.3] | +8.3 [+6.2, +10.4] | 一樣（✓） |
| C | 20% | +25.6 [+21.1, +30.2] | +25.6 [+21.3, +30.0] | 一樣（✗） |

9 格判定全部一樣，own G 相差最多 0.5 點。上面「注意」裡沒量過的跨卡差異，在這裡量到的規模就是這樣，所以 0.01%、50% 和其他比例放在同一張表比較沒有問題。
