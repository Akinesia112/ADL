# T27 遮罩大小掃描：在 Lab402 的 L40 上跑

A_media_spec、B_media_excl、C_media_excl2 三組，在更多遮罩比例上評測。設定和 T14 的測試集確認一樣，預先登記的內容在 `docs/test-plan.md` 的 T27。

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
