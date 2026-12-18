# 如何重算與重跑

## 只重算統計

在專案根目錄使用有 NumPy、SciPy 的 Python。以下指令讀取已保存的分數，不需要 GPU 或下載原始對話。

```bash
python -m adl.emotion_auc results/runs > /tmp/t22.json
python -m adl.probe_report doc/codex/scores > /tmp/t23_t24.json
```

T22 的 JSON 值乘過 100。新實驗的 JSON 用 0 到 1，差值保留正負號。每個目標的 `random` 列出三個隨機種子。

## 新實驗資料

- [MELD](https://aclanthology.org/P19-1050/) 使用 [官方 test CSV](https://github.com/declare-lab/MELD/tree/master/data/MELD)。去掉 surprise，將 joy 對應到 happiness。以 22 為種子，每類抽 50 句。fear 只有 50 筆，全部納入。
- [CPED](https://github.com/scutcyr/CPED) 使用官方 test CSV。13 類只取和影音相同的六類，happy 對應 happiness，不把擔憂或沮喪併入。以 23 為種子，每類抽 100 句。保留簡體原文，使用繁體選項。
- [TREC](https://huggingface.co/datasets/CogComp/trec) 使用 500 題測試集，依問題所求的答案類型做六選一。類別不平衡，正確率按題目計，AUROC 按類別平均。
- 所有文字題都不附影音。情緒題只給單句，不給劇情、角色姓名和前後文。劇中情緒可能需要語境才能讀出，因此兩個語料的分數不能單獨當成人類閱讀能力的上限。

## 從定位資料重建並執行

本次在 cml9 的 `/tmp2/rayhuang/adl/exp22` 工作。請使用相同的 Qwen2.5-Omni-7B Thinker、Python 3.10、PyTorch 2.7.1、Transformers 4.52.4。模型快照為 `ae9e1690543ffd5c0221dc27f79834d0294cba00`。在有原始 T11 歸因、B 與 C 遮罩、媒體和清單的主機，從這份程式碼的專案根目錄執行。使用新目錄避免沿用不同版的預測。

```bash
set -euo pipefail
root=/tmp2/rayhuang/adl
export HF_HOME="$root/hf" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD"
work=$(mktemp -d "$root/replay22.XXXXXX")
cd "$work"
curl -fLsS https://raw.githubusercontent.com/declare-lab/MELD/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD/test_sent_emo.csv -o test.csv
curl -fLsS https://raw.githubusercontent.com/scutcyr/CPED/1e4b81c28a123f22387e06664f37e5dc9322380f/data/CPED/test_split.csv -o cped.csv
curl -fLsS https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label -o trec.txt
sha256sum -c <<'HASH'
8d37103938f7067600839fe29d5a114a6cd1bcdafb75bec101e06464c5006888  test.csv
a4bcde678438ba1f95224d8e772e40f1f1df7c72f348796b3fafd421c2443a53  cped.csv
033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e  trec.txt
HASH
py="$root/venv/bin/python"
"$py" -m adl.shared_mask "$root/runs/t11/attr" shared
bash "$root/repo/scripts/gpu_run.sh" 20480 "$py" -u -m adl.emotion_probe "$root" scores
"$py" -m adl.probe_report scores > t23_t24.json
```

## 檔案和位置

[ranking.tsv](ranking.tsv) 依分數遞減，層和 gate 都從 0 起算。D 是前 530 列，D1 是全部 5,304 列。每個 `.jsonl` 的一行包含同一題所有條件。`order` 是編號對應的標籤，`logits` 依編號存放。`first` 是不限制選項的第一個 token 對應的標籤，其值為 null 代表沒有直接輸出合法編號，後面是否補答未知。

`span` 是左含右不含的刺激位置。文字的 `media` 指引句所佔 token，含 A 前綴及可能與最後標點合併的換行。選項不在引句內。`all` 涵蓋整段提示，包括系統指令。`post` 從刺激結束處開始，包含題目、選項及回答開頭。新實驗只算首步分數，沒有後續解碼。模型先編碼一次輸入，再把語言模型的 batch 展開，每列套一個遮罩。所有條件共用同一個選項順序。每種輸入首題另外用原本的 GateHooks 單獨推論，檢查每層都有執行，最高分選項一致且最大 logit 差小於 1。[單題檢查紀錄](forward-checks.txt)的最大絕對差為 0.25。

## T25 三模態定位

接續前述工作目錄。定位只讀 MELD train，並排除與 test 相同的句子。文字採用與 T11 相同的 `GateGrads`，每層 gate 輸出設為獨立葉節點。這種近似忽略經過後續 gate 分支的部分梯度，排名須由實際消融驗證。

```bash
curl -fLsS https://raw.githubusercontent.com/declare-lab/MELD/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD/train_sent_emo.csv -o train.csv
echo 'd2fa2d6529cf03cac2989efec05c9b27d8fd2f4c8fc5974c7ae88aa537fa02db  train.csv' | sha256sum -c
bash "$root/repo/scripts/gpu_run.sh" 20480 "$py" -u -m adl.text_attr
"$py" -m adl.shared_mask "$root/runs/t11/attr" shared text_post.npy
bash "$root/repo/scripts/gpu_run.sh" 20480 "$py" -u -m adl.emotion_probe "$root" joint --joint
"$py" -m adl.probe_report joint > t25.json
```

## 驗證結果與離線圖表

在專案根目錄執行下面兩行。第一行用另一種秩次算法核對各類 AUROC 的平均，檢查題數、分群、順序和數值。第二行把三份統計 JSON 的摘要寫進 `results.js`。用瀏覽器開啟同目錄的 `index.html`，無須啟動伺服器。

```bash
python doc/codex/verify.py
python doc/codex/build_chart.py
```

## 排除中性與偏好校正

```bash
python -m adl.nonneutral results/runs doc/codex > /tmp/five.json
python -m adl.neutral_bias results/runs > /tmp/bias.json
```

第一個指令重新計算五類分數的 AUROC。第二個指令在 CREMA-D 計算選項偏好，對 RAVDESS 重新排序。兩項均使用已存分數，不會修改模型。

決策表時間採 UTC，代表寫入紀錄的時間。有些項目是在步驟完成後補記。實驗與文件留在本機及實驗室專案空間，沒有對外發表或公開預註冊。

## 核對紀錄

- 按 Build the Lever 原則，把歸因、遮罩重建、評分和結果圖表做成可重跑的程式。
- 按 Explain the Number 原則，同時報告正確率、中性率、排序能力和格式異常，另估計固定類別偏好能解釋多少變化。
- 按 Prove It Works 原則，實跑兩批各 3,084 筆，核對兩批的輸入位置與選項。12 項計分任務共驗證 216 組任務與條件。每批另有 120 題抄選和 4 句示範。
- 同系列 Codex 審查另以正負樣本直接配對核對 E 的 12 項 AUROC。已將場景、年齡和中文區間的限制補進報告。本環境沒有其他供應商的審查模型。
