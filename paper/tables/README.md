# Generated tables and values

This file is maintained by hand. `paper/scripts/make_tables.py` writes the tables and their provenance
files, not this file; `make_tab_conflict.py` and `make_tab_order.py` write one table each.

Each `tab_*.tex` is a bare `tabular`; the caption and the `table`/`table*` wrapper are in `sections/`.
Each `tab_*.prov.csv` has one line per printed cell: `table, row, column, printed, values, source, line,
note`. Lines are 1-based file lines of `results/tables/cells.csv` (header = line 1) or of
`results/tables/text_and_shared.csv` (`T&S`); for `tab_app_conflict` and `tab_app_order` they are JSON paths
in `results/runs/t30_report.json`. Δ = target − mean of three layer-matched random masks, in
points (`adlpaper.delta()`); negative = the lesion hurts more. Own-task rule: Δ ≤ −5 and the interval
excludes 0. Off-target limit: |Δ| ≤ 5 or the interval contains 0. Selective = own-task rule and every other
task within the limit. Intervals: 95%, 2,000 bootstrap resamples. Cells print `Δ [95% CI]` unless stated.

## Tables

### tab_main.tex
Tab. 1, `tab:main`, Sec. 5.1 (`table*`). Function `tab_main()`.
Rows: Intact (accuracy %), `\LAs{5}`, `\LBs{1}`, `\LCs{1}`, and a last row with n items (resampling units).
Columns: the nine tasks, then Sel. Lesion cells: accuracy % (Δ).
Symbols: bold = own task, with its interval below; grey text (`\ceil`) = intact accuracy ≥ 99.5% (Object,
Face sex, Sentence); shaded cell (`\excl`) = task whose attribution was used to select the lesion, read
from `results/runs/masks/*/masks.json` (Scene: Object; Face: Voice emo.; Voice: Face emo., Voice sex, Voice
age, plus `voice_age_answers`, which has no column); ✓ = selective.
Sources: T15 `A_media_spec` 5% lines 271–279; T27d `B_media_excl` 1% 659–667; T18 `C_media_excl2` 1% 334–342.

### tab_localizer.tex
Tab. 2, `tab:localizer`, Sec. 5.2. Functions `tab_localizer()`, `ladder_rows()`.
Rows, in three groups:
- *Baselines, zeroed at all positions.* Activation contrast (T8): Scene 5% (65–73), Face 5% (83–91),
  Voice 5% (92–100). Whole-prompt attribution: Scene 1% (T12 `A_attr`, 185–188), Face 1% (T11 `B_attr`,
  155–157), Voice 1%† (T11 `C_attr`, validation, 143–145), and "Scene 1%, contrast" (`A_spec`: T13 rows
  201–207 plus the two emotion rows of T12, 195–196).
- *Ablations of our lesions.* Media tokens, no contrast or exclusion: Scene 5% (T15 `A_media`, 262–270),
  Face 1%† (T14 `B_media`, validation, 222–224), Voice 1%† (T14 `C_media`, validation, 228–233). Our masks
  zeroed at all positions (T27a): `\LAs{5}` (406–414), `\LBs{5}` (415–423), `\LCs{1}` (424–432).
- *Ours: media tokens + contrast or exclusion.* `\LAs{5}` (271–279), `\LBs{1}` (659–667), `\LCs{1}` (334–342).

Columns: Own Δ; worst other Δ and its task (the off-target task outside the limit with the largest |Δ|; if
none is outside, the largest |Δ|); Off = off-target tasks outside the limit / off-target tasks measured;
Pass. Rows that did not run all nine tasks: whole-prompt Scene (3 measured), Face (2), Voice† (2);
media-token Face† (2), Voice† (5).
Symbols: bold in Own = own-task rule met; bold in Worst other = outside the limit; † = validation split
(all other rows: test); ✓ / × = criterion met / not met. The code can print (✓) for a row that passes on
fewer than nine tasks; no row prints it now.

### tab_robust.tex
Tab. 3, `tab:robust`, Sec. 5.3. Function `tab_robust()`.
Columns: `\LAs{5}`, `\LBs{1}`, `\LCs{1}`. Each cell: own-task Δ and a mark, interval below.
Rows: Unseen actors (RAVDESS) = T20, criterion over five tasks (face and voice emotion, face and voice sex,
sentence): Face-1% 378–382, Voice-1% 394–398. Disjoint test items = T19 Voice-1%, nine tasks, 352–360.
Daily-Omni benchmark = T27c overall accuracy, 514 (Scene-5%), 521 (Face-1%), 535 (Voice-1%).
Symbols: ✓ = selective on the tasks available; for Daily-Omni ✓ = Δ ≥ −5 or the interval contains 0;
– = not evaluated.

### tab_app_full.tex
Tab. 6, `tab:app-full`, App. B.1 (`table*`). Function `tab_app_full()`.
Columns: Task, line type, n (items/units), Intact (%), `\LAs{5}`, `\LBs{1}`, `\LBs{5}`, `\LCs{1}`,
`\LCs{5}`. Two lines per task: accuracy Δ, and AUROC Δ ×100 from the `G_AUROC` columns. Last row:
Selective.
Symbols: bold = own task; underline = off-target outside the limit (only Voice-5%, voice age); ✓ / ×.
Sources: T15 271–279; T27d 659–667; T16 `B_media_excl` 5% 292–300; T18 334–342 and 343–351 (Voice-5%).

### tab_app_sweep.tex
Tab. 7, `tab:app-sweep`, App. B.2 (`table*`). Functions `tab_app_sweep()`, `sweep_rows()`.
Rows: sizes 0.01, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50 (% of gate neurons). Per family three columns: own Δ,
worst other task and Δ, pass mark.
Symbols: bold own Δ = the whole criterion holds; underline = worst other task outside the limit; ✓ / ×.
Sources: T27d citable rows, Scene 542–622, Face 623–703, Voice 704–775; the sizes T27d did not run come from
T15 (Scene 5%, 271–279), T16 (Face 5%, 292–300) and T18 (Voice 1% and 5%, 334–351).

### tab_app_threshold.tex
Tab. 8, `tab:app-threshold`, App. B.3 (`table*`). Function `tab_app_threshold()`.
Columns: exclusion threshold 5%, 10%, 20%. Rows per lesion: own task (labelled "(own)", not bold), the
critical off-target task (Voice emo. for `\LBs{5}`, Voice age for `\LCs{1}`), worst other, Pass.
Symbols: underline = critical task outside the limit; ✓ / ×.
Sources: `\LBs{5}`: T27b `B_media_excl_top5` 469–477, T16 292–300, T27b `B_media_excl_top20` 460–468.
`\LCs{1}`: T27b `C_media_excl2_top5` 496–504, the T27b rerun of the main mask 442–450 (`可引用` = 否), T27b
`C_media_excl2_top20` 478–486.

### tab_app_allpos.tex
Tab. 9, `tab:app-allpos`, App. B.4 (`table*`). Function `tab_app_allpos()`.
Columns: `\LAs{5}`, `\LBs{5}`, `\LCs{1}` zeroed at all positions (T27a, 406–414, 415–423, 424–432), and the
Face variant with per-group exclusion, 2%, disjoint test items (T28 `B_all_excl`, 875–883). Rows: nine
tasks, Pass, and the own Δ of the same mask zeroed at media tokens only (cells.csv 271, 294, 337).
Symbols: bold = own task; underline = off-target outside the limit; ✓ / ×; – = no media-only run.

### tab_app_ravdess.tex
Tab. 11, `tab:app-ravdess`, App. B.5 (`table*`). Function `tab_app_ravdess()`.
Columns: Task, n, Units, Intact, `\LBs{1}`, `\LBs{5}`, `\LCs{1}`, union `\LBs{5} ∪ \LCs{1}` (`BC_media`
5+1). Two blocks, each with the criterion tasks, a Selective row, then rows under "Not in the selectivity
criterion".
- CREMA-D test: nine tasks (T27d 659–667, T16 292–300, T18 334–342, union T20 within 361–377); AV emotion
  (T21, 402–405); AV emotion, video tokens only (T29, 885; Face-1% column only).
- RAVDESS: five tasks (T20: Face-1% 378–382, Face-5% 386–390, Voice-1% 394–398, union within 361–377);
  face and voice intensity and AV emotion (T20, e.g. Face-1% 383–385); video tokens only (T29, 884).

Symbols: bold = own task (both emotions for the union); underline = off-target outside the limit, only for
criterion tasks (none at present); ✓ / ×; empty cells in the video-only rows (only Face-1% was run).

### tab_app_conflict.tex
Tab. 12, `tab:app-conflict`, App. B.6 (`table*`). Script `make_tab_conflict.py`.
Rows: Intact; then for `\LBs{1}` and `\LCs{1}` the lesion, the mean of its three random lesions, the shift Δ and
its interval. Columns: share of answers (%) that follow the face, the voice, or another emotion with five
options (no "neutral"); face, voice, "neutral", other with six options. No symbols. Intervals resample actors.
Source: `results/runs/t30_report.json`, sections `t30.five` and `t30.six400` (T30, 400 conflict items without a
neutral face or voice, 22 actors, video first). The shifts are stored in the paper's sign.

### tab_app_order.tex
Tab. 13, `tab:app-order`, App. B.7 (`table`, one column). Script `make_tab_order.py`.
Rows: video first, audio first, each with its intervals below. Columns: Intact (accuracy %), Δ under `\LBs{1}`,
Δ under `\LCs{1}`, and their difference (Face minus Voice). No symbols. Intervals resample actors.
Source: `results/runs/t30_report.json`, section `t31.order` (T31, 600 audio-visual items in both orders, 22
actors); it stores G, so the script flips the sign and the interval.

### tab_app_dailyomni.tex
Tab. 14, `tab:app-dailyomni`, App. B.8 (`table*`). Function `tab_app_dailyomni()`.
Columns: Question type, n, Videos, Intact, `\LAs{5}`, `\LBs{1}`, `\LBs{5}`, `\LCs{1}`. Rows: All questions,
then the six Daily-Omni question types. No symbols. Intervals resample videos.
Sources: T27c 514–520, 521–527, 528–534, 535–541. Intact accuracies are formatted from
`results/runs/t27_intact/daily_omni.summary.json` and checked against `cells.csv`.

### tab_app_text.tex
Tab. 15, `tab:app-text`, App. B.9 (`table*`). Function `tab_app_text()`.
Rows: MELD (EN), CPED (ZH), TREC (control), each zeroed on the quote or the whole prompt. Columns: n,
Units, Intact accuracy and AUROC ×100, then Δ accuracy and Δ AUROC ×100 for `\LBs{5}` and `\LCs{1}`.
No symbols. Source: `T&S` T23 rows 82–140, column `目標 − 隨機` with `下界`/`上界` (asserted equal to −G).

### tab_app_shared.tex
Tab. 16, `tab:app-shared`, App. B.12 (`table*`). Function `tab_app_shared()`.
Columns: `\SFVa` (530), `\SFVb` (5,304), `\SFVT` (530), each with Δ accuracy, Δ AUROC ×100 [CI], Δ
neutral-answer rate. Rows: Face emo., Voice emo., MELD (EN), CPED (ZH); largest control |Δ| accuracy over
eight non-emotion controls (task in parentheses); largest rise in invalid answers (task); Shared-set
criterion met.
Symbols: × = criterion not met (all three sets). Criterion as coded: Δ AUROC ×100 ≤ −5 with upper bound
< 0 on face, voice and MELD; control |Δ| ≤ 5; invalid-answer rise < 5.
Sources: `T&S` T24 rows 98–193 (`\SFVa`, `\SFVb`), T25 rows 206–240 (`\SFVT`).

### tab_app_shared_t26.tex
Tab. 17, `tab:app-shared-nn`, App. B.12 (`table*`). Function `tab_app_shared_t26()`.
Columns: Task group, n, Intact, `\SFVT`, `\SFVb`, `\LBs{5}`, `\LCs{1}`. Groups: (a) five options without
neutral (floor 35%), (b) emotion matching without emotion words (floor 60%), (c) non-emotion matching
(floor 60%). Last rows: criteria 1–3 for `\SFVT` and `\SFVb`.
Symbols: grey text = intact accuracy below the floor, not interpreted; ✓ / × in the criterion rows;
– = criterion 2 cannot be evaluated (all of (b) is below the floor).
Source: `T&S` T26 rows 246–316.

### Tables written by hand
Not generated: `tab:items` (Tab. 4, `A1_app_method.tex`, typed counts), `tab:masks` (Tab. 5,
`A1_app_method.tex`, `\val{pos.*}` and `\val{e3.sweep.*}`), `tab:app-pos` (Tab. 10,
`sections/A2_tab_pos.tex`, `\val{pos.*}`), `tab:clinical` (Tab. 18, `sections/A3_tab_clinical.tex`,
`\val{clin.*}`, `b1.*`, `b5.*`, `c1.*`, `f1.*`).

## Value files

`\val{key}` prints a value from `vals_<name>.tex`; `main.tex` loads all fifteen with `\inputvals{}`. Each
`vals_<name>.prov.csv` lists `key, printed, source, line, note`. Script = `paper/scripts/make_vals_<name>.py`.

| File | Keys | Holds | Sources |
|---|---|---|---|
| `vals_main` | `main.*` | own-task Δ, accuracies and max off-target of the main lesions and Face-5%; neutral rates; total gate neurons; disjoint items, RAVDESS, Daily-Omni, AV and all-position values used in the text | `cells.csv`; one constant |
| `vals_setup` | `setup.*` | test item counts, test actors | `cells.csv` |
| `vals_e12` | `e12.*` | baselines and ablations (activation contrast, whole-prompt attribution, media tokens without the specificity step), cross cells and Δ_AUC of the main lesions | `cells.csv`; two keys from `masks/{A,B}_attr/masks.json` |
| `vals_e3` | `e3.*` | size sweep (ranges, saturation, failures), disjoint items, RAVDESS, threshold, all positions, Daily-Omni | `cells.csv` |
| `vals_e45` | `e45.*` | intensity, audio-visual, text emotion, shared sets, per-emotion confusion | `cells.csv`, `T&S`, `paper/analysis/`, one constant |
| `vals_b1` | `b1.*`, `b5.*`, `c1.*` | offline AUROC, neutral rates, five-way AUROC, per-emotion recall, cross-fitted bias correction | `paper/analysis/b1_auc.json`, `b1_bias.json`, `per_emotion.csv` (the `line` column holds the JSON path or CSV key) |
| `vals_app` | `app.*` | mask rebuild Jaccard, repeat-run check on voice age | mask `.npy` files, prediction files |
| `vals_ar` | `ar.*` | results appendix B | `cells.csv`, `T&S`, `paper/analysis/`, `doc/codex/bias.json`, `doc/codex/ranking.tsv`, mask `.npy` files |
| `vals_clin` | `clin.*` | patient comparison table | `cells.csv` |
| `vals_inter` | `inter.*` | lesion × task interaction | saved test predictions under `results/runs/` |
| `vals_rev` | `rev.*` | stricter off-target rule, spread of the random lesions, threshold rerun, Face-1% Δ_AUC | `cells.csv`, `results/tables/runs.csv` |
| `vals_f1` | `f1.*` | Face-1% on RAVDESS, audio-visual, video tokens only | `cells.csv`, `results/runs/t29_report.txt` |
| `vals_pos` | `pos.*` | position shares of whole-prompt attribution, mask overlaps, late-layer shares, split-half stability, excluded counts | `results/runs/masks/*/masks.json`, `target_*.npy`, `score.npy` |
| `vals_fusion` | `fus.*` | face / voice / audio-visual accuracies and neutral share under Face-1% and Voice-1%, shared-clip comparison | `cells.csv`; shared clips from `results/runs/<run>/<task>.test.jsonl` |
| `vals_t30` | `t30.*`, `t31.*` | conflict clips (T30: answer shares, shifts, single-clip accuracies) and input order (T31: audio-visual Δ per order, shifts between orders, audio-first conflict clips) | `results/runs/t30_report.json` (the `line` column holds the JSON path) |

`make_a_offline_b1.py` writes `paper/analysis/` and runs first in `make gen` (scripts run in sorted order).
