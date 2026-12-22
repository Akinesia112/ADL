# Claims map

The main claims of the paper body, where they are made, and where their numbers come from.
Line numbers are 1-based file lines (the header is line 1) of `results/tables/cells.csv`, unless another
file is named. `T&S` = `results/tables/text_and_shared.csv`. Every line number below is copied from the
`.prov.csv` file of the value file that holds the key (`paper/tables/vals_<name>.prov.csv`). Those files are
rewritten each time the scripts run, so they are the authority if this file disagrees with them.

## Conventions

- **Sign.** `cells.csv` stores `G = mean(random) − target` (positive = the lesion hurts more). The paper
  prints `Δ = target − mean(random) = −G`, so drops are negative and the interval flips:
  `[lo, hi]_Δ = [−G_hi, −G_lo]`. `paper/scripts/adlpaper.py` (`delta()`, `delta_auc()`) does this; do not
  retype numbers. In `T&S` the column `目標 − 隨機` already has the paper's sign.
- **Main lesions** (`adlpaper.MAIN`). Scene = `A_media_spec` 5% (T15). Face = `B_media_excl` 1% (T27d).
  Voice = `C_media_excl2` 1% (T18). A 1% mask has 5,304 units and a 5% mask 26,522 (`ar.n.r1`, `ar.n.r5`).
- **Face-5%** = `B_media_excl` 5% (T16, `adlpaper.B5`). It is always printed as `\LBs{5}`. It is used
  where an analysis exists only at 5%: exclusion threshold (T27b), zeroing at all positions (T27a), text
  emotion (T23), the union of both lesions (T20a, `BC_media` 5+1), the shared-set comparison (T26 positive
  control; overlap with `\SFVb`), and the CREMA-D → RAVDESS bias transfer (`doc/codex/bias.json`). The
  appendix tables also show it next to Face-1% (nine tasks, sweep, RAVDESS, audio-visual, Daily-Omni).
- **Names in the paper** (`preamble.tex`). `\LA`, `\LB`, `\LC` print Scene, Face, Voice; `\LAs{5}`,
  `\LBs{1}`, `\LCs{1}` print Scene-5%, Face-1%, Voice-1%. The neuron sets of the shared-emotion analysis
  print as `\SFVa` = FV-0.1% (internal D, 530 units), `\SFVb` = FV-1% (internal D1, 5,304), `\SFVT` =
  FVT-0.1% (internal E, 530). `\D` = Δ, `\Dauc` = Δ_AUC. Internal IDs (T15, `B_media_excl`, D1, …) are not
  printed in the paper.
- **Criterion** (internal name: T8 rule). Own task `Δ ≤ −5` and the 95% interval excludes 0; each of the
  other eight tasks `|Δ| ≤ 5` or its interval contains 0 (`adlpaper.selective()`). On RAVDESS it is applied
  to five tasks. Daily-Omni uses `Δ ≥ −5` or an interval containing 0. Intervals: 2,000 bootstrap
  resamples of actors (CREMA-D test 22, RAVDESS 24), images, or videos.
- **AUROC.** Printed on the 0–1 scale in the text and ×100 in the tables. Two sources: `cells.csv`
  (`G_AUROC` columns; e.g. `rev.B.dauc`) and the offline analysis in `paper/analysis/` (`b1_auc.json`;
  keys `b1.*`, `b5.*`, `c1.*`). Point values agree; intervals can differ slightly because the bootstrap
  draws differ (Face-1% Δ_AUC: `rev.B.dauc.ci` [−0.114, −0.065] from `cells.csv`, `b1.face.dauc.ci`
  [−0.116, −0.065] from `b1_auc.json`). The body prints the `cells.csv` interval.
- **Bias correction** has two procedures: cross-fitted within CREMA-D (`paper/analysis/b1_bias.json`, keys
  `*.cf.*`) and transfer from CREMA-D to RAVDESS (`doc/codex/bias.json`, keys `ar.bias.*`, Face-5% and
  Voice-1% only). Both are in App. B.11 (`app:bias`).

## Claims

Sections: 1 Intro, 3 Method, 4 Setup, 5.1 `sec:selective`, 5.2 `sec:localizer`, 5.3 `sec:robust`,
5.4 `sec:breaks`, 5.5 `sec:pitfall`, 6 Discussion. Abstract = Abs.

| # | Claim | Section | Lesion, size | Data, split | `\val{}` keys | Source |
|---|---|---|---|---|---|---|
| 1 | 1% at video tokens lowers facial emotion by 16.2 points against random lesions (37.7% → 21.3%) and spares vocal emotion (−0.9) | Abs., 1, 5.1 | Face-1% (T27d) | CREMA-D test | `main.B.dabs`, `main.B.d`, `main.B.ci`, `main.B.base`, `main.B.acc`, `e12.B.voice` | cells 661 (face emo.), 662 (voice emo.); nine tasks 659–667 |
| 2 | 1% at audio tokens does the converse: vocal emotion −13.9 (42.3% → 27.7%), facial emotion −1.1 | Abs., 1, 5.1 | Voice-1% (T18) | CREMA-D test | `main.C.dabs`, `main.C.d`, `main.C.base`, `main.C.acc`, `e12.C.face` | cells 337, 336; nine tasks 334–342 |
| 3 | The dissociation holds for unseen actors (RAVDESS): Face-1% −24.7 on facial, Voice-1% −12.8 on vocal emotion; both selective on five tasks (Tab. 3) | Abs., 1, 5.3 | Face-1%, Voice-1% (T20b) | RAVDESS, 24 actors | `f1.rav.d`, `main.rav.C.d` | cells 378, 395; five tasks 378–382, 394–398 |
| 4 | No lesion changes Daily-Omni accuracy by more than 0.8 points ("one point" in Sec. 1) | Abs., 1, 5.3 | Scene-5%, Face-1%, Face-5%, Voice-1% (T27c) | Daily-Omni, 1,197 questions | `e3.do.maxabs` | cells 514, 521, 528, 535 |
| 5 | Audio-visual answers rest mainly on the face: an intact voice does not compensate for the Face lesion (AV Δ −20.0 CREMA-D, −28.9 RAVDESS, at least as large as with the face alone), and the Voice lesion changes audio-visual answers little (AV Δ −3.7, −2.4). The paper does not claim that the face compensates for a lesioned voice | Abs., 1, 5.4, 7 | Voice-1%, Face-1% (T21, T20) | CREMA-D test, RAVDESS; audio-visual items | `main.av.C.d`, `e45.av.rav.C.d`, `f1.av.d`, `f1.av.rav.d` | cells 405, 401, 403, 385 |
| 6 | Whole-prompt attribution lies after the media: 82–93% of the attribution of the top 5% of units (scene 93, face 91, voice 82) | 1, 5.2 | whole-prompt attribution (`A_attr`, `B_attr`, `C_attr`) | localization split | `pos.share.post.A`, `pos.share.post.B`, `pos.share.post.C` | `results/runs/masks/{A,B,C}_attr/masks.json`, field `top5_share_by_position` |
| 7 | Whole-prompt face and voice masks overlap by 39% (2,076 of 5,304 units, 39 times chance); scene and face masks share 1,537 | 1, 5.2 | whole-prompt attribution, 1% | localization split | `pos.ov.attr.BC.pct`, `pos.ov.attr.BC.n`, `pos.n1`, `pos.ov.attr.BC.x`, `pos.ov.attr.AB.n` | `results/runs/masks/{A,B,C}_attr/target_1.npy` |
| 8 | 1% means 1% of the 530,432 gate neurons | 1 | – | – | `main.n.total` | constant 28 × 18,944 (`adl/omni.py`) |
| 9 | 5% at image tokens lowers scene recognition by 6.4 (86.0% → 79.0%); no other task moves by more than 1.5 | 1, 5.1 | Scene-5% (T15) | Places365 / Caltech-101 / CREMA-D test | `main.A.dabs`, `main.A.d`, `main.A.base`, `main.A.acc`, `main.A.maxoff` | cells 271, 273; nine tasks 271–279 |
| 10 | The CREMA-D test split has 22 actors | 4 | – | CREMA-D test | `setup.actors.test` | cells 661 |
| 11 | All three lesions are selective; Face-1% and Voice-1% move no control task by more than 3.1 (Tab. 1) | 5.1 | Scene-5%, Face-1%, Voice-1% | test | `main.maxoff.main` | max of `main.A.maxoff` (cells 273), `main.B.maxoff` (667), `main.C.maxoff` (342) |
| 12 | Lesion × task interaction of the double dissociation: −28.1 [−33.1, −23.2] | 5.1 | Face-1%, Voice-1% | CREMA-D test, actor bootstrap | `inter.d`, `inter.ci` | saved predictions `results/runs/t14_test_media_{B_media_excl,C_media_excl2}_{target_1,random_1_s0..s2}/` (`make_vals_inter.py`) |
| 13 | Whole-prompt face mask lowers facial (−21.1), vocal emotion (−26.3) and scene (−8.6) | 5.2 | `B_attr` 1%, all positions (T11) | test | `e12.attr.B.face`, `e12.attr.B.voice`, `e12.attr.B.scene` | cells 156, 157, 155 |
| 14 | Whole-prompt masks extend through the late layers: 26–36% of units in the last nine layers, at most 0.7% for our masks | 5.2 | whole-prompt 1%; our three masks | – | `pos.late.attr.C`, `pos.late.attr.B`, `pos.late.final.max` | `results/runs/masks/{C,B}_attr/target_1.npy`; `A_media_spec/target_5.npy`, `B_media_excl/target_1.npy`, `C_media_excl2/target_1.npy` |
| 15 | Activation-contrast masks change scene and facial emotion by at most 1.3 points | 5.2 | t-masks Scene 5%, Face 0.1%, Face 5%, all positions (T8) | test | `e12.t.ownmax` | cells 65 (the max); other two rows 76, 85 (`e12.t.B01.own`, `e12.t.B5.own`) |
| 16 | At media tokens without the contrast or exclusion step, the 1% face and voice masks still share 519 units; the scene mask lowers face age (−5.3) and the face mask vocal emotion (−9.8, validation) | 5.2 | `B_media`/`C_media` 1%; `A_media` 5% (T15); `B_media` 1% (T14) | test; validation for `B_media` | `pos.ov.media.BC.n`, `e12.media.A.faceage`, `e12.media.B.voice` | `results/runs/masks/{B,C}_media/target_1.npy`; cells 269, 224 |
| 17 | With the exclusion step the face and voice masks are disjoint (0 shared units; Tab. 10) | 5.2 | Face-1%, Voice-1% | – | `pos.ov.final.BC.n` | `results/runs/masks/B_media_excl/target_1.npy`, `C_media_excl2/target_1.npy` |
| 18 | Zeroed at all positions, Face and Voice lose selectivity: Face-5% raises vocal emotion (+8.0) and lowers voice age (−10.9); Voice-1% raises voice sex (+5.8) | 5.2 | Face-5%, Voice-1%, all positions (T27a) | test | `e3.allpos.B5.voiceemotion.d`, `e3.allpos.B5.voiceage.d`, `e3.allpos.C.voicesex.d` | cells 418, 423, 429; columns 406–432 |
| 19 | A Face variant with exclusion applied separately before, at and after the media is selective at all positions (details in App. B.4) | 5.2 | `B_all_excl` 2%, all positions (T28) | disjoint test sample | none in the body; App. B.4 uses `ar.t28.face.d` | cells 877; nine tasks 875–883 |
| 20 | Selective ranges: Face 0.1–50%, Voice 0.25–2%, Scene 5–20% | 5.3 | three families, 0.01–50% (T27d + T15, T16, T18) | test | `e3.sweep.B.lo/hi`, `e3.sweep.C.lo/hi`, `e3.sweep.A.lo/hi` | Face 632–640 (0.1%), 695–703 (50%); Voice 722–730, 740–748; Scene 271–279, 605–613 |
| 21 | Face saturates: from 5% up the model answers "neutral" on at least 99.8% of facial emotion items | 5.3 | Face 5–50% | CREMA-D test | `e3.sweep.B.floor.neutral` | cells 294, 679, 688, 697 |
| 22 | Voice stops being selective from 5% up: voice age down to −11.8, voice sex −19.6 | 5.3 | Voice 5–50% | test | `e3.sweep.C.vage.min`, `e3.sweep.C.vsex.min` | cells 775, 763 |
| 23 | Exclusion threshold 5/10/20%: Face-5% selective at all three, Voice-1% at 10% and 20% (Tab. 8) | 5.3 | Face-5%, Voice-1% (T27b; T16 for Face 10%) | test | none in the body; App. B.3 uses `ar.thr.*` | Face 469–477, 292–300, 460–468; Voice 496–504, 442–450 (rerun, 可引用 = 否), 478–486 |
| 24 | On a disjoint sample of CREMA-D test items Voice-1% stays selective (−14.0) | 5.3 | Voice-1% (T19) | disjoint test sample | `main.C.fresh.d` | cells 355; nine tasks 352–360 |
| 25 | The intact voice does not compensate for the Face lesion: with face and voice, Face-1% reaches 22.0% (93.0% "neutral"), below the 41.3% it reaches from the voice alone; on the 215 clips in both test sets 26.5% vs 44.7% (App. B.5 only) | 5.4 | Face-1% (T21, T27d) | CREMA-D test | `fus.cd.B.av.acc`, `fus.cd.B.av.neu`, `fus.cd.B.voice.acc`, `fus.cd.B.shared.av`, `fus.cd.B.shared.voice`, `fus.cd.shared.n` | cells 403, 662; shared clips from `results/runs/t21_test_media_B_media_excl_target_1/av_emotion.test.jsonl` and `results/runs/t14_test_media_B_media_excl_target_1/voice_emotion.test.jsonl` |
| 26 | Zeroing Face-1% only at the video tokens gives nearly the same drop (−19.9; difference −0.1 [−0.8, 0.5]) | 5.4 | Face-1%, video span only (T29) | CREMA-D test, audio-visual | `f1.vid.d`, `f1.vid.diff.d`, `f1.vid.diff.ci` | cells 885; `results/runs/t29_report.txt` line 8 |
| 27 | A lesioned model answers "neutral": intact 56.0% (face) and 55.0% (voice); Face-1% 93.8%, Voice-1% 78.7% | 5.5 | Face-1%, Voice-1% | CREMA-D test | `b1.face.neutral.intact`, `c1.voice.neutral.intact`, `b1.face.neutral.target`, `c1.voice.neutral.target` | `paper/analysis/b1_auc.json` (`auroc.<lesion>.<task>.neutral.*`) |
| 28 | The lesions remove information: macro AUROC 0.725 → 0.636 under Face-1% (Δ_AUC −0.089 [−0.114, −0.065]) and 0.788 → 0.693 under Voice-1%; without neutral items and options Δ_AUC −0.093 and −0.088 | 5.5 | Face-1%, Voice-1% | CREMA-D test | `b1.face.auc.intact`, `b1.face.auc.target`, `rev.B.dauc`, `rev.B.dauc.ci`, `c1.voice.auc.intact`, `c1.voice.auc.target`, `b1.face.five.dauc`, `c1.voice.five.dauc` | `paper/analysis/b1_auc.json`; `rev.B.dauc*` from cells 661 |
| 29 | Face-1% leaves some recognition of happiness (recall 24.0% vs 74.0% under random lesions) | 5.5 | Face-1% | CREMA-D test | `b1.face.recall.HAP.target`, `b1.face.recall.HAP.random` | `paper/analysis/per_emotion.csv` (rows `b1,face_emotion,HAP,*`) |
| 30 | Zeroed on a quoted utterance, Face-5% and Voice-1% leave text emotion nearly unchanged (largest Δ_AUC −0.018) | 5.5 | Face-5%, Voice-1% (T23) | MELD, CPED | `e45.text.dauc.max` | T&S 91 |
| 31 | Without a "neutral" option, FV-1% still lowers facial (−7.7) and vocal emotion (−7.5) but not text emotion (−3.2 [−7.5, 1.0]); a stage shared with text is not supported | 5.5 | FV-1% (internal D1, T26) | RAVDESS, MELD dev | `ar.t26.D1.face.d`, `ar.t26.D1.voice.d`, `ar.t26.D1.meld.d`, `ar.t26.D1.meld.ci` | T&S 248, 256, 264 |
| 32 | Limitation: intact emotion accuracy is modest (37.7% and 42.3%) | 6 | – | CREMA-D test | `main.B.base`, `main.C.base` | cells 661, 337 |
| 33 | When face and voice disagree, the intact model more often answers with the face's emotion: 39.0% face, 26.8% voice, difference +12.2 [2.8, 21.5]; five options without "neutral", 400 pairs | Abs., 1, 5.4 | intact model (T30) | CREMA-D test actors (22), conflict clips, video first | `t30.n`, `t30.F.intact`, `t30.V.intact`, `t30.D.d`, `t30.D.ci` | `results/runs/t30_report.json`, `t30.five` (`n`, `F_intact`, `V_intact`, `D`) |
| 34 | On the conflict clips Face-1% removes answers that follow the face (−8.4 [−11.2, −5.4]); those that follow the voice rise by only +3.6 [0.4, 6.9], and with a "neutral" option 94.2% of the answers are "neutral" | 5.4 | Face-1% (T30) | conflict clips, 400 pairs, five and six options, video first | `t30.B.dF.d`, `t30.B.dF.ci`, `t30.B.dV.d`, `t30.B.dV.ci`, `t30.six.B.N.t` | `results/runs/t30_report.json`, `t30.five` (`dF_B`, `dV_B`), `t30.six400` (`N_B`) |
| 35 | Voice-1% changes the conflict-clip answers little (voice −1.8 [−4.0, 0.3]). It hardly reduces the answers that follow the voice, so these clips do not test whether the face compensates for a lesioned voice (App. B.6) | 5.4 | Voice-1% (T30) | conflict clips, 400 pairs, five options, video first | `t30.C.dV.d`, `t30.C.dV.ci` | `results/runs/t30_report.json`, `t30.five` (`dV_C`) |
| 36 | The pattern does not depend on input order: with the audio before the video, AV Δ is −17.4 [−22.4, −13.2] under Face-1% and −3.0 under Voice-1%; video first, rerun on the same GPU type, −19.8 and −4.1 (App. B.7, Tab. 13) | 5.4 | Face-1%, Voice-1% (T31) | CREMA-D test, the 600 audio-visual items in both orders | body: `t31.af.B.d`, `t31.af.B.ci`, `t31.af.C.d`; App. B.7: `t31.n`, `t31.vf.*`, `t31.af.*`, `t31.shift.*` | `results/runs/t30_report.json`, `t31.order` (`G_B_*`, `G_C_*`, `asym_*`, `dG_*`, `acc_*`, `d_acc`; stored as G, so the sign flips except for `acc_*` and `d_acc`) |
| 37 | Audio first, the conflict clips (six options only) give the same picture: intact 30.5% face, 11.2% voice (+19.2 [13.4, 25.1]); under Face-1% 82.0% "neutral" and answers that follow the voice fall (−6.3 [−8.7, −3.9]); Voice-1% changes the shares less (at most 8.0 points, "neutral") | none in the body; App. B.7 | Face-1%, Voice-1% (T31) | conflict clips, 400 pairs, six options, audio first | `t31.six.*` | `results/runs/t30_report.json`, `t31.six400` |

The conclusion repeats claims 1–3 and 5 without new numbers.

## Numbers that are not in cells.csv

From the `source` column of `paper/tables/vals_*.prov.csv` and `paper/figures/*.prov.csv`:

- **`T&S`** (`text_and_shared.csv`): text emotion T23 (`ar.text.*`, `e45.text.*`, `tab_app_text`), shared
  sets T24–T26 (`ar.sh.*` except the unit counts, `ar.t26.*`, `e45.shared.*`, `tab_app_shared`,
  `tab_app_shared_t26`), and the intact AUROC in `fig_bias` (T22 rows, lines 3 and 15).
- **Mask files** under `results/runs/masks/`: all `pos.*` (`masks.json`, `target_*.npy`, `score.npy`),
  `e12.share.post.A/B`, `ar.n.r1`, `ar.n.r5`, `ar.t28.n`, `ar.sh.n.D1`, `ar.sh.n.E`, `ar.sh.D1.B5.overlap`,
  `app.attr.rebuild.jaccard`, the counts printed in `fig_framework`, and the shaded cells of `tab_main`.
  `ar.sh.n.D` comes from `doc/codex/ranking.tsv`.
- **Prediction files** `results/runs/<run>/<task>.test.jsonl`: `inter.*`, the shared-clip keys
  `fus.*.shared.*` and `fus.*.intact.shared.*`, and `app.repro.voiceage`.
- **Reports**: `results/runs/t29_report.txt` lines 8 and 17 (`f1.vid.diff.*`, `f1.vid.rav.diff.*`);
  `doc/codex/bias.json` (`ar.bias.*`); `results/tables/runs.csv` (`rev.rnd.*`).
- **Conflict clips and input order** `results/runs/t30_report.json` (written with `t30_report.txt` by
  `python -m adl.t30_report results/runs`): all `t30.*` and `t31.*`, `tab_app_conflict`, `tab_app_order`.
  The `line` column holds the JSON path. `t30.*` and `t31.six*` shifts already have the paper's sign;
  `t31.order` stores G.
- **Offline analysis** `paper/analysis/` (written by `make_a_offline_b1.py`): `b1_auc.json`,
  `b1_bias.json` and `per_emotion.csv` for all `b1.*`, `b5.*`, `c1.*`; `per_emotion.csv` and
  `confusion.csv` for `ar.pe.*`, `ar.conf.*`, `e45.b1.*`, `e45.b5.*`, and `fig_per_emotion`.
- **Run summary** `results/runs/t27_intact/daily_omni.summary.json`: the intact accuracies printed in
  `tab_app_dailyomni` (checked against `cells.csv`).
- **Constants**: `main.n.total` (28 × 18,944), `pos.late.uniform` (100 · 9/28), `e45.chance6` (100/6).
