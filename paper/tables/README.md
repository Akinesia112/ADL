# Generated tables

Written by `paper/scripts/make_tables.py`; do not edit by hand (rerun the script).
Each `tab_*.tex` is a bare `tabular` (wrap it in `table`/`table*` and caption it); each
`tab_*.prov.csv` lists every printed cell with its source file and line (cells.csv lines are
1-based file lines, the header is line 1). Δ = target − mean of three layer-matched random masks,
in points; negative = the lesion hurts more than random. Off-target limit: |Δ| ≤ 5 or the 95%
interval contains 0. Own-task rule: Δ ≤ −5 and the interval excludes 0.

## tab_main.tex (main text, `table*`)

Nine-task result of the three main lesions on the CREMA-D/Places365/Caltech-101 **test** items, zeroed
at media tokens only. Rows: intact accuracy; `\LAs{5}` = A_media_spec 5% (T15, cells.csv lines
271–279); `\LBs{1}` = B_media_excl 1% (T27d, lines 659–667);
`\LCs{1}` = C_media_excl2 1% (T18, lines 334–342); below a rule, the pre-registered
`\LBs{5}` (T16, lines 292–300). Cells: target accuracy % (Δ), Δ = target − mean of
three layer-matched random masks, in points. Own-task cell bold with its 95% bootstrap interval below.
Grey text: task at ceiling in the intact model (intact accuracy ≥ 99.5%, computed): Object, Face sex, Sentence.
Grey cell: task whose attribution was used when selecting the lesion, read from
`results/runs/masks/*/masks.json`: Scene → Object (subtracted);
Face → Voice emo. (top 10% excluded);
Voice → Face emo., Voice sex, Voice age (top 10% excluded) plus
"answering at all" on voice-age items (`voice_age_answers`, not a task column).
These sets match the editor's description. Last column "Sel." = selectivity criterion over the nine rows.
Bottom row: items n and resampling units (images for Scene and Object, actors otherwise; 2,000 resamples).
Caption must say: test set; Face-1% and Voice-1% are post hoc sizes (Face-1% rows are part of the
descriptive size sweep T27d; Voice-1% is the T18 secondary result); Face-5% is the pre-registered size.
Neurons: Scene-5% 26,522, Face-1% 5,304, Voice-1% 5,304,
Face-5% 26,522. GPU (`顯卡` column): \LAs{5} RTX A6000; \LBs{1} L40; \LCs{1} RTX A6000; \LBs{5} RTX A6000.

## tab_localizer.tex (main text, single column)

Experiment-1 ladder: how the localizer changes the own-task Δ and the worst off-target Δ. One row per
mask; plain-text labels ("Scene 5%") are earlier masks for that ability, `\LAs{5}` etc. are the final
lesions. Columns: own Δ (bold = own-task criterion met: Δ ≤ −5 and interval excludes 0); worst other Δ
and its task (the off-target task outside the limit with the largest |Δ|; if none is outside, the largest
|Δ|; bold = outside the limit); "Out" = off-target tasks outside the limit / off-target tasks measured
(8 means all nine tasks were run); "Pass": ✓ criterion met on all nine tasks, ✗ failed,
(✓) met on the tasks measured but not all nine were run (0 such rows at present).
Markers: † validation set (step ii Voice = C_attr 1% val; step iv Face = B_media 1% val, Voice =
C_media 1% val); ∗ rows not pre-registered (`性質` ≠ 預先登記: T8 Face 5% was added after validation;
final Face-1% is a descriptive-sweep row; Voice-1% is the T18 secondary result). Zeroing position: all
positions in steps i–iii, media tokens in iv–v. Step iii Scene 1% combines T13 (seven tasks, incl. a scene
rerun) with the two emotion rows of T12 (T13's note says the emotion tasks were reused from T12); T12's own
scene row gives −22.8
instead of the T13 −23.7 printed.
Step iv Face uses B_media 1% (same size as the final Face lesion); every B_media size on validation also
lowers voice emotion: 0.1%: −5.8 (line 217); 0.25%: −5.7 (line 219); 0.5%: −7.1 (line 221); 1.0%: −9.8 (line 224); 5.0%: −14.2 (line 227). Exact attributions for every row are in tab_localizer.prov.csv.
Not shown (exist, validation only, post hoc): B_spec and C_spec (T11 attribution contrast for emotions).
Step i rows are full nine-task test results (cells.csv 65–100). Test set unless marked †.

## tab_robust.tex (main text, single column)

Robustness checks. Columns = lesion families; the header gives the main size; a cell that used another
size states it first (e.g. "5%:"). Each cell: own-task Δ and pass mark; 95% interval; worst off-target
task and its Δ (largest |Δ| outside the limit, else largest |Δ|). Rows:
(1) Unused test items = T19, Voice-1% only, new CREMA-D test items never used before (voice age n doubled),
nine tasks. (2) New actors = T20b, RAVDESS 24 actors, **Face-1%** (post hoc; Face-5% pre-registered, in tab_app_ravdess) and Voice-1%; criterion and worst other
over the five pre-registered tasks only (face/voice emotion, face/voice sex, sentence); intensity
(T20c) and audio-visual (T21) are descriptive and excluded; RAVDESS has no age labels, so Voice's usual
problem task (voice age) is not checked here.
(3) Zero at all positions = T27a, **Face-5%**, Scene-5%, Voice-1%, nine tasks, test set.
(3b) Redesigned Face mask = T28 B_all_excl **2%** (exclusion done separately in pre/media/post), zeroed at
all positions, on the unused T19 items; criterion pre-registered but the design came after seeing T27a.
(4) Daily-Omni = T27c, 1,197 four-choice questions, 684 videos as resampling units, **Face-1%** (post hoc; Face-5% in tab_app_dailyomni); masks
zeroed at video and audio tokens; mark = pre-registered T27c criterion 1 (Δ ≥ −5 or interval contains 0),
one-sided unlike the off-target rule. The Face column of rows 2–4 is Face-5%; the caption must say so.

## tab_app_full.tex (appendix, `table*`)

Full nine-task results, test set, media tokens: \LAs{5} = T15 A_media_spec 5.0% lines 271–279; \LBs{1} = T27d B_media_excl 1.0% lines 659–667; \LBs{5} = T16 B_media_excl 5.0% lines 292–300; \LCs{1} = T18 C_media_excl2 1.0% lines 334–342; \LCs{5} = T18 C_media_excl2 5.0% lines 343–351.
Per task two lines: accuracy Δ [95% CI] (own task bold) and AUROC Δ ×100 [95% CI] from option logits
(G_AUROC, sign flipped like accuracy). n = items/resampling units (images for Scene and Object, CREMA-D
actors otherwise); Intact = intact accuracy %. AUROC is 100 at ceiling tasks, so its Δ is 0 there.
Voice-5% is the pre-registered primary size and fails (voice age); Face-5% is the pre-registered Face size.

## tab_app_sweep.tex (appendix, `table*`)

Size sweep, test set, media tokens, nine tasks per cell. Own Δ [95% CI] (bold when the whole criterion
passes), worst off-target task and Δ (underlined when outside the limit), pass mark. Rows come from T27d
(citable rows only; the 可引用=否 hardware reruns of 0.1/0.5/20% are not used) except the cells marked §,
which come from the main experiments: Scene 5% = T15, Face 5% = T16, Voice 1% and 5% = T18 (A6000; T27d ran
on L40). ∗ = sizes added after seeing the other sizes (post hoc): 0.01%, 50%.
T27d is descriptive (`性質` 只描述) apart from those. Passing sizes (computed): Scene 5, 10, 20;
Face 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50; Voice 0.25, 0.5, 1, 2 (%). Face-1% (main) is the T27d 1% row.

## tab_app_threshold.tex (appendix)

Exclusion threshold (top fraction of the other task's |attribution| that is never picked): 5/10/20%,
test set, media tokens, nine tasks. **Face is Face-5%** (only size run in T27b); Voice is Voice-1%.
Rows per lesion: own Δ [CI]; the critical off-target task (voice emotion for Face, voice age for Voice;
underlined when outside the limit); worst off-target task; pass. 5% and 20% columns = T27b (citable);
10% column = the citable T16 row for Face and, for Voice, the T27b rerun of the main mask and its random
masks on RTX 3090 (the GPU type of the 5% and 20% columns), as the T27b plan fixed. T27b also re-ran the 10% masks
on another machine (cml27; cells.csv lines 433–441 for Face-5%, 442–450 for Voice-1%, 可引用 = 否).
The Face-5% rerun rows store only target accuracy (no G or interval); its target accuracies differ from T16 by
at most 0.7 points. The Voice-1% rerun differs from T18 by at most 0.9 points in Δ over the
nine tasks (voice emotion −14.5 vs −13.9;
voice age −2.4 vs −3.1). The T27b report
(`docs/test-plan.md`) compares Voice thresholds against the rerun, not T18; verdicts are the same either way.
Voice-5% at 5/20% (T27b secondary, lines 487–513) is not in this table.

## tab_app_allpos.tex (appendix)

Zeroing at all positions (T27a: Scene-5%, **Face-5%**, Voice-1%; test set, same items as the main table)
and the redesigned Face mask (T28: B_all_excl 2%, exclusion of five voice attributions done separately in
the pre/media/post segments, all positions, unused T19 test items — so its n and intact accuracies differ
from the other columns). All nine tasks with Δ [95% CI]; own task bold; off-target outside the limit
underlined. Last row: own Δ of the same mask zeroed at media tokens only (T15, T16, T18). T28's design came
after seeing T27a (criterion pre-registered before its result).

## tab_app_ravdess.tex (appendix, `table*`)

Face and Voice lesions alone and together. Columns: Face-1% (CREMA-D nine tasks = T27d; RAVDESS and audio-visual
rows added post hoc on 2026-12-21), Face-5% (pre-registered), Voice-1%, and the union Face-5% ∪ Voice-1%
(BC_media, 5+1; no union with Face-1% was run). Rows "AV emotion, video only" (§) = T29: Face-1% zeroed
only at the video span of the audio-visual clip. CREMA-D block: the nine test tasks
(Face-5% = T16, Voice-1% = T18, union = T20a) and the audio-visual emotion task (‡, T21: same clip with face
and voice, zeroed at both media segments). RAVDESS block (T20b, 24 actors never used): the five
pre-registered tasks, the two intensity tasks (∗, T20c, descriptive, not in the criterion) and audio-visual
emotion (‡, T21). Δ [95% CI], own task(s) bold, off-target outside the limit underlined; "Pass" = criterion
over the pre-registered tasks (nine on CREMA-D, five on RAVDESS; the union's own tasks are both emotions).
Units: actors (CREMA-D 22, RAVDESS 24) except Scene/Object (images). AV rows are not part of any pass row.

## tab_app_dailyomni.tex (appendix)

Daily-Omni (T27c): 1,197 four-choice questions on 684 videos (four options), masks zeroed at video and audio
tokens. Columns: Scene-5%, Face-1% (added post hoc after the 5% result was read; RTX 4500 Ada, the other
13 runs RTX 3090), Face-5% (pre-registered), Voice-1%. First row = all questions (pre-registered criterion 1: Δ ≥ −5 or
interval contains 0; met by all four); the six question types are descriptive (criterion 2, no correction).
Δ [95% CI], intervals resample videos. Question-type names are Daily-Omni's own (English in the source).

## tab_app_text.tex (appendix, `table*`)

Text emotion (T23, exploratory): MELD (English, 300 utterances, 165 dialogues as units), CPED (Chinese,
600, 488 dialogues) and TREC question classification (500, non-emotion control). Same neurons as
the paper's **Face-5%** (26,522) and Voice-1% (5,304), zeroed on the quoted sentence ("quote") or on the whole prompt
(stress test). Δ = target − mean random from the `目標 − 隨機` column of text_and_shared.csv (checked equal to
−G); intervals are that column's 下界/上界. AUROC ×100, six-class one-vs-rest on option logits. Accuracy
here is first-token accuracy restricted to option numbers (as in T24–T26), not the generated accuracy of
the main table.

## tab_app_shared.tex (appendix, `table*`)

Cross-modal "shared emotion" candidates, T24 (D: 530 neurons, D1: 5,304; localized jointly on face and voice)
and T25 (E: 530; face, voice and MELD-train text). Exploratory (Codex, checked by rayhuang). Zeroed at all
positions after the stimulus. Six-option first-token accuracy restricted to option numbers (not the main
table's generated accuracy). Per mask: Δ accuracy, Δ AUROC ×100 [95% CI], Δ neutral-answer rate (points);
all target − mean of three layer-matched random masks (`目標 − 隨機`). CREMA-D rows use 300 items per task
(22 actors), MELD 300 (165 dialogues), CPED 600 (488). Bottom: largest control |Δ| over the eight non-emotion
controls (TREC, face/voice sex, face/voice age, sentence, scene, object) and largest rise in invalid first
tokens, then the pre-registered T24 candidate criterion (`doc/codex/plan.md`: AUROC drop ≥ 5 points with
upper bound < 0 on face, voice and MELD; controls within ±5; invalid-answer rise < 5), which E inherits:
D fails on AUROC drop on Face emo., MELD (EN); D1 fails on AUROC drop on MELD (EN), invalid answers; E fails on AUROC drop on MELD (EN). Neutral-rate rises on face and voice range from +14.0 to
+42.3 points: the "shift toward neutral" pattern. E's intact reference is its own batch (intact
accuracy differs from D/D1 by at most 0.7 points on the four emotion inputs; see shared.md).
T26 is in tab_app_shared_t26.tex.

## tab_app_shared_t26.tex (appendix)

T26: is E an "emotion judgement" set? Pre-registered in docs/test-plan.md ("T26"). New data never used for
localizing E (RAVDESS, MELD dev, CPED valid, TREC test). E and D1 zeroed after the stimulus;
positive controls **Face-5%** (B) and Voice-1% (C) zeroed at the media tokens or the quoted sentence.
(a) five options without "neutral"; (b) matching a reference by felt emotion with no emotion words;
(c) same-format non-emotion matching. First-token accuracy over option numbers; Δ = target − random
(`目標 − 隨機`) [95% CI; actors, dialogues or items resampled]. Grey rows: intact accuracy below the
pre-registered floor (35% for a, 60% for b and c) = not interpretable; all of (b) is grey, so criterion 2 is
"n/i". ∗ Chinese rows descriptive. Criteria rows apply the pre-registered rules to E and D1 (computed):
E ✗, n/i, ✓,
D1 ✗, n/i, ✓ for criteria 1, 2, 3.
E passes only if 1–3 all hold. Key contrast for the text: E's six-option voice drop (tab_app_shared) vs the
five-option drop here. T26d (E_ar, E zeroed everywhere after the reference) is not shown (descriptive).
