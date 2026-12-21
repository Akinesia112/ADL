# Claims map

> **Second shift (43965df, 2026-12-21).** That merge inserted eight Face-1% RAVDESS rows at lines 378–385, one Face-1% audio-visual row at 403, and two T29 rows at 884–885. Rows C7, C14, C15 below carry the new numbers; other line numbers ≥ 378 written before this merge are 8 too low (≥ 395: 9 too low; ≥ 875: 11 too low), on top of the shift described next. The `.prov.csv` files are regenerated and always current.
>
> **Line numbers after 2026-12-21.** Merging origin/main (c1305a6) inserted seven Daily-Omni Face-1% rows at `cells.csv` lines 512–518. Line numbers ≥ 512 written in this file before that date are 7 too low (e.g. Face-5 Daily-Omni overall is now 519, Voice-1 526, Face-1 sweep rows 650–658). The regenerated `tables/*.prov.csv` files are authoritative.

Every claim in the paper, the experiment behind it, which lesion and size, and where the numbers live.
Line numbers are 1-based lines of `results/tables/cells.csv` unless another file is named
(`T&S` = `results/tables/text_and_shared.csv`).

## Conventions (binding for every section, table and figure)

- **Sign.** `cells.csv` stores `G = mean(random) − target` (positive = hurts more). The paper reports
  `Δ = target − mean(random) = −G`, so drops are negative, and the interval flips:
  `[lo, hi]_Δ = [−G_hi, −G_lo]`. Use `paper/scripts/adlpaper.py` (`delta()`), never retype numbers.
- **Main lesions.** Scene = `A_media_spec` 5% (26,522 neurons). Face = `B_media_excl` **1%** (5,304).
  Voice = `C_media_excl2` 1% (5,304). `B_media_excl` 5% (26,522) is the pre-registered Face size and is
  always labelled "Face-5%". Never print a Face-5% number as Face-1%.
- **Names in the paper.** `\LA` Scene, `\LB` Face, `\LC` Voice (`preamble.tex`); sizes as `\LBs{1}`.
  Internal IDs (T15, B_media_excl, …) appear only in the appendix experiment log.
- **Criterion** (the "selectivity criterion", internal name T8 rule): own task `Δ ≤ −5` and the 95%
  interval excludes 0; every other task `|Δ| ≤ 5` or its interval contains 0. Intervals: 2,000
  bootstrap resamples over actors (CREMA-D 22, RAVDESS 24), images, or videos (Daily-Omni).
- **Status words.** "pre-registered" = criterion and analysis written into `docs/test-plan.md` and
  committed before the result was read (internal registration, not a public registry — say so once).
  "post hoc" = chosen after seeing results. "descriptive" = reported without a pass/fail criterion.
  The `性質` column of `cells.csv` is the source of truth per row.

## Status of each main result

| Lesion | Size | Nine-task rows | Status to state in the paper |
|---|---|---|---|
| Scene | 5% | T15, 271–279 | pre-registered, test set, passes |
| Face | 1% | T27d, 643–651 | **post hoc size**: rows are part of the size sweep (`性質` = 只描述). Chosen after the sweep |
| Face | 5% | T16, 292–300 | pre-registered, test set, passes. Supplementary row / appendix |
| Voice | 1% | T18, 334–342 | **secondary test**: added after the validation results and written into `docs/test-plan.md` before any T18 test result was read (2026-12-15 09:16); read while the 5% primary run was still going; two Voice sizes were tried on test without correction; the primary 5% failed. `cells.csv` marks the rows 看過結果才加 (= after seeing validation). Confirmed on unused items T19, 352–360 (pre-registered criterion, designed after seeing 1% pass) |
| Voice | 5% | T18, 343–351 | pre-registered primary, **fails** (voice age Δ = −10.0) |

Reasons for Face-1% over Face-5% (state all three, they are the owner's):
1. same size as Voice-1% (5,304 neurons each);
2. Face-5% puts face emotion at 16.7% = chance for six options, with ~all answers "neutral" (line 294:
   neutral rate 0.998); Face-1% leaves 21.3% (line 645: neutral 0.938);
3. Face-1% off-target |Δ| ≤ 1.3 (max: voice age, line 651); Face-5% max 2.2 (voice emotion, line 295).

## Claims

| # | Claim | Experiment | Lesion, size | Rows | Status |
|---|---|---|---|---|---|
| C1 | Activation-contrast (Welch t) localizers are not selective: A-t 5% and B-t 0.1% do not lower their own task; C-t 5% lowers voice emotion (Δ −10.3) but also voice age (Δ −9.3); B-t 5% lowers voice, not face | T8 | t-masks `A` 5, `B` 0.1/5, `C` 5, zeroed at all positions | 65–100 | pre-registered (B 5% post hoc) |
| C2 | Per-item attribution finds causally relevant neurons but they are shared answer machinery: face-attr 1% lowers face (−21.1), voice (−26.3) and scene (−8.6); scene-attr 1% lowers scene (−56.7) and object (−30.0) | T11, T12 | `B_attr` 1, `A_attr` 1, all positions | 155–157, 185–188 | pre-registered |
| C3 | Subtracting the object attribution helps but still fails off-target at all positions: scene −22.8/−23.7, sentence −7.5, voice sex +6.7 | T12, T13 | `A_spec` 1, all positions | 193–196, 201–207 | pre-registered |
| C4 | Restricting to media tokens alone is not enough for emotion: face media-attr lowers face and voice together (val) | T14 | `B_media` 0.1–5, media | 214–233 (val) | pre-registered, validation only |
| C5 | Media-token attribution + contrast/exclusion gives three selective lesions (main table) | T15, T27d, T18 | Scene-5, Face-1, Voice-1 | 271–279, 643–651, 334–342 | see status table |
| C5b | Face-5% (pre-registered) also passes: face −20.8, others within 2.2 | T16 | Face-5 | 292–300 | pre-registered |
| C5c | Voice-5% (pre-registered primary) fails on voice age (−10.0 [−16.7, −2.4]) | T18 | Voice-5 | 343–351 | pre-registered, negative |
| C5d | Without the extra exclusions Voice fails: voice age | T17 | `C_media_excl` 1 | 313–321 | pre-registered, negative |
| C6 | Voice-1% replicates on unused test items: voice −14.0, others in range | T19 | Voice-1 | 352–360 | pre-registered criterion, post hoc design |
| C7 | New actors (RAVDESS, 24 actors): Face-1 lowers face emotion −24.7 [−28.1, −20.9] (post hoc), Face-5 −36.5 (pre-registered); Voice-1 lowers voice emotion −12.8; others in range | T20b | **Face-1** (main text, Tab. 3), Face-5 (appendix), Voice-1 | 378–382 (Face-1), 386–390 (Face-5), 394–398 (Voice-1) | Face-5 and Voice-1 pre-registered; Face-1 added post hoc on 2026-12-21 (性質 看過結果才加); Voice is candidate-grade; no age labels in RAVDESS |
| C8 | Lesioning Face and Voice together equals the two alone | T20a | Face-5 ∪ Voice-1 | 361–369 | pre-registered |
| C9 | Size sweep 0.01–50%: Face passes from 0.1% to 50% (so both 1% and 5% are inside the passing range); Voice passes 0.25–2%; Scene passes 5–20%. Layer-matched random masks do far less damage but are not harmless at 50% (largest drop below the intact model 6.4 points, voice sex, Scene family's random masks) — do not write "harmless" | T27d (+T15, T16, T18 rows for the sizes not rerun) | all three | 526–759 (citable rows), plus 271–279, 292–300, 334–351 | descriptive; 0.01% and 50% post hoc |
| C10 | Exclusion threshold 5/10/20%: Face-5 passes at all three; Voice-1 passes at 10 and 20, fails at 5 (voice age −5.3) | T27b | **Face-5**, Voice-1 | 451–468, 469–477, 487–495 (10% rerun rows 424–441 are check-only, not citable; cite T16/T18 for 10%) | pre-registered |
| C11 | Zeroing at all positions: only Scene-5 still passes (scene −11.9); Face-5 and Voice-1 fail. Two of the three off-target violations are gains, not losses: Face-5 voice emotion +8.0, Voice-1 voice sex +5.8; the third is Face-5 voice age −10.9 | T27a | Scene-5, **Face-5**, Voice-1, all positions | 397–423 | pre-registered, mostly negative |
| C12 | A redesigned Face mask (three-segment exclusion) passes at all positions: face −14.4 | T28 | `B_all_excl` 2%, all positions, unused items | 859–867 | pre-registered criterion, designed after C11 |
| C13 | No general damage: Daily-Omni (1,197 items) Δ within 1 pt for Scene-5, **Face-5**, Voice-1 | T27c | Scene-5, Face-5, Voice-1; zeroed at video and audio tokens | 505, 512, 519 (overall); 506–511, 513–518, 520–525 (types) | pre-registered for Scene-5, Face-5, Voice-1. **Face-1 arrived 2026-12-21** (origin/main c1305a6): Δ +0.4 [−0.6, 1.3], cells.csv line 512, post hoc (性質 = 看過結果才加), RTX 4500 Ada while the other 13 runs used RTX 3090. Main-text Tab. 3 now shows Face-1; the appendix table shows both sizes |
| C14 | The Face lesion also removes expression intensity (RAVDESS): face intensity → 50% (Face-5) and 50.5% (Face-1), chance = 50%; Voice lowers vocal intensity −10.7 | T20c | Face-5, **Face-1** (post hoc), Voice-1 | 383–384, 391–392, 399–400 | descriptive; appendix only |
| C15 | Audio-visual asymmetry: with face and voice together, the Face-1 lesion is not compensated by the voice (−20.0 CREMA-D, −28.9 RAVDESS; Face-5: −23.4, −45.9); Voice-1 is mostly compensated by the face (−3.7, −2.4). Zeroing Face-1 only at the video span gives nearly the same drop (−19.9 [−24.4, −16.1]; paired difference −0.1 [−0.8, 0.5]; RAVDESS −28.2, difference −0.6 [−2.0, 0.7]), so the override reading holds by T29's rule 1 | T21, T29 | **Face-1** (main text), Face-5 (appendix), Voice-1 | 403 (Face-1 AV), 385 (Face-1 RAVDESS AV), 404, 393 (Face-5), 405, 401 (Voice-1), 884–885 (T29); paired differences from `results/runs/t29_report.txt` lines 8, 17 | Face-5 and Voice-1 pre-registered (prediction of two-way compensation failed for Face); Face-1 rows post hoc; T29: design post hoc, rule written before any result (docs/test-plan.md, 2026-12-21 01:15), RAVDESS repeat descriptive |
| C16 | Accuracy misleads because the intact model already answers "neutral" on 55–56% of items; lesions push this to 79–100%. AUROC from option logits shows remaining discrimination | T22 + main rows | Face-1 (offline), Face-5, Voice-1 | neutral rates: 294, 645, 337; AUROC columns same rows; T&S 2–81 | exploratory |
| C17 | Bias correction on new actors: Face-5 17.7% → 35.9%, still 14.1 below equally corrected random (bias.json gives −14.1; the internal note rounds to 14.2) | T22 | **Face-5**, Voice-1 | `doc/codex/bias.json`, `doc/codex/t22_auc.md` | exploratory |
| C18 | Text emotion (MELD, CPED) is largely preserved under Face-5 / Voice-1 | T23 | **Face-5**, Voice-1, zeroed on the quoted sentence | T&S 82–141 | exploratory |
| C19 | Negative: no cross-modal "emotion judgement" neurons found; candidates mostly shift answers to neutral and fail without the neutral option | T24–T26 | D, D1, E | T&S 98–317 | exploratory, negative |
| C20 | Per-emotion profile of the Face-1 lesion | offline from T27d option logits | Face-1 | `paper/analysis/` (phase 1 output) | exploratory, offline |

## Pending (re-check `git fetch` at each phase)

Nothing is pending. All Face-1% follow-ups are on `origin/main` and merged into `paper`:

- Face-1% Daily-Omni — arrived at c1305a6 (2026-12-21); see C13.
- Face-1% on RAVDESS (T20b), Face-1% audio-visual (T21), and Face-1% zeroed only at the video span
  (T29) — arrived at 43965df (2026-12-21); see C7, C14, C15. Values: `paper/scripts/make_vals_f1.py`.
- The union lesion (C10, `BC_media` 5+1) exists only with Face-5% and is labelled so.
- Exclusion threshold (T27b) and all-position runs of the original masks (T27a) exist only with Face-5%
  and are labelled so in the appendix.

Not run (owner decision 2026-12-21): activation-magnitude-matched random masks and mean ablation.
State both as limitations.

## Numbers that are not in cells.csv

| Number | Source |
|---|---|
| T22 AUROC, neutral rates per dataset | `results/tables/text_and_shared.csv` (T22 rows), `doc/codex/t22_auc.json` |
| Bias-corrected accuracy | `doc/codex/bias.json` |
| T23–T26 | `results/tables/text_and_shared.csv`, `doc/codex/t23_t24.json`, `t25.json` |
| Layer distribution of the masks, neuron counts | `results/runs/masks/*/masks.json`, mask `.npy` |
| Attribution share by position (pre / media / post) | `docs/results-report.md` T11, T12 (recompute only if the attribution release is available) |
| Face-1% AUROC, neutral bias, per emotion | `paper/analysis/` (offline, from `results/runs/t14_test_media_B_media_excl_*_1`) |

## Offline Face-1% analysis (verified by the editor, 2026-12-21)

Source: `paper/analysis/` (commands in its README), values as `\val{b1.*}`, `\val{b5.*}`, `\val{c1.*}`.
CREMA-D test set only (22 actors, 600 items per task, 100 per emotion).

- **Which interval to print.** Nine-task tables and Δ accuracy: `cells.csv`. Anything about AUROC,
  neutral rate, per-emotion recall, or the bias correction: `paper/analysis/` (same bootstrap as
  `adl.emotion_auc`). The two bootstraps use different random streams; intervals differ by ≤ 0.2 pt and
  point estimates agree to four decimals. Never mix the two sources inside one sentence.
- **Bias correction is a different procedure from T22.** T22 fits per-option offsets on CREMA-D and
  applies them to RAVDESS. Face-1% had no RAVDESS runs when this was done (they arrived on 2026-12-21 and were not analysed this way), so `b1.*.cf.*` is cross-fitted within CREMA-D
  by actor and scores the restricted first-step choice. Label it as such; do not carry over the T22
  sentence that the correction costs the intact model accuracy (here intact goes up, 37.7 → 41.8).
- **Two intact runs.** Recall and neutral rate use generated answers (`baseline`); AUROC uses
  `logit_test_baseline`. They differ on 7/600 face items. Same convention as T22.
- Per-emotion intervals are wide (100 items per class) and uncorrected: exploratory.

| # | Claim | Values |
|---|---|---|
| C16a | Face-1%: macro AUROC 0.725 → 0.636 (random 0.725), Δ −0.089 [−0.114, −0.065] (interval from cells.csv, `rev.B.dauc.ci`; the offline stream gives [−0.116, −0.065]); neutral answers 56.0% → 93.8% | `b1.face.auc.*`, `b1.face.dauc`, `b1.face.neutral.*` |
| C16b | Without neutral (five-way), the deficit remains: Face-1% Δ AUROC −0.093; Voice-1% −0.088 | `b1.face.five.*`, `c1.voice.five.*` |
| C17a | Cross-fitted correction: Face-1% 21.3 → 28.8, still −11.7 [−16.5, −7.1] below equally corrected random | `b1.face.cf.*` |
| C20 | Per emotion, Face-1%: happy is the only non-neutral emotion still recognised (recall 74.0 under random lesions → 24.0; intact 73.0); Face-5% answers neutral to everything. Voice-1%: anger and fear drop most | `*.recall.*`, `*.drecall.*`, Fig. per-emotion |

## Editor rulings (phase 2)

- AUROC and ΔAUROC are printed on the 0–1 scale in the text and figures; the nine-task appendix table prints ΔAUROC ×100 and says so in its caption.
- Daily-Omni per-type intervals: under cells.csv none of the 18 type-by-lesion intervals excludes 0 beyond the limit; the internal report's "2 of 18 exclude 0" is not used.
- The first-round criterion reported the face–voice cell apart; the paper applies the eight-task rule to every round (stated in the method appendix).

## Editor rulings (phase 4, after review)

- **Voice-1% status, one account everywhere:** a secondary test, added after validation and written down before any Voice test result was read; the pre-registered primary size (5%) failed. Never "chosen after seeing test results"; that phrase is for Face-1% only. The `*` in the localizer table means "not a pre-registered primary analysis".
- **Stricter off-target rule** (whole 95% interval within ±5; `rev.strict.*`, post hoc, descriptive): Scene-5% and Face-1% pass; Voice-1% misses on voice age, Face-5% on face age. Sweep ranges under it are in Appendix B.2.
- **Interaction of the double dissociation** (`inter.*`, post hoc, actor bootstrap from saved predictions): −28.1 [−33.1, −23.2].
- **What the dissociation shows:** a face-specific and a voice-specific remainder at media tokens, partly by construction. Not "the model separates the two abilities".
- **Negative result wording:** without a neutral option the larger candidate set (D1) still lowers faces and voices but not text; a shared audio-visual stage after the stimulus is not excluded.
- **Random lesions:** "no task lowered by more than 6.7" is the mean of three seeds; a single seed reaches 11.2 (`rev.rnd.single.maxdrop`).
- **Exclusion-threshold table:** the Voice-1% 10% column is the same-GPU rerun (T27b rows marked 可引用=否), as the T27b plan fixed; the main T18 run is quoted in the caption.
- **Notation:** exclusion set 𝒮 (K is the number of options); option score q_k; mean media attribution ā in text and Fig. 2.
- Not done, stated as limitations: magnitude-matched random lesions, mean ablation, more than three random masks, a null-dissociation control, validation of the first-order attribution.
- **After the second audit (2026-12-21):** Voice-1% was written down "before any test result of this mask was read" (earlier Voice masks had been read on test; the 1% run was started while validation was still running). The T19 repeat is "a second draw of test items, unused by its first evaluation": only the emotion items had never been evaluated by any mask. Do not write "unused test items" or "before any test result".
