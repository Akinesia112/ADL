# Figures

Each figure is built by `paper/scripts/make_fig_<name>.py` (run from the repo root or from `paper/`;
`make gen` runs all scripts). Next to each PDF, `<name>.prov.csv` lists every plotted value with its source
file and 1-based line. Sign: Δ = lesion − mean of three layer-matched random masks (`adlpaper.delta()`).
Sizes below are read with `pdfinfo`. All figures except `fig_per_emotion` are saved at an exact size;
`fig_per_emotion` is saved with a tight bounding box.

| File | Size (in) | Script | Where | Label |
|---|---|---|---|---|
| `fig_teaser.pdf` | 3.25 × 2.30 | `make_fig_teaser.py` | body, Sec. 1, `\linewidth` | `fig:teaser` (Fig. 1) |
| `fig_framework.pdf` | 6.86 × 1.91 | `make_fig_framework.py` | body, `figure*` in `02_related.tex`, `\textwidth` | `fig:framework` (Fig. 2) |
| `fig_sweep.pdf` | 3.25 × 2.25 | `make_fig_sweep.py` | body, Sec. 5.3, `\linewidth` | `fig:sweep` (Fig. 3) |
| `fig_av.pdf` | 3.25 × 1.65 | `make_fig_av.py` | body, Sec. 5.4, `\linewidth` | `fig:av` (Fig. 4) |
| `fig_bias.pdf` | 3.25 × 1.25 | `make_fig_bias.py` | body, Sec. 5.5, `\linewidth` | `fig:bias` (Fig. 5) |
| `fig_per_emotion.pdf` | 3.23 × 1.89 | `make_fig_per_emotion.py` | appendix B.10, `\linewidth` | `fig:peremotion` (Fig. 6) |

## fig_teaser

Top band: the clinical double dissociation, drawn as a schematic (patients X and Y, no data). Bottom left:
schematic of one model with the Face lesion at video tokens and the Voice lesion at audio tokens. Bottom
right: Δ with 95% interval on facial and vocal emotion for Face-1% and Voice-1%, CREMA-D test set; dotted
line at Δ = −5. Pictograms are drawn; no dataset images.
Numbers: `cells.csv` 661, 662 (Face-1%, T27d) and 336, 337 (Voice-1%, T18).

## fig_framework

Method overview in five panels: (a) attribution per item, summed separately before, at and after the
media; (b) mean media-token score over the localizer items; (c) the specificity step (Scene: scene minus
object, each divided by its s.d.; Face and Voice: drop the top 10% by |ā| for the abilities to spare) and
the top r%; (d) zeroing at media tokens with layer-matched random masks; (e) the selectivity criterion, with
a bar chart marked "schematic". The script compiles the TikZ source `fig_framework.tex` with pdflatex.
Before building it checks the method facts against `results/runs/masks/<mask>/masks.json` and the `.npy`
masks, and writes the printed numbers from those files: neuron counts 26,522 / 5,304 / 5,304, 300 localizer
items, 10% exclusion, 3 random masks, 28 × 18,944 gate neurons.

## fig_sweep

Upper panel: own-task Δ with 95% interval against lesion size (0.01–50% of all gate neurons, log axis)
for Scene, Face and Voice, zeroed at media tokens, test set. Filled marker: selective over the nine tasks
(`adlpaper.selective()`); hollow: not. Rings mark the three reported sizes (Scene-5%, Face-1%, Voice-1%).
Dotted line: Δ = −5. Lower strip: selective range per family (Scene 5–20%, Face 0.1–50%, Voice 0.25–2%).
Rows: T27d for every size it ran, plus T15 (Scene 5%), T16 (Face 5%) and T18 (Voice 1% and 5%). The
`nine_task_lines` column of `fig_sweep.prov.csv` gives the nine rows behind each point.

## fig_av

Caption: "Audio-visual answers rest on the face." With both inputs, the Face-1% lesion is not compensated by
the intact voice, also when zeroed at the video tokens only; the Voice-1% lesion changes little. The
face + voice prompts have the video first; the audio-first run is in Tab. 13 (`tab_app_order`), not here.
Emotion accuracy (%) from the face only, the voice only, and face + voice, in two panels: CREMA-D test set
and RAVDESS (unseen actors). Bars per group: intact (white), Face-1% lesion, Voice-1% lesion; in the
face + voice group one more bar, Face-1% zeroed at the video tokens only. A dark horizontal line on each
lesion bar marks the mean of its three random masks. Dotted line: chance (16.7%, six options). In the
face + voice task the masks are zeroed at both media spans, except for the video-only bar.
Numbers (`cells.csv`): CREMA-D face and voice 661, 662 (Face-1%, T27d) and 336, 337 (Voice-1%, T18);
face + voice 403, 405 (T21); video only 885 (T29). RAVDESS face, voice, face + voice 378, 379, 385
(Face-1%) and 394, 395, 401 (Voice-1%), all T20; video only 884 (T29). `make_vals_fusion.py` prints the same
rows as `\val{fus.*}` and checks them against `fig_av.prov.csv`. Face-5% is not in this figure.

## fig_bias

Two rows, each lesion on its own CREMA-D test task: Face-1% on facial emotion, Voice-1% on vocal emotion.
Three panels: accuracy (%), share of "neutral" answers (%), macro AUROC from the option logits. Black tick:
intact; grey cross: mean of the random masks; coloured marker: lesion, joined to the random mean. Dotted
lines: chance accuracy (16.7%), the true share of neutral items (16.7%), AUROC 0.5.
Numbers: `cells.csv` 661 (Face-1%) and 337 (Voice-1%), columns for accuracy, neutral answers and AUROC; the
intact AUROC is not in `cells.csv` and comes from the T22 rows of `text_and_shared.csv` (lines 3, 15).

## fig_per_emotion

Recall (%) per emotion (anger, disgust, fear, happiness, sadness, neutral) on the CREMA-D test set. Left:
facial emotion under Face-1% (intact, random mean, lesion) and Face-5% (lesion only, open marker). Right:
vocal emotion under Voice-1%. Numbers: `paper/analysis/per_emotion.csv`, written by
`make_a_offline_b1.py`.
