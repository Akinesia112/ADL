# Figures

Each figure is built by `paper/scripts/make_fig_<name>.py`. Run it from the repo root or from `paper/`.
Every plotted number comes from `results/tables/cells.csv` through `adlpaper.py`. The intact AUROC in
`fig_bias` comes from the T22 rows of `text_and_shared.csv`. `<name>.prov.csv` lists each plotted
value with its source file and 1-based line. Figures are drawn at their final size, so include them at
`width=\columnwidth` or `width=\textwidth` without further scaling.

| File | Size (in) | Script |
|---|---|---|
| `fig_teaser.pdf` | 3.25 × 2.30 | `make_fig_teaser.py` |
| `fig_framework.pdf` | 6.88 × 1.92 | `make_fig_framework.py` (TikZ source `fig_framework.tex`, pdflatex) |
| `fig_sweep.pdf` | 3.25 × 2.25 | `make_fig_sweep.py` |
| `fig_bias.pdf` | 3.25 × 1.85 | `make_fig_bias.py` |
| `fig_av.pdf` | 3.25 × 1.80 | `make_fig_av.py` |

## fig_teaser

**What it shows.** The top band is the clinical logic. Patient X has impaired face-emotion recognition
and spared voice-emotion recognition; patient Y shows the reverse. Below it is a schematic of the lesion,
with gate neurons zeroed only at the video tokens or only at the audio tokens. On the right is the measured
crossover: Δ with 95% CI on face emotion and voice emotion for Face-1% and Voice-1%. The pictograms are
drawn, with no dataset images.

**The caption must state:** CREMA-D test set; Face-1% and Voice-1% (5,304 neurons each); Δ = lesion −
mean of 3 layer-matched random masks; the schematic puts video and audio in one prompt only for
illustration, because each test task has one medium; patients X and Y are generic. Cite the cases in the
text, for example SM/SP for X and right-hemisphere stroke for Y (see `docs/research-positioning.md`).

**Draft caption.** *Neuropsychology infers separable functions from double dissociations: one patient
loses facial but not vocal emotion recognition, another the reverse. We reproduce this pattern inside one
omni-modal model. Zeroing 1% of MLP gate neurons only at video tokens (Face lesion) lowers facial emotion
accuracy by 16.2 points and leaves vocal emotion intact. The Voice lesion, zeroed only at audio tokens,
does the reverse. Δ is accuracy relative to layer-matched random masks, CREMA-D test set, 95% CI over
actors.*

## fig_framework

**What it shows.** (a) Per-item attribution a_i = Σ_t g_{i,t} ∂m/∂g_{i,t}, summed separately over the
tokens before the media, the media tokens, and the tokens after them. (b) The score is the mean
media-token attribution over the 300 localizer items. (c) Making the score specific (Scene: z(scene) −
z(object); Face and Voice: exclusion), then the top r%. (d) The chosen neurons are zeroed only at
media-token positions, with 3 layer-matched random masks as the control. (e) The selectivity criterion.
The bar chart in (e) is labelled schematic and its values are invented. The script reads the neuron
counts, item count, exclusion share and number of random masks from `results/runs/masks/*/masks.json`
and the `.npy` masks, and checks the method facts there before building.

**The caption must state:** m is the log-probability of the correct option's index, normalized over the
option indices only; z(s) = s / sd(s), which is a scaling with no mean subtracted; exclusion uses the
other task's media-token attribution; "answering at all" is the log-odds of answering with an option
index on voice-age items, which catches refusals; the main sizes are Scene 5%, Face 1% and Voice 1%.

**Draft caption.** *Method. (a) For each localizer item we estimate how much zeroing each gate neuron
would lower m, the log-probability of the correct option, with a first-order attribution summed
separately over the tokens before, inside and after the media. (b) A neuron's score is its mean
attribution at the media tokens. (c) We make the score specific to one ability. For Scene we subtract
the standardized object score. For Face and Voice we drop the neurons in the top 10% of |score| for the
abilities the lesion must spare, then keep the top r% of the rest. (d) The chosen neurons are zeroed only
at the media-token positions and compared with three random masks that match the lesion's neuron count in
every layer. (e) A lesion is selective if its own task drops by at least 5 points (CI excluding 0) while
all eight other tasks stay within ±5 points or their CI contains 0.*

## fig_sweep

**What it shows.** Own-task Δ with 95% CI against lesion size, 0.01–50% on a log axis, for the three
families. Filled markers pass the selectivity criterion over the nine tasks (`adlpaper.selective()`);
hollow markers fail. Rings mark Scene-5%, Face-1%, Voice-1% and Face-5% (pre-registered). The lower
strip shows the passing range per family: Scene 5–20%, Face 0.1–50%, Voice 0.25–2%. Sizes 0.01% and 50%
are greyed and labelled post hoc. The dotted line marks Δ = −5.

**The caption must state:** test set, media tokens. The rows mix experiments: the sweep T27d, plus T15
(Scene 5%), T16 (Face 5%) and T18 (Voice 1% and 5%) for the sizes the sweep did not rerun. This is
descriptive, and 0.01% and 50% were added post hoc. 1% = 5,304 neurons and 5% = 26,522. Face-1% and
Face-5% both lie inside Face's passing range. Face at 10–50% passes even though some off-target |Δ|
reach 6.9–8.7 (face age), because those intervals contain 0. The Voice failures from 5% up are voice age
or voice sex, and the Scene failure at 50% is voice sex (+5.8).

**Draft caption.** *Lesion size. Own-task Δ (95% CI) for each family at 0.01–50% of the 530,432 gate
neurons, CREMA-D, Places365 and Caltech-101 test sets, zeroed at media tokens. Filled markers satisfy
the selectivity criterion on all nine tasks; the bars below give the passing range. Rings mark the
operating points used in the paper: Scene-5%, Face-1% and Voice-1%, plus the pre-registered Face-5%. Both
Face sizes lie well inside Face's passing range (0.1–50%). Voice is selective only at 0.25–2%: larger
masks also impair voice age or voice sex. Sizes 0.01% and 50% were added post hoc.*

## fig_bias

**What it shows.** Each lesion is shown on its own CREMA-D test task. For Face-1%, Face-5%, Voice-1% and
Voice-5% the figure plots accuracy, the share of "neutral" answers and macro AUROC from the option
logits, each for the intact model, the random-mask mean and the lesion. Dotted lines mark chance:
16.7% accuracy (six options) and AUROC 0.5.

**The caption must state:** CREMA-D test set (600 items, 22 actors). Face-1% comes from the T27d sweep
(post hoc size); Face-5% and Voice-5% are pre-registered. Voice-5% fails the criterion on voice age and is
shown here only for the bias. The intact neutral rate is 56% for face and 55% for voice. Under the
lesions it rises to 93.8%, 99.8%, 78.7% and 96.2%.

**Draft caption.** *Accuracy alone is misleading. The intact model already answers "neutral" on 55–56%
of CREMA-D test items, and each emotion lesion pushes this to 79–100%. Accuracy therefore bottoms out
at chance (16.7%) for the 5% lesions, while macro AUROC from the option logits shows that some
discrimination survives (Face-5%: 0.58, Voice-5%: 0.55). The 1% lesions lower AUROC less (Face 0.64,
Voice 0.69). Black ticks are the intact model; crosses are the mean of three layer-matched random masks.*

## fig_av

**What it shows.** Emotion accuracy with the face only, the voice only, and both together, for the
intact model, Face-5% and Voice-1%. A grey bar marks the mean of each lesion's three random masks. The
two panels are CREMA-D test and RAVDESS (24 new actors). Face is labelled Face-5% in the figure.

**The caption must state:** the Face lesion here is **Face-5%**, because the audio-visual (T21) and
RAVDESS (T20) runs exist only for that size; Face-1% is pending. In the audio-visual task both masks are
zeroed at the video and the audio tokens, so Face-5% also acts on the audio tokens there; video-only
zeroing has not been run. Unimodal CREMA-D bars come from the main nine-task rows (T16, T18). The
compensation predicted before the run did not occur for Face.

**Draft caption.** *Face and voice together. Given only the face, the Face-5% lesion drops emotion
accuracy to chance. Adding the intact voice does not help: the audio-visual accuracy also falls to
chance (CREMA-D −23.4, RAVDESS −45.9 points relative to random masks), and the model answers "neutral".
The Voice-1% lesion costs 13.9 points with the voice alone but only 3.7 (CREMA-D) and 2.4 (RAVDESS)
when the face is also shown. In the audio-visual task the masks are zeroed at both video and audio
tokens. RAVDESS: 24 actors not used anywhere else.*

Numbers in the draft captions should be set with `\val{}` from the prose scripts, not typed. The values
above are for checking only and match `cells.csv` lines 294, 337, 346, 395, 396, 385, 393, 645 and 646.
