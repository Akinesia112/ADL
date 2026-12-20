# Reference verification status

Checked 2026-12-21. Sources were primary records: the arXiv API (title, full author list, abstract, comments), Crossref by DOI (venue, volume, pages), PubMed/PMC through NCBI E-utilities (abstracts, full text where in PMC), ACL Anthology, PMLR, ICLR proceedings, publisher pages. No search snippets were used for author lists.

Levels:
- **FULL TEXT**: full text read, or searched for the passages the citing sentence relies on.
- **ABSTRACT**: original abstract, or the post or page itself, read.
- **METADATA**: existence, authors, venue and year verified; content not read. For a classic, the attribution rests on secondary sources.
- **NOT FOUND**: not verified, so not in `refs.bib`.

Every key below is in `paper/refs.bib` (62 entries). `bibtex` with `ieeenat_fullname.bst` runs with no warnings.

## 1. References in `refs.bib`

### Lesion studies, neuron localization

| Key | Level | URL | Supports | Correction vs `docs/research-positioning.md` |
|---|---|---|---|---|
| honarmand2025dyslexia | FULL TEXT | https://arxiv.org/abs/2509.24597 ; https://proceedings.iclr.cc/paper_files/paper/2026/hash/4b03821747e89ce803b2dac590f6a39b-Abstract-Conference.html | t-statistic localizer (word images vs three non-word categories) on MLP `gate_proj` units. In Qwen2-VL-72B, ablating ~6.89% of units impairs reading while general visual and language abilities stay intact. Control: the same number of random units, chosen within each layer. Also run on Molmo-72B and Pixtral-12B. | **Published at ICLR 2026**: key says 2025, entry says 2026. Their random control is already layer-matched, so layer matching is not our novelty. |
| alkhamissi2025language | ABSTRACT | https://arxiv.org/abs/2411.02280 ; DOI 10.18653/v1/2025.naacl-long.544 | Language-selective units in 18 LLMs, found with the neuroscience localizer. Ablating them, but not random units, causes drastic language deficits. NAACL 2025. | — |
| alkhamissi2026topoomni | FULL TEXT | https://arxiv.org/abs/2606.09770 | Topo-Omni is fine-tuned from Qwen2.5-Omni-3B. Suppressing face-selective units in the vision encoder impairs face identification. No voice cluster suppressed, no emotion task, no random-unit control, no double dissociation. In the bib but **not cited yet**; useful for the novelty check. | New |
| yang2026aphasia | ABSTRACT | https://arxiv.org/abs/2607.11621 | Perturbs LLaVA 1.6 (layer, proportion, noise). Reproduces picture-naming error profiles of 278 people with aphasia: ≥6/7 categories for 97.8%, all 7 for 79.5%. | Confirmed. The perturbations include added noise, not only zeroing. |
| wang2026aphasia | ABSTRACT | https://arxiv.org/abs/2601.19723 | Component-level lesioning (MoE and dense) gives Broca/Wernicke-like regressions on WAB subtests. Subtype-targeted perturbations beat size-matched random perturbations. Text only. | Confirmed. Note: it does use random controls. |
| roll2026aphasias | ABSTRACT | https://arxiv.org/abs/2605.16222 | Zeroing parameters of five 1B-scale LMs gives the full range of symptoms (TAB), but in distributions largely distinct from humans. | Confirmed |
| zhao2026emotion | FULL TEXT | https://arxiv.org/abs/2601.03115 ; DOI 10.18653/v1/2026.acl-long.687 | Emotion-sensitive neurons (SwiGLU gate activations, zeroed by mask) in Qwen2.5-Omni-7B, Kimi-Audio-7B-Instruct and Audio Flamingo 3, on IEMOCAP, MELD and MSP-Podcast. Deactivating one emotion's neurons mainly hurts that emotion. Random baseline: same budget, 5 seeds. No visual input; no off-target tasks outside speech emotion recognition. ACL 2026, pp. 15056–15071. | Confirmed (same model, 7B). It is three models, not one. It **does** have random-neuron baselines. |
| lin2026crossmodal | ABSTRACT | https://arxiv.org/abs/2610.28189 | Cross-modal audio–text neurons in three LALMs for four acoustic attribute types (emotion, gender, language, …). Steering and deactivation show causal roles. | Confirmed |
| zhao2026culture | ABSTRACT | https://arxiv.org/abs/2510.24942 ; DOI 10.18653/v1/2026.eacl-long.155 | Ablating culture-sensitive neurons in three VLMs disproportionately harms questions about the matching culture. EACL 2026. In the bib, not cited. | New |
| goh2021multimodal | ABSTRACT | https://distill.pub/2021/multimodal-neurons/ ; DOI 10.23915/distill.00030 | "We report the existence of multimodal neurons in artificial neural networks" (CLIP), including emotion neurons. | — |
| schwettmann2023multimodal | ABSTRACT | https://arxiv.org/abs/2308.01544 ; DOI 10.1109/ICCVW60793.2023.00308 | "Multimodal neurons" that convert visual representations into text, in a frozen text transformer with a linear image projection. ICCV 2023 Workshops. | — |
| pan2024multimodal | ABSTRACT | https://arxiv.org/abs/2311.07470 ; DOI 10.18653/v1/2024.findings-acl.60 | Finds and edits multimodal neurons in multimodal LLMs (captioning). Findings of ACL 2024. | — |
| huang2024miner | ABSTRACT | https://arxiv.org/abs/2410.04819 | Modality-specific neurons in Qwen2-VL and Qwen2-Audio. Deactivating 2% of them sharply lowers performance. | No venue found; cited as arXiv |
| huo2024mmneuron | ABSTRACT | https://arxiv.org/abs/2406.11193 ; DOI 10.18653/v1/2024.emnlp-main.387 | Domain-specific neurons in MLLMs. EMNLP 2024. In the bib, not cited. | — |
| dai2022knowledge | FULL TEXT | DOI 10.18653/v1/2022.acl-long.581 | Knowledge attribution "based on integrated gradients" locates FFN neurons that express facts (§3.2). ACL 2022. | — |
| tang2024language | ABSTRACT | DOI 10.18653/v1/2024.acl-long.309 | Language-specific neurons found with LAPE. ACL 2024. In the bib, not cited. | — |
| geva2021keyvalue | ABSTRACT | DOI 10.18653/v1/2021.emnlp-main.446 | FFN layers act as key-value memories. In the bib for the Method section, not cited in Related Work. | — |
| dobs2022brainlike | FULL TEXT | https://pmc.ncbi.nlm.nih.gov/articles/PMC8926347/ | Dual-task CNNs: lesioning the filters most important for faces (ranked by ablation loss) impairs face but not object recognition, and vice versa. Random tasks give no segregation. | New |
| prince2024contrastive | ABSTRACT | DOI 10.1126/sciadv.adl1776 | In contrastive self-supervised models, lesioning face, body, scene or word-selective units gives "selective, dissociable recognition deficits". | New |

### Attribution and ablation methodology

| Key | Level | URL | Supports | Correction |
|---|---|---|---|---|
| sundararajan2017ig | ABSTRACT | https://arxiv.org/abs/1703.01365 ; PMLR 70:3319–3328 | Integrated gradients, from the sensitivity and implementation-invariance axioms. | — |
| nanda2023attribution | ABSTRACT (post read) | https://www.neelnanda.io/mechanistic-interpretability/attribution-patching | Attribution patching is a linear approximation to activation patching: `(clean_act − corrupted_act) * corrupted_grad_act`. | Page `datePublished` is 2023-02-04. Kramár et al. cite it as 2022; we use 2023. |
| syed2023attribution | ABSTRACT | https://arxiv.org/abs/2310.10348 ; DOI 10.18653/v1/2024.blackboxnlp-1.25 | Attribution patching (a linear approximation of activation patching) outperforms prior automated circuit discovery methods. | **Published 2024** (BlackboxNLP, pp. 407–416). The key says 2023, which is the arXiv year; the entry says 2024. |
| kramar2024atp | ABSTRACT | https://arxiv.org/abs/2403.00745 | AtP has two classes of failure modes that cause false negatives; AtP* fixes them while staying scalable. | arXiv only |
| zhang2024patching | ABSTRACT | https://arxiv.org/abs/2309.16042 | Activation-patching results vary with the metric and the corruption method; gives best-practice recommendations. ICLR 2024. | — |
| chan2022scrubbing | ABSTRACT (post read) | https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN | "Zero and mean ablations take your model off distribution in an unprincipled manner"; proposes resampling ablation. | Full author names come from common usage; the page lists some authors by handle (e.g. "Buck", "jenny"). |
| hase2021ood | ABSTRACT | https://arxiv.org/abs/2106.00786 | Removing input features creates out-of-distribution counterfactuals, which confounds feature-importance metrics. NeurIPS 2021. | Pages not verified, so omitted |
| morcos2018single | ABSTRACT | https://arxiv.org/abs/1803.06959 | "Class selectivity is a poor predictor of task importance" of units. ICLR 2018. | New: directly relevant to our activation-contrast localizer failing |

### Multiple-choice evaluation and response bias

| Key | Level | URL | Supports | Correction |
|---|---|---|---|---|
| zheng2024selectors | ABSTRACT | https://arxiv.org/abs/2309.03882 | LLMs prefer specific option IDs ("selection bias", from token bias); proposes PriDe debiasing. ICLR 2024. | — |
| pezeshkpour2024order | ABSTRACT | DOI 10.18653/v1/2024.findings-naacl.130 | Reordering options changes LLM accuracy by roughly 13% to 75% across benchmarks; calibration helps. Findings of NAACL 2024. | — |
| zhao2021calibrate | ABSTRACT | https://arxiv.org/abs/2102.09690 ; PMLR 139:12697–12706 | Few-shot instability comes from bias toward certain answers. Contextual calibration with a content-free input. | — |
| wang2024answerc | ABSTRACT | DOI 10.18653/v1/2024.findings-acl.441 | First-token option probabilities are severely misaligned with text answers in instruction-tuned LLMs. Caveat for any logit-based metric such as our AUROC. In the bib, not cited yet. **Recommend the Method or Limitations section cite it.** | New |

### Neuropsychology

| Key | Level | URL | Supports | Correction |
|---|---|---|---|---|
| teuber1955 | METADATA | DOI 10.1146/annurev.ps.06.020155.001411 | Commonly credited with coining "double dissociation" (Annu. Rev. Psychol. 6:267–296). Original not read; the attribution comes from secondary sources. | — |
| shallice1988 | METADATA | DOI 10.1017/CBO9780511526817 | Standard monograph on the inference from dissociations to functional architecture. Not read. | — |
| plaut1995double | ABSTRACT | PubMed 7629273 | A double dissociation (concrete vs abstract word reading) arises after damage to a connectionist network without separable components. | — |
| adolphs1994sm | ABSTRACT | PubMed 7990957 | Bilateral amygdala damage (one patient, SM): impaired recognition of fear and of multiple emotions in one facial expression; identity recognition spared. | The abstract says nothing about prosody. |
| adolphs1996cortical | ABSTRACT | PubMed 8922424 | 37 focal-lesion subjects. All recognized happy expressions normally. Impaired negative emotions (especially fear and sadness) correlate with right inferior parietal and right mesial anterior infracalcarine cortex. | Confirmed ("right mesial anterior infracalcarine", not "right medial occipital") |
| adolphs1999prosody | ABSTRACT | PubMed 10530728 | Two bilateral and seven unilateral amygdala patients. The bilateral patient whose lesion was restricted to the amygdala was entirely normal on emotional prosody; the other was normal on most measures. | The abstract does not name the patient SM. Only say "SM" if Calder 2001 or this paper's full text is checked. |
| adolphs2005eyes | ABSTRACT | PubMed 15635411 | SM's fear-recognition deficit stems from not using the eye region (no spontaneous fixations on eyes). It became "entirely normal" when she was told to look at the eyes. | Confirmed |
| anderson1998sp | ABSTRACT | PubMed 9858368 | SP (bilateral amygdala damage, basal ganglia intact) evaluates vocal fear normally but is impaired on facial expressions, including fear. "Analysis of nonverbal signals of fear from different input channels are dissociable." | No DOI in PubMed, so omitted. Crossref's guessed DOI is a different paper. |
| scott1997dr | ABSTRACT | PubMed 9000073 | DR (bilateral amygdala lesions): impaired perception of vocal-affect intonation despite normal hearing. Fear and anger are most affected, as in her facial-expression deficit. | Last author is Michael Johnson (Crossref misspells it "Johnsons"). |
| calder2000nk | ABSTRACT | PubMed 11036262 | NK (insula and putamen damage) shows a disgust-recognition deficit across multiple modalities. | — |
| calder2001fear | ABSTRACT | PubMed 11331919 | Review: signals of fear and disgust are processed by distinct neural substrates. | Not used as the source for SM's prosody claim, since I did not read the full text. |
| sheppard2021aprosodia | FULL TEXT | https://pmc.ncbi.nlm.nih.gov/articles/PMC8489691/ | 20 acute right-hemisphere stroke patients with receptive aprosodia; controls score 92.4% (SD 4.4) on facial expressions. **Cluster 1** (n=8, frontotemporal lesions) is the mildest, with poor Stage 2 matching of features to emotions; its "deficit did not appear to extend to other modalities as their mean accuracy on the facial expression task (78.8%) was relatively high". **Cluster 2** (n=6, subcortical) is impaired on everything, faces 50.7%. **Cluster 3** (n=6, posterior) has a Stage 1 acoustic deficit. | **Correction:** the positioning doc says cluster 1 "cannot hear pitch and other acoustic features" (Stage 1). The Results give cluster 1 a **Stage 2** deficit with good tone discrimination; Stage 1 is cluster 3. The paper's abstract orders the groups differently from its Results. Also, 78.8% is about 3 SD below controls: "relatively spared", **not normal**. |
| wright2018prosody | FULL TEXT (searched) | https://pmc.ncbi.nlm.nih.gov/articles/PMC6487306/ | Four patients (three right-hemisphere stroke, one FTD) with distinct selective impairments of components of affective prosody. The battery includes a face–emotion-label matching task. | Per-case face results were not extracted. Do not cite for spared faces. |
| hornak1996face | ABSTRACT | PubMed 8657356 | Ventral frontal damage: impaired facial and vocal expression identification, which "did not necessarily occur together in the same patients". | Confirmed |
| humphreys1993expression | ABSTRACT | PubMed 8455786 | Two patients. One is impaired at facial identity and at static expression but normal for expression from moving light-dot faces; the other is relatively good at identity but poor at expression from static and moving faces. | Confirmed |
| rapcsak1989anomia | ABSTRACT | PubMed 2797411 | Right temporal damage: selective impairment naming and pointing to facial expressions; perceptual and associative facial-emotion tasks intact. | Confirmed |
| rapcsak1993anomia | ABSTRACT | PubMed 8358598 | Second case (right middle temporal gyrus): a category-specific visual–verbal disconnection for facial emotions. | Confirmed |
| lindquist2014semantic | ABSTRACT | PubMed 24512242 | Three semantic-dementia patients perceive pleasant vs unpleasant but not discrete emotions (anger, disgust, fear, sadness), even without emotion words. | Confirmed |
| milesi2014atl | ABSTRACT | https://pmc.ncbi.nlm.nih.gov/articles/PMC4017134/ | Five anterior temporal lobectomy patients: impaired categorization of joy in all modalities; confused joyful with neutral faces. Group differences vanish after controlling for lesion size. Voice compensation is only surmised ("We can surmise"). | Confirmed |
| epstein1998ppa | ABSTRACT | PubMed 9560155 | The PPA responds selectively to scenes, weakly to single objects, not to faces. Spatial layout is the critical factor. | New |
| robin2017scene | ABSTRACT | PubMed 28437623 | Patient LH (topographical disorientation, landmark agnosia) is impaired on scene configuration but not scene surface properties, and intact on object geometry and surface. | Confirmed. The lesion site is not in the abstract. |
| mendez2003scenes | ABSTRACT | PubMed 12757910 | Right medial occipitotemporal stroke: cannot recognize scenes lacking salient landmarks; recognizes major landmarks, reads and draws maps, gives directions. | Confirmed |
| vanassche2016parahippocampal | ABSTRACT | PubMed 26909331 | A right PHC lesion gives mild topographic agnosia (familiar places). | Confirmed; object recognition not reported in the abstract |

### Model and datasets

| Key | Level | URL | Supports | Correction |
|---|---|---|---|---|
| xu2025qwen25omni | ABSTRACT | https://arxiv.org/abs/2503.20215 | Qwen2.5-Omni: Thinker–Talker architecture, block-wise audio and visual encoders, TMRoPE. 14 authors. | — |
| cao2014cremad | ABSTRACT | DOI 10.1109/TAFFC.2014.2336244 | CREMA-D. IEEE TAFFC 5(4):377–390. | — |
| livingstone2018ravdess | FULL TEXT (searched) | DOI 10.1371/journal.pone.0196391 | RAVDESS: 24 actors. The dataset is CC BY-NC-SA 4.0; the paper itself is CC BY 4.0. | — |
| zhou2017places | ABSTRACT | DOI 10.1109/TPAMI.2017.2723009 | Places database. TPAMI 40(6):1452–1464. | **Year 2018** (issue date): key says 2017 (online), entry says 2018 |
| feifei2004caltech101 | METADATA | DOI 10.1109/CVPR.2004.383 | Caltech-101 paper. CVPR Workshops 2004, p. 178. | — |
| zhou2025dailyomni | FULL TEXT (searched) | https://arxiv.org/abs/2505.17862 | 684 videos, 1,197 multiple-choice questions, 6 task families. Videos from AudioSet, Video-MME and FineVideo (YouTube). | arXiv only. The authors' own BibTeX uses year 2026 (v2, Mar 2026); we use 2025 (v1). |
| poria2019meld | ABSTRACT | DOI 10.18653/v1/P19-1050 | MELD: about 13k utterances from *Friends*. ACL 2019. | — |
| chen2022cped | ABSTRACT | https://arxiv.org/abs/2205.14727 | CPED: Chinese personalized and emotional dialogue dataset. | arXiv (also on TechRxiv); no peer-reviewed venue found |

Counts (62 entries): FULL TEXT (incl. searched) 9 · ABSTRACT (incl. post or page read) 50 · METADATA 3 (teuber1955, shallice1988, feifei2004caltech101) · NOT FOUND 0 in the bib.

## 2. Looked for and rejected, or not added

| Item | Reason |
|---|---|
| Bau et al. 2020 PNAS, "Understanding the role of individual units…" (DOI 10.1073/pnas.1907375117) | Exists. The scene-classifier unit-ablation result is not in the abstract and the full text is not in PMC, so not added. |
| Fu et al. 2026, arXiv 2606.17057 (DECODE, modality-specific neurons) | Exists, but it is about knowledge editing; not relevant enough. |
| "Category-selective neurons… vision vs vision-language models", arXiv 2502.16456 | Seen only in a search result; not verified. Not added. |
| Anderson & Phelps 1998 DOI | PubMed has none. Crossref's top hit 10.1097/00001756-199811160-00010 is a different paper (schizophrenia genetics). Cited without DOI. |
| MINER venue | No accepted venue found; cited as arXiv. |
| Hase et al. 2021 page numbers | Not verified; omitted. |
| Daily-Omni peer-reviewed venue | None found. Crossref title search returned unrelated EMNLP 2026 papers. |
| Teuber 1955 full text | Not accessible. Attribution of the term rests on secondary sources (Springer reference entry, Wikipedia, Davies 2010 as quoted). |
| SM's normal prosody, sourced from Calder 2001 full text in the positioning doc | Not re-verified (I read only the Calder 2001 abstract). Use adolphs1999prosody without naming SM, or check the full text first. |
| Sheppard 2021 cluster numbers in the positioning doc ("工具摘要") | Checked against the full text: 78.8% and 50.7% are correct, but cluster 1's processing stage is wrong (see §1). |
| Wright 2018 face results | Not found in the case descriptions read; not cited for faces. |

**Placeholder in another section:** `sections/01_intro.tex` line 6 cites `\cite{CITE:sheppard2021}`. Use `sheppard2021aprosodia`. That sentence also says these patients read faces "largely within the normal range". This is not supported: 78.8% vs controls 92.4% (SD 4.4). Suggested wording: "with relatively spared recognition of facial expressions". The same sentence attributes "no clear deficit for emotional prosody" to `adolphs1994sm`, which does not test prosody; add `adolphs1999prosody,anderson1998sp`.

## 3. Licences (for figures with actor faces or dataset images)

| Dataset | Licence and terms (quoted) | Frame or image in a non-commercial academic paper? | Attribution | Restrictions | URL |
|---|---|---|---|---|---|
| CREMA-D | "made available under the Open Database License … Any rights in individual contents of the database are licensed under the Database Contents License" (ODbL 1.0 / DbCL 1.0). DbCL grants "a worldwide, royalty-free, non-exclusive, perpetual, irrevocable copyright license" over the contents. Under ODbL a "Produced Work" includes "an image, audiovisual material"; "if you Publicly Use a Produced Work, You must include a notice". Share-alike applies to derivative databases, not to Produced Works. | **Permitted by the copyright licence.** | Notice that the content comes from CREMA-D (cite Cao et al. 2014 and name the ODbL). | **Actor consent for publishing their likeness: unclear.** Neither the repo nor the paper mentions consent or image use. | https://github.com/CheyneyComputerScience/CREMA-D (LICENSE.txt); https://opendatacommons.org/licenses/odbl/1-0/ ; https://opendatacommons.org/licenses/dbcl/1-0/ |
| RAVDESS | "released under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License, CC BY-NC-SA 4.0"; "Published academic papers should use the academic paper citation for our PLoS1 paper." The PLOS ONE paper (CC BY 4.0) says: "Facial images of several actors are displayed later in this manuscript. These individuals gave written informed consent, as outlined in the PLOS consent form, to publish these case details." Fig. 3 holds still frames of the eight emotions. | **Permitted** (non-commercial). | Cite Livingstone & Russo 2018. | **Share-alike:** an adapted frame (cropped, overlaid) must be shared under BY-NC-SA, which may clash with the proceedings' copyright terms. **Consent to publish likeness is documented only for the actors shown in the PLOS paper.** Reusing PLOS Fig. 3 frames is CC BY 4.0 with attribution. | https://zenodo.org/records/1188976 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC5955500/ |
| Places365 | "You will use the data only for non-commercial research and educational purposes. You will NOT distribute the above images. … including but not limited to your use of any copies of copyrighted images" | **Unclear, likely not permitted**: printing an image in a paper is distribution, and the images are third-party copyrighted. | Cite Zhou et al. | No redistribution; copyright stays with the original owners. | http://places2.csail.mit.edu/download-private.html |
| Caltech-101 | CaltechDATA record: "Creative Commons Attribution 4.0 International", which "allows re-distribution and re-use of a licensed work on the condition that the creator is appropriately credited." | **Permitted** under the record's licence. | Credit Fei-Fei Li, Marco Andreetto, Marc'Aurelio Ranzato, Pietro Perona (DOI 10.22002/D1.20086) and cite the paper. | The page says nothing about who holds copyright in the individual web-collected photos, so that is unclear. | https://data.caltech.edu/records/mzrjq-6wc02 |
| Daily-Omni | Hugging Face dataset card: `license: cc-by-nc-sa-4.0`. Videos are "sourced from AudioSet, Video-MME, and FineVideo" (YouTube). | **Unclear.** The CC licence covers the benchmark; the YouTube uploaders' copyright in the frames is not addressed. | Cite Zhou et al.; CC BY-NC-SA notice. | Share-alike; third-party video copyright; identifiable people. | https://huggingface.co/datasets/liarliar/Daily-Omni ; https://arxiv.org/abs/2505.17862 |

**Recommendation for the teaser:** do not show CREMA-D faces until actor consent for publication is confirmed with the dataset maintainers. If a real face is needed, use a RAVDESS frame of an actor shown in PLOS ONE Fig. 3, whose consent to publication is documented. Reproduce that frame unmodified, attribute it ("Livingstone & Russo 2018, CC BY 4.0"), and choose the model's example clip from the same actor and emotion. Keep any overlay outside the photo so it is not an adaptation. Use no Places365 images; draw scene examples from Caltech-101 (CC BY 4.0) or use icons.

## 4. Clinical facts for the Discussion

Safe to state:
1. After bilateral amygdala damage, SM was impaired at recognizing fear (and blends) in faces with identity recognition spared~\cite{adolphs1994sm}. Her fear recognition became normal when she was told to look at the eyes~\cite{adolphs2005eyes}.
2. Amygdala damage need not impair vocal emotion: SP was impaired on facial expressions but evaluated vocal fear normally~\cite{anderson1998sp}. A patient with amygdala-restricted bilateral lesions was normal on emotional prosody~\cite{adolphs1999prosody}.
3. After acute right-hemisphere stroke, 8 of 20 patients with receptive aprosodia had relatively high facial-expression accuracy (78.8%, controls 92.4%). Another 6 were impaired on both (faces 50.7%)~\cite{sheppard2021aprosodia}.
4. Combined face and voice deficits can be emotion-specific: fear and anger in DR~\cite{scott1997dr}, disgust in NK~\cite{calder2000nk}. After ventral frontal damage, face and voice expression deficits did not necessarily co-occur~\cite{hornak1996face}.
5. Happiness was recognized normally by all 37 focal-lesion subjects~\cite{adolphs1996cortical}. Temporal lobectomy patients confused joyful with neutral faces, and voice compensation was only conjectured~\cite{milesi2014atl}.
6. Expression naming can fail with perception intact~\cite{rapcsak1989anomia,rapcsak1993anomia}. Semantic dementia leaves valence but not discrete emotion categories~\cite{lindquist2014semantic}.
7. LH was impaired on scene layout but intact on scene surface properties and on object geometry and surface~\cite{robin2017scene}. The PPA responds to scenes far more than to objects~\cite{epstein1998ppa}.
8. Double dissociations can arise without modules~\cite{plaut1995double}, and lesioned LMs give symptom distributions largely distinct from patients'~\cite{roll2026aphasias}.

Must NOT state:
- That Sheppard's cluster-1 patients recognized faces "normally" or "within the normal range", or that their deficit was acoustic (Stage 1). It was Stage 2.
- That SM had normal prosody, citing adolphs1994sm (not in that paper), or naming SM in adolphs1999prosody, without checking the full text.
- That Milesi et al. showed the voice compensates for faces. They only surmised it.
- That any model layer or neuron set corresponds to a brain region, or that our lesions model stroke anatomy.
- That random-unit or layer-matched controls are new. Honarmand et al. (per layer), Zhao et al., AlKhamissi et al. and Wang et al. use random controls.
- That Zhao et al. lack random baselines or use one model. They have both baselines and three models; what they lack is visual input and off-target tasks.
- Anything about Wright 2018 face results.
