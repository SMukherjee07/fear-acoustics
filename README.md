# Acoustics of Fear
Explainable audio analysis of what makes horror sound scary. Data: Freesound CC0/CC-BY previews (see meta/attributions.csv).

## Pre-registered hypotheses (written before any acoustic EDA)
- **H1 (roughness):** horror > tense > neutral in 30-150 Hz amplitude-modulation power ratio (roughness proxy).
- **H2 (spectral instability):** horror has higher spectral-flux variance and 2-5 kHz energy than tense.
- **H3 (explainability tax):** interpretable features separate horror from non-horror (tense+neutral) above chance under uploader-grouped CV, within 10 balanced-accuracy points of CLAP/PANNs embeddings.
- **Positive control (not a hypothesis):** screams > neutral speech on roughness. If this fails, the feature is broken.

## Analysis plan
- Unit = one 5 s clip (loudest window, LUFS -23, 22.05 kHz mono). Primary features frozen: roughness, spectral flux mean/var, 2-5 kHz energy, f0 jump rate, HNR, crest factor, loudness range.
- Primary family = H1 + H2 contrasts (horror vs tense, horror vs neutral). Effect sizes (Cliff's delta) with 10,000-resample bootstrap 95% CIs; permutation tests; Holm correction across the family.
- Classification: StratifiedGroupKFold (groups = Freesound uploader, k=5), metric = balanced accuracy, chance from label-permutation null. Logistic regression and EBM vs CLAP embeddings.
- Clip QC (00_data): within-class robust-z outlier flags on generic spectral features (centroid, rolloff, flatness, ZCR, <200 Hz fraction) plus informal listening. No hypothesis features (roughness, flux, 2-5 kHz, f0, HNR) are computed in 00_data.
- Anything not listed here is exploratory and will be labelled exploratory.
- Negative results will be reported.

## Known limitations
128 kbps MP3 previews (same for all classes); relevance-ranked retrieval from Freesound; class labels are uploader-assigned and only informally screened; clips under 5 s excluded.

## Amendment 1 (2026-12-10): made after generic-feature QC, before any hypothesis feature was computed
QC medians show horror/tense are low-frequency drones (centroid ~0.9-1.1 kHz, ~55% of energy <200 Hz) while the original `neutral` class is brighter (centroid ~1.6 kHz, 18% <200 Hz), so horror-vs-neutral is confounded with spectral balance. Changes:
- Added class `neutral_low` (calm low-register drones/pads) as a spectrally matched control.
- Primary contrasts for H1, H2 and H3 are now horror vs tense and horror vs `neutral_low`. Horror vs the original `neutral` is secondary/exploratory.
- Everything else unchanged.

## Amendment 2 (2026-12-10): made after generic-feature QC, before any hypothesis feature was computed
Amendment 1's `neutral_low` class did not achieve spectral matching (centroid ~2.2 kHz, n=22). It is superseded by `neutral_matched`:
- Pool = `neutral` + `neutral_low`. Each horror clip is matched 1:1, greedy nearest-neighbour without replacement, on log10 centroid, log10 rolloff and log10(low-energy fraction + 0.001), standardized by the horror SD (Euclidean distance).
- Caliper = the largest in {0.25, 0.5, 0.75, 1.0, 1.5} with max |SMD| <= 0.1 on the matching features.
- Primary contrasts: horror(matched subset) vs `neutral_matched`, and horror vs tense. Original `neutral` stays secondary/exploratory.
- If matched n < 40, the horror vs neutral contrast is reported as underpowered/exploratory; the rule is not loosened.

## Amendment 3 (2026-12-10): roughness feature frozen; Gate A outcome (controls only; no horror/tense/neutral clip analysed)
- Gate A on the first control sets FAILED as pre-specified (A1 and A2). Results on all controls: rough_ratio AUC 0.645 [0.50, 0.77], rho vs MoSQITo -0.03; rough_depth AUC 0.478, rho vs MoSQITo 0.371 [0.15, 0.55]; MoSQITo's own AUC(scream>speech) = 0.186. A local-normalisation variant (250 ms windows) gave no gain (dev rho 0.305 vs 0.349) and is discarded. Thresholds were not relaxed.
- Diagnostics: the control classes were contaminated (speech included synthetic oscillators, robot/alien voices, babble and street ambience; scream included a battle recording); rough_ratio tracks temporal density (rho 0.55 with active-frame share within screams); within speech, roughness falls as f0 rises (rho -0.29 / -0.38), consistent with pitch leakage into 30-150 Hz.
- Decisions: (1) `rough_depth` is the primary H1 feature (effective modulation depth in 30-150 Hz, code fearlib/roughness.py, sha256 3e0d530a1098); `rough_ratio` (the originally pre-registered form) is reported as a secondary, non-claimed result and is outside the primary Holm family. (2) A title/tag purity filter (fixed independent of roughness values, but written after seeing the outliers) was applied to all controls.
- Purified controls: own depth AUC(scream>speech) 0.487 [0.34, 0.64]; MoSQITo own AUC 0.163; rho(depth, MoSQITo) 0.396 [0.13, 0.62] on 56 clips. Positive control PREMISE FAILED: the Daniel-Weber model (MoSQITo) itself rates speech rougher than screams in this sample, so scream>speech is not a valid check; it is dropped. Gate rests on A0 (synthetic truth).
- Claim downgrade: A2 (rho >= 0.6) was NOT met on the purified controls either, so the feature is reported as a 30-150 Hz amplitude-modulation depth proxy moderately correlated with Daniel-Weber roughness, not as validated psychoacoustic roughness.
- Every variant tried on the controls is listed above.

## Amendment 4 (2026-12-10): features and confirmatory analysis frozen BEFORE any hypothesis feature is computed on horror/tense/neutral clips
- Code: fearlib/features.py (sha256 70ad6e7a9cd2) and fearlib/roughness.py (sha256 3e0d530a1098), tested on synthetic signals only.
- Primary features: `rough_depth` (H1; 30-150 Hz amplitude-modulation depth proxy, see Amendment 3), `flux_var` (H2; time-variance of level-invariant spectral flux, silent frames gated), `band_2_5k` (H2; fraction of spectral power in 2-5 kHz).
- Secondary/exploratory (reported, not in the confirmatory family): `rough_ratio`, `flux_mean`, `f0_jump_rate` (pitch steps >1 semitone per 23 ms frame, periodic clips only), `hnr_db`, `crest_db`, `loudness_range`.
- Primary family = 3 features x 2 contrasts = 6 two-sided tests: horror (all) vs tense (all); horror (the 79 matched clips) vs neutral_matched (their matched controls, meta/matched_controls.csv). Predicted direction: horror higher on every feature.
- Effect size: Cliff's delta (2*AUC-1) with 95% uploader-cluster bootstrap CI (5000 resamples). p-values: clip-level permutation test (20000 permutations, two-sided), Holm-corrected across the six.
- A contrast counts as SUPPORTED only if Holm p < 0.05 AND the bootstrap CI excludes 0 AND the sign is as predicted. Otherwise it is reported as not supported (negative results are published). Sensitivity: repeat excluding clipped clips (clip_frac > 0.005).
- Everything not listed here is exploratory and will be labelled exploratory.

## Amendment 5 (2026-12-11): classification analysis frozen before any model is fit to the real labels
- **Code:** fearlib/cv.py (sha256 642af1f5ec51); tested on synthetic data only (planted signal recovered, shuffled labels at chance). interpret 0.7.8, scikit-learn 1.6.1.
- **Tasks (positive class = horror).** A: horror (all 94) vs tense (84). B: horror (the 79 matched clips) vs non-horror = tense (84) + neutral_matched (79 controls, meta/matched_controls.csv). This narrows H3's "tense+neutral" to the spectrally matched controls (Amendment 2); the original `neutral` class is excluded, as are the 15 unmatched horror clips (no matched control; including them reintroduces the spectral-balance confound).
- **Features:** rough_depth, flux_mean, flux_var, band_2_5k, f0_jump_rate, hnr_db, crest_db, loudness_range. Excluded: rough_ratio and the matching features (centroid, rolloff, low-energy share). f0_jump_rate: training-fold median imputation plus a missing-indicator. All imputation and scaling are fit on training folds only.
- **CV:** StratifiedGroupKFold, k=5, groups = uploader, 20 seeds (0-19). Metric: balanced accuracy (BA) on pooled out-of-fold predictions per seed, averaged over seeds. Models output balanced-prior probabilities; threshold 0.5.
- **Models:** L2 logistic regression (class_weight=balanced; C in {0.01, 0.1, 1, 10} by inner grouped 3-fold CV on BA) and a main-effects EBM (`interpret`, interactions=0, other defaults; pairwise search dropped for run time).
- **Uncertainty:** 95% CI = uploader-cluster bootstrap (2000 resamples) of seed-averaged BA. Null: 200 (LR) / 100 (EBM) label permutations through the identical pipeline, one CV seed per permutation (conservative relative to the 20-seed observed value); p = (1 + #null >= obs) / (1 + N). A model is "above chance" iff CI lower bound > 0.5 AND p < 0.05.
- **Gate:** if neither model is above chance on task A, horror vs tense is declared near chance; the article is reframed around "fear is more than acoustics" and the synthesizer is kept as a demonstration, not a causal test.
- **Descriptive only (no tests):** standardized LR coefficients, SHAP (LR) and EBM term importances fit on all data; LR-only leave-one-family-out and single-family ablations (families: roughness {rough_depth}; spectral {flux_mean, flux_var, band_2_5k}; pitch/harmonic {f0_jump_rate, hnr_db}; dynamics {crest_db, loudness_range}), exploratory.
- **H3** is judged in 04_blackbox with the same fold structure (fearlib/cv.py): supported if the interpretable BA is above the null and within 10 BA points of the embedding BA. Everything else is exploratory.

## Amendment 6 (2026-12-12): embedding baselines (CLAP, PANNs) frozen before any real clip is embedded
- **Code:** fearlib/embed.py (sha256 e2e8a4e887d4), fearlib/cv.py (sha256 642af1f5ec51, unchanged). transformers 5.24.1, panns-inference 0.1.1, torch 2.14.1+cu130. Encoder smoke test on synthetic audio only.
- **Encoders (frozen, no fine-tuning, no layer selection, one extraction of all manifest clips):** CLAP `laion/clap-htsat-unfused` audio embedding (512-d, 48 kHz); PANNs Cnn14 AudioSet checkpoint via panns_inference, 2048-d embedding (32 kHz). Clips are the 22.05 kHz, -23 LUFS 5 s clips used everywhere else (resampled up by the encoder front-end; same for all classes).
- **Tasks A and B identical to Amendment 5** (same rows, labels, uploader groups and folds; verified against meta/oof_*.npz).
- **Sanity check (not a hypothesis):** scream vs speech with each encoder. Expected balanced accuracy >= 0.90. If either encoder falls below that, extraction is treated as broken and no other embedding result is interpreted.
- **Classifier:** cv.lr_fp, same CV as Amendment 5 (20 seeds, k=5, in-fold z-scoring), L2 logistic regression with C in [0.0001, 0.001, 0.01, 0.1, 1.0] (wider/stronger grid because dimensionality >> n; the interpretable LR keeps its Amendment 5 grid), C chosen by inner grouped 3-fold CV. No EBM on embeddings. CI = uploader-cluster bootstrap (2000); null = 100 label permutations, one CV seed each; "above chance" iff CI lower bound > 0.5 AND p < 0.05.
- **H3 verdict (formal test on task B, i.e. horror vs non-horror; task A reported alongside):** SUPPORTED iff the interpretable LR (Amendment 5, full feature set) is above chance AND BA(better of the two embeddings) - BA(interpretable LR) <= 0.10. The better embedding is chosen by BA, which is conservative against H3. Paired differences (uploader-cluster bootstrap, same resamples for both models) are reported per encoder as descriptive.
- **Explainability tax** = BA(embedding) - BA(interpretable LR). If an embedding is not above chance, no tax is defined and the result is stated as "this encoder does not separate the classes".
- Everything else (including any inspection of what the embeddings encode) is exploratory.

## Amendment 7 (2026-12-12): sanity gate applied per encoder; PANNs demoted (written after the scream-vs-speech sanity check, before any task A/B embedding result was computed)
- Amendment 6's gate (scream-vs-speech BA >= 0.90) gave CLAP 0.913 [0.864, 0.953] (pass) and PANNs 0.813 [0.739, 0.875] (fail). As written, either failure would void all embedding results.
- Diagnostics on scream/speech clips only: PANNs embeddings finite, no duplicate rows; PANNs' native AudioSet head separates scream from speech at AUC 0.866, so the forward pass works; 1207/2048 dims have zero variance on these clips (consistent with ReLU sparsity; not treated as a bug). CLAP classifies 14 of PANNs' 20 errors correctly, and several errors are clips whose content visibly does not match the class label (title inspection, post hoc): label contamination.
- Decision: the gate is applied per encoder; the 0.90 threshold is NOT lowered. CLAP passes and is the primary embedding. PANNs is reported for tasks A and B but labelled "failed sanity gate; exploratory" and excluded from the H3 verdict. H3 rule otherwise unchanged: supported iff interpretable LR is above chance AND BA(CLAP) - BA(interpretable LR) <= 0.10. H3 now rests on one encoder.
- Supplementary, descriptive only (not a gate): scream-vs-speech BA on the 81 purified clips (rough_controls_purified.csv, pure == True): CLAP 0.897 [0.831, 0.954], PANNs 0.877 [0.800, 0.939].


## Results to date (2026-12-12, original pipeline)
- **H1, H2 not supported:** all six confirmatory contrasts (Holm p 0.70-1.0); every CI includes 0.
- **Task A (horror vs tense):** LR BA 0.569, p = 0.075; EBM 0.542, p = 0.178. Gate: near chance.
- **Task B:** LR 0.573 [0.515, 0.632], p = 0.040; EBM 0.577 [0.522, 0.637], p = 0.0495.
- **H3 not supported:** CLAP 0.701 vs LR 0.573, gap 0.128 [0.048, 0.207], above the 0.10 margin. PANNs exploratory (Amendment 7).

## Amendment 8 (2026-12-12): methods correction, written after the 03/04 results and a code review of 3d55a79, before any corrected result is computed
- **Errors:** (1) imputation/scaling were fitted on the whole outer training fold before the inner C search (outer test folds were protected; EBM has no inner search); (2) observed BA averaged 20 seeds but each null score used one seed; Amendment 5 called this conservative, which is not guaranteed; (3) the null shuffled clips independently although only 4/113 (A) and 5/159 (B) uploaders have mixed labels; (4) caches were keyed by name only.
- **Correction (fearlib/cv_nested.py, sha256 eae77bcbf30a; cv.py unchanged):** preprocessing is fitted inside each inner training fold. Test statistic = mean BA over seeds 0-4, identical for observed and permuted labels. Null: whole uploader label vectors are exchanged among uploaders with the same clip count, which keeps class totals, within-uploader composition and cluster sizes (H0: an uploader's label composition is independent of its clips' features). Permutations: interpretable LR 999, EBM 199, embeddings 199. Cache names carry a data/config/code fingerprint.
- **Unchanged:** rows, folds, features, embeddings, C grids, 20-seed BA, uploader bootstrap CI, "above chance" rule, gate rule, H3 rule.
- **Reading:** original results remain the pre-registered record; corrected results are labelled as corrected. Where verdicts differ, both are reported and the article uses the one claiming less. The CLAP/PANNs sanity-gate decision (Amendment 7) is not re-decided.
- **H1/H2:** their permutation test was also clip-level. It is not rerun because every CI includes 0, so no permutation p-value could make a contrast SUPPORTED under Amendment 4.
- Ablations remain from the original pipeline (exploratory).

## Amendment 9 (2026-12-12): confound controls, before any control is computed
Diagnostics of CLAP's advantage, not hypothesis tests. Same tasks, folds, pipeline and null as Amendment 8; comparator = corrected CLAP results.
- **C1, metadata only:** LR on log1p(dur_orig), log1p(start_s), lufs_in, peak_limited, silence_frac (999 permutations).
- **C2, title only:** TF-IDF (word 1-2 grams, min_df = 2, sublinear tf, file extensions removed), C in {0.01, 0.1, 1, 10, 100} (199 permutations).
- **Reading C1/C2:** "comparable to CLAP" iff above chance AND BA >= BA(CLAP) - 0.03; "partial signal" iff above chance but lower; else "no detected signal". CLAP never receives titles, so C2 measures how labels track uploader text, not what CLAP uses.
- **C3:** CLAP was trained on LAION-Audio-630K, which includes Freesound and was assembled by 2022-11-05. Corrected out-of-fold predictions are split by Freesound upload date at 2023-01-01; CLAP BA, LR BA and paired gap are reported per side if the later side has >= 15 clips per class. A later-side CLAP CI above 0.5 means separability does not depend on clips CLAP could have trained on; a CI including 0.5 is inconclusive.

## Run order
pipeline.ipynb runs the analysis from the frozen clips: feature check, H1/H2 reproduction, embeddings, corrected classification, confound controls, figure. Data collection and matching were done in the earlier notebooks. Older amendments use their original file names.
