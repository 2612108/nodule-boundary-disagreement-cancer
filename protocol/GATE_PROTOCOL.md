# Gate protocol (written 2026-12-13, before any link between contour disagreement and cancer was computed)
Already seen: counts of nodules by type, reader number and cancer label (a reference table prepared earlier); the dataset documentation. Not seen: any contour or any disagreement value.

**Question.** Does disagreement between readers about the nodule boundary carry information about cancer beyond nodule size?
**Data.** LIDC-annot-NLST501 per-reader segmentations (TCIA, DOI 10.7937/y2dx-e334), 501 patients (152 cancer).
**Nodule.** Contours from different readers of one scan, clustered by overlap or centroid distance. Analysed: segmented by >= 3 readers.
**Label.** Cancer is known per patient. Primary unit = patient: the nodule with the most segmenting readers, ties broken by largest mean volume (rule does not use the label).
**Predictor.** D = 1 - mean pairwise Dice between readers.
**Size.** log equivalent-sphere diameter of the mean volume, as a restricted cubic spline (3 df); the number of segmenting readers and slice thickness are also in the base model.
**Primary test.** Logistic model base vs base + D, likelihood-ratio test, alpha 0.05, plus change in 10x repeated 5-fold cross-validated AUC with patient bootstrap 95% CI.
**Second step.** Same test with texture, margin, spiculation and mean reader suspicion added to the base.
**Sensitivity.** Mean surface distance between readers (mm), which depends less on size than Dice; nodules of 6 to 20 mm only.
**Go:** LRT p < 0.05 AND AUC gain >= 0.01 with lower CI bound > 0, and the same direction in the surface-distance analysis. **Otherwise stop**; no network is trained.
**Known limit.** The dataset excluded patients whose only cancer was pure ground-glass, so no claim about pure GGO cancer is possible.

## Amendment G1 (2026-12-13, download still running; no contour disagreement has been computed)
Two secondary analyses, exploratory. **The go/stop rule above is unchanged and does not use them.**
1. **Shape of disagreement.** For each analysed nodule, boundary radius per reader along 1,500 directions from the consensus centroid. Uniform part = mean over directions of the between-reader SD; uneven part = SD over directions of the between-reader SD. Both divided by the mean equivalent radius. Test: base + both parts vs base (LRT).
2. **Reader coupling.** Within a nodule, does a reader who draws a larger volume also give a higher suspicion score? Within-nodule correlation of (log volume, suspicion), bootstrap by patient.
Reason: idea added on 2026-12-14. A synthetic check (src/toy_decomp.py) showed that nested contours do not imply uniform disagreement, and that the angular (surface normal) measure depends on the smoothing width, so the direction-wise radius is used.

## Amendment G2 (before any contour disagreement was computed)
**Repeatability, secondary, reported first.** Nodules segmented by 4 readers: 1 - Dice within one random reader pair vs within the other pair (Spearman, averaged over the 3 possible pairings, patient bootstrap CI), raw and after removing log diameter. Reason: Z440 reported that disagreement in malignancy SCORES on LIDC hardly repeats between reader pairs (rho 0.049). The go/stop rule is unchanged, but low repeatability argues against using contour disagreement as a training label in step 2.
