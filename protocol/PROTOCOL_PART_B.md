# Part B protocol: does a wider boundary help or add noise? (written 2026-12-14 VN, before any image feature was computed)
Already seen: Part A results on the same 414 patients (disagreement adds nothing; base AUC 0.918). Not seen: any CT feature of any region.

**Question.** When the region used to describe the nodule is widened, does discrimination of cancer improve, stay the same, or get worse, with nodule size held fixed?
**Units.** The 414 patients and nodules of Part A. Cancer label per patient.
**Regions (nested).** R1 core = voxels marked by all readers; R2 majority = at least half of the readers; R3 union = any reader; R4-R6 = majority + 2, 5, 10 mm (physical distance). Widened voxels must lie in the lung mask supplied with the dataset. If core or majority is empty, the voxels with the most votes are used.
**Features, identical for every region (12).** HU clipped to -1000..600: mean, SD, skewness, kurtosis, 10th/50th/90th percentiles, entropy (25-HU bins), fraction > -300 HU, fraction -700 to -300 HU, mean and SD of the gradient magnitude.
**Model.** Ridge logistic regression; penalty by inner 5-fold CV in {0.001, 0.01, 0.1, 1, 10}. Every model also contains the Part A base (size spline from mean reader volume, number of readers, slice thickness), so region size cannot act as a hidden size feature. 10 x 5-fold CV, averaged out-of-fold predictions, 2,000 patient bootstraps.
**Primary contrast.** AUC(majority + 5 mm) - AUC(majority).
- "Helps": gain >= 0.01 and lower 95% bound > 0. "Adds noise": upper bound < 0. Otherwise "no detectable effect".
**Secondary (descriptive, no correction).** The curve over R1-R6 against R2; R2 + separate 0-5 mm ring features against R2; the same with a ring of identical shape placed elsewhere in the lungs of the same patient (control for general lung disease); nodules of 6-20 mm.
