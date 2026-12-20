# Part D: additional analyses after internal blind review (written 2026-12-14, after the results of Parts A-C were known, before any analysis below was run)
Post hoc by definition. They test whether the null results could come from label noise, from the base model or from the way the models were fitted. They do not replace Parts A-C; everything is reported whichever way it goes.
Sets: M = main set (414 patients, patient label). K = M restricted to cancer patients whose chosen nodule is a confirmed cancer, plus all patients without cancer. N = nodule-level set of Part C (665).
D1 Label noise: Questions 1 and 2 (primary contrasts) in K.
D2 Base model: Question 1 with size only as base; with size + slice thickness; original base; original base + age, sex, current smoking; that + reader texture and spiculation scores. Sets M, K, N.
D3 Contentious nodules: Question 1 with one nodule per patient chosen among nodules with >= 2 readers; base with size only and original base.
D4 Penalty: Question 2 with base variables left unpenalized and features penalized. All regions, sets M, K, N; 6-20 mm in M and N.
D5 Refit bootstrap (500 resamples of patients, whole cross-validation refitted, copies of a patient in one fold) for the two primary contrasts in M, with D4 models for Question 2. Spread over the 10 CV repeats.
D6 Direct contrast ring minus control ring with CI in all sets (D4 models). Count control rings with lung fraction < 0.95 or not placed.
D7 Meaning of disagreement: Spearman of D with margin, spiculation, texture, suspicion, slice thickness, pixel spacing, size; odds ratio per SD with 95% CI; nonlinear term (spline of D, LRT 2 df).
D8 Repeatability after removing size, slice thickness, pixel spacing, manufacturer and kernel; reliability of the four-reader mean by Spearman-Brown from the pair-pair correlation.
D9 Calcified nodules (at least half of the readers report a calcification pattern) excluded: both primary contrasts in M.
