# Part E: follow-up of the nonlinear term (written 2026-12-14 after Part D showed P = .0036 for a spline of D, P = .0016 for nonlinearity, in the main set; before anything below was run)
Question: does disagreement, in nonlinear form, improve cancer discrimination, and is the association explained by benign calcified nodules (sharp edge, low disagreement)?
E1 Spline of D (3 df, knots at 5/35/65/95%) added to the original base: likelihood ratio test (M, K, M without calcified nodules) or patient-clustered Wald test (N, N without calcified), and AUC change by 10 x 5-fold CV with patient bootstrap. Same for the size-only base in M.
E2 Cubic polynomial of D instead of the spline in M (dependence on the functional form).
E3 Shape: odds ratio at the 10th, 25th, 75th, 90th percentile of D against the median, in M, K, N and without calcified nodules.
Reading rule: the original criterion (gain >= 0.01, lower bound > 0, P < .05) in M, with the same shape in N. Anything less is reported as an exploratory association that did not translate into discrimination. Reported whichever way it goes.
