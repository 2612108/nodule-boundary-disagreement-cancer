"""Figure 6: fitted odds ratio of cancer by disagreement (spline of Part E), against the median, with pointwise patient-clustered 95% bands."""
import sys; sys.path.insert(0, "/path/to/project/src")
from partE import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
nc = lambda d: d[d.calc < .5].reset_index(drop=True); f, ax = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)
for a, (d, t) in zip(ax.flat, ((M, "A  Patient-level label, all nodules"), (nc(M), "B  Patient-level label, no calcified nodules"), (NN, "C  Nodule-level label, all nodules"), (nc(NN), "D  Nodule-level label, no calcified nodules"))):
    D = d.D.values; t5 = np.percentile(D, [5, 35, 65, 95]); c3 = lambda v: np.clip(v, 0, None) ** 3
    T = lambda v: np.column_stack([v] + [(c3(v - t5[j]) - c3(v - t5[2]) * (t5[3] - t5[j]) / (t5[3] - t5[2]) + c3(v - t5[3]) * (t5[2] - t5[j]) / (t5[3] - t5[2])) / (t5[3] - t5[0]) ** 2 for j in (0, 1)])
    b, V, _, mu, s = fit(np.column_stack([base(d), T(D)]), d.y.values, d.pid.values); x = np.linspace(*np.percentile(D, [5, 95]), 100); h = (T(x) - T(np.array([np.median(D)]))) / s[-3:]; e = h @ b[-3:]; se = np.sqrt(np.einsum("ij,jk,ik->i", h, V[-3:, -3:], h))
    a.fill_between(x, np.exp(e - 1.96 * se), np.exp(e + 1.96 * se), color="#0072B2", alpha=.18, lw=0); a.plot(x, np.exp(e), color="#0072B2", lw=1.8); a.axhline(1, color="black", lw=.8, ls="--"); a.set_yscale("log"); a.set_yticks([.05, .1, .25, .5, 1, 2, 4], ["0.05", "0.1", "0.25", "0.5", "1", "2", "4"]); a.minorticks_off(); a.set_ylim(.03, 4); a.set_title(t, loc="left", fontsize=9, fontweight="bold"); a.plot(D[d.y == 1], np.full((d.y == 1).sum(), .042), "|", color="#D55E00", ms=5, mew=.6); a.plot(D[d.y == 0], np.full((d.y == 0).sum(), .035), "|", color="#555555", ms=5, mew=.6); a.set_xlim(.08, .6)
for a in ax[0]: a.tick_params(labelbottom=True)
ax[0, 0].plot([], [], "|", color="#D55E00", ms=7, mew=1.5, label="Cancer"); ax[0, 0].plot([], [], "|", color="#555555", ms=7, mew=1.5, label="No cancer"); ax[0, 0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2, handletextpad=.1, columnspacing=.8)
for a in ax[1]: a.set_xlabel("Reader disagreement (1 − Dice)")
for a in ax[:, 0]: a.set_ylabel("Odds ratio of cancer vs median")
f.tight_layout(); f.savefig(f"{H}/manuscript/figures/Figure_6.png", dpi=600, bbox_inches="tight"); f.savefig(f"{H}/manuscript/figures/Figure_6.pdf", bbox_inches="tight"); print("FIG6")
