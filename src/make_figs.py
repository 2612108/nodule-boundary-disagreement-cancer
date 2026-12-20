"""Figures 1-5 of the manuscript. Numbers come from results/*.json and *.csv; CT images from the public NLST series.
Example nodules are chosen by a fixed rule, not by eye: 4 readers, diameter 8-20 mm, nodule-level label known, D closest to the 10th or 90th percentile of D in that group."""
import json, os, numpy as np, pandas as pd, pydicom, SimpleITK as sitk, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from scipy.ndimage import distance_transform_edt as edt
H = "/path/to/project"; OUT = f"{H}/manuscript/figures"; V = "/path/to/nlst/volumes"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
J = lambda n: json.load(open(f"{H}/results/{n}.json")); G, B, C = J("gate"), J("partB"), J("partC")
N = pd.read_csv(f"{H}/results/nodules.csv", dtype={"pid": str}); P = pd.read_csv(f"{H}/raw/LIDC-annot-NLST501-patients.csv", dtype=str)
X = N[N.n_readers >= 3].sort_values(["pid", "n_readers", "vol"], ascending=[True, False, False]).drop_duplicates("pid").merge(P[["pid", "nlst_diagnosis"]], on="pid"); X["y"] = (X.nlst_diagnosis == "cancer").astype(int)
COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]; LS = ["-", "--", "-.", ":"]
def save(f, n): f.savefig(f"{OUT}/{n}.png", dpi=600, bbox_inches="tight"); f.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight"); plt.close(f)
def fig1():
    f, ax = plt.subplots(figsize=(7.2, 6.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 92)
    def box(x, y, w, h, t, b):
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=1.6)); ax.text(x + w / 2, y + h - 1.6, t, ha="center", va="top", fontsize=9.5, fontweight="bold"); ax.text(x + w / 2, y + h - 5.4, b, ha="center", va="top", fontsize=8.5, linespacing=1.3)
    arr = lambda a, b, c, d: ax.annotate("", (c, d), (a, b), arrowprops=dict(arrowstyle="->", lw=1.4, color="black", mutation_scale=12))
    box(20, 79, 60, 12, "LIDC-annot-NLST501", "501 patients (152 with lung cancer), one CT scan each\nfour independent readings per scan")
    box(20, 62, 60, 12, "Contours grouped into nodules", "3,323 nodules in 492 patients\n9 patients had no segmented nodule")
    box(20, 45, 60, 12, "Nodules contoured by at least three readers", "948 nodules in 414 patients\n78 patients had no such nodule")
    box(0, 24, 47, 15, "Main analysis (patient-level label)", "One nodule per patient\n414 nodules\n149 patients with cancer")
    box(53, 24, 47, 15, "Sensitivity analysis (nodule-level label)", "37 nodules not linked, 246 of unknown status\nexcluded (53 patients)\n665 nodules, 112 cancers, 361 patients")
    box(0, 1, 100, 16, "Same two questions in both analyses", "1. Does reader disagreement (1 − Dice) add information to a model with nodule size?\n2. Does a wider region help? Core, majority, union, majority + 2, + 5 and + 10 mm\nNodule size is in every model")
    arr(50, 79, 50, 74); arr(50, 62, 50, 57); arr(35, 45, 23.5, 39); arr(65, 45, 76.5, 39); arr(23.5, 24, 23.5, 17); arr(76.5, 24, 76.5, 17)
    save(f, "Figure_1")
def load(r, fs):
    im = sitk.ReadImage(f"{V}/{r.series}.nii.gz"); o, sp, D = im.GetOrigin(), im.GetSpacing(), im.GetDirection(); A = sitk.GetArrayFromImage(im); m = {}; lung = np.zeros(A.shape, bool)
    w = dict(zip(r.readers.split("|"), [[float(i) for i in x.split(",")] for x in r.fids.split("|")]))
    for f in fs:
        d = pydicom.dcmread(f); px = d.pixel_array; px = px[None] if px.ndim == 2 else px; lab = {s.SegmentNumber: s.SegmentLabel for s in d.SegmentSequence}; k0 = str(d.ContentCreatorName); q = np.zeros(A.shape, bool)
        for k, g in enumerate(d.PerFrameFunctionalGroupsSequence):
            z = int(round((float(g.PlanePositionSequence[0].ImagePositionPatient[2]) - o[2]) / (sp[2] * D[8]))); L = lab[g.SegmentIdentificationSequence[0].ReferencedSegmentNumber]
            if L == "Lung": lung[z] |= px[k] > 0
            elif float(L.split()[-1]) in w.get(k0, []): q[z] |= px[k] > 0
        if q.any(): m[k0] = q
    return A, sp, m, lung
def view(A, sp, m, half):
    v = sum(x.astype(int) for x in m.values()); z = int(np.argmax((v * 2 >= len(m)).sum((1, 2)))); c = np.argwhere(v[z] > 0).mean(0); n = int(round(half / sp[0])); y, x = [int(round(i)) for i in c]
    y, x = max(n, min(A.shape[1] - n, y)), max(n, min(A.shape[2] - n, x)); return z, slice(y - n, y + n), slice(x - n, x + n)
def show(ax, I, sp):
    n = I.shape[0]; ax.imshow(np.clip(I, -1000, 400), cmap="gray", vmin=-1000, vmax=400, extent=(0, n, n, 0), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    L = 10 / sp[0]; ax.plot([n * .05, n * .05 + L], [n * .95] * 2, color="white", lw=2.5, solid_capstyle="butt", path_effects=[pe.withStroke(linewidth=4, foreground="black")]); ax.text(n * .05 + L / 2, n * .925, "10 mm", color="white", ha="center", va="bottom", fontsize=8, path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
def line(ax, M, c, ls, lw=1.4):
    k = 8; U = np.kron(M, np.ones((k, k))); U = np.pad(U, 1); t = (np.arange(U.shape[0]) - .5) / k; ax.contour(t, t, U, [.5], colors=[c], linestyles=[ls], linewidths=[lw])
F = J("seg_index"); picks = []; XL = X.merge(pd.read_csv(f"{H}/results/partC_link.csv").merge(pd.read_csv("/path/to/nlst501_refs.csv")[["aid", "label"]], on="aid")[["series", "cluster", "label"]], on=["series", "cluster"])
for y in (1, 0):
    g = XL[(XL.label == y) & (XL.n_readers == 4) & XL.diam.between(8, 20)]
    for q in (.1, .9): picks.append(g.loc[(g.D - g.D.quantile(q)).abs().idxmin()])
def fig2():
    f, ax = plt.subplots(2, 4, figsize=(7.2, 4.35))
    for i, r in enumerate(picks):
        A, sp, m, _ = load(r, F[r.pid]); z, a, b = view(A, sp, m, max(16, r.diam * 1.1)); u, w = ax[i // 2, 2 * (i % 2)], ax[i // 2, 2 * (i % 2) + 1]; assert len(m) == 4
        for e in (u, w): show(e, A[z, a, b], sp)
        for k, s in enumerate(sorted(m)): line(w, m[s][z, a, b], COL[k], LS[k])
        u.set_title(f"{'ABCD'[i]}  {'Cancer' if r.y else 'No cancer'}, {r.diam:.0f} mm", loc="left", fontsize=9, fontweight="bold"); w.set_title(f"1 − Dice = {r.D:.2f}", loc="left", fontsize=9)
        print("fig2", "ABCD"[i], r.pid, r.y, round(r.diam, 1), round(r.D, 3), "ASD", round(r.ASD, 2))
    f.legend([Line2D([], [], color=c, ls=s, lw=1.6) for c, s in zip(COL, LS)], [f"Reader {k}" for k in range(1, 5)], ncol=4, loc="lower center", frameon=False, fontsize=9); f.subplots_adjust(left=0, right=1, top=.94, bottom=.07, wspace=.04, hspace=.16); save(f, "Figure_2")
def fig3():
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for y, c, mk, n in ((0, COL[0], "o", "No cancer (n = 265)"), (1, COL[1], "^", "Cancer (n = 149)")):
        g = X[X.y == y]; ax[0].scatter(g.diam, g.D, s=15, c=c if y else "none", edgecolors=c, marker=mk, lw=.8, label=n, alpha=.85)
    ax[0].set_xscale("log"); ax[0].set_xticks([4, 6, 8, 15, 30], ["4", "6", "8", "15", "30"]); ax[0].minorticks_off(); ax[0].set_xlabel("Mean equivalent diameter (mm)"); ax[0].set_ylabel("Reader disagreement (1 − Dice)"); ax[0].set_ylim(0, .85); ax[0].legend(frameon=False, fontsize=8.5, loc="upper right", handletextpad=.2); ax[0].set_title("A", loc="left", fontweight="bold")
    Q = N[N.n_readers == 4].dropna(subset=["p0a"]); ax[1].scatter(Q.p0a, Q.p0b, s=11, c="none", edgecolors="#444444", lw=.6); ax[1].plot([0, 1], [0, 1], color="#999999", lw=.8, ls="--"); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1); ax[1].set_aspect("equal"); ax[1].set_xlabel("1 − Dice, one pair of readers"); ax[1].set_ylabel("1 − Dice, the other pair"); r = json.load(open(f"{H}/results/partG.json"))["G4"]["raw"]
    ax[1].set_title("B", loc="left", fontweight="bold"); ax[1].text(.97, .04, f"ρ = {r[0]:.2f} (95% CI: {r[1]:.2f}, {r[2]:.2f})", ha="right", fontsize=8.5); f.tight_layout(w_pad=2); save(f, "Figure_3")
def fig5():
    K = [("base", "No image features"), ("core", "Core"), ("union", "Union"), ("plus2", "Majority + 2 mm"), ("plus5", "Majority + 5 mm"), ("plus10", "Majority + 10 mm"), ("majority+ring5", "Majority, 5 mm ring separate"), ("majority+background_ring", "Majority, control ring")]
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True, sharex=True)
    for a, d, t in ((ax[0], B["all"], "A  Patient-level label (149 cancers)"), (ax[1], C["B"]["C1"], "B  Nodule-level label (112 cancers)")):
        a.axvline(0, color="black", lw=.9); a.axvline(.01, color="#777777", lw=.9, ls="--")
        for i, (k, n) in enumerate(K): g, lo, hi = d["vs_majority"][k]; a.plot([lo, hi], [-i] * 2, color="black", lw=1.4); a.plot(g, -i, "s", ms=6 if k == "plus5" and a is ax[0] else 5, mfc="black" if k == "plus5" and a is ax[0] else "white", mec="black", mew=1.2)
        if a is ax[0]:
            for k, ci in (("plus5", json.load(open(f"{H}/results/partF.json"))["F4"]["ci"]), ("majority+ring5", json.load(open(f"{H}/results/partG.json"))["G6"][1:])): i = [q[0] for q in K].index(k); a.plot(ci, [-i - .28] * 2, color="#888888", lw=1.4)
        a.set_title(t, loc="left", fontsize=9, fontweight="bold"); a.set_xlabel("Change in AUC from the majority region"); a.tick_params(axis="y", length=0)
    ax[0].set_yticks([-i for i in range(len(K))], [n for _, n in K]); ax[0].set_xlim(-.034, .017); f.tight_layout(w_pad=1.5); save(f, "Figure_5")
def fig4():
    r = picks[1]; A, sp, m, lung = load(r, F[r.pid]); v = sum(x.astype(int) for x in m.values()); z, a, b = view(A, sp, m, r.diam / 2 + 18); maj = v * 2 >= 4; pz = 8; zs = slice(max(z - pz, 0), z + pz + 1); dist = edt(~maj[zs], sampling=sp[::-1])[z - zs.start]; lu = lung[z]
    R = [("Core", v[z] == 4, 1), ("Majority", maj[z], 1), ("Union", v[z] > 0, 1)] + [(f"Majority + {k} mm", maj[z] | ((dist <= k) & lu), 0) for k in (2, 5, 10)]
    f, ax = plt.subplots(2, 3, figsize=(7.2, 5.05))
    for i, (n, M, _) in enumerate(R):
        e = ax.flat[i]; show(e, A[z, a, b], sp); line(e, M[a, b], COL[1], "-", 1.6)
        if i > 2: line(e, maj[z][a, b], COL[0], "--", 1.1)
        e.set_title(f"{'ABCDEF'[i]}  {n}", loc="left", fontsize=9, fontweight="bold")
    f.subplots_adjust(left=0, right=1, top=.95, bottom=0, wspace=.04, hspace=.12); save(f, "Figure_4"); print("fig4", r.pid, "y", r.y)
if __name__ == "__main__": fig1(); fig2(); fig3(); fig4(); fig5(); print("FIGDONE")
