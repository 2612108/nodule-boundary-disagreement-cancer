"""Graphical abstract (Academic Radiology / Elsevier: at least 531 x 1328 px, readable at 5 x 13 cm).
CT images: the cancer of Figure 2B / Figure 4 (public NLST). Numbers: results/*.json, with refitted-model CIs."""
import json, sys, numpy as np
sys.path.insert(0, "/path/to/project/src")
import make_figs as M
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import distance_transform_edt as edt
D, F = M.J("partD"), M.J("partF"); R = [(M.G["primary"]["gain"], *D["D5"]["q1"]["ci"]), (M.B["all"]["vs_majority"]["plus5"][0], *F["F4"]["ci"])]
print([[round(x, 3) for x in r] for r in R], "n", len(M.X), "cancer", int(M.X.y.sum()))
cm = 1 / 2.54; W, H = 13.0, 5.2; f = plt.figure(figsize=(W * cm, H * cm)); bg = f.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
ax = lambda x, y, w, h: f.add_axes([x / W, y / H, w / W, h / H])
T = lambda x, y, s, z=7, **k: bg.text(x, y, s, fontsize=z, **{"ha": "left", "va": "center", "linespacing": 1.15, **k})
T(W / 2, 4.93, "Do nodule boundaries and nearby lung tissue reveal cancer beyond nodule size?", 8.6, ha="center", fontweight="bold")
for x, t in ((.15, "Two questions"), (5.35, "Change in AUC, with nodule size in every model")): T(x, 4.47, t, 7.4, fontweight="bold")
r = M.picks[1]; A, sp, m, lung = M.load(r, M.F[r.pid]); v = sum(q.astype(int) for q in m.values()); z, a, b = M.view(A, sp, m, 14.5); maj = v * 2 >= 4; zs = slice(max(z - 8, 0), z + 9); wide = maj[z] | ((edt(~maj[zs], sampling=sp[::-1])[z - zs.start] <= 5) & lung[z])
S = 1.75; Y = (2.5, .55)
for k, y in enumerate(Y):
    e = ax(.15, y, S, S); I = A[z, a, b]; e.imshow(np.clip(I, -1000, 400), cmap="gray", vmin=-1000, vmax=400, extent=(0, I.shape[1], I.shape[0], 0), interpolation="nearest"); e.set_xticks([]); e.set_yticks([]); [q.set_visible(False) for q in e.spines.values()]
    if k == 0: [M.line(e, m[s][z, a, b], M.COL[i], M.LS[i], .9) for i, s in enumerate(sorted(m))]
    else: M.line(e, wide[a, b], M.COL[1], "-", 1.1); M.line(e, maj[z][a, b], M.COL[0], "--", .8)
    T(2.05, y + S / 2, ("1. Boundary\ndisagreement\namong 3–4 readers", "2. Region widened\nby 5 mm vs\nnodule region alone")[k])
g = ax(5.5, 1.15, 4.0, 3.1); g.set_xlim(-.036, .019); g.set_ylim(-.1, 3.1); c = [y + S / 2 - 1.15 for y in Y]
g.spines["left"].set_visible(False); g.set_yticks([]); g.axvline(0, color="black", lw=.9); g.axvline(.01, color="#777777", lw=.8, ls="--")
for (p, lo, hi), y, col in zip(R, c, (M.COL[0], M.COL[1])): g.plot([lo, hi], [y, y], color=col, lw=1.8, solid_capstyle="butt"); g.plot(p, y, "s", ms=5, color=col)
g.set_xticks([-.03, -.02, -.01, 0, .01], ["−0.03", "−0.02", "−0.01", "0", "0.01"], fontsize=7); g.tick_params(length=2, pad=1.5)
T(5.5 + 4.0 * (.0 + .036) / .055, .58, "Change in AUC (95% CI)", 7, ha="center"); g.text(.0108, 3.1, "useful\ngain", fontsize=7, color="#555555", va="top", ha="left", linespacing=1.0)
fm = lambda x: (f"{x:.3f}".replace("-", "−") if round(x, 3) else "0.000")
for (p, lo, hi), y, w in zip(R, Y, ("No improvement\ndetected", "Inconclusive:\nsmall gain possible")): T(9.75, y + S / 2 + .22, w, 7.4, fontweight="bold"); T(9.75, y + S / 2 - .34, f"{fm(p)} ({fm(lo)}, {fm(hi)})", 7)
T(W / 2, .2, "414 screening patients, 149 with lung cancer; low-dose CT read by four radiologists", 7, ha="center")
O = "/path/to/project/manuscript/figures/Graphical_Abstract"
f.savefig(O + ".png", dpi=600); f.savefig(O + ".pdf"); print("ok")
