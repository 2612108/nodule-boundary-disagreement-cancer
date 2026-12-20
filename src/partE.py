"""Part E as fixed in PROTOCOL_PART_E.md."""
import sys; sys.path.insert(0, "/path/to/project/src")
from partD import *
def fit(X, y, g):
    s = X.std(0); s[s == 0] = 1; mu = X.mean(0); Z = np.column_stack([np.ones(len(y)), (X - mu) / s]); b = np.zeros(Z.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-Z @ b)); st = np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]), Z.T @ (y - p)); b = b + st
        if abs(st).max() < 1e-10: break
    I = np.linalg.inv(Z.T @ (Z * (p * (1 - p))[:, None])); U = pd.DataFrame(Z * (y - p)[:, None]).groupby(g).sum().values; G = len(U); return b, I @ U.T @ U @ I * G / (G - 1), float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum()), mu, s
def e1(d, pool, kind="orig", form="spline"):
    y, g = d.y.values, d.pid.values; B = base(d, kind); D = d.D.values; t = np.percentile(D, [5, 35, 65, 95]); f = lambda a: np.clip(a, 0, None) ** 3
    T = (lambda v: np.column_stack([v] + [(f(v - t[j]) - f(v - t[2]) * (t[3] - t[j]) / (t[3] - t[2]) + f(v - t[3]) * (t[2] - t[j]) / (t[3] - t[2])) / (t[3] - t[0]) ** 2 for j in (0, 1)])) if form == "spline" else (lambda v: np.column_stack([v, v ** 2, v ** 3]))
    F = np.column_stack([B, T(D)]); b, V, l1, mu, s = fit(F, y, g); l0 = fit(B, y, g)[2]; c = b[-3:]; W = float(c @ np.linalg.solve(V[-3:, -3:], c)); q = np.percentile(D, [10, 25, 50, 75, 90]); X = T(q) / s[-3:]; sh = {}
    for k, i in (("p10", 0), ("p25", 1), ("p75", 3), ("p90", 4)): h = X[i] - X[2]; e = h @ c; se = np.sqrt(h @ V[-3:, -3:] @ h); sh[k] = [round(float(np.exp(e + z * se)), 2) for z in (0, -1.96, 1.96)]
    R, sp, _ = cv(dict(b=B, f=F), d, pool, False, 0); return dict(n=len(d), cancers=int(y.sum()), p_lrt=round(float(chi2.sf(2 * (l1 - l0), 3)), 4), p_wald=round(float(chi2.sf(W, 3)), 4), auc=[round(auc(y, R["b"]), 4), round(auc(y, R["f"]), 4)], diff=contrast(d, R["f"], R["b"]), D_pct=[round(float(v), 3) for v in q], OR_vs_median=sh)
if __name__ == "__main__":
    nc = lambda d: d[d.calc < .5].reset_index(drop=True)
    with Pool(8) as p: o = dict(M=e1(M, p), M_sizeonly=e1(M, p, "size"), M_cubic=e1(M, p, form="cubic"), K=e1(K, p), M_nocalc=e1(nc(M), p), N=e1(NN, p), N_nocalc=e1(nc(NN), p))
    q = pd.qcut(M.D, 5, labels=False); o["quintiles_M"] = {int(k): dict(n=len(g), cancer=int(g.y.sum()), diam=round(float(g.diam.median()), 1), calc=int((g.calc >= .5).sum())) for k, g in M.groupby(q)}
    json.dump(o, open(f"{H}/results/partE.json", "w"), indent=1); [print(k, v) for k, v in o.items()]; print("PARTEDONE")
