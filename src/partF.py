"""Part F as fixed in PROTOCOL_PART_F.md."""
import sys; sys.path.insert(0, "/path/to/project/src")
from partD import *
import partD
def feats(d, k): return d[[f"{k}_{i}" for i in range(12)]].values
def cvr(mods, d, pool, nb):
    y, g = d.y.values, d.pid.values; R = pool.map(oof1, [(X, y, g, r, nb, True) for X in mods.values() for r in range(10)], chunksize=1); return {k: np.mean([R[i * 10 + r][0] for r in range(10)], 0) for i, k in enumerate(mods)}
def q2b(d, pool):
    B = base(d); n = B.shape[1]; c = lambda *k: np.column_stack([B] + [feats(d, j) for j in k]); m = dict(base=B, majority=c("majority"), plus5=c("plus5"), ring=c("majority", "ring"), control=c("majority", "bg")); o = dict(n=len(d), cancers=int(d.y.sum())); y = d.y.values
    for v, nb in (("orig", 0), ("unpen", n)):
        R = cvr(m, d, pool, nb); o[v] = dict(auc={k: round(auc(y, p), 4) for k, p in R.items()}, plus5=contrast(d, R["plus5"], R["majority"]), majority_vs_base=contrast(d, R["majority"], R["base"]), ring=contrast(d, R["ring"], R["majority"]), ring_minus_control=contrast(d, R["ring"], R["control"]))
    return o
def refit0(seed):
    i = np.random.RandomState(seed).randint(0, len(M), len(M)); d = M.iloc[i].reset_index(drop=True); y, g = d.y.values, d.pid.values; B = base(d); a = lambda k: auc(y, oof1((np.column_stack([B, feats(d, k)]), y, g, 0, 0, True))[0]); return a("plus5") - a("majority")
def ll(X, y):
    s = X.std(0); s[s == 0] = 1; Z = np.column_stack([np.ones(len(y)), (X - X.mean(0)) / s]); b = np.zeros(Z.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-Z @ b)); st = np.linalg.lstsq(Z.T @ (Z * (p * (1 - p))[:, None]), Z.T @ (y - p), rcond=None)[0]; b = b + st
        if abs(st).max() < 1e-8: break
    p = np.clip(1 / (1 + np.exp(-Z @ b)), 1e-12, 1 - 1e-12); return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum()), b, Z
def sim(a):
    OR, seed, cvv = a; rng = np.random.RandomState(seed); B = base(M); _, b, Z = ll(B, M.y.values); D = (M.D.values - M.D.mean()) / M.D.std(ddof=0); e = Z @ b + np.log(OR) * D; lo, hi = -20., 20.
    for _ in range(60):
        m = (lo + hi) / 2
        if (1 / (1 + np.exp(-(e + m)))).mean() > M.y.mean(): hi = m
        else: lo = m
    y = (rng.rand(len(e)) < 1 / (1 + np.exp(-(e + lo)))).astype(int); F = np.column_stack([B, M.D]); p = chi2.sf(2 * (ll(F, y)[0] - ll(B, y)[0]), 1); g = np.nan
    if cvv: f = lambda X: auc(y, oof1((X, y, M.pid.values, 0, X.shape[1], False))[0]); g = f(F) - f(B)
    return p < .05, g
if __name__ == "__main__":
    o = {}; w = lambda d: d[(d.diam >= 8) & (d.diam < 15)].reset_index(drop=True); nc = lambda d: d[d.calc < .5].reset_index(drop=True)
    with Pool(8) as p:
        o["F1"] = {}
        for OR in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5): R = p.map(sim, [(OR, s, s < 200) for s in range(1000)], chunksize=10); o["F1"][str(OR)] = dict(power=round(float(np.mean([r[0] for r in R])), 3), gain=round(float(np.nanmean([r[1] for r in R])), 4))
        print("F1", o["F1"], flush=True); o["F2"] = {f"{s}_{c}": q1(d, "orig", p, c) for s, d in (("M", M), ("N", NN)) for c in ("tl_spiculation", "calc")}; print("F2", o["F2"], flush=True)
        o["F3"] = {s: dict(q1=q1(w(d), "orig", p), q2=q2b(w(d), p)) for s, d in (("M", M), ("N", NN))}; print("F3", o["F3"], flush=True); o["F5"] = {s: dict(q1=q1(nc(d), "orig", p), q2=q2b(nc(d), p)) for s, d in (("M", M), ("N", NN))}; print("F5", o["F5"], flush=True); o["all"] = {s: q2b(d, p) for s, d in (("M", M), ("K", K), ("N", NN))}; print("all", o["all"], flush=True)
        o["F6"] = {}
        for s, d in (("M", M), ("N", NN)):
            B = base(d); R, _, _ = cv(dict(base=B, full=np.column_stack([B, d.D])), d, p, False, 0); y = d.y.values
            for k, q in R.items(): q = np.clip(q, 1e-6, 1 - 1e-6); m = LogisticRegression(C=np.inf).fit(np.log(q / (1 - q))[:, None], y); o["F6"][f"{s}_{k}"] = dict(brier=round(float(np.mean((q - y) ** 2)), 4), slope=round(float(m.coef_[0][0]), 2), intercept=round(float(m.intercept_[0]), 2))
        r = np.array(p.map(refit0, range(1000, 1500), chunksize=5)); o["F4"] = dict(ci=[round(float(v), 4) for v in np.percentile(r, [2.5, 97.5])], mean=round(float(r.mean()), 4))
    allp = P.merge(CL, on="pid"); allp["inc"] = allp.pid.isin(M.pid); allp["anyseg"] = allp.pid.isin(N.pid); o["F7"] = {f"{a}_{b}": dict(n=len(g), no_contour=int((~g.anyseg).sum()), age=float(g.age.median())) for (a, b), g in allp.groupby(["nlst_diagnosis", "inc"])}
    o["F7_link"] = {str(k): dict(n=len(g), diam=round(float(g.diam.median()), 2), D=round(float(g.D.median()), 3), four=round(float((g.n_readers == 4).mean()), 2)) for k, g in E.groupby(E.label.notna())}
    json.dump(o, open(f"{H}/results/partF.json", "w"), indent=1); print({k: o[k] for k in ("F4", "F6", "F7", "F7_link")}); print("PARTFDONE")
