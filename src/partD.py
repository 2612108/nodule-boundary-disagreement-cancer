"""Part D as fixed in PROTOCOL_PART_D.md (post hoc, after internal review)."""
import json, sys, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from scipy.stats import spearmanr, chi2, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score as auc
warnings.filterwarnings("ignore"); H = "/path/to/project"; BIG = 1e3; Cs = [.001, .01, .1, 1, 10]
REG = ["core", "majority", "union", "plus2", "plus5", "plus10"]; rd = lambda p, **k: pd.read_csv(p, **k)
N = rd(f"{H}/results/nodules.csv", dtype={"pid": str}); P = rd(f"{H}/raw/LIDC-annot-NLST501-patients.csv", dtype=str)[["pid", "nlst_diagnosis"]]
CL = rd("/path/to/nlst/clinical/nlst_prsn.csv", dtype=str, low_memory=False)[["pid", "age", "gender", "cigsmok"]].astype({"age": float, "gender": float, "cigsmok": float})
S = rd(f"{H}/raw/LIDC-annot-NLST501-series.csv", dtype={"pid": str}).drop_duplicates("series_uid").set_index("series_uid")
A = rd(f"{H}/raw/LIDC-annot-NLST501-annotations.csv", low_memory=False); A = A[A.mask_id.notna()].drop_duplicates(["series_uid", "reader_id", "finding_id"]).set_index(["series_uid", "reader_id", "finding_id"])
ORD = {"tl_texture": {"GGO / Non-Solid": 1, "Part Solid/Mixed": 2, "Solid": 3}, "tl_margin": {"Poorly Defined / Near Poorly Defined": 1, "Medium Margin": 2, "Sharp / Near Sharp": 3}, "tl_spiculation": {"No Spiculation / Nearly No Spiculation": 1, "Medium Spiculation": 2, "Marked Spiculation / Near Marked Spiculation": 3}}
for c, m in ORD.items(): A[c] = A[c].map(m)
print(A.tl_calcification.value_counts(dropna=False).to_dict()); A["calc"] = (~A.tl_calcification.astype(str).str.lower().str.contains("absent|nan")).astype(float); A["susp"] = pd.to_numeric(A.tl_malignancy_suspicion)
def attr(r, c): return np.nanmean([np.nanmean([A[c].get((r.series, k, float(i)), np.nan) for i in f.split(",")]) for k, f in zip(r.readers.split("|"), r.fids.split("|"))])
L = rd(f"{H}/results/partC_link.csv").merge(rd("/path/to/nlst501_refs.csv")[["aid", "label"]], on="aid")[["series", "cluster", "label"]]
def prep(d):
    d = d.merge(P, on="pid").merge(CL, on="pid", how="left").merge(L, on=["series", "cluster"], how="left").reset_index(drop=True); d["y"] = (d.nlst_diagnosis == "cancer").astype(int)
    for c in ("tl_texture", "tl_margin", "tl_spiculation", "susp", "calc"): d[c] = [attr(r, c) for r in d.itertuples()]
    d["px"] = d.series.map(S.reconstruction_diameter).astype(float) / 512; d["mf"] = d.series.map(S.manufacturer).str.upper().str[:2]; d["kern"] = d.series.map(S.reconfilter).astype(str); return d
first = lambda d: d.sort_values(["pid", "n_readers", "vol"], ascending=[True, False, False]).drop_duplicates("pid")
E = prep(N[N.n_readers >= 3]); M = first(E).merge(rd(f"{H}/results/partB_features.csv", dtype={"pid": str}), on="pid").reset_index(drop=True); K = M[(M.y == 0) | (M.label == 1)].reset_index(drop=True)
NN = E[E.label >= 0].assign(y=lambda d: d.label.astype(int)).merge(rd(f"{H}/results/partC_features.csv", dtype={"pid": str}), on=["pid", "cluster"]).reset_index(drop=True); W2 = first(prep(N[N.n_readers >= 2])).reset_index(drop=True)
assert len(M) == 414 and len(NN) == 665 and NN.y.sum() == 112, (len(M), len(NN))
def rcs(l, k=(5, 35, 65, 95)):
    t = np.percentile(l, k); f = lambda a: np.clip(a, 0, None) ** 3
    return np.column_stack([l] + [(f(l - t[j]) - f(l - t[2]) * (t[3] - t[j]) / (t[3] - t[2]) + f(l - t[3]) * (t[2] - t[j]) / (t[3] - t[2])) / (t[3] - t[0]) ** 2 for j in (0, 1)])
def base(d, kind="orig"):
    B = [rcs(np.log(d.diam.values))]
    if kind != "size": B.append(d.dz.values)
    if kind in ("orig", "clin", "clin+"): B.append(d.n_readers.values)
    if kind in ("clin", "clin+"): B.append(d[["age", "gender", "cigsmok"]].values)
    if kind == "clin+": B.append(d[["tl_texture", "tl_spiculation"]].values)
    return np.column_stack(B)
def fitpred(Xa, ya, Xb, nb, C):  # first nb columns effectively unpenalized
    mu, s = Xa.mean(0), Xa.std(0); s[s == 0] = 1; w = np.ones(Xa.shape[1]); w[:nb] = BIG
    if C is None: C = 1e6
    m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=500).fit((Xa - mu) / s * w, ya); return m.decision_function((Xb - mu) / s * w)
def oof1(a):  # one CV repeat; ridge => inner CV for C
    X, y, g, r, nb, ridge = a; o = np.zeros(len(y)); pick = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(X, y, g):
        C = None
        if ridge:
            sc = np.zeros(len(Cs))
            for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=100 + r).split(X[tr], y[tr], g[tr]):
                if len(np.unique(y[tr][j])) > 1: sc += [auc(y[tr][j], fitpred(X[tr][i], y[tr][i], X[tr][j], nb, c)) for c in Cs]
            C = Cs[int(np.argmax(sc))]; pick.append(C)
        o[te] = 1 / (1 + np.exp(-fitpred(X[tr], y[tr], X[te], nb, C)))
    return o, pick
def cv(mods, d, pool, ridge, nb):
    y, g = d.y.values, d.pid.values; J = [(X, y, g, r, nb if ridge else X.shape[1], ridge and X.shape[1] > nb) for X in mods.values() for r in range(10)]; R = pool.map(oof1, J, chunksize=1)
    return {k: np.mean([R[i * 10 + r][0] for r in range(10)], 0) for i, k in enumerate(mods)}, {k: [round(auc(y, R[i * 10 + r][0]), 4) for r in range(10)] for i, k in enumerate(mods)}, {k: pd.Series(sum([R[i * 10 + r][1] for r in range(10)], [])).value_counts().to_dict() for i, k in enumerate(mods)}
def contrast(d, p, q, B=2000):
    y = d.y.values; ix = list(d.groupby("pid").indices.values()); rng = np.random.RandomState(19); b = []
    while len(b) < B:
        i = np.concatenate([ix[j] for j in rng.randint(0, len(ix), len(ix))])
        if 0 < y[i].sum() < len(i): b.append(auc(y[i], p[i]) - auc(y[i], q[i]))
    return [round(float(v), 4) for v in (auc(y, p) - auc(y, q), *np.percentile(b, [2.5, 97.5]))]
def wald(X, y, g):
    s = X.std(0); s[s == 0] = 1; Z = np.column_stack([np.ones(len(y)), (X - X.mean(0)) / s]); b = np.zeros(Z.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-Z @ b)); st = np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]), Z.T @ (y - p)); b = b + st
        if abs(st).max() < 1e-10: break
    I = np.linalg.inv(Z.T @ (Z * (p * (1 - p))[:, None])); U = pd.DataFrame(Z * (y - p)[:, None]).groupby(g).sum().values; G = len(U); se = np.sqrt((I @ U.T @ U @ I * G / (G - 1))[-1, -1]); ll = float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
    return dict(OR=round(float(np.exp(b[-1])), 3), ci=[round(float(np.exp(b[-1] + z * se)), 3) for z in (-1.96, 1.96)], p=round(float(chi2.sf((b[-1] / se) ** 2, 1)), 4)), ll
def q1(d, kind, pool, col="D"):
    d = d.dropna(subset=["age", "tl_texture", "tl_spiculation"]).reset_index(drop=True); B = base(d, kind); F = np.column_stack([B, d[col]]); w, l1 = wald(F, d.y.values, d.pid.values); R, sp, _ = cv(dict(b=B, f=F), d, pool, False, 0); y = d.y.values
    return dict(n=len(d), cancers=int(y.sum()), auc_base=round(auc(y, R["b"]), 4), auc_full=round(auc(y, R["f"]), 4), diff=contrast(d, R["f"], R["b"]), repeats=[round(float(v), 4) for v in (np.subtract(sp["f"], sp["b"]).min(), np.subtract(sp["f"], sp["b"]).max())], **w)
def q2(d, pool, full=True):
    B = base(d); c = lambda k: d[[f"{k}_{i}" for i in range(12)]].values; m = {"base": B, "majority": np.column_stack([B, c("majority")]), "plus5": np.column_stack([B, c("plus5")])}
    if full: m.update({k: np.column_stack([B, c(k)]) for k in REG if k not in m}); m["ring"] = np.column_stack([B, c("majority"), c("ring")]); m["control"] = np.column_stack([B, c("majority"), c("bg")])
    ok = ~np.isnan(np.column_stack(list(m.values()))).any(1); d = d[ok].reset_index(drop=True); m = {k: v[ok] for k, v in m.items()}; R, sp, C = cv(m, d, pool, True, B.shape[1]); y = d.y.values; dd = np.subtract(sp["plus5"], sp["majority"])
    o = dict(n=len(d), cancers=int(y.sum()), auc={k: round(auc(y, p), 4) for k, p in R.items()}, vs_majority={k: contrast(d, p, R["majority"]) for k, p in R.items() if k != "majority"}, plus5_repeats=[round(float(dd.min()), 4), round(float(dd.max()), 4)], C={k: {str(a): b for a, b in v.items()} for k, v in C.items()})
    if full: o["ring_minus_control"] = contrast(d, R["ring"], R["control"])
    return o
def refit(seed):
    rng = np.random.RandomState(seed); i = rng.randint(0, len(M), len(M)); d = M.iloc[i].reset_index(drop=True); y, g = d.y.values, d.pid.values; B = base(d); nb = B.shape[1]; c = lambda k: np.column_stack([B, d[[f"{k}_{j}" for j in range(12)]].values]); F = np.column_stack([B, d.D]); a = lambda X, r: auc(y, oof1((X, y, g, 0, nb if r else X.shape[1], r))[0])
    return a(F, False) - a(B, False), a(c("plus5"), True) - a(c("majority"), True)
if __name__ == "__main__":
    o = {}; mid = lambda d: d[(d.diam >= 6) & (d.diam <= 20)].reset_index(drop=True)
    with Pool(8) as p:
        o["D1_D2"] = {f"{s}_{k}": q1(d, k, p) for s, d in (("M", M), ("K", K), ("N", NN)) for k in ("size", "size+dz", "orig", "clin", "clin+")}; print("D2 ok", flush=True)
        o["D3"] = {k: q1(W2, k, p) for k in ("size", "orig")}; o["D3_readers"] = W2.n_readers.value_counts().to_dict()
        o["D4"] = {n: q2(d, p) for n, d in (("M", M), ("K", K), ("N", NN), ("M_6_20", mid(M)), ("N_6_20", mid(NN)))}; print("D4 ok", flush=True)
        nc = M[M.calc < .5].reset_index(drop=True); o["D9"] = dict(excluded=len(M) - len(nc), excluded_cancer=int(M.y.sum() - nc.y.sum()), q1=q1(nc, "orig", p), q2=q2(nc, p, False)); R = np.array(p.map(refit, range(1000, 1500), chunksize=5)); o["D5"] = {n: dict(ci=[round(float(v), 4) for v in np.percentile(R[:, j], [2.5, 97.5])], sd=round(float(R[:, j].std()), 4), mean=round(float(R[:, j].mean()), 4)) for j, n in enumerate(("q1", "q2"))}
    o["D6_control_ring"] = {n: dict(not_placed=int(d.bg_0.isna().sum()), lung_lt_95=int((d.bg_lung < .95).sum()), median=float(d.bg_lung.median())) for n, d in (("M", M), ("N", NN))}
    def sp(a, b, d):
        rng = np.random.RandomState(19); ix = list(d.groupby("pid").indices.values()); f = lambda q: spearmanr(q[a], q[b], nan_policy="omit")[0]; return [round(float(f(d)), 3)] + [round(float(v), 3) for v in np.percentile([f(d.iloc[np.concatenate([ix[j] for j in rng.randint(0, len(ix), len(ix))])]) for _ in range(1000)], [2.5, 97.5])]
    o["D7_spearman"] = {n: {c: sp("D", c, d) for c in ("tl_margin", "tl_spiculation", "tl_texture", "susp", "diam", "dz", "px")} for n, d in (("M", M), ("E948", E))}
    B = base(M); _, l0 = wald(B, M.y.values, M.pid.values); _, l1 = wald(np.column_stack([B, rcs(M.D.values)]), M.y.values, M.pid.values); _, l2 = wald(np.column_stack([B, M.D]), M.y.values, M.pid.values); o["D7_nonlinear"] = dict(p_any_3df=round(float(chi2.sf(2 * (l1 - l0), 3)), 4), p_nonlinear_2df=round(float(chi2.sf(2 * (l1 - l2), 2)), 4))
    Q = prep(N[N.n_readers == 4].dropna(subset=["p0a"])); kt = Q.kern.value_counts(); Q["kern"] = Q.kern.where(Q.kern.map(kt) >= 10, "other"); Z = np.column_stack([np.ones(len(Q)), rcs(np.log(Q.diam.values)), Q.dz, Q.px.fillna(Q.px.median()), pd.get_dummies(Q[["mf", "kern"]], drop_first=True).values.astype(float)])
    def rep(q, z): return float(np.mean([spearmanr(*[v - z @ np.linalg.lstsq(z, v, rcond=None)[0] for v in (q[f"p{k}a"].values, q[f"p{k}b"].values)])[0] for k in range(3)]))
    ix = list(Q.groupby("pid").indices.values()); rng = np.random.RandomState(19); b = []
    for _ in range(1000): i = np.concatenate([ix[j] for j in rng.randint(0, len(ix), len(ix))]); b.append(rep(Q.iloc[i], Z[i]))
    r = rep(Q, Z); o["D8"] = dict(n=len(Q), rho_adjusted=round(r, 3), ci=[round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])], spearman_brown_2pairs=round(2 * .393 / 1.393, 3))
    json.dump(o, open(f"{H}/results/partD.json", "w"), indent=1); print(json.dumps(o, indent=None)); print("PARTDDONE")
