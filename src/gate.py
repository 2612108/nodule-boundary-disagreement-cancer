"""Gate analysis, as fixed in GATE_PROTOCOL.md (+ G1, G2). Written before the outcome was joined to any disagreement value."""
import json, numpy as np, pandas as pd
from scipy.stats import chi2, spearmanr, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
H = "/path/to/project"; rng = np.random.RandomState(19)
N = pd.read_csv(f"{H}/results/nodules.csv", dtype={"pid": str}); P = pd.read_csv(f"{H}/raw/LIDC-annot-NLST501-patients.csv", dtype=str)
A = pd.read_csv(f"{H}/raw/LIDC-annot-NLST501-annotations.csv", low_memory=False, dtype={"pid": str}); A = A[A.mask_id.notna()]
A = A.set_index(["series_uid", "reader_id", "finding_id"]); A = A[~A.index.duplicated()]
def attr(r, c):  # reader means of one characteristic; several lesions of one reader are averaged first
    v = []
    for k, f in zip(r.readers.split("|"), r.fids.split("|")):
        q = [A[c].get((r.series, k, float(i)), np.nan) for i in f.split(",")]; q = [x for x in q if pd.notna(x)]
        v.append(np.mean(q) if q else np.nan)
    return v
E = N[N.n_readers >= 3].copy()
ORD = {"tl_texture": {"GGO / Non-Solid": 1, "Part Solid/Mixed": 2, "Solid": 3}, "tl_margin": {"Poorly Defined / Near Poorly Defined": 1, "Medium Margin": 2, "Sharp / Near Sharp": 3},
       "tl_spiculation": {"No Spiculation / Nearly No Spiculation": 1, "Medium Spiculation": 2, "Marked Spiculation / Near Marked Spiculation": 3}}
num = ["tl_texture", "tl_margin", "tl_spiculation", "tl_malignancy_suspicion"]
for c in num:
    A[c] = A[c].map(ORD[c]) if c in ORD else pd.to_numeric(A[c]); E[c] = [np.nanmean(attr(r, c)) for r in E.itertuples()]
E = E.merge(P[["pid", "nlst_diagnosis"]], on="pid"); E["y"] = (E.nlst_diagnosis == "cancer").astype(int)
X = E.sort_values(["pid", "n_readers", "vol"], ascending=[True, False, False]).drop_duplicates("pid").reset_index(drop=True)
def rcs(v, kn):  # restricted cubic spline, 4 knots = 3 df
    t = kn; f = lambda a: np.clip(a, 0, None) ** 3; o = [v]
    for j in range(len(t) - 2): o.append((f(v - t[j]) - f(v - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2]) + f(v - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2])) / (t[-1] - t[0]) ** 2)
    return np.column_stack(o)
def base(d):
    l = np.log(d.diam.values); return np.column_stack([rcs(l, np.percentile(l, [5, 35, 65, 95])), d.n_readers, d.dz])
def z(M): s = M.std(0); s[s == 0] = 1; return (M - M.mean(0)) / s
def fit(M, y):
    m = LogisticRegression(C=np.inf, max_iter=5000, tol=1e-8).fit(z(M), y); p = np.clip(m.predict_proba(z(M))[:, 1], 1e-12, 1 - 1e-12)
    return m, float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
def oof(M, y, reps=10):
    o = np.zeros(len(y))
    for r in range(reps):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=r).split(M, y):
            mu, s = M[a].mean(0), M[a].std(0); s[s == 0] = 1; p = LogisticRegression(C=np.inf, max_iter=5000).fit((M[a] - mu) / s, y[a]).predict_proba((M[b] - mu) / s)[:, 1]; o[b] += p / reps
    return o
def test(d, add, extra=()):
    d = d.dropna(subset=list(add) + list(extra)); y = d.y.values; B = base(d)
    if extra: B = np.column_stack([B, d[list(extra)].values])
    F = np.column_stack([B, d[list(add)].values]); _, l0 = fit(B, y); m, l1 = fit(F, y); p0, p1 = oof(B, y), oof(F, y); bs = []
    for _ in range(2000):
        i = rng.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): bs.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
    k = len(add); return dict(n=len(y), cancers=int(y.sum()), coef_per_sd=[round(float(v), 3) for v in m.coef_[0][-k:]], lrt=round(2 * (l1 - l0), 3), p=float(chi2.sf(2 * (l1 - l0), k)),
        auc_base=round(roc_auc_score(y, p0), 4), auc_full=round(roc_auc_score(y, p1), 4), gain=round(roc_auc_score(y, p1) - roc_auc_score(y, p0), 4), ci=[round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])])
out = dict(nodules=len(E), patients=len(X), primary=test(X, ["D"]), surface=test(X, ["ASD"]), adjusted=test(X, ["D"], list(num)), size_6_20=test(X[(X.diam >= 6) & (X.diam <= 20)], ["D"]), G1_shape=test(X, ["uniform", "uneven"]))
p, s = out["primary"], out["surface"]; out["GO"] = bool(p["p"] < .05 and p["gain"] >= .01 and p["ci"][0] > 0 and p["coef_per_sd"][0] * s["coef_per_sd"][0] > 0)
# G2 repeatability
Q = N[N.n_readers == 4].dropna(subset=["p0a"]).reset_index(drop=True)
def rep(q, adj):
    r = []
    for k in range(3):
        a, b = q[f"p{k}a"].values, q[f"p{k}b"].values
        if adj: L = np.column_stack([np.ones(len(q)), rcs(np.log(q.diam.values), np.percentile(np.log(q.diam.values), [5, 35, 65, 95]))]); a, b = [v - L @ np.linalg.lstsq(L, v, rcond=None)[0] for v in (a, b)]
        r.append(spearmanr(a, b)[0])
    return float(np.mean(r))
def pboot(q, fn, B=1000):
    g = {k: v.index.values for k, v in q.groupby("pid")}; u = list(g); return [round(float(v), 3) for v in np.nanpercentile([fn(q.loc[np.concatenate([g[u[i]] for i in rng.randint(0, len(u), len(u))])].reset_index(drop=True)) for _ in range(B)], [2.5, 97.5])]
out["G2_repeatability"] = {n: dict(nodules=len(Q), rho=round(rep(Q, a), 3), ci=pboot(Q, lambda q: rep(q, a))) for n, a in (("raw", False), ("size_removed", True))}
# G1.2 reader coupling: within-nodule centred log volume vs suspicion
W = []
for r in E.itertuples():
    m = np.array(attr(r, "tl_malignancy_suspicion"), float); v = np.log([float(i) for i in r.vols.split("|")]); ok = ~np.isnan(m)
    if ok.sum() >= 3: W += [(r.pid, a, b) for a, b in zip(v[ok] - v[ok].mean(), m[ok] - m[ok].mean())]
W = pd.DataFrame(W, columns=["pid", "v", "m"]); f = lambda q: np.corrcoef(q.v, q.m)[0, 1]; out["G1_coupling"] = dict(readings=len(W), r=round(float(f(W)), 3), ci=pboot(W, f))
out["rho_D_diam"] = round(float(spearmanr(X.D, X.diam)[0]), 3); out["missing_attr"] = {c: int(X[c].isna().sum()) for c in num}
json.dump(out, open(f"{H}/results/gate.json", "w"), indent=1); print(json.dumps(out, indent=1))
