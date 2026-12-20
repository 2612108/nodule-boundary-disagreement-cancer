"""Part C as fixed in PROTOCOL_PART_C.md. link: no label read. features: no label read except to skip unknown lesions. test: joins all."""
import sys, json, numpy as np, pandas as pd
H = "/path/to/project"; exec(open(f"{H}/src/partB.py").read().split('if sys.argv[1] == "features"')[0])
REF = "/path/to/nlst501_refs.csv"
def link():
    N = pd.read_csv(f"{H}/results/nodules.csv", dtype={"pid": str}); N = N[N.n_readers >= 3].reset_index(drop=True)
    A = pd.read_csv(f"{H}/raw/LIDC-annot-NLST501-annotations.csv", low_memory=False); A = A[A.mask_id.notna()].drop_duplicates(["series_uid", "reader_id", "finding_id"]).set_index(["series_uid", "reader_id", "finding_id"])[["extracted_x", "extracted_y", "extracted_z"]]
    R = pd.read_csv(REF)[["aid", "series", "row", "col", "z_mm", "diameter"]]; out = []
    for s, g in N.groupby("series"):
        r = R[R.series == s]; f = sitk.ImageFileReader(); f.SetFileName(f"{V}/{s}.nii.gz"); f.ReadImageInformation(); sp = f.GetSpacing(); o = f.GetOrigin(); d = f.GetDirection()
        C = []
        for q in g.itertuples():
            c = np.mean([np.mean([A.loc[(s, k, float(i))].values.astype(float) for i in x.split(",")], 0) for k, x in zip(q.readers.split("|"), q.fids.split("|"))], 0); C.append([c[0] * sp[0], c[1] * sp[1], o[2] + d[8] * sp[2] * (f.GetSize()[2] - 1 - c[2])])
        if not len(r): continue
        C = np.array(C); T = np.column_stack([r.col * sp[0], r.row * sp[1], r.z_mm]); D = np.linalg.norm(C[:, None] - T[None], axis=2); lim = np.maximum(3, g.diam.values / 2); ui, uj = set(), set()
        for k in np.argsort(D, axis=None):
            i, j = np.unravel_index(k, D.shape)
            if i in ui or j in uj or D[i, j] > lim[i]: continue
            ui.add(i); uj.add(j); out.append(dict(series=s, cluster=g.cluster.values[i], aid=r.aid.values[j], dist=D[i, j], diam=g.diam.values[i], diam_ref=r.diameter.values[j]))
    L = pd.DataFrame(out); L.to_csv(f"{H}/results/partC_link.csv", index=False)
    print("clusters", len(N), "linked", len(L), "dist", L.dist.describe().round(2).to_dict(), "log-diam r", round(np.corrcoef(np.log(L.diam), np.log(L.diam_ref))[0, 1], 3))
def units():
    N = pd.read_csv(f"{H}/results/nodules.csv", dtype={"pid": str}); X = N[N.n_readers >= 3].merge(pd.read_csv(f"{H}/results/partC_link.csv")[["series", "cluster", "aid"]], on=["series", "cluster"]).merge(pd.read_csv(REF)[["aid", "label"]], on="aid")
    assert not X.duplicated(["series", "cluster"]).any(); return X[X.label >= 0].rename(columns={"label": "y"}).sort_values(["pid", "n_readers", "vol"], ascending=[True, False, False]).reset_index(drop=True)
def one2(a): return {**one(a), "cluster": a[0]["cluster"]}
if sys.argv[1] == "link": link()
elif sys.argv[1] == "features":
    F = json.load(open(f"{H}/results/seg_index.json")); J = [(r, F[r["pid"]]) for r in units().drop(columns="y").to_dict("records")]
    with Pool(4) as p: T = pd.DataFrame(list(p.imap(one2, J, chunksize=2)))
    T.to_csv(f"{H}/results/partC_features.csv", index=False); o = pd.read_csv(f"{H}/results/partB_features.csv", dtype={"pid": str}).merge(pd.read_csv(f"{H}/results/nodules.csv", dtype={"pid": str}).query("n_readers>=3").sort_values(["pid", "n_readers", "vol"], ascending=[True, False, False]).drop_duplicates("pid")[["pid", "cluster"]], on="pid").merge(T, on=["pid", "cluster"])
    print("FEATDONE", len(T), "NaN", int(T.isna().sum().sum()), "zerr>0.05", int((T.zerr > .05).sum()), "| same nodule as Part B:", len(o), "max diff", max(float(np.abs(o[f"{k}_{i}_x"] - o[f"{k}_{i}_y"]).max()) for k in REG + ["ring", "bg"] for i in range(12)))
else:
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score as auc
    def base(d):
        l = np.log(d.diam.values); t = np.percentile(l, [5, 35, 65, 95]); f = lambda a: np.clip(a, 0, None) ** 3
        return np.column_stack([l] + [(f(l - t[j]) - f(l - t[2]) * (t[3] - t[j]) / (t[3] - t[2]) + f(l - t[3]) * (t[2] - t[j]) / (t[3] - t[2])) / (t[3] - t[0]) ** 2 for j in (0, 1)] + [d.n_readers, d.dz])
    def wald(M, y, g):  # patient-clustered sandwich, last column, per SD
        s = M.std(0); s[s == 0] = 1; Z = (M - M.mean(0)) / s; m = LogisticRegression(C=np.inf, max_iter=10000, tol=1e-9).fit(Z, y); p = m.predict_proba(Z)[:, 1]; Z1 = np.column_stack([np.ones(len(y)), Z]); B = np.linalg.pinv(Z1.T @ (Z1 * (p * (1 - p))[:, None]))
        U = pd.DataFrame(Z1 * (y - p)[:, None]).groupby(g).sum().values; G = len(U); C = B @ (U.T @ U) @ B * G / (G - 1); b, se = m.coef_[0][-1], np.sqrt(C[-1, -1]); return round(float(b), 3), round(float(se), 3), round(float(2 * norm.sf(abs(b / se))), 4)
    def oof(a):
        M, y, g, r, ridge = a; o = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(M, y, g):
            if ridge: m = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), {"logisticregression__C": [.001, .01, .1, 1, 10]}, scoring="roc_auc", cv=StratifiedGroupKFold(5, shuffle=True, random_state=100 + r)).fit(M[tr], y[tr], groups=g[tr])
            else: m = make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=10000)).fit(M[tr], y[tr])
            o[te] = m.predict_proba(M[te])[:, 1]
        return o
    ci = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
    def score(A, d, pool, ridge):
        y, g = d.y.values, d.pid.values; R = {k: np.mean(pool.map(oof, [(M, y, g, r, ridge) for r in range(10)]), 0) for k, M in A.items()}; ix = list(d.groupby("pid").indices.values()); rng = np.random.RandomState(19); I = []
        while len(I) < 2000:
            i = np.concatenate([ix[j] for j in rng.randint(0, len(ix), len(ix))])
            if 0 < y[i].sum() < len(i): I.append(i)
        return {k: auc(y, p) for k, p in R.items()}, {k: np.array([auc(y[i], p[i]) for i in I]) for k, p in R.items()}
    def partA(d, c, pool):
        B = base(d); F = np.column_stack([B, d[c]]); b, se, p = wald(F, d.y.values, d.pid.values); a, bs = score(dict(base=B, full=F), d, pool, False); g = a["full"] - a["base"]; q = ci(bs["full"] - bs["base"])
        return dict(nodules=len(d), patients=d.pid.nunique(), cancers=int(d.y.sum()), coef=b, se=se, p=p, auc_base=round(a["base"], 4), auc_full=round(a["full"], 4), gain=round(g, 4), ci=q, positive=bool(p < .05 and g >= .01 and q[0] > 0))
    def partB(d, pool):
        B = base(d); c = lambda k: d[[f"{k}_{i}" for i in range(12)]].values; A = {"base": B, **{k: np.column_stack([B, c(k)]) for k in REG}, "majority+ring5": np.column_stack([B, c("majority"), c("ring")]), "majority+background_ring": np.column_stack([B, c("majority"), c("bg")])}
        a, bs = score(A, d, pool, True); o = dict(nodules=len(d), patients=d.pid.nunique(), cancers=int(d.y.sum()), auc={k: [round(v, 4), *ci(bs[k])] for k, v in a.items()}, vs_majority={k: [round(v - a["majority"], 4), *ci(bs[k] - bs["majority"])] for k, v in a.items() if k != "majority"})
        o["ring5_minus_background_ring"] = [round(a["majority+ring5"] - a["majority+background_ring"], 4), *ci(bs["majority+ring5"] - bs["majority+background_ring"])]; g, lo, hi = o["vs_majority"]["plus5"]; o["verdict"] = "helps" if g >= .01 and lo > 0 else "adds noise" if hi < 0 else "no detectable effect"; return o
    X = units(); Y = X.merge(pd.read_csv(f"{H}/results/partC_features.csv", dtype={"pid": str}), on=["pid", "cluster"]); assert len(Y) == len(X) and not Y.isna()[[c for c in Y if c[-2:] in ("_0", "_1")]].any().any()
    assert X.groupby("pid").y.nunique().max() == 1; X2, Y2 = X.drop_duplicates("pid").reset_index(drop=True), Y.drop_duplicates("pid").reset_index(drop=True); mid = lambda d: d[(d.diam >= 6) & (d.diam <= 20)].reset_index(drop=True)
    with Pool(6) as p:
        out = {"A": {f"{n}_{c}{t}": partA(q, c, p) for n, d in (("C1", X), ("C2", X2)) for c, t, q in (("D", "", d), ("ASD", "", d), ("D", "_6_20", mid(d)))}}; print(json.dumps(out, indent=1), flush=True)
        out["B"] = {n: partB(d, p) for n, d in (("C1", Y), ("C2", Y2), ("C1_6_20", mid(Y)))}
    json.dump(out, open(f"{H}/results/partC.json", "w"), indent=1); print(json.dumps(out["B"], indent=1)); print("PARTCDONE")
