"""Part B as fixed in PROTOCOL_PART_B.md. 'features' step reads no outcome; 'test' step joins it."""
import sys, os, glob, json, numpy as np, pandas as pd, pydicom, SimpleITK as sitk
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt as edt
from scipy.stats import skew, kurtosis
H = "/path/to/project"; V = "/path/to/nlst/volumes"; REG = ["core", "majority", "union", "plus2", "plus5", "plus10"]
def feats(h, g):
    if len(h) < 2: h = np.repeat(h, 2); g = np.repeat(g, 2)
    c = np.bincount(((h + 1000) // 25).astype(int), minlength=65); p = c[c > 0] / c.sum(); s = h.std()
    return [h.mean(), s, skew(h) if s > 0 else 0, kurtosis(h) if s > 0 else 0, *np.percentile(h, [10, 50, 90]), -(p * np.log2(p)).sum(), (h > -300).mean(), ((h >= -700) & (h <= -300)).mean(), g.mean(), g.std()]
def one(a):
    r, fs = a; im = sitk.ReadImage(f"{V}/{r['series']}.nii.gz"); o = np.array(im.GetOrigin()); sp = np.array(im.GetSpacing()); D = np.array(im.GetDirection()).reshape(3, 3)
    assert np.allclose(np.abs(np.diag(D)), 1, atol=1e-3), r["pid"]
    H0 = sitk.GetArrayFromImage(im).astype(np.float32); sh = H0.shape; vote = np.zeros(sh, np.int8); lung = np.zeros(sh, bool); allles = np.zeros(sh, bool); zerr = 0.
    want = dict(zip(r["readers"].split("|"), [[float(i) for i in x.split(",")] for x in r["fids"].split("|")]))
    for f in fs:
        d = pydicom.dcmread(f); px = d.pixel_array; px = px[None] if px.ndim == 2 else px; lab = {s.SegmentNumber: s.SegmentLabel for s in d.SegmentSequence}; m = np.zeros(sh, bool)
        for k, q in enumerate(d.PerFrameFunctionalGroupsSequence):
            p = [float(v) for v in q.PlanePositionSequence[0].ImagePositionPatient]; zf = (p[2] - o[2]) / (sp[2] * D[2, 2]); z = int(round(zf)); zerr = max(zerr, abs(zf - z), abs(p[0] - o[0]), abs(p[1] - o[1]))
            L = lab[q.SegmentIdentificationSequence[0].ReferencedSegmentNumber]
            if not 0 <= z < sh[0]: zerr = 99; continue
            if L == "Lung": lung[z] |= px[k] > 0
            else:
                allles[z] |= px[k] > 0
                if float(L.split()[-1]) in want.get(str(d.ContentCreatorName), []): m[z] |= px[k] > 0
        vote += m
    n = r["n_readers"]; core = vote == n; maj = vote * 2 >= n; top = vote == vote.max(); core = core if core.any() else top; maj = maj if maj.any() else top
    w = np.argwhere(vote > 0); pad = np.ceil(12 / sp[::-1]).astype(int) + 1; lo = np.maximum(w.min(0) - pad, 0); hi = np.minimum(w.max(0) + pad + 1, sh); S = tuple(slice(a, b) for a, b in zip(lo, hi))
    h = np.clip(H0[S], -1000, 600); G = np.sqrt(sum(x ** 2 for x in np.gradient(h, *sp[::-1]))); dist = edt(~maj[S], sampling=sp[::-1]); lu = lung[S]
    M = dict(core=core[S], majority=maj[S], union=vote[S] > 0); M.update({f"plus{k}": maj[S] | ((dist <= k) & lu) for k in (2, 5, 10)}); ring = M["plus5"] & ~M["majority"] & ~(vote[S] > 0)
    out = dict(pid=r["pid"], zerr=zerr, lung_frac_ring=float(lu[(dist <= 5) & ~maj[S]].mean()), hu_majority=float(h[M["majority"]].mean())); 
    for k in REG: out[f"nvox_{k}"] = int(M[k].sum()); out.update({f"{k}_{i}": v for i, v in enumerate(feats(h[M[k]], G[M[k]]))})
    if ring.sum() < 20: ring = (dist <= 5) & ~maj[S]
    out.update({f"ring_{i}": v for i, v in enumerate(feats(h[ring], G[ring]))})
    rg = np.argwhere(ring) - (np.array(ring.shape) // 2); rs = np.random.RandomState(int(r["pid"])); L = np.argwhere(lung); tree = cKDTree(np.argwhere(allles) * sp[::-1]); best = (-1, None)
    for c in L[rs.randint(0, len(L), 400)]:
        q = rg + c
        if (q < 1).any() or (q >= np.array(sh) - 1).any() or tree.query(c * sp[::-1])[0] < 20: continue
        t = tuple(q.T); s = lung[t].mean()
        if s > best[0]: best = (s, t)
        if s >= .98: break
    t = best[1]; out["bg_lung"] = best[0]
    if t is not None:
        b0, b1 = np.maximum(np.min(t, 1) - 1, 0), np.max(t, 1) + 2; hb = np.clip(H0[tuple(slice(a, b) for a, b in zip(b0, b1))], -1000, 600); gb = np.sqrt(sum(x ** 2 for x in np.gradient(hb, *sp[::-1]))); u = tuple(a - b for a, b in zip(t, b0))
        out.update({f"bg_{i}": v for i, v in enumerate(feats(hb[u], gb[u]))})
    return out
def pick():
    N = pd.read_csv(f"{H}/results/nodules.csv", dtype={"pid": str}); E = N[N.n_readers >= 3]
    return E.sort_values(["pid", "n_readers", "vol"], ascending=[True, False, False]).drop_duplicates("pid").reset_index(drop=True)
if sys.argv[1] == "features":
    X = pick(); F = {}; C = f"{H}/results/seg_index.json"
    if os.path.exists(C): F = json.load(open(C))
    else:
        for f in sorted(glob.glob(f"{H}/raw/seg/*.dcm")): F.setdefault(pydicom.dcmread(f, specific_tags=["PatientID"], stop_before_pixels=True).PatientID, []).append(f)
        json.dump(F, open(C, "w"))
    J = [(r, F[r["pid"]]) for r in X.to_dict("records")]; J = J[: int(sys.argv[2])] if len(sys.argv) > 2 else J
    with Pool(4) as p: T = pd.DataFrame(list(p.imap(one, J, chunksize=1)))
    T.to_csv(f"{H}/results/partB_features{'_test' if len(sys.argv) > 2 else ''}.csv", index=False)
    print("FEATDONE", len(T), "max position error", T.zerr.max(), "n>0.05:", (T.zerr > .05).sum(), "NaN", int(T.isna().sum().sum()))
    print(T[["hu_majority", "lung_frac_ring", "bg_lung"] + [f"nvox_{k}" for k in REG]].describe().round(2).to_string())
else:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score as auc
    X = pick().merge(pd.read_csv(f"{H}/results/partB_features.csv", dtype={"pid": str}), on="pid"); P = pd.read_csv(f"{H}/raw/LIDC-annot-NLST501-patients.csv", dtype=str)
    X = X.merge(P[["pid", "nlst_diagnosis"]], on="pid"); X["y"] = (X.nlst_diagnosis == "cancer").astype(int)
    def base(d):
        l = np.log(d.diam.values); t = np.percentile(l, [5, 35, 65, 95]); f = lambda a: np.clip(a, 0, None) ** 3
        return np.column_stack([l] + [(f(l - t[j]) - f(l - t[2]) * (t[3] - t[j]) / (t[3] - t[2]) + f(l - t[3]) * (t[2] - t[j]) / (t[3] - t[2])) / (t[3] - t[0]) ** 2 for j in (0, 1)] + [d.n_readers, d.dz])
    def oof(a):
        M, y, r = a; o = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(M, y):
            m = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), {"logisticregression__C": [.001, .01, .1, 1, 10]}, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=100 + r)).fit(M[tr], y[tr]); o[te] = m.predict_proba(M[te])[:, 1]
        return o
    def run(d, pool):
        y = d.y.values; B = base(d); c = lambda k: d[[f"{k}_{i}" for i in range(12)]].values
        A = {"base": B, **{k: np.column_stack([B, c(k)]) for k in REG}, "majority+ring5": np.column_stack([B, c("majority"), c("ring")]), "majority+background_ring": np.column_stack([B, c("majority"), c("bg")])}
        R = {k: np.mean(pool.map(oof, [(M, y, r) for r in range(10)]), 0) for k, M in A.items()}; rng = np.random.RandomState(19); I = [rng.randint(0, len(y), len(y)) for _ in range(2000)]
        bs = {k: np.array([auc(y[i], p[i]) for i in I]) for k, p in R.items()}; ci = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
        o = dict(n=len(y), cancers=int(y.sum()), auc={k: [round(auc(y, p), 4), *ci(bs[k])] for k, p in R.items()}, vs_majority={k: [round(auc(y, R[k]) - auc(y, R["majority"]), 4), *ci(bs[k] - bs["majority"])] for k in R if k != "majority"})
        o["ring5_minus_background_ring"] = [round(auc(y, R["majority+ring5"]) - auc(y, R["majority+background_ring"]), 4), *ci(bs["majority+ring5"] - bs["majority+background_ring"])]; return o
    with Pool(6) as p: out = dict(all=run(X, p), size_6_20=run(X[(X.diam >= 6) & (X.diam <= 20)].reset_index(drop=True), p))
    g, lo, hi = out["all"]["vs_majority"]["plus5"]; out["PRIMARY"] = "helps" if g >= .01 and lo > 0 else "adds noise" if hi < 0 else "no detectable effect"
    json.dump(out, open(f"{H}/results/partB.json", "w"), indent=1); print(json.dumps(out, indent=1))
