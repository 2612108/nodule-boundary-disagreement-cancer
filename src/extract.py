"""Per-reader nodule masks -> clusters across readers -> disagreement measures. Does NOT read any outcome.
Matching rule: lesions of different readers are the same nodule if their masks share a voxel, or their centroids are closer than
the larger of 3 mm and the bigger equivalent-sphere radius (single linkage). Several lesions of one reader in a cluster are merged."""
import glob, itertools, sys, numpy as np, pandas as pd, pydicom
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
H = "/path/to/project"
def lesions(f):
    d = pydicom.dcmread(f); s = d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0]
    px = d.pixel_array; px = px[None] if px.ndim == 2 else px
    dz = float(s.get("SpacingBetweenSlices") or s.SliceThickness); sp = [float(v) for v in s.PixelSpacing]
    lab = {g.SegmentNumber: g.SegmentLabel for g in d.SegmentSequence}; fr = {}
    for k, q in enumerate(d.PerFrameFunctionalGroupsSequence):
        n = q.SegmentIdentificationSequence[0].ReferencedSegmentNumber
        if lab[n].startswith("finding_id"): fr.setdefault(n, []).append((k, float(q.PlanePositionSequence[0].ImagePositionPatient[2])))
    out = []
    for n, L in fr.items():
        c = [np.column_stack([np.full(m.sum(), int(round(z * 100))), *np.nonzero(m)]) for k, z in L for m in [px[k] > 0] if m.any()]
        if c: out.append(dict(reader=str(d.ContentCreatorName), fid=float(lab[n].split()[-1]), vox=np.concatenate(c)))
    return str(d.PatientID), d.ReferencedSeriesSequence[0].SeriesInstanceUID, dz, sp, out
def surf(v, dz, sp):
    z = np.round((v[:, 0] - v[:, 0].min()) / (dz * 100)).astype(int); o = v[:, 1:].min(0); a = np.zeros((z.max() + 3, *(np.ptp(v[:, 1:], axis=0) + 3)), bool)
    a[z + 1, v[:, 1] - o[0] + 1, v[:, 2] - o[1] + 1] = 1; e = a & ~binary_erosion(a); p = np.argwhere(e)
    return np.column_stack([(p[:, 0] - 1) * dz + v[:, 0].min() / 100, (p[:, 1] - 1 + o[0]) * sp[0], (p[:, 2] - 1 + o[1]) * sp[1]])
def scan(fs):
    R = [lesions(f) for f in fs]; pid, ser, dz, sp, _ = R[0]
    assert len({r[1] for r in R}) == 1 and len({r[0] for r in R}) == 1, fs
    L = [l for r in R for l in r[4]]; vv = dz * sp[0] * sp[1]
    for l in L:
        l["set"] = set(map(tuple, l["vox"])); l["vol"] = len(l["set"]) * vv; l["r"] = (3 * l["vol"] / 4 / np.pi) ** (1 / 3)
        l["c"] = l["vox"].mean(0) * [.01, *sp]
    par = list(range(len(L)))
    def find(i):
        while par[i] != i: i = par[i]
        return i
    for i, j in itertools.combinations(range(len(L)), 2):
        a, b = L[i], L[j]
        if a["reader"] != b["reader"] and (a["set"] & b["set"] or np.linalg.norm(a["c"] - b["c"]) < max(3, a["r"], b["r"])): par[find(i)] = find(j)
    G = {}
    for i in range(len(L)): G.setdefault(find(i), []).append(L[i])
    rows = []
    for g, M in enumerate(G.values()):
        rd = {}
        for l in M: rd.setdefault(l["reader"], []).append(l)
        K = sorted(rd); S = [set().union(*(l["set"] for l in rd[k])) for k in K]
        row = dict(pid=pid, series=ser, cluster=g, n_readers=len(K), merged=len(M) - len(K), dz=dz, vol=np.mean([len(s) for s in S]) * vv,
                   readers="|".join(K), fids="|".join(",".join(str(l["fid"]) for l in rd[k]) for k in K), vols="|".join(f"{len(s)*vv:.2f}" for s in S))
        row["diam"] = 2 * (3 * row["vol"] / 4 / np.pi) ** (1 / 3)
        if len(K) >= 2:
            P = [surf(np.array(sorted(s)), dz, sp) for s in S]; T = [cKDTree(p) for p in P]; dd = {}; sd = {}
            for i, j in itertools.combinations(range(len(K)), 2):
                dd[i, j] = 1 - 2 * len(S[i] & S[j]) / (len(S[i]) + len(S[j])); x, y = T[j].query(P[i])[0], T[i].query(P[j])[0]; sd[i, j] = (x.sum() + y.sum()) / (len(x) + len(y))
            row["D"] = np.mean(list(dd.values())); row["ASD"] = np.mean(list(sd.values()))
            if len(K) == 4:
                for q, (a, b) in enumerate([((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]): row[f"p{q}a"], row[f"p{q}b"] = dd[a], dd[b]
            # direction-wise boundary radius per reader from the consensus centroid (Amendment G1)
            allv = [np.array(sorted(s)) * [.01, *sp] for s in S]; c = np.mean([v.mean(0) for v in allv], 0)
            u = np.random.RandomState(0).normal(size=(1500, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True); h = np.array([dz, *sp]) / 2; rr = []
            for v in allv:
                w = v - c; n = np.linalg.norm(w, axis=1); t = cKDTree(w); r = np.arange(0, n.max() + .5, .5); q = u[:, None] * r[None, :, None]
                near = t.query(q.reshape(-1, 3), p=np.inf, distance_upper_bound=h.max())[1].reshape(len(u), -1)
                ok = near < len(w); e = np.zeros_like(ok); e[ok] = (np.abs(q[ok] - w[near[ok]]) <= h + 1e-6).all(1); rr.append((e * r).max(1))
            s = np.std(rr, axis=0); row["uniform"] = s.mean() / (row["diam"] / 2); row["uneven"] = s.std() / (row["diam"] / 2)
        rows.append(row)
    return rows
if __name__ == "__main__":
    fs = sorted(glob.glob(f"{H}/raw/seg/*.dcm")); D = {}
    with Pool(6) as p:
        ids = [pydicom.dcmread(f, specific_tags=["PatientID"], stop_before_pixels=True).PatientID for f in fs]
        for f, i in zip(fs, ids): D.setdefault(i, []).append(f)
        J = list(D.values())[: int(sys.argv[1])] if len(sys.argv) > 1 else list(D.values())
        T = pd.DataFrame([r for x in p.imap(scan, J) for r in x])
    T.to_csv(f"{H}/results/nodules{'_test' if len(sys.argv) > 1 else ''}.csv", index=False)
    print("EXTRACTDONE files", len(fs), "patients", len(J), "nodules", len(T)); print(T.n_readers.value_counts().to_dict(), "merged", (T.merged > 0).sum())
    print(T[T.n_readers >= 3][["diam", "D", "ASD", "uniform", "uneven"]].describe().round(3).to_string())
