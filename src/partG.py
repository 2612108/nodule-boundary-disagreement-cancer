"""Part G as fixed in PROTOCOL_PART_G.md."""
import sys; sys.path.insert(0, "/path/to/project/src")
from partF import *
import pydicom, SimpleITK as sitk
def fboot(y, p, q, seed, B=1000):  # bootstrap of an AUC difference with one nodule per patient
    rng = np.random.RandomState(seed); a, b = np.where(y == 1)[0], np.where(y == 0)[0]; K_ = lambda s: (s[a][:, None] > s[b]) + .5 * (s[a][:, None] == s[b]); H_ = K_(p) - K_(q); W = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), B); wa, wb = W[:, a], W[:, b]; d = np.einsum("ij,jk,ik->i", wa, H_, wb) / (wa.sum(1) * wb.sum(1)); return H_.mean(), *np.percentile(d, [2.5, 97.5])
def draw(e, rng, prev):
    lo, hi = -30., 30.
    for _ in range(60):
        m = (lo + hi) / 2
        if (1 / (1 + np.exp(-(e + m)))).mean() > prev: hi = m
        else: lo = m
    return (rng.rand(len(e)) < 1 / (1 + np.exp(-(e + lo)))).astype(int)
zs = lambda v: (v - v.mean()) / v.std()
def g1(a):
    OR, s = a; B = base(M); _, b, Z = ll(B, M.y.values); D = M.D.values; y = draw(Z @ b + np.log(OR) * zs(D), np.random.RandomState(7000 + s), M.y.mean()); F = np.column_stack([B, D]); l0 = ll(B, y)[0]; l1, b1, _ = ll(F, y); bs = ll(np.column_stack([B, M.ASD]), y)[1][-1]; g = M.pid.values
    f = lambda X: np.mean([oof1((X, y, g, r, X.shape[1], False))[0] for r in range(10)], 0); d, lo, _ = fboot(y, f(F), f(B), s); return chi2.sf(2 * (l1 - l0), 1) < .05, d >= .01, lo > 0, chi2.sf(2 * (l1 - l0), 1) < .05 and d >= .01 and lo > 0 and b1[-1] * bs > 0, d
def g2(a):
    OR, s = a; B = base(M); m = np.column_stack([B, feats(M, "majority")]); z = np.column_stack([np.ones(len(M)), (m - m.mean(0)) / m.std(0)]); t = M["ring_0"].values; t = zs(t - z @ np.linalg.lstsq(z, t, rcond=None)[0]); y0 = M.y.values; g = M.pid.values; C = G2C; e = fitpred(m, y0, m, 0, C); y = draw(e + np.log(OR) * t, np.random.RandomState(9000 + s), y0.mean())
    f = lambda X: oof1((X, y, g, 0, 0, True))[0]; pm = f(m); r = []
    for X in (np.column_stack([B, feats(M, "plus5")]), np.column_stack([m, feats(M, "ring")])): d, lo, _ = fboot(y, f(X), pm, s); r += [d, d >= .01 and lo > 0]
    return r
m0 = np.column_stack([base(M), feats(M, "majority")]); G2C = float(pd.Series(oof1((m0, M.y.values, M.pid.values, 0, 0, True))[1]).mode().min())
def refitring(seed):
    i = np.random.RandomState(seed).randint(0, len(M), len(M)); d = M.iloc[i].reset_index(drop=True); y, g = d.y.values, d.pid.values; m = np.column_stack([base(d), feats(d, "majority")]); a = lambda X: auc(y, oof1((X, y, g, 0, 0, True))[0]); return a(np.column_stack([m, feats(d, "ring")])) - a(m)
def fall(r):  # votes, as in partB.one
    FS, r = r; im = sitk.ReadImage(f"/path/to/nlst/volumes/{r['series']}.nii.gz"); o = im.GetOrigin()[2]; dz = im.GetSpacing()[2] * im.GetDirection()[8]; vote = {}; want = dict(zip(r["readers"].split("|"), [[float(i) for i in x.split(",")] for x in r["fids"].split("|")]))
    for f in FS:
        d = pydicom.dcmread(f); px = d.pixel_array; px = px[None] if px.ndim == 2 else px; lab = {s.SegmentNumber: s.SegmentLabel for s in d.SegmentSequence}; m = {}
        for k, q in enumerate(d.PerFrameFunctionalGroupsSequence):
            L = lab[q.SegmentIdentificationSequence[0].ReferencedSegmentNumber]
            if L != "Lung" and float(L.split()[-1]) in want.get(str(d.ContentCreatorName), []): z = int(round((float(q.PlanePositionSequence[0].ImagePositionPatient[2]) - o) / dz)); m[z] = m.get(z, 0) | (px[k] > 0)
        for z, v in m.items(): vote[z] = vote.get(z, 0) + v.astype(int)
    t = max(v.max() for v in vote.values()); return r["pid"], r["cluster"], bool(t < r["n_readers"]), bool(2 * t < r["n_readers"])
def repeat(q, B=2000):
    q = q.reset_index(drop=True); l = rcs(np.log(q.diam.values)); acq = np.column_stack([q.dz, q.px, pd.get_dummies(q.mf).values, pd.get_dummies(q.kern.where(q.kern.map(q.kern.value_counts()) >= 10, "other")).values]).astype(float); ids = sorted(set(sum([x.split("|") for x in q.readers], []))); PR = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]; rr = [x.split("|") for x in q.readers]
    def R(ix, mode):
        o = []
        for k, (A_, B_) in enumerate(PR):
            v = [q[f"p{k}a"].values[ix], q[f"p{k}b"].values[ix]]
            if mode:
                for j, pr in enumerate((A_, B_)):
                    X = [np.ones((len(ix), 1)), l[ix]] + ([acq[ix]] if mode > 1 else []) + ([RD[k][j][ix]] if mode > 2 else []); X = np.column_stack(X); v[j] = v[j] - X @ np.linalg.lstsq(X, v[j], rcond=None)[0]
            o.append(spearmanr(*v)[0])
        return float(np.mean(o))
    RD = [[np.array([[float(i in (x[a], x[b])) for i in ids] for x in rr]) for a, b in pr] for pr in PR]; G_ = list(q.groupby("pid").indices.values()); rng = np.random.RandomState(19); out = {}; n = np.arange(len(q)); S_ = [np.concatenate([G_[j] for j in rng.randint(0, len(G_), len(G_))]) for _ in range(B)]
    for nm, md in (("raw", 0), ("size", 1), ("size_acq", 2), ("size_acq_reader", 3)): out[nm] = [round(v, 3) for v in (R(n, md), *np.percentile([R(s, md) for s in (S_ if md != 3 else S_[:1000])], [2.5, 97.5]))]
    return dict(n=len(q), patients=len(G_), readers=len(ids), **out)
if __name__ == "__main__":
    o = {}; save = lambda: json.dump(o, open(f"{H}/results/partG.json", "w"), indent=1, default=float)
    B = base(M); maj = np.column_stack([B, feats(M, "majority")]); p5 = np.column_stack([B, feats(M, "plus5")]); y = M.y.values; g = M.pid.values
    o["G7"] = {}; h = rd("/path/to/nlst/clinical/nlst_prsn.csv", dtype=str).set_index("pid"); c = M[M.y == 1].pid; o["G7"]["de_type"] = h.de_type.reindex(c).fillna("missing").value_counts().to_dict(); o["G7"]["de_stag"] = h.de_stag.reindex(c).fillna("missing").value_counts().to_dict()
    for n, d in (("all", M), ("cancer", M[M.y == 1]), ("no", M[M.y == 0])): o["G7"][n] = dict(texture=np.histogram(d.tl_texture, [0, 1.5, 2.5, 3.1])[0].tolist(), margin=np.histogram(d.tl_margin, [0, 1.5, 2.5, 3.1])[0].tolist(), spic=np.histogram(d.tl_spiculation, [0, 1.5, 2.5, 3.1])[0].tolist(), susp=[float(v) for v in d.susp.quantile([.5, .25, .75])])
    print(o["G7"], "G2C", G2C, flush=True)
    with Pool(8) as p:
        FI = json.load(open(f"{H}/results/seg_index.json")); R = p.map(fall, [(FI[r["pid"]], r) for r in E.to_dict("records")], chunksize=4); V_ = pd.DataFrame(R, columns=["pid", "cluster", "core", "maj"]); k = lambda d: V_.merge(d[["pid", "cluster"]], on=["pid", "cluster"])[["core", "maj"]].sum().tolist(); o["G7"]["fallback"] = dict(main=k(M), nodule=k(NN)); print(o["G7"]["fallback"], flush=True); save()
        o["G4"] = repeat(E[(E.n_readers == 4) & E.p0a.notna()]); print("G4", o["G4"], flush=True)
        R = p.map(oof1, [(X, y, g, r, 0, True) for X in (B, maj, p5) for r in range(100)], chunksize=1); P_ = [[np.mean([R[i * 100 + b * 10 + j][0] for j in range(10)], 0) for b in range(10)] for i in range(3)]; A_ = np.array([[auc(y, q) for q in r] for r in P_]); rg = lambda v: [round(float(x), 4) for x in (v.min(), np.median(v), v.max())]; full = [np.mean(r, 0) for r in P_]
        o["G3"] = dict(auc_base=rg(A_[0]), majority_vs_base=rg(A_[1] - A_[0]), plus5=rg(A_[2] - A_[1]), all100_majority_vs_base=contrast(M, full[1], full[0]), all100_plus5=contrast(M, full[2], full[1])); print("G3", o["G3"], flush=True); save()
        nc = np.where(M.calc.values < .5)[0]; o["G5"] = {}
        for v, nb in (("orig", 0), ("unpen", B.shape[1])):
            r1 = cvr(dict(b=B, m=maj), M, p, nb); D_ = M.iloc[nc].reset_index(drop=True); r2 = cvr(dict(b=base(D_), m=np.column_stack([base(D_), feats(D_, "majority")])), D_, p, nb); f1 = {k: np.full(len(M), np.nan) for k in r2}
            for k in r2: f1[k][nc] = r2[k]
            gg = lambda i: (auc(y[i], r1["m"][i]) - auc(y[i], r1["b"][i])) - (lambda j: auc(y[j], f1["m"][j]) - auc(y[j], f1["b"][j]))(i[M.calc.values[i] < .5]); rng = np.random.RandomState(19); bs = [gg(rng.randint(0, len(M), len(M))) for _ in range(2000)]; o["G5"][v] = [round(float(x), 4) for x in (gg(np.arange(len(M))), *np.percentile(bs, [2.5, 97.5]))]
        print("G5", o["G5"], flush=True); save()
        r = np.array(p.map(refitring, range(2000, 2500), chunksize=5)); o["G6"] = [round(float(x), 4) for x in (r.mean(), *np.percentile(r, [2.5, 97.5]))]; print("G6", o["G6"], flush=True); save()
        o["G1"] = {}
        for OR in (1.0, 1.5, 1.75, 2.0, 2.5, 3.0): r = np.array(p.map(g1, [(OR, s) for s in range(300)], chunksize=2), float).mean(0); o["G1"][str(OR)] = dict(zip(("lrt", "gain_ge", "lower_gt0", "rule", "mean_gain"), [round(float(x), 4) for x in r])); print("G1", OR, o["G1"][str(OR)], flush=True); save()
        o["G2"] = {}
        for OR in (1.0, 1.5, 2.0, 3.0, 4.0): r = np.array(p.map(g2, [(OR, s) for s in range(200)], chunksize=2), float).mean(0); o["G2"][str(OR)] = dict(zip(("plus5_gain", "plus5_rule", "ring_gain", "ring_rule"), [round(float(x), 4) for x in r])); print("G2", OR, o["G2"][str(OR)], flush=True); save()
    print("PARTGDONE")
