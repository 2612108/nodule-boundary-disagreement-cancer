"""Part H as fixed in PROTOCOL_PART_H.md."""
import sys; sys.path.insert(0, "/path/to/project/src"); MODE = sys.argv[1]; sys.argv = ["x", "none"]
from partF import *
import re
src = open(f"{H}/src/partB.py").read().split('if sys.argv[1] == "features":')[0]
a = '    M = dict(core='; assert src.count(a) == 1 and src.count('    for k in REG: out[f"nvox_{k}"]') == 1
src = src.replace(a, '''    _m = maj[S]; _t = _m & (h >= -500); fell = bool(_t.sum() < 10 or r["tex"] < 1.5); _t = _m if fell else _t; _d = edt(~_t, sampling=sp[::-1]); _p = _t | ((_d <= 5) & (lu | _m)); _r = _p & ~_t
    o2 = dict(pid=r["pid"], fell=fell, hu_tight=float(h[_t].mean()), hu_maj=float(h[_m].mean()), keep=float(_t.sum() / _m.sum())); [o2.update({f"{k}_{i}": v for i, v in enumerate(feats(h[q], G[q]))}) for k, q in (("tight", _t), ("tplus5", _p), ("tring", _r))]; return o2
''' + a)
ns = {"__name__": "pb"}; exec(compile(src, "partB_mod", "exec"), ns); one_ = ns["one"]
def one(a): return one_(a)
def q2c(d, pool, B, mods, cons):
    y = d.y.values; o = dict(n=len(d), cancers=int(y.sum()))
    for v, nb in (("orig", 0), ("unpen", B.shape[1])): R = cvr({k: np.column_stack([B] + [feats(d, j) for j in q]) for k, q in mods.items()}, d, pool, nb); o[v] = dict(auc={k: round(auc(y, p), 4) for k, p in R.items()}, **{k: contrast(d, R[a], R[b]) for k, (a, b) in cons.items()})
    return o
def rf(seed):
    i = np.random.RandomState(seed).randint(0, len(T), len(T)); d = T.iloc[i].reset_index(drop=True); y, g = d.y.values, d.pid.values; B = base(d); a = lambda *k: auc(y, oof1((np.column_stack([B] + [feats(d, j) for j in k]), y, g, 0, 0, True))[0]); t = a("tight"); return a("tplus5") - t, a("tight", "tring") - t
if MODE == "features":
    F = json.load(open(f"{H}/results/seg_index.json")); J = [({**r, "tex": r["tl_texture"]}, F[r["pid"]]) for r in M.to_dict("records")]
    with Pool(4) as p: X = pd.DataFrame(p.map(one, J, chunksize=1))
    X.to_csv(f"{H}/results/partH_features.csv", index=False); print("FEATDONE", len(X), "fallback", int(X.fell.sum()), X[["hu_maj", "hu_tight", "keep"]].median().round(2).to_dict(), "NaN", int(X.isna().sum().sum()))
else:
    T = M.merge(rd(f"{H}/results/partH_features.csv", dtype={"pid": str}), on="pid"); assert len(T) == 414; chk = np.abs(T.hu_maj - T.hu_majority).max(); print("HU check", chk); assert chk < 1e-3
    CB = lambda d: np.column_stack([base(d, "clin+"), d.calc]); o = {}
    with Pool(8) as p:
        for s, d in (("M", M), ("N", NN)):
            d = d.dropna(subset=["age", "tl_texture", "tl_spiculation"]).reset_index(drop=True); B = CB(d); D1 = np.column_stack([B, d.D]); w, _ = wald(D1, d.y.values, d.pid.values); R, _, _ = cv(dict(b=B, f=D1), d, p, False, 0); y = d.y.values
            o[f"H1_{s}"] = dict(q1=dict(n=len(d), cancers=int(y.sum()), auc_base=round(auc(y, R["b"]), 4), auc_full=round(auc(y, R["f"]), 4), diff=contrast(d, R["f"], R["b"]), **w), q2=q2c(d, p, B, dict(base=[], majority=["majority"], plus5=["plus5"], ring=["majority", "ring"], control=["majority", "bg"]), dict(plus5=("plus5", "majority"), majority_vs_base=("majority", "base"), ring=("ring", "majority"), ring_minus_control=("ring", "control")))); print(s, o[f"H1_{s}"], flush=True)
            o[f"H3_{s}"] = q1(d[d.n_readers == 4].assign(n_readers=lambda q: 4).reset_index(drop=True), "orig", p) if False else None
            d4 = d[d.n_readers == 4].reset_index(drop=True); B4 = np.column_stack([base(d4, "size"), d4.dz]); F4 = np.column_stack([B4, d4.D]); w4, _ = wald(F4, d4.y.values, d4.pid.values); R, _, _ = cv(dict(b=B4, f=F4), d4, p, False, 0); y4 = d4.y.values; o[f"H3_{s}"] = dict(n=len(d4), cancers=int(y4.sum()), auc_base=round(auc(y4, R["b"]), 4), auc_full=round(auc(y4, R["f"]), 4), diff=contrast(d4, R["f"], R["b"]), **w4); print(o[f"H3_{s}"], flush=True)
        o["H2"] = q2c(T, p, base(T), dict(base=[], majority=["majority"], tight=["tight"], tplus5=["tplus5"], tring=["tight", "tring"]), dict(tight_vs_majority=("tight", "majority"), tight_vs_base=("tight", "base"), plus5=("tplus5", "tight"), ring=("tring", "tight"))); print("H2", o["H2"], flush=True)
        r = np.array(p.map(rf, range(3000, 3500), chunksize=5)); o["H2_refit"] = {k: [round(float(v), 4) for v in np.percentile(r[:, j], [2.5, 97.5])] for j, k in enumerate(("plus5", "ring"))}
    o["H3_corr"] = {s: [round(float(np.exp(np.log(v) / np.sqrt(.56))), 2) for v in (q["OR"], *q["ci"])] for s, q in json.load(open(f"{H}/results/partD.json"))["D1_D2"].items() if s in ("M_orig", "N_orig")}
    X = T[["hu_maj", "hu_tight", "keep"]].median().round(3).to_dict(); o["H2_desc"] = dict(fallback=int(T.fell.sum()), **X); print(o["H2_refit"], o["H3_corr"], o["H2_desc"]); json.dump(o, open(f"{H}/results/partH.json", "w"), indent=1, default=float); print("PARTHDONE")
