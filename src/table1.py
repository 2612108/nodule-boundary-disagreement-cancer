"""Descriptive numbers for the manuscript (Table 1, flow, distributions). No hypothesis test."""
import json, sys, numpy as np, pandas as pd
H="/path/to/project"; N=pd.read_csv(f"{H}/results/nodules.csv",dtype={"pid":str}); P=pd.read_csv(f"{H}/raw/LIDC-annot-NLST501-patients.csv",dtype=str); S=pd.read_csv(f"{H}/raw/LIDC-annot-NLST501-series.csv",dtype={"pid":str}).drop_duplicates("series_uid").set_index("series_uid")
E=N[N.n_readers>=3]; X=E.sort_values(["pid","n_readers","vol"],ascending=[True,False,False]).drop_duplicates("pid").merge(P[["pid","nlst_diagnosis"]],on="pid"); X["y"]=(X.nlst_diagnosis=="cancer").astype(int); X["mf"]=X.series.map(S.manufacturer)
q=lambda v:f"{v.median():.2f} ({v.quantile(.25):.2f}-{v.quantile(.75):.2f})"
o={"patients_total":len(P),"cancer_total":int((P.nlst_diagnosis=="cancer").sum()),"patients_with_any_contour":N.pid.nunique(),"clusters":len(N),"by_readers":N.n_readers.value_counts().sort_index().to_dict(),"clusters_ge3":len(E),"patients_ge3":E.pid.nunique(),"clusters_ge3_by_readers":E.n_readers.value_counts().to_dict(),"nodules_per_patient":q(E.groupby("pid").size())}
for n,g in (("all",X),("cancer",X[X.y==1]),("no_cancer",X[X.y==0])):
    o[n]=dict(n=len(g),diam=q(g.diam),D=q(g.D),ASD=q(g.ASD),dz=q(g.dz),readers={int(k):int(v) for k,v in g.n_readers.value_counts().items()},size={k:int(v) for k,v in zip(("<6","6-<8","8-<15",">=15"),np.histogram(g.diam,[0,6,8,15,999])[0])},mf=g.mf.value_counts(dropna=False).to_dict())
b=pd.cut(X.diam,[0,6,8,15,999],right=False,labels=["<6","6-<8","8-<15",">=15"]); o["D_by_size_cancer"]={f"{k[0]}|{k[1]}":f"{len(v)}: {q(v)}" for k,v in X.groupby([b,"y"],observed=True).D}
L=pd.read_csv(f"{H}/results/partC_link.csv"); o["linked"]=len(L); R=pd.read_csv("/path/to/nlst501_refs.csv").set_index("aid"); l=L.aid.map(R.label); o["link_labels"]=l.value_counts().to_dict(); o["link_dist_mean"]=float(L.dist.mean())
print(json.dumps(o,indent=1,default=str)); json.dump(o,open(f"{H}/results/table1.json","w"),indent=1,default=str)
