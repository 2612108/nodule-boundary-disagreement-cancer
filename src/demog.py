"""Age, sex, race, smoking of the analysed patients (NLST participant table, read only)."""
import pandas as pd, json
H="/path/to/project"; C=pd.read_csv("/path/to/nlst/clinical/nlst_prsn.csv",dtype=str,low_memory=False)
print([c for c in C.columns if any(k in c.lower() for k in("pid","age","gender","sex","race","cig","pack","pkyr","stage","hist","canc"))][:60])
N=pd.read_csv(f"{H}/results/nodules.csv",dtype={"pid":str}); P=pd.read_csv(f"{H}/raw/LIDC-annot-NLST501-patients.csv",dtype=str); X=P[P.pid.isin(N[N.n_readers>=3].pid)].merge(C,on="pid",how="left",suffixes=("","_c")); print(len(X),X.study_yr.value_counts().to_dict())
for n,g in(("all",X),("cancer",X[X.nlst_diagnosis=="cancer"]),("no",X[X.nlst_diagnosis!="cancer"])):
    print(n,len(g)); a=pd.to_numeric(g.age); print(" age",a.median(),a.quantile([.25,.75]).tolist(),"missing",int(a.isna().sum()))
    for c in("gender","race","cigsmok","de_type","de_stag"):
        if c in g: print(" ",c,g[c].value_counts(dropna=False).head(12).to_dict())
    if "pkyr" in g: k=pd.to_numeric(g.pkyr); print(" pkyr",k.median(),k.quantile([.25,.75]).tolist())
