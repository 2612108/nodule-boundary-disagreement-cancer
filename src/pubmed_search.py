import urllib.request,urllib.parse,json,time
B="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
def g(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"litcheck/1.0"}),timeout=40).read().decode()
        except Exception as e: time.sleep(3)
    return "{}"
Q={"disagree_malig":'(lung OR pulmonary) AND nodule* AND (segmentation OR contour* OR delineation) AND (disagreement OR "inter-reader" OR interobserver OR "inter-observer") AND (malignan* OR cancer) AND CT',
"seg_uncertainty":'(segmentation uncertainty OR segmentation variability OR annotator disagreement) AND (malignan* OR diagnosis) AND (nodule* OR lesion*) AND (informative OR predict*)',
"acra_nodule_var":'"Acad Radiol"[jour] AND nodule* AND (variability OR agreement OR segmentation)',
"lidc_contour":'(LIDC OR "Lung Image Database Consortium") AND (variability OR agreement) AND (contour* OR boundar* OR outline* OR segmentation)',
"nlst501":'LIDC-annot-NLST501 OR (NLST AND multi-reader AND annotation* AND nodule*)',
"perinod":'(perinodular OR peritumoral) AND (nodule*) AND radiomic* AND (malignan* OR benign) AND lung',
"radiomics_seg_robust":'radiomic* AND lung AND (segmentation OR delineation) AND (robustness OR reproducibility OR stability) AND (nodule* OR tumor*)',
"size_confound":'radiomic* AND (volume OR size) AND (confound* OR "added value" OR surrogate OR dependency) AND lung'}
for k,q in Q.items():
    r=json.loads(g(B+"esearch.fcgi?"+urllib.parse.urlencode(dict(db="pubmed",term=q,retmode="json",retmax=25,sort="relevance")))).get("esearchresult",{})
    ids=r.get("idlist",[]); print(f"\n## {k} n={r.get('count')}"); time.sleep(.5)
    if not ids: continue
    s=json.loads(g(B+"esummary.fcgi?"+urllib.parse.urlencode(dict(db="pubmed",id=",".join(ids),retmode="json"))))["result"]; time.sleep(.5)
    for i in ids: print(i,s[i]["pubdate"][:4],s[i]["source"],"|",s[i]["title"][:150])
