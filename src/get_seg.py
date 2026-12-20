"""Download the 2,004 per-reader SEG series (public, CC BY 4.0) listed in the TCIA manifest. Resumable."""
import os, sys, io, time, zipfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
OUT = "/path/to/project/raw/seg"; os.makedirs(OUT, exist_ok=True)
L = [l.strip() for l in open("/path/to/project/raw/LIDC-annot-NLST501_Seg.tcia")]
U = [l for l in L[L.index("ListOfSeriesToDownload=") + 1:] if l]
if len(sys.argv) > 1: U = U[:int(sys.argv[1])]
def one(u):
    f = f"{OUT}/{u}.dcm"
    if os.path.exists(f): return 1
    for k in range(5):
        try:
            b = urllib.request.urlopen(f"https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID={u}", timeout=180).read()
            z = zipfile.ZipFile(io.BytesIO(b)); n = [x for x in z.namelist() if x.lower().endswith(".dcm")]
            assert len(n) == 1, n
            open(f + ".part", "wb").write(z.read(n[0])); os.rename(f + ".part", f); return 1
        except Exception as e: err = e; time.sleep(5 * (k + 1))
    print("MISS", u, repr(err)[:200], flush=True); return 0
t = time.time()
with ThreadPoolExecutor(4) as p: n = sum(p.map(one, U))
print("SEGDONE", n, "of", len(U), round(time.time() - t), "s")
