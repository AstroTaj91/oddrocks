import json, os, time, re
import numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
cov=pd.read_parquet('/home/claude/data/comet_coverage.parquet')
names=cov[cov.tmag<23.5].name.unique().tolist()
v=pd.read_parquet('/home/claude/data/visits.parquet')
jd0=v.mjd.min()+2400000.5-0.5; nbd=int((v.mjd.max()-v.mjd.min()+1.5)*6)
os.makedirs('/home/claude/data/ephem_c',exist_ok=True)
def key(n):
    m=re.match(r'^(\d+[PDI])',n)
    if m: return m.group(1)
    return n.split(' (')[0]
def go(n):
    k=key(n); fn=f"/home/claude/data/ephem_c/{k.replace('/','_').replace(' ','_')}.json"
    if os.path.exists(fn): return n,'cached'
    p={'-name':f'c:{k}','-ep':f'{jd0}','-nbd':nbd,'-step':'4h','-observer':'X05','-mime':'json','-tcoor':1,'-output':'--jd'}
    for _ in range(3):
        try:
            r=requests.get('https://ssp.imcce.fr/webservices/miriade/api/ephemcc.php',params=p,timeout=180)
            j=r.json()
            if 'data' in j: json.dump(j,open(fn,'w')); return n,'ok'
            return n,'nodata '+str(j.get('message',''))[:80]
        except Exception as e: err=repr(e)[:80]; time.sleep(5)
    return n,'fail '+err
with ThreadPoolExecutor(3) as ex:
    for n,s in ex.map(go,names): print(n,s,flush=True)
