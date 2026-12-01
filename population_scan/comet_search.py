import glob, json, re, time, numpy as np, pandas as pd, requests
from astropy.time import Time
from scipy.interpolate import CubicSpline
v=pd.read_parquet('/home/claude/data/visits.parquet')
COLS=",".join(["r:diaObjectId","r:diaSourceId","r:midpointMjdTai","r:ra","r:dec","r:psfFlux","r:psfFluxErr","r:band","r:visit","r:reliability","r:extendedness","r:trailLength","r:ixx","r:iyy","r:ixy","r:ixxPSF","r:iyyPSF","r:ixyPSF","r:apFlux","r:snr","r:templateFlux","f:firstDiaSourceMjdTaiFink"])
def hms(x,h):
    s=-1 if str(x).startswith('-') else 1; p=[float(t) for t in str(x).strip('+-').split(':')]; return s*(p[0]+p[1]/60+p[2]/3600)*(15 if h else 1)
def sep(r1,d1,r2,d2):
    r1,d1,r2,d2=map(np.radians,(r1,d1,r2,d2)); return np.degrees(np.arccos(np.clip(np.sin(d1)*np.sin(d2)+np.cos(d1)*np.cos(d2)*np.cos(r1-r2),-1,1)))
rows=[]; summ=[]
for fn in sorted(glob.glob('/home/claude/data/ephem_c/*.json')):
    name=fn.split('/')[-1][:-5]
    d=pd.DataFrame(json.load(open(fn))['data']); mjd=d.Date.astype(float).to_numpy()-2400000.5
    sra=CubicSpline(mjd,np.unwrap(np.radians([hms(x,True) for x in d.RA]))); sde=CubicSpline(mjd,np.radians([hms(x,False) for x in d.DEC]))
    sv=CubicSpline(mjd,d.VMag.astype(float).to_numpy())
    pr,pdc=np.degrees(sra(v.mjd.to_numpy()))%360,np.degrees(sde(v.mjd.to_numpy()))
    hit=sep(pr,pdc,v.ra.to_numpy(),v.dec.to_numpy())<np.maximum(1.75,v.maxsep.to_numpy()+0.2)
    g=v[hit].sort_values('mjd')
    if not len(g): summ.append(dict(comet=name,n_visits=0)); continue
    blocks=(g.mjd.diff()>2/24).cumsum(); nret=0; ndet=0
    for _,b in g.groupby(blocks):
        t1,t2=b.mjd.min()-15/1440,b.mjd.max()+15/1440; tm=(t1+t2)/2
        span=sep(np.degrees(sra(t1)),np.degrees(sde(t1)),np.degrees(sra(t2)),np.degrees(sde(t2)))*3600
        rad=min(span/2+60,1800)
        pl={'ra':str(np.degrees(sra(tm))%360),'dec':str(np.degrees(sde(tm))),'radius':str(rad),'startdate':Time(t1,format='mjd').iso,'window':t2-t1,'kind':'across','columns':COLS,'output-format':'json'}
        try: r=requests.post('https://api.lsst.fink-portal.org/api/v1/conesearch',json=pl,timeout=180); res=r.json() if r.status_code==200 else []
        except Exception: res=[]
        nret+=len(res)
        for o in res:
            o={k.split(':',1)[-1]:val for k,val in o.items()}; t=o['midpointMjdTai']
            if not (t1<=t<=t2): continue
            p_r,p_d=np.degrees(sra(t))%360,np.degrees(sde(t))
            o.update(comet=name,pred_ra=p_r,pred_dec=p_d,pred_v=float(sv(t)),offset=float(sep(p_r,p_d,o['ra'],o['dec'])*3600)); rows.append(o); ndet+=1
    summ.append(dict(comet=name,n_visits=len(g),n_blocks=blocks.nunique(),n_returned=nret,n_in_window=ndet,vmin=float(np.nanmin(sv(g.mjd.to_numpy())))))
    print(summ[-1],flush=True)
pd.DataFrame(rows).to_parquet('/home/claude/data/comet_hits.parquet'); pd.DataFrame(summ).to_csv('/home/claude/data/comet_search_summary.csv',index=False)
h=pd.DataFrame(rows)
if len(h): print(h.sort_values('offset')[['comet','midpointMjdTai','band','psfFlux','snr','offset','pred_v']].head(80).to_string())
