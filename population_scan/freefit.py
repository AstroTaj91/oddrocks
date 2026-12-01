import io, sys, numpy as np, pandas as pd, requests
sys.path.insert(0,'/home/claude/oddrocks')
from oddrocks.cutouts import _load, _shift_psf
from astropy.io import fits
from astropy.wcs import WCS
B="https://api.lsst.fink-portal.org/api/v1"
def get(sid): return requests.post(f"{B}/cutouts",json={'diaSourceId':str(sid),'kind':'Difference','output-format':'FITS'},timeout=120).content
def fit(b, sig_as):
    img,unc,psf=_load(b); psf=np.nan_to_num(psf)
    s=sig_as/0.2; ny,nx=img.shape; yy,xx=np.mgrid[0:ny,0:nx]
    outer=np.hypot(xx-(nx-1)/2,yy-(ny-1)/2)>12
    mad=1.4826*np.median(np.abs(img[outer]-np.median(img[outer])))
    med=np.median(unc); sig=np.sqrt(unc) if abs(np.log(np.sqrt(med)/mad))<abs(np.log(med/mad)) else unc
    w=np.clip(img*(np.hypot(xx-(nx-1)/2,yy-(ny-1)/2)<2*s),0,None); y0,x0=(w*yy).sum()/w.sum(),(w*xx).sum()/w.sum()
    best=None
    for dy in np.arange(-1.0,1.01,0.1):
        for dx in np.arange(-1.0,1.01,0.1):
            cy,cx=y0+dy,x0+dx
            m=_shift_psf(psf,img.shape,cy,cx)
            core=np.hypot(xx-cx,yy-cy)<1.5*s
            a=(img[core]*m[core]/sig[core]**2).sum()/(m[core]**2/sig[core]**2).sum()
            chi=(((img-a*m)/sig)[core]**2).sum()
            if best is None or chi<best[0]: best=(chi,cy,cx,a,m)
    _,cy,cx,a,m=best
    res=img-a*m; r=np.hypot(xx-cx,yy-cy); ring=(r>=2.5*s)&(r<7*s)
    ux,uy=(xx-cx)/np.maximum(r,1e-6),(yy-cy)/np.maximum(r,1e-6)
    dxp,dyp=(res*ux)[ring].sum()/a,(res*uy)[ring].sum()/a
    with fits.open(io.BytesIO(b)) as h: wc=WCS(h[0].header,naxis=2)
    (r0,d0),(r1,d1)=wc.all_pix2world([[cx,cy],[cx+dxp*50,cy+dyp*50]],0)
    r0,d0,r1,d1=map(np.radians,(r0,d0,r1,d1))
    pa=np.degrees(np.arctan2(np.sin(r1-r0)*np.cos(d1),np.cos(d0)*np.sin(d1)-np.sin(d0)*np.cos(d1)*np.cos(r1-r0)))%360
    ringsum=res[ring].sum()/a; ringerr=np.sqrt((sig[ring]**2).sum())/a
    return np.hypot(dxp,dyp), pa, ringsum, ringsum/ringerr
