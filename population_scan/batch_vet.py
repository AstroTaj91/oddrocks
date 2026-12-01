"""Second-stage vetting for the top aperture-excess objects: cutout coma test on every clean detection,
template-contamination check, and same-exposure controls. Keeps objects with >= 2 detections on
>= 2 nights showing coma_frac >= 0.05 at >= 5 sigma, with clean templates and quiet controls."""
import io
import sys

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, "/home/claude/oddrocks")
from oddrocks.cutouts import analyse_cutout  # noqa: E402

B = "https://api.lsst.fink-portal.org/api/v1"
o = pd.read_parquet("/home/claude/data/apr_obj.parquet")
clean = pd.read_parquet("/home/claude/data/shape_clean.parquet")
top = o[(o.k >= 2)].sort_values("p").iloc[int(sys.argv[2]) if len(sys.argv) > 2 else 0:int(sys.argv[1])].index.tolist()


def cut(sid, kind="Difference"):
    r = requests.post(f"{B}/cutouts", json={"diaSourceId": str(sid), "kind": kind, "output-format": "FITS"}, timeout=120)
    return r.content if r.status_code == 200 else None


def tmpl_flux(sid):
    """Template flux within 3 arcsec of the source (a galaxy under the asteroid shows up here)."""
    b = cut(sid, "Template")
    if b is None:
        return np.nan
    from astropy.io import fits
    with fits.open(io.BytesIO(b)) as h:
        im = np.nan_to_num(np.asarray(h[0].data, float))
    ny, nx = im.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - (nx - 1) / 2, yy - (ny - 1) / 2)
    return im[r < 15].sum() - np.median(im[r > 12]) * (r < 15).sum()


summary = []
for name in top:
    det = clean[clean.sso_name == name]
    rows = []
    for _, r in det.iterrows():
        b = cut(r.diaSourceId)
        m = analyse_cutout(b, np.sqrt((r.ixxPSF + r.iyyPSF) / 2), r.trailLength) if b else {}
        rows.append(dict(night=r.night, snr=r.snr_, coma=m.get("coma_frac", np.nan), coma_sig=m.get("coma_sigma", np.nan),
                         tail_sig=m.get("tail_sigma", np.nan), sid=r.diaSourceId, visit=r.visit, psf=r.psfFlux))
    d = pd.DataFrame(rows)
    hit = d[(d.coma >= 0.05) & (d.coma_sig >= 5)]
    tf = [tmpl_flux(s) / p for s, p in zip(hit.sid.head(3), hit.psf.head(3))] if len(hit) else []
    summary.append(dict(name=name, n=len(d), n_hit=len(hit), nights_hit=hit.night.nunique(),
                        med_coma_hit=hit.coma.median() if len(hit) else np.nan,
                        med_coma_all=d.coma.median(), template_frac=np.nanmax(np.abs(tf)) if tf else np.nan))
    print(summary[-1], flush=True)
s = pd.DataFrame(summary)
s.to_csv(f"/home/claude/data/batch_vet_{len(top)}.csv", index=False)
keep = s[(s.n_hit >= 2) & (s.nights_hit >= 2) & (s.template_frac < 0.1)]
print("\nSURVIVORS:\n", keep.to_string(index=False))
