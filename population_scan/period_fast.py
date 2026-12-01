"""Vectorised version of period_search.search (nh=1): batched normal equations over frequency chunks."""
import numpy as np, pandas as pd

def base(d):
    bands = sorted(d.band.unique())
    cols = [np.ones(len(d)), d.phaseAngle.to_numpy() - d.phaseAngle.mean()]
    cols += [(d.band.to_numpy() == b).astype(float) for b in bands[1:]]
    return np.vstack(cols).T

def chi2_curve(t, y, w, B, freqs, chunk=2000):
    Bw = B * w[:, None]; yw = y * w
    out = np.empty(len(freqs))
    for s in range(0, len(freqs), chunk):
        f = freqs[s:s+chunk]
        ph = 2*np.pi*np.outer(f, t)
        C = np.cos(ph)*w; S = np.sin(ph)*w                      # F x N
        F = len(f); p = B.shape[1]
        X = np.concatenate([np.broadcast_to(Bw.T, (F, p, len(t))), C[:, None, :], S[:, None, :]], axis=1)  # F x (p+2) x N
        A = X @ X.transpose(0, 2, 1); b = X @ yw
        c = np.linalg.solve(A + 1e-9*np.eye(p+2), b[..., None])[..., 0]
        out[s:s+chunk] = (yw**2).sum() - (c*b).sum(1)
    return out

def search(d, pmin_h=0.5, pmax_h=100, ntop=6):
    t = d.t.to_numpy(); y = d.red.to_numpy(); w = 1/d.err.to_numpy(); B = base(d)
    span = t.max()-t.min(); freqs = np.arange(24/pmax_h, 24/pmin_h, 1/(10*span))
    chi = chi2_curve(t, y, w, B, freqs)
    c0, *_ = np.linalg.lstsq(B*w[:, None], y*w, rcond=None); chi_flat = (((y-B@c0)*w)**2).sum()
    idx = [i for i in range(1, len(chi)-1) if chi[i] < chi[i-1] and chi[i] < chi[i+1]]
    idx = sorted(idx, key=lambda i: chi[i])[:ntop]
    res = []
    for i in idx:
        f = freqs[i]; X = np.column_stack([B, np.cos(2*np.pi*f*t), np.sin(2*np.pi*f*t)])
        c, *_ = np.linalg.lstsq(X*w[:, None], y*w, rcond=None)
        res.append(dict(P_rot_h=2*24/f, chi2=chi[i], amp=2*np.hypot(c[-2], c[-1])))
    dof = len(d) - B.shape[1] - 2
    return pd.DataFrame(res), chi_flat, dof
