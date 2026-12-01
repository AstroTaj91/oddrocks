"""Rotation-period search on Rubin sparse photometry.

Model: m_red = H + c_band + beta*alpha + Fourier series (2 harmonics) in rotational phase,
fitted jointly at each trial frequency (no separate detrending, so phase-angle trends and
rotation do not trade off). chi2 vs frequency; best minima reported with their aliases.
Validated on objects with published periods before being applied to candidates.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/oddrocks")
from oddrocks.photometry import BAND_MINUS_V, hg_phase_function  # noqa: E402


def prep(d):
    d = d[(d.psfFlux > 0) & (d.snr > 10)].copy()
    d["mag"] = 31.4 - 2.5 * np.log10(d.psfFlux)
    d["err"] = np.clip(1.0857 * d.psfFluxErr / d.psfFlux, 0.01, None)
    d["red"] = d.mag - 5 * np.log10(d.helioRange * d.topoRange) - d.band.map(BAND_MINUS_V) - hg_phase_function(d.phaseAngle, 0.15)
    d["t"] = d.midpointMjdTai - 0.0057755 * d.topoRange
    return d.dropna(subset=["red"])


def design(d, f, nh=2):
    bands = sorted(d.band.unique())
    cols = [np.ones(len(d)), d.phaseAngle.to_numpy() - d.phaseAngle.mean()]
    cols += [(d.band.to_numpy() == b).astype(float) for b in bands[1:]]
    ph = 2 * np.pi * f * d.t.to_numpy()
    for k in range(1, nh + 1):
        cols += [np.cos(k * ph), np.sin(k * ph)]
    return np.vstack(cols).T


def chi2_curve(d, freqs, nh=2):
    y, w = d.red.to_numpy(), 1 / d.err.to_numpy()
    out = np.empty(len(freqs))
    for i, f in enumerate(freqs):
        X = design(d, f, nh)
        c, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        out[i] = (((y - X @ c) * w) ** 2).sum()
    return out


def search(d, pmin_h=1.0, pmax_h=150.0, nh=2):
    span = d.t.max() - d.t.min()
    fmin, fmax = 24 / pmax_h, 24 / pmin_h  # cycles/day, LIGHT-CURVE frequency of the 2-harmonic model = rotation
    df = 1 / (10 * span)
    freqs = np.arange(fmin, fmax, df)
    chi = chi2_curve(d, freqs, nh)
    X0 = design(d, 1.0, 0)
    y, w = d.red.to_numpy(), 1 / d.err.to_numpy()
    c0, *_ = np.linalg.lstsq(X0 * w[:, None], y * w, rcond=None)
    chi_flat = (((y - X0 @ c0) * w) ** 2).sum()
    # local minima
    idx = [i for i in range(1, len(chi) - 1) if chi[i] < chi[i - 1] and chi[i] < chi[i + 1]]
    idx = sorted(idx, key=lambda i: chi[i])[:6]
    best = []
    for i in idx:
        f = freqs[i]
        X = design(d, f, nh)
        c, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        g = np.linspace(0, 1, 400)
        k0 = X.shape[1] - 2 * nh
        curve = sum(c[k0 + 2 * (k - 1)] * np.cos(2 * np.pi * k * g) + c[k0 + 2 * (k - 1) + 1] * np.sin(2 * np.pi * k * g) for k in range(1, nh + 1))
        best.append(dict(period_h=24 / f, chi2=chi[i], amp=float(np.ptp(curve))))
    dof = len(d) - (X0.shape[1] + 2 * nh)
    return pd.DataFrame(best), chi_flat, dof, freqs, chi


if __name__ == "__main__":
    lc = pd.read_parquet("/home/claude/data/amp_lightcurves.parquet")
    known = {"1981 EN6": 56.7, "1998 FG32": 15.692}
    for name in sys.argv[1:]:
        d = prep(lc[lc.obj == name])
        res, chi_flat, dof, freqs, chi = search(d)
        res["chi2_red"] = res.chi2 / dof
        res["delta_chi2_vs_2nd"] = res.chi2.iloc[1] - res.chi2.iloc[0] if len(res) > 1 else np.nan
        print(f"\n{name}: n={len(d)} nights={np.floor(d.t - 0.5).nunique()} span={d.t.max() - d.t.min():.1f} d  "
              f"flat chi2_red={chi_flat / (dof + 4):.1f}  known={known.get(name, '-')}")
        print(res.round(3).to_string(index=False))
        np.save(f"/home/claude/data/chi2_{name.replace(' ', '_')}.npy", np.vstack([freqs, chi]))
