"""Light-curve tests on an asteroid's full detection history.

Steps for one object:
1. Turn each detection into a reduced magnitude (1 au from Sun and Earth, in V).
2. Fit H + per-band colour + linear phase slope. What is left is rotation,
   activity, or noise.
3. Lomb-Scargle on the residuals. An elongated body shows two maxima per
   turn, so spin period = 2 x the light-curve period.
4. Flag spins below the ~2.2 h rubble-pile limit for bodies large enough
   that they should be rubble piles (H <= 22, roughly D > 150 m), and
   amplitudes over 1 mag (very elongated or contact binaries).

Survey data are sparse, so periods alias easily. Everything here is a
candidate list for follow-up, never a measurement.
"""

import numpy as np
import pandas as pd

from .photometry import LIGHT_TIME_DAYS_PER_AU, reduced_mag, h_to_diameter_km

SPIN_BARRIER_H = 2.2

ROTATION_RULES = [
    ("spin_barrier_breaker", 8, "Spins faster than 2.2 h yet is big enough to be a rubble pile: needs strength or is mis-measured"),
    ("history_outburst", 8, "Latest detections are much brighter than this object's own past"),
    ("extreme_amplitude", 6, "Light curve swings by more than 1 mag: very elongated body or contact binary"),
    ("scatter_excess", 4, "Brightness jumps around far more than its errors with no clean period: tumbler, binary, or patchy activity"),
]
ROTATION_WEIGHTS = {t: w for t, w, _ in ROTATION_RULES}
ROTATION_REASONS = {t: r for t, _, r in ROTATION_RULES}


def _fit_phase_model(red, alpha, bands, err):
    """Weighted least squares: red = H + c_band + beta * alpha."""
    ub = sorted(set(bands))
    X = [np.ones_like(red), alpha]
    for b in ub[1:]:
        X.append((bands == b).astype(float))
    X = np.vstack(X).T
    w = 1.0 / np.clip(err, 0.02, None)
    coef, *_ = np.linalg.lstsq(X * w[:, None], red * w, rcond=None)
    return coef, X @ coef


def analyse_history(det: pd.DataFrame, H_hint=np.nan, min_points=20):
    """det columns: mjd, mag, magerr, band, helioRange, topoRange, phaseAngle."""
    out = dict(n_det=len(det), n_nights=np.nan, H_fit=np.nan, beta=np.nan, resid_rms=np.nan,
               median_err=np.nan, spin_period_h=np.nan, amplitude=np.nan, fap=np.nan,
               recent_excess=np.nan, recent_excess_sigma=np.nan, diameter_km=np.nan)
    d = det.copy()
    d["red"] = reduced_mag(d.mag, d.helioRange, d.topoRange, d.band.values)
    d = d[np.isfinite(d.red) & np.isfinite(d.phaseAngle) & np.isfinite(d.magerr) & (d.magerr < 0.3)]
    if len(d) < 6:
        return out
    d = d.sort_values("mjd")
    out["n_det"] = len(d)
    out["n_nights"] = int(np.floor(d.mjd - 0.5).nunique())
    t = d.mjd.values - LIGHT_TIME_DAYS_PER_AU * d.topoRange.values
    # "Recent" = the latest observing night. The phase model is fitted on the
    # older nights only, so a fresh outburst is not absorbed into H or the slope.
    night = np.floor(d.mjd.values - 0.5)
    recent = night == night.max()
    base_mask = ~recent if (~recent).sum() >= 10 else np.ones_like(recent)
    coef, _ = _fit_phase_model(d.red.values[base_mask], d.phaseAngle.values[base_mask],
                               d.band.values[base_mask], d.magerr.values[base_mask])
    ub = sorted(set(d.band.values[base_mask]))
    model = coef[0] + coef[1] * d.phaseAngle.values
    for k, b in enumerate(ub[1:]):
        model = model + coef[2 + k] * (d.band.values == b)
    unseen = ~np.isin(d.band.values, ub)
    resid = np.where(unseen, np.nan, d.red.values - model)
    keep = np.isfinite(resid)
    d, t, resid, recent = d[keep], t[keep], resid[keep], recent[keep]
    out["H_fit"], out["beta"] = coef[0], coef[1]
    H = H_hint if np.isfinite(H_hint) else coef[0]
    out["diameter_km"] = float(h_to_diameter_km(H))
    med = np.median(resid)
    out["resid_rms"] = 1.4826 * np.median(np.abs(resid - med))
    out["median_err"] = float(np.median(d.magerr))

    # self-calibrated outburst: recent points vs this object's own baseline
    if recent.sum() >= 1 and (~recent).sum() >= 5:
        base = np.median(resid[~recent])
        base_scatter = 1.4826 * np.median(np.abs(resid[~recent] - base))
        rec = np.median(resid[recent])
        exc = base - rec  # positive = brighter now
        sig = exc / np.sqrt(base_scatter ** 2 + np.median(d.magerr.values[recent]) ** 2 / recent.sum() + 0.05 ** 2)
        out["recent_excess"], out["recent_excess_sigma"] = exc, sig

    # period search on the baseline only (an outburst would fake a period)
    sig = out["recent_excess_sigma"]
    if np.isfinite(sig) and sig >= 5:
        d, t, resid = d[~recent], t[~recent], resid[~recent]
    if len(d) < min_points:
        return out
    from astropy.timeseries import LombScargle

    ls = LombScargle(t, resid, d.magerr.values)
    # spin periods 0.25 h to 100 h -> light-curve periods half that
    fmin, fmax = 1 / (50 / 24.0), 1 / (0.125 / 24.0)
    freq, power = ls.autopower(minimum_frequency=fmin, maximum_frequency=fmax, samples_per_peak=10)
    k = int(np.argmax(power))
    f_lc = freq[k]
    out["fap"] = float(ls.false_alarm_probability(power[k], minimum_frequency=fmin, maximum_frequency=fmax))
    spin_f = f_lc / 2.0
    out["spin_period_h"] = 24.0 / spin_f
    # 2-harmonic Fourier fit at the spin frequency for the amplitude
    ph = 2 * np.pi * spin_f * t
    X = np.vstack([np.ones_like(t), np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)]).T
    w = 1 / np.clip(d.magerr.values, 0.02, None)
    c, *_ = np.linalg.lstsq(X * w[:, None], resid * w, rcond=None)
    grid = np.linspace(0, 2 * np.pi, 400)
    curve = c[0] + c[1] * np.cos(grid) + c[2] * np.sin(grid) + c[3] * np.cos(2 * grid) + c[4] * np.sin(2 * grid)
    out["amplitude"] = float(curve.max() - curve.min())
    return out


def rotation_flags(h: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=h.index)
    periodic = (h.fap < 1e-4) & (h.n_det >= 20) & (h.n_nights >= 3)
    big_enough = h.H_fit.le(22) | h.diameter_km.ge(0.15)
    f["spin_barrier_breaker"] = periodic & (h.spin_period_h < SPIN_BARRIER_H) & big_enough & (h.amplitude >= 0.2)
    f["extreme_amplitude"] = periodic & (h.amplitude >= 1.0)
    f["scatter_excess"] = (~periodic) & (h.n_det >= 15) & (h.resid_rms > 0.3) & (h.resid_rms > 3 * h.median_err)
    f["history_outburst"] = (h.recent_excess >= 0.75) & (h.recent_excess_sigma >= 5)
    return f.fillna(False).astype(bool)
