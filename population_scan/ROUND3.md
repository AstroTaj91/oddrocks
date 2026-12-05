# Round 3: unlabelled comet detections and rotation periods (2026-12-01)

## A. Comet detections Rubin did not label

Method: every known comet (4,092) propagated two-body through the 3,888 alert-producing
exposures (`comet_coverage.py`), precise positions from IMCCE Miriade (`comet_ephem.py`),
then Fink cone searches around each prediction (`comet_search.py`). Rubin attaches an
asteroid label only within 1" of the predicted position, so comets with stale orbits fall
out of the asteroid stream and sit as ordinary unlabelled sources.

Result: 61 reliable detections of 21 comets within 20" of prediction.

| Item | What we see | Why it matters |
|---|---|---|
| 357P | 6.8" from prediction, clearly extended | Orbit is off; detections are usable astrometry for an orbit update |
| 218P | 5.8" from prediction, extended | Same |
| 491P | Extended (ring 1.8 to 2.1) at about 4.75 AU, incl. Nov 12 | Activity far from the Sun |
| C/2019 E3 | Extended (ring 2 to 3) at about 15 AU | Very distant activity (known to be active; adds Rubin epochs) |
| 139P, 245P, 84P, C/2025 M2, C/2025 A4 | Extended | Activity record from Rubin |
| 294P, 230P (2 of 3) | Point-like | Constraints on low activity |
| 99P/Kowal 1 | Two SNR 9 detections, July 2026, r_h = 6.64 AU (Miriade) | See below |

99P test: low-SNR control set of 80 asteroid detections at SNR 7.5 to 12.5
(`results/lowsnr_controls.csv`). Ring excess above 0.45 occurs in 7.5% of controls; both 99P
detections exceed it (0.49 and 0.80), joint chance about 0.6% if independent. Suggestive,
not a detection. Needs deeper data or stacking of more Rubin epochs.

P/2016 P5: one detection with ring 1.23, above all 80 controls (max 0.87).

## B. Rotation periods from sparse Rubin photometry

Method: joint fit of H, band offsets, phase slope and one Fourier harmonic at each trial
frequency (`period_fast.py`, vectorised); rotation period = 2 x light-curve period.

Validation:
* 1981 EN6: 56.74 h recovered (published 56.7 h).
* 1998 FG32: published 15.69 h comes out as the second minimum; the best minimum (11.8 h)
  is its one-cycle-per-day alias. Rubin sees each object from one site, so daily aliases
  cannot be ranked by chi-square alone. Periods below are reported as alias families.

| Object | Data | Period family (h) | Amplitude (mag) | Notes |
|---|---|---|---|---|
| (177584) 2004 GJ11 | 118 pts, 22 nights, 45 d | 25.4 / 16.6 / 54.3 | 0.75 at 16 deg phase (about 0.5 at zero phase) | Fink a/b = 2.5; no published period |
| (43577) 2001 HH36 | 33 pts, 7 nights, 12 d | 11.1 / 14.4 / 7.6 | 1.4 at 23 deg phase (about 0.8 at zero phase) | Fink a/b = 2.9; no published period |
| 2001 XZ136, 2005 EZ326, 2001 QC163, 1999 VV11, 2000 UD11, 1990 VO4, Hegde | 6 to 36 pts, 3 to 5 nights | Not constrained | | Need dedicated light curves |

Both main-belt objects are good targets for a short photometric campaign (2 to 3 nights on a
0.4 to 1 m telescope) to break the alias and publish in the Minor Planet Bulletin.

## Corrections and prior work (due-diligence audit, 5 Dec 2026)

An independent audit (full report: OPERATION ZEUS project, Rubin_Comets_Due_Diligence.md) found:

* **Already reported by others.** Known comets sitting unlabelled in Rubin alerts were listed on the Rubin
  Community Forum from 30 Jun 2026 (M. McLeod, thread 12204, including 491P on 27 Jun, C/2019 E3, 84P,
  C/2025 A4, C/2025 M2, 230P, 294P, 70P, 94P); J. Kurlander (Rubin) confirmed the 1" radius; A. Sibilev runs
  an at-scale catalogue (sso.fullnode.pro). Activity of 491P (at 3.97 au) and 99P (at 6.13 au, and to 6.7 au
  in stacked follow-up) in Rubin data is published in Chandler et al., arXiv:2609.30361. Nothing in this
  file is a first.
* **Heliocentric distances.** The r_h column in results/comet_activity.csv is one value per comet, not per
  epoch. Correct values: 491P 4.61 au (27 Jun 2026), 4.64 au (9 Jul), 4.90 au (12 Nov); 99P 6.66 au
  (not 6.64 or 6.72); 357P 3.90 to 3.93 au; 218P 1.78 to 1.89 au.
* **Time scale.** Rubin MJDs are TAI; the Miriade comparison appears to have used them as UTC (a 37 s slip,
  about 0.2" for 357P and 218P). Fix before any astrometry is shared.
* **Mechanism.** 28 of the 61 detections lie within 1" of prediction, so the 1" radius cannot explain all
  missing labels; comets missing from Rubin's association catalogue is the likelier general cause.
* **357P "clearly extended"** is not supported (ring values -0.08 to 0.95, no controls at SNR 13 to 40):
  read "possibly extended". The 357P orbit offset (8.6 to 8.8" from the MPC orbit, 6.9 to 7.2" from Miriade)
  was reproduced independently (T1). The 218P offset rests on one code path.
* **MPC.** Rubin (1 Dec 2026) asks that community submissions of X05 data be vetted by Rubin first and that
  general alert-stream submissions be held. We will not submit to the MPC directly.
