## New Rubin livestream filter: `filter_odd_sso`

Selects alerts that Rubin has matched to a known Solar System object and that look odd.
It aims at the activity and rare-orbit science cases.

**Activity (asteroids only, since comets are expected to be active)**
- Minor-axis broadening: the smaller eigenvalue of the source's second moments compared with the PSF's.
  Trailing does not affect it. Fires at >= 1.25 when SNR >= 20.
- Outburst: at least 1 mag brighter than `ssSource.ephVmag` (or the H-based prediction), at >= 3 sigma, with a 0.35 mag systematic floor.
- Cutout test: scales `PSFIMAGE` to the core flux and subtracts it from the difference cutout, using the variance plane for errors.
  - Ring excess (3 to 6 sigma radius) >= 0.15 of the core flux at >= 5 sigma counts as a coma.
  - A one-sided wedge excess >= 5 sigma and >= 8% of the core flux counts as a tail.
  - Cutouts are decoded only for clean detections at SNR >= 20, and the test is skipped for trails longer than 2 FWHM.

**Rare orbits (from `mpc_orbits`)**
hyperbolic, Vatira, Atira, retrograde, Earth co-orbital, Mars and Uranus Trojans, Damocloid (T_J < 2), q < 0.15 au, and PHA with H <= 18.
Ordinary PHAs are left out on purpose, to keep the stream's volume down.

**Tests**
- On the three SSO alerts in `rubin_test_data_10_0.parquet` (ordinary main-belt asteroids), the filter returns 0. Their leftover ring light stays within ±12% of the core flux.
- On synthetic cutouts built in the same format (30x30 image, variance plane, 41x41 Moffat PSFIMAGE), it recovers a coma, a tail, an outburst and each orbit class, and leaves alone a trailed object, a plain asteroid and a known comet.
- The doctest expects 0 on the standard Rubin test frame.
- Passes `ruff check` and `ruff format`.

Happy to add a `datatest/odd_sso` parquet with positive cases if you can point me to real active-asteroid alerts.
