# oddrocks: find odd asteroids in Rubin's live alerts

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24707562.svg)](https://doi.org/10.5281/zenodo.24707562)

Rubin sends out millions of public alerts a night, and many of them are asteroids.
Most of those are ordinary rocks. This tool goes through them and puts the few
odd ones at the top of a ranked list:

| Family | What it catches | How |
|---|---|---|
| **Dust** | coma, tails, outbursts on bodies that should be inert | PSF-subtracted image test on the alert cutout; image width across the direction of motion; brightness against the orbit's prediction; brightness against the object's own history |
| **Spin** | rotation faster than the 2.2 h "spin barrier" for bodies over ~150 m; light curves swinging over 1 mag; jumpy, period-less light curves | Phase-corrected light curve and a Lomb-Scargle period search |
| **Orbit** | hyperbolic, retrograde, Vatira/Atira, Earth co-orbitals, Mars/Uranus/Neptune Trojans, Damocloids, comet-like asteroid orbits, Centaurs, large PHAs, orbits that already need non-gravitational forces | Rules on the MPC orbit that comes inside each alert |

Combinations score highest. Dust on an ordinary main-belt orbit is a
**main-belt comet candidate**, scored 10/10, because only a few dozen are known.

Scores run from 0 to 10. Look at anything scoring 8 or more on the same day.
Every flag is a **candidate**, not a discovery.

---

## 1. Install (Windows, about 5 minutes)

1. Install Python 3.10 or newer from python.org. Tick **"Add Python to PATH"**.
2. Unzip this folder, for example to `C:\oddrocks`.
3. Open **PowerShell** and run:
   ```
   cd C:\oddrocks
   python -m venv .venv
   .venv\Scripts\activate
   pip install -e .
   ```
4. Check that it works:
   ```
   python -m oddrocks --out demo_out demo
   python -m pytest -q tests
   ```
   Open `demo_out\oddrocks_report.html`. You should see synthetic main-belt
   comets, a Vatira, a hyperbolic orbit and others at the top. All 7 tests should pass.

## 2. Route A: monthly scan of everything (no account needed)

Each month Fink publishes every Rubin asteroid light curve it has collected.
This route scores all of them for spin, outbursts and orbits.

```
python -m oddrocks --out runs\2026-12 scan-bulk --save-raw runs\ssobulk_2026-12.parquet
```

* The download is large. `--save-raw` keeps a copy, so you can re-run with
  `--file runs\ssobulk_2026-12.parquet` without downloading again.
* If Fink's table has no orbits, add `--bft` (after `pip install space-rocks`) to
  pull orbits from the SsODNet ssoBFT (about 550 MB, downloaded once).
* If the run stops with "Light curve is missing [...]", Fink has renamed a column.
  The error lists the columns it found. Add the new name to `normalise_lightcurve`
  in `oddrocks/io.py`.

## 3. Route B: nightly live alerts (best for catching dust)

The dust tests need the image cutouts, which come with live alerts.

1. Register with Fink (email contact@fink-broker.org) and install the client:
   `pip install fink-client`.
2. Find the solar-system topic. It should be named `fink_is_solar_system_lsst`,
   but check the list first:
   ```
   finkctl topic list -survey lsst
   finkctl topic subscribe -survey lsst -name fink_is_solar_system_lsst
   ```
3. Leave this running overnight in one PowerShell window:
   ```
   finkctl stream -survey lsst --save -outdir alerts\tonight
   ```
4. In the morning, score what came in:
   ```
   python -m oddrocks --out runs\tonight scan-alerts alerts\tonight
   ```
5. To run it every day, add step 4 to Windows Task Scheduler as a daily task.

You can also point `scan-alerts` at a parquet file from Fink's Data Transfer
service (lsst.fink-portal.org/download, block `b_is_solar_system`).

## 4. Route C: check one object

```
python -m oddrocks lookup "2015 BC557"
```

This pulls every Rubin detection of the object from Fink and scores its full history.

## 5. Route D: run the filter inside Fink for everyone

`fink_filter/filter_odd_sso/` is written to Fink's rules for Rubin filters and
passes their linter. If Fink merges it, they run it on the full stream and
publish a topic that anyone can subscribe to.

1. Fork https://github.com/astrolabsoftware/fink-filters on GitHub.
2. Copy `fink_filter/filter_odd_sso` into `fink_filters/rubin/livestream/`.
3. Open a pull request. Paste in `PR_NOTES.md` as the description.
4. If you change the scoring code here, run `python tools/build_fink_filter.py`
   to rebuild the filter's `utils.py` first.

## 6. Checking a candidate

1. **Look at the cutout** in the report. Is there a star or galaxy edge next to
   it, a satellite streak, or a detector artefact? If so, discard it.
2. **Check whether it is already known.** Use the MPC and JPL links. Does the
   object already have a comet designation? Is its activity already reported?
3. **Check that it repeats.** For dust, look for a second night with the same
   result. For spin, run `lookup` again after more detections arrive.
4. **Share it.** Post it in the Solar System category of the Rubin Community
   Forum (rubin.community) with the diaSourceIds and cutouts. The Adler (LSST:UK)
   and SNAPS teams work on asteroid activity in Rubin data. Confirmed activity
   is reported to the Minor Planet Center and the CBAT, usually with follow-up
   images from another telescope.

## 7. Known limits

* **Only objects Rubin has matched to a known orbit are scored.** Rubin matches a
  detection only when it falls within 1 arcsecond of the predicted position. An
  active asteroid or comet that has drifted further than that arrives with
  `ssObjectId = 0` and is skipped. Matching those against known orbits is the
  obvious next step.
* **Brightness tests depend on alert schema v11.** Alerts from early 2026
  carried placeholder distances and no `ephVmag`, so the brightness tests stay
  silent on that data.
* **Spin periods from survey data alias easily.** The thresholds are strict:
  at least 20 detections, at least 3 nights, and a false-alarm probability
  below 1e-4. Even so, a candidate fast rotator needs a dedicated light curve
  to confirm.
* **Colours are approximated** as a typical asteroid's. The single-alert
  brightness test only fires at 1 mag or more.
* **Tested so far** on synthetic alerts with known answers and on three real
  Rubin asteroid alerts from Fink's test set, which correctly score 0. It has
  not yet been run against the live Fink API.

## Files

```
oddrocks/          the library and CLI (python -m oddrocks ...)
  orbits.py        orbit rules
  activity.py      per-alert dust and brightness tests
  cutouts.py       PSF-subtracted coma and tail test on the cutout FITS
  rotation.py      light-curve spin and outburst tests
  score.py         combines everything into a 0-10 score with reasons
  fink.py          Fink REST API client
  io.py, report.py input readers, CSV and HTML report
fink_filter/       drop-in filter for the fink-filters repository
tests/             pytest suite, synthetic data generator, real sample alerts
tools/             rebuilds the Fink filter from the library
```
