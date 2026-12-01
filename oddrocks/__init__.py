"""oddrocks: flag unusual asteroids in the Rubin (LSST) alert stream.

Three families of oddness are scored:

* activity  - dust or gas: a fuzzy (non point-like) image, a tail, or a
              sudden brightening above what the orbit predicts
* rotation  - spin periods below the ~2.2 h "spin barrier" for bodies big
              enough to be rubble piles, or extreme light-curve amplitudes
* orbit     - hyperbolic, retrograde, cometary-looking orbits for asteroids,
              Atira / Vatira, Earth co-orbitals, PHAs, Trojans, Centaurs, and
              orbits that already need non-gravitational terms

Everything works on plain pandas DataFrames whose columns follow the Rubin
alert schema (lsst.v11): diaSource, ssSource and mpc_orbits.
"""

__version__ = "0.1.0"

from .score import score_alerts, score_object_history  # noqa: F401
