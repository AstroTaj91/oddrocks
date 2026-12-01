"""Test 1:1 resonance (co-orbital) status with an N-body integration and orbit clones.

Planets: Sun + 8 planets (Earth = Earth-Moon barycentre) from ERFA plan94 at the epoch.
Asteroid: JPL SBDB elements and covariance; 100 clones drawn from the covariance.
Output: fraction of clones whose resonant angle phi = lambda_ast - lambda_planet librates
(does not circulate through 360 deg) over the window, and the libration centre:
~0 deg quasi-satellite, ~+/-60 deg Trojan (tadpole), ~180 deg horseshoe.

usage: python coorbital.py "2019 WG7" Mars 2000
"""
import json
import sys
import urllib.parse

import erfa
import numpy as np
import rebound
import requests

GM_SUN = 0.01720209895 ** 2  # au^3/day^2
MASS_RATIO = {1: 6023600.0, 2: 408523.71, 3: 328900.56, 4: 3098708.0, 5: 1047.3486,
              6: 3497.898, 7: 22902.98, 8: 19412.24}  # Sun/planet (Earth = Earth+Moon)
PLANET_ID = {"Mercury": 1, "Venus": 2, "Earth": 3, "Mars": 4, "Jupiter": 5, "Saturn": 6, "Uranus": 7, "Neptune": 8}
EPS = np.radians(23.4392911)


def eq_to_ecl(v):
    c, s = np.cos(EPS), np.sin(EPS)
    return np.array([v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]])


def sbdb(name):
    url = "https://ssd-api.jpl.nasa.gov/sbdb.api?sstr=" + urllib.parse.quote(name) + "&full-prec=1&cov=mat"
    j = requests.get(url, timeout=60).json()
    orb = j["orbit"]
    el = {e["name"]: float(e["value"]) for e in orb["elements"]}
    epoch = float(orb["epoch"])
    cov = None
    if orb.get("covariance"):
        cv = orb["covariance"]
        labels = cv["labels"]
        cov = (np.array(cv["data"], float), labels, float(cv["epoch"]))
        # the covariance belongs to its own epoch: use the matching element set
        el = {e["name"]: float(e["value"]) for e in cv["elements"]}
        epoch = float(cv["epoch"])
        if "a" not in el:
            el["a"] = el["q"] / (1 - el["e"])
        if "ma" not in el:
            n_mot = np.degrees(np.sqrt(GM_SUN / el["a"] ** 3))
            el["ma"] = (n_mot * (epoch - el["tp"])) % 360
    return j["object"]["fullname"], epoch, el, cov, orb.get("condition_code"), orb.get("data_arc")


def make_sim(jd, ast_elems):
    sim = rebound.Simulation()
    sim.units = ("day", "AU", "Msun")
    sim.add(m=1.0)
    for k in range(1, 9):
        pv = erfa.plan94(jd, 0.0, k)
        pos, vel = eq_to_ecl(pv["p"]), eq_to_ecl(pv["v"])
        sim.add(m=1.0 / MASS_RATIO[k], x=pos[0], y=pos[1], z=pos[2], vx=vel[0], vy=vel[1], vz=vel[2])
    # plan94 gives heliocentric vectors: the Sun sits at the origin, which is fine for a
    # heliocentric set-up; move to the barycentre for the integration.
    for e in ast_elems:
        sim.add(primary=sim.particles[0], m=0.0, a=e["a"], e=e["e"], inc=np.radians(e["i"]),
                Omega=np.radians(e["om"]), omega=np.radians(e["w"]), M=np.radians(e["ma"]))
    sim.move_to_com()
    sim.integrator = "mercurius"  # handles close planetary encounters
    sim.dt = 1.0 if any(x["a"] < 1.2 for x in ast_elems) else 2.0
    return sim


def clones(el, cov, n, rng):
    base = [dict(el)]
    if cov is None:
        return base
    C, labels, _ = cov
    names = {"e": "e", "q": "q", "tp": "tp", "node": "om", "peri": "w", "i": "i"}
    mean = []
    keys = []
    for lab in labels:
        k = names.get(lab)
        if k is None:
            return base
        keys.append(k)
        mean.append(el[k])
    draws = rng.multivariate_normal(mean, C, size=n)
    out = base
    for d in draws:
        x = dict(el)
        for k, v in zip(keys, d):
            x[k] = v
        x["a"] = x["q"] / (1 - x["e"])
        n_mot = np.sqrt(GM_SUN / x["a"] ** 3)  # rad/day
        x["ma"] = np.degrees(n_mot * (el["epoch_jd"] - x["tp"])) % 360
        out.append(x)
    return out


def run(name, planet, years, nclones=30, seed=7):
    full, epoch, el, cov, cc, arc = sbdb(name)
    el["epoch_jd"] = epoch
    rng = np.random.default_rng(seed)
    elems = clones(el, cov, nclones, rng)
    pid = PLANET_ID[planet]
    res = {}
    for direction in (+1, -1):
        sim = make_sim(epoch, elems)
        nsamp = 1500
        times = np.linspace(0, direction * years * 365.25, nsamp)
        phi = np.zeros((len(elems), nsamp))
        amax = np.zeros((len(elems), nsamp))
        for k, t in enumerate(times):
            sim.integrate(t, exact_finish_time=0)
            pl = sim.particles[pid].orbit(primary=sim.particles[0])
            for j in range(len(elems)):
                o = sim.particles[9 + j].orbit(primary=sim.particles[0])
                phi[j, k] = np.degrees(o.l - pl.l)
                amax[j, k] = o.a
        phi = (phi + 180) % 360 - 180
        res[direction] = (phi, amax, times)
    # classify: unwrap and check whether phi stays within a window < 360 deg
    summary = []
    for j in range(len(elems)):
        ph = np.concatenate([res[-1][0][j][::-1], res[+1][0][j]])
        un = np.degrees(np.unwrap(np.radians(ph)))
        span = un.max() - un.min()
        centre = (np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ph))))))
        summary.append((span, centre))
    spans = np.array([s for s, _ in summary])
    centres = np.array([c for _, c in summary])
    lib = spans < 340
    out = dict(object=full, planet=planet, years=years, condition_code=cc, data_arc_days=arc,
               n_clones=len(elems), frac_librating=float(lib.mean()), nominal_span=float(spans[0]),
               nominal_centre=float(centres[0]),
               centre_quantiles=np.percentile(centres[lib], [5, 50, 95]).round(1).tolist() if lib.any() else None)
    return out, res


if __name__ == "__main__":
    name, planet, years = sys.argv[1], sys.argv[2], float(sys.argv[3])
    out, res = run(name, planet, years)
    print(json.dumps(out, indent=1))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.2))
    for d in (-1, 1):
        phi, _, t = res[d]
        for j in range(min(20, phi.shape[0])):
            ax.plot(t / 365.25, phi[j], ",", alpha=0.5 if j else 1, color="k" if j == 0 else "tab:blue")
    ax.set_xlabel("years from epoch")
    ax.set_ylabel(f"lambda - lambda_{planet} (deg)")
    ax.set_title(out["object"])
    fig.tight_layout()
    fig.savefig(f"/home/claude/data/coorb_{name.replace(' ', '_')}_{planet}.png", dpi=90)
