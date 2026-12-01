"""Astrometric RA/Dec from Rubin (X05) using the current MPC orbit, N-body (Sun + 8 planets, plan94),
light-time iterated, topocentric observer, optional Marsden-style non-gravitational A1/A2."""
import json, numpy as np, rebound, erfa, requests
from astropy.time import Time
from astropy.coordinates import EarthLocation
import astropy.units as u
EPS = np.radians(84381.448/3600)
R = np.array([[1,0,0],[0,np.cos(EPS),-np.sin(EPS)],[0,np.sin(EPS),np.cos(EPS)]])  # ecl -> eq
MASS_RATIO = {1:6023600.,2:408523.71,3:328900.56,4:3098708.,5:1047.3486,6:3497.898,7:22902.98,8:19412.24}
X05 = EarthLocation.of_site('Rubin Observatory') if False else EarthLocation(lat=-30.2446*u.deg, lon=-70.7494*u.deg, height=2647*u.m)
K2 = 0.01720209895**2

def orbit(desig):
    j = requests.get('https://data.minorplanetcenter.net/api/get-orb', json={"desig": desig}, timeout=60).json()
    o = j[0]['mpc_orb'][0]; k = dict(zip(o['KEP']['coefficient_names'], o['KEP']['coefficient_values']))
    return o['epoch_data']['epoch'], k

def _sim(jd, k):
    sim = rebound.Simulation(); sim.units = ("day", "AU", "Msun"); sim.add(m=1.0)
    for p in range(1, 9):
        pv = erfa.plan94(jd, 0.0, p); pos, vel = R.T @ pv["p"], R.T @ pv["v"]
        sim.add(m=1/MASS_RATIO[p], x=pos[0], y=pos[1], z=pos[2], vx=vel[0], vy=vel[1], vz=vel[2])
    sim.add(primary=sim.particles[0], m=0, a=k['a'], e=k['e'], inc=np.radians(k['i']), Omega=np.radians(k['node']),
            omega=np.radians(k['argperi']), M=np.radians(k['mean_anomaly']))
    A1, A2 = k.get('A1', 0.0), k.get('A2', 0.0)
    if A1 or A2:
        def ng(reb):
            s = sim.particles[0]; c = sim.particles[9]
            r = np.array([c.x-s.x, c.y-s.y, c.z-s.z]); v = np.array([c.vx-s.vx, c.vy-s.vy, c.vz-s.vz]); rn = np.linalg.norm(r)
            g = 0.1112620426*(rn/2.808)**-2.15*(1+(rn/2.808)**5.093)**-4.6142
            rh = r/rn; h = np.cross(r, v); nh = h/np.linalg.norm(h); th = np.cross(nh, rh)
            a = g*(A1*rh + A2*th); c.ax += a[0]; c.ay += a[1]; c.az += a[2]
        sim.additional_forces = ng; sim.force_is_velocity_dependent = 1
    sim.move_to_com(); sim.integrator = "ias15"
    return sim

def radec(desig, mjd_tai_list):
    ep, k = orbit(desig); sim = _sim(ep + 2400000.5, k); t0 = ep
    out = []
    for m in sorted(mjd_tai_list):
        tt = Time(m, format='mjd', scale='tai').tt; jdtt = tt.jd
        pvh, pvb = erfa.epv00(jdtt, 0.0)
        g, _ = X05.get_gcrs_posvel(tt); obs = pvh[0] + g.xyz.to(u.AU).value
        tau = 0.0
        for _ in range(3):
            sim.integrate(jdtt - tau - 2400000.5 - t0 + 0) if False else sim.integrate(tt.mjd - tau - t0)
            s, c = sim.particles[0], sim.particles[9]
            rc = R @ np.array([c.x-s.x, c.y-s.y, c.z-s.z]); d = rc - obs; tau = np.linalg.norm(d)*0.0057755183
        ra = np.degrees(np.arctan2(d[1], d[0])) % 360; dec = np.degrees(np.arcsin(d[2]/np.linalg.norm(d)))
        out.append((m, ra, dec, np.linalg.norm(rc), np.linalg.norm(d)))
    return out
