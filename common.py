"""
common.py
Shared parameters, integrators and helpers for Section 3
(Numerically Solving Non-Standard Cosmologies).

Unit convention (unless a script says otherwise):
    time      -> units of the Hubble time 1/H0
    H         -> units of H0, so E(a) = H(a)/H0
    distances -> units of the Hubble distance c/H0
"""
import os
import numpy as np
import astropy.units as u
from astropy.cosmology import Planck18
from scipy.integrate import cumulative_simpson

# Massless-neutrino copy of Planck18 for Sections 3A-3C
BASE = Planck18.clone(m_nu=0 * u.eV)

H0 = BASE.H0.value
h = BASE.h
OMEGA_M = BASE.Om0                         # CDM + baryons (astropy excludes massive nu)
OMEGA_R = BASE.Ogamma0 + BASE.Onu0         # photons + massless neutrinos from Tcmb0, Neff
OMEGA_K = 0.0
OMEGA_DE = BASE.Ode0                       # astropy enforces flatness
HUBBLE_TIME_GYR = BASE.hubble_time.to_value(u.Gyr)
HUBBLE_DIST_MPC = BASE.hubble_distance.to_value(u.Mpc)


FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def savefig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  saved {path}")


# ---------------- Hand-written fixed-step RK4 ----------------
def rk4(f, t_span, y0, n_steps):
    """Classical 4th-order Runge-Kutta with n_steps equal steps.
    f(t, y) must return a numpy array with the same shape as y."""
    t0, t1 = t_span
    dt = (t1 - t0) / n_steps
    t = np.linspace(t0, t1, n_steps + 1)
    y = np.empty((n_steps + 1, len(np.atleast_1d(y0))))
    y[0] = y0
    for i in range(n_steps):
        ti, yi = t[i], y[i]
        k1 = f(ti, yi)
        k2 = f(ti + dt / 2, yi + dt / 2 * k1)
        k3 = f(ti + dt / 2, yi + dt / 2 * k2)
        k4 = f(ti + dt, yi + dt * k3)
        y[i + 1] = yi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


# ---------------- Exact flat matter + Lambda solution (validation) ----------------
def lcdm_t_of_a(a, Om, OL):
    """t(a) in units of 1/H0 for flat Om + OL = 1 (no radiation)."""
    return 2.0 / (3.0 * np.sqrt(OL)) * np.arcsinh(np.sqrt(OL / Om) * a**1.5)


def lcdm_a_of_t(t, Om, OL):
    return (Om / OL) ** (1 / 3) * np.sinh(1.5 * np.sqrt(OL) * t) ** (2 / 3)


# ---------------- Observables (flat geometry) ----------------
def distances(z, E):
    """4th-order cumulative Simpson instead of trapezoid (outline Sec. 4 observables)."""
    Dc = cumulative_simpson(1.0 / E, x=z, initial=0.0)
    tL = cumulative_simpson(1.0 / ((1 + z) * E), x=z, initial=0.0)
    return Dc, (1 + z) * Dc, Dc / (1 + z), tL



def deceleration(z, E):
    """q(z) = -1 + (1+z) E'(z)/E(z), derivative by finite differences."""
    return -1.0 + (1 + z) * np.gradient(E, z) / E