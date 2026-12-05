"""
cpl_dark_energy.py  --  Section 3A: CPL evolving dark energy.

ODE:  da/dt = a E(a)       (t in units of 1/H0)
E(a)^2 = Or a^-4 + Om a^-3 + Ok a^-2 + Ode * a^{-3(1+w0+wa)} exp[-3 wa (1-a)]
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.cosmology import Flatw0waCDM
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from common import (OMEGA_M, OMEGA_R, OMEGA_K, OMEGA_DE, BASE,
                    HUBBLE_TIME_GYR, HUBBLE_DIST_MPC,
                    rk4, lcdm_t_of_a, lcdm_a_of_t, distances, deceleration, savefig)

MODELS = [
    (-1.0, 0.0, r"$\Lambda$CDM ($w_0=-1,\ w_a=0$)"),
    (-0.9, 0.0, r"$w_0=-0.9$ (quintessence-like)"),
    (-1.1, 0.0, r"$w_0=-1.1$ (phantom)"),
    (-0.75, -0.8, r"$w_0=-0.75,\ w_a=-0.8$ (DESI-like, illustrative)"),
]


def w_cpl(a, w0, wa):
    return w0 + wa * (1.0 - a)


def rho_de_ratio(a, w0, wa):
    """rho_de(a) / rho_de,0 from integrating the continuity equation."""
    return a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a))


def E_cpl(a, w0, wa, Om=OMEGA_M, Or=OMEGA_R, Ok=OMEGA_K):
    Ode = 1.0 - Om - Or - Ok
    return np.sqrt(Or * a**-4 + Om * a**-3 + Ok * a**-2
                   + Ode * rho_de_ratio(a, w0, wa))


def make_rhs(w0, wa, **params):
    def rhs(t, y):
        a = y[0]
        return np.array([a * E_cpl(a, w0, wa, **params)])
    return rhs


def t_initial(a_i, Om=OMEGA_M, Or=OMEGA_R):
    """Exact radiation+matter age at a_i (dark energy negligible that early;
    requires w0 + wa < 0)."""
    u = Or + Om * a_i
    return 2.0 / (3.0 * Om**2) * (np.sqrt(u) * (Om * a_i - 2.0 * Or) + 2.0 * Or**1.5)


def solve_cpl(w0, wa, a_i=1e-4, t_max=2.5):
    """Adaptive Dormand-Prince 8(5,3). Event a = 1 gives the age t0."""
    today = lambda t, y: y[0] - 1.0
    sol = solve_ivp(make_rhs(w0, wa), (t_initial(a_i), t_max), [a_i],
                    method="DOP853", rtol=1e-10, atol=1e-14,
                    events=today, dense_output=True)
    return sol, sol.t_events[0][0]

def z_transition(w0, wa):
    """Redshift where q = 0, i.e. where expansion starts accelerating.
    From the acceleration equation: q = 0  <=>  sum_i rho_i (1 + 3 w_i) = 0."""
    def accel(z):
        a = 1 / (1 + z)
        return (OMEGA_M * a**-3                        # matter:    1 + 3(0)   = 1
                + 2 * OMEGA_R * a**-4                  # radiation: 1 + 3(1/3) = 2
                + OMEGA_DE * rho_de_ratio(a, w0, wa) * (1 + 3 * w_cpl(a, w0, wa)))
    return brentq(accel, 0.0, 5.0, xtol=1e-12)


# ----------------------------------------------------------------------
def plot_background():
    z = np.linspace(0, 3, 1201)
    a = 1 / (1 + z)
    E_ref = E_cpl(a, -1.0, 0.0)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    print("Transition redshift z_t (q = 0):")
    for w0, wa, lab in MODELS:
        E = E_cpl(a, w0, wa)
        q = deceleration(z, E)
        ax[0, 0].plot(z, w_cpl(a, w0, wa), label=lab)
        ax[0, 1].plot(z, rho_de_ratio(a, w0, wa), label=lab)
        ax[1, 0].plot(z, E / E_ref - 1, label=lab)
        ax[1, 1].plot(z, q, label=lab)
        zt = z_transition(w0, wa)
        idx = np.where(np.diff(np.sign(q)))[0]
        zt_grid = z[idx[0]] if idx.size else np.nan
        print(f"  {lab:50s} z_t = {zt:.6f} (brentq), {zt_grid:.6f} (grid + finite diff)")
        ax[1, 1].axvline(zt, color=ax[1, 1].lines[-1].get_color(), ls=":", lw=0.8)
    ax[0, 0].set_ylabel("$w(z)$")
    ax[0, 1].set_ylabel(r"$\rho_{de}(z)/\rho_{de,0}$")
    ax[1, 0].set_ylabel(r"$H(z)/H_{\Lambda CDM}(z) - 1$")
    ax[1, 1].set_ylabel("$q(z)$")
    ax[1, 1].axhline(0, color="k", lw=0.5)
    for axi in ax.flat:
        axi.set_xlabel("$z$")
        axi.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("CPL dark energy: background quantities")
    fig.tight_layout()
    savefig(fig, "cpl_background.png")


def plot_expansion_and_distances():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    z = np.linspace(0, 2.5, 2501)
    a_z = 1 / (1 + z)
    _, DL_ref, _, _ = distances(z, E_cpl(a_z, -1.0, 0.0))
    mu_ref = 5 * np.log10(DL_ref[1:] * HUBBLE_DIST_MPC) + 25
    print("Ages from ODE solution:")
    for w0, wa, lab in MODELS:
        sol, t0 = solve_cpl(w0, wa)
        t = np.linspace(sol.t[0], sol.t[-1], 3000)
        ax[0].plot((t - t0) * HUBBLE_TIME_GYR, sol.sol(t)[0],
                   label=f"{lab}\nage = {t0 * HUBBLE_TIME_GYR:.3f} Gyr")
        print(f"  {lab:50s} t0 = {t0 * HUBBLE_TIME_GYR:.4f} Gyr")
        _, DL, _, _ = distances(z, E_cpl(a_z, w0, wa))
        mu = 5 * np.log10(DL[1:] * HUBBLE_DIST_MPC) + 25
        ax[1].plot(z[1:], mu - mu_ref, label=lab)
    ax[0].set_xlabel(r"$t - t_0$ [Gyr]")
    ax[0].set_ylabel("$a(t)$")
    ax[0].axvline(0, color="k", lw=0.5)
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("$z$")
    ax[1].set_ylabel(r"$\mu - \mu_{\Lambda CDM}$ [mag]")
    for axi in ax:
        axi.grid(alpha=0.3)
    fig.tight_layout()
    savefig(fig, "cpl_expansion_distances.png")


def validate_against_analytic():
    """With w0=-1, wa=0, Or=0 the exact sinh^(2/3) solution exists."""
    Om = OMEGA_M
    OL = 1 - Om
    rhs = make_rhs(-1.0, 0.0, Om=Om, Or=0.0, Ok=0.0)
    a_i = 0.1
    t_i, t_f = lcdm_t_of_a(a_i, Om, OL), lcdm_t_of_a(1.0, Om, OL)
    a_exact = lcdm_a_of_t(t_f, Om, OL)

    Ns = 2 ** np.arange(4, 14)
    errs = np.array([abs(rk4(rhs, (t_i, t_f), [a_i], N)[1][-1, 0] - a_exact)
                     for N in Ns])
    hs = (t_f - t_i) / Ns
    good = errs > 1e-13
    slope = np.polyfit(np.log(hs[good][-5:]), np.log(errs[good][-5:]), 1)[0]
    print(f"RK4 observed order of convergence: {slope:.2f} (expected 4)")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(hs, errs, "o-", label=f"RK4 (slope = {slope:.2f})")
    ax[0].loglog(hs, errs[-1] * (hs / hs[-1]) ** 4, "k--", label=r"$\propto h^4$")
    ax[0].set_xlabel(r"step size $h$ [$1/H_0$]")
    ax[0].set_ylabel(r"$|a_{num}(t_0) - a_{exact}(t_0)|$")
    ax[0].legend()

    ax[1].loglog(4 * Ns, errs, "o-", label="RK4 (fixed step)")
    for method in ["RK45", "DOP853"]:
        nfev, e = [], []
        for rtol in np.logspace(-4, -12, 9):
            s = solve_ivp(rhs, (t_i, t_f), [a_i], method=method,
                          rtol=rtol, atol=rtol * 1e-3)
            nfev.append(s.nfev)
            e.append(abs(s.y[0, -1] - a_exact))
        ax[1].loglog(nfev, e, "s-", label=f"{method} (adaptive)")
    ax[1].set_xlabel("function evaluations")
    ax[1].set_ylabel("error at $t_0$")
    ax[1].legend()
    for axi in ax:
        axi.grid(alpha=0.3, which="both")
    fig.suptitle(r"Validation vs. exact flat $\Lambda$CDM solution")
    fig.tight_layout()
    savefig(fig, "cpl_validation.png")

def validate_with_astropy():
    """Compare my E(z), luminosity distance and ODE age with astropy's
    independent Flatw0waCDM implementation."""
    z = np.linspace(0, 2.5, 2501)
    a = 1 / (1 + z)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    print("Comparison with astropy Flatw0waCDM:")
    for w0, wa, lab in MODELS:
        ref = Flatw0waCDM(H0=BASE.H0, Om0=BASE.Om0, w0=w0, wa=wa,
                          Tcmb0=BASE.Tcmb0, Neff=BASE.Neff, m_nu=0 * u.eV)
        E_mine = E_cpl(a, w0, wa)
        _, DL, _, _ = distances(z, E_mine)
        DL_ref = ref.luminosity_distance(z[1:]).to_value(u.Mpc) / HUBBLE_DIST_MPC
        _, t0 = solve_cpl(w0, wa)
        age_ref = ref.age(0).to_value(u.Gyr)

        dE = E_mine / ref.efunc(z) - 1
        dDL = DL[1:] / DL_ref - 1
        print(f"  {lab:50s} max|dE/E| = {np.max(np.abs(dE)):.1e}, "
              f"max|dDL/DL| = {np.max(np.abs(dDL)):.1e}, "
              f"age: {t0 * HUBBLE_TIME_GYR:.6f} vs {age_ref:.6f} Gyr")
        ax[0].semilogy(z, np.abs(dE) + 1e-18, label=lab)
        ax[1].semilogy(z[1:], np.abs(dDL) + 1e-18, label=lab)

    ax[0].set(xlabel="$z$", ylabel=r"$|E^{\rm mine}/E^{\rm astropy} - 1|$")
    ax[1].set(xlabel="$z$", ylabel=r"$|D_L^{\rm mine}/D_L^{\rm astropy} - 1|$")
    for axi in ax:
        axi.grid(alpha=0.3, which="both")
        axi.legend(fontsize=7)
    fig.suptitle("CPL: my implementation vs astropy")
    fig.tight_layout()
    savefig(fig, "cpl_vs_astropy.png")


if __name__ == "__main__":
    plot_background()
    plot_expansion_and_distances()
    validate_against_analytic()
    validate_with_astropy()
    # plt.show()