"""
massive_neutrinos.py  --  Section 3D: massive neutrinos via Fermi-Dirac integrals.

rho_nu,i(a) = rho_nu,massless,i(a) * F(y)/F(0),   y = m_i a / (k T_nu0)
F(y) = int_0^inf x^2 sqrt(x^2+y^2)/(e^x+1) dx      (energy density)
G(y) = int_0^inf x^4 /(3 sqrt(x^2+y^2))/(e^x+1) dx (pressure);  w_nu = G/F
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import astropy.units as u
from astropy.constants import k_B
from astropy.cosmology import FlatLambdaCDM
from scipy.integrate import quad
from scipy.special import zeta
from common import h, OMEGA_M, BASE, savefig

T_CMB = BASE.Tcmb0.to_value(u.K)
KB_EV = k_B.to_value(u.eV / u.K)
KT_NU0 = (4 / 11) ** (1 / 3) * T_CMB * KB_EV          # ~1.68e-4 eV
N_EFF = BASE.Neff                                      # 3.046 in Planck18
OMEGA_G = BASE.Ogamma0
OMEGA_NU_ML = (7 / 8) * (4 / 11) ** (4 / 3) * (N_EFF / 3) * OMEGA_G  # per species
F0 = 7 * np.pi**4 / 120

MASS_SETS = {
    "massless": [0.0, 0.0, 0.0],
    r"$\Sigma m_\nu = 0.06$ eV (normal, minimal)": [0.0, 0.0086, 0.0506],
    r"$\Sigma m_\nu = 0.3$ eV (degenerate)": [0.1] * 3,
    r"$\Sigma m_\nu = 0.6$ eV (degenerate)": [0.2] * 3,
}


def k_rho(x, y):
    return x**2 * np.sqrt(x**2 + y**2)


def k_P(x, y):
    return x**4 / (3 * np.maximum(np.sqrt(x**2 + y**2), 1e-300))


def simpson(kernel, y, n=2000, xmax=60.0):
    """Composite Simpson on [0, xmax]; n must be even. Vectorized over y."""
    x = np.linspace(0, xmax, n + 1)
    wts = np.ones(n + 1)
    wts[1:-1:2], wts[2:-1:2] = 4, 2
    y = np.atleast_1d(y)[:, None]
    return (kernel(x[None, :], y) / (np.exp(x) + 1) * wts).sum(axis=1) * (xmax / n) / 3


def gauss_laguerre(kernel, y, n):
    """int_0^inf e^{-x} g(x) dx with g = kernel / (1 + e^{-x})."""
    x, wts = np.polynomial.laguerre.laggauss(n)
    y = np.atleast_1d(y)[:, None]
    return (kernel(x[None, :], y) / (1 + np.exp(-x)) * wts).sum(axis=1)


def F_quad(y):
    return quad(lambda x: k_rho(x, y) / (np.exp(x) + 1), 0, 100,
                epsabs=0, epsrel=1e-13, limit=200)[0]


F = lambda y: simpson(k_rho, y)
G = lambda y: simpson(k_P, y)


def omega_nu(a, m):
    """rho_nu,i(a) / rho_crit,0 for one species of mass m [eV]."""
    return OMEGA_NU_ML * a**-4 * F(m * a / KT_NU0) / F0


def E_of_a(a, masses, Ocb=OMEGA_M):
    """Flat universe; Omega_cb held fixed, Omega_Lambda adjusted for flatness."""
    Onu0 = sum(omega_nu(np.array([1.0]), m)[0] for m in masses)
    OL = 1 - OMEGA_G - Ocb - Onu0
    return np.sqrt(OMEGA_G * a**-4 + Ocb * a**-3 + OL
                   + sum(omega_nu(a, m) for m in masses))

def compare_with_astropy(masses):
    """Compare my Fermi-Dirac quadrature with astropy's fitting formula.
    Returns z, relative error in rho_nu, relative error in E(z)."""
    ref = FlatLambdaCDM(H0=BASE.H0, Om0=BASE.Om0, Tcmb0=BASE.Tcmb0,
                        Neff=BASE.Neff, m_nu=np.array(masses) * u.eV)
    z = np.logspace(-2, 4, 400)
    a = 1 / (1 + z)
    mine = sum(omega_nu(a, m) for m in masses)        # rho_nu(z) / rho_crit,0
    theirs = ref.Onu(z) * ref.efunc(z) ** 2           # same quantity from astropy
    E_rel = E_of_a(a, masses) / ref.efunc(z) - 1
    return z, mine / theirs - 1, E_rel


def main():
    # --- sanity checks ---
    print(f"kT_nu0 = {KT_NU0:.4e} eV")
    print(f"F(0): Simpson = {F(0.0)[0]:.12f}, exact 7pi^4/120 = {F0:.12f}")
    print(f"G(0)/F(0) = {G(0.0)[0] / F(0.0)[0]:.10f} (expect 1/3)")
    for masses in ([0.1] * 3, [0.2] * 3):
        Onu_h2 = sum(omega_nu(np.array([1.0]), m)[0] for m in masses) * h**2
        print(f"Sum m = {sum(masses):.2f} eV: Omega_nu h^2 = {Onu_h2:.5f}, "
              f"implied Sum m/(Omega h^2) = {sum(masses) / Onu_h2:.2f} eV (≈93 expected)")

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    # (a) quadrature convergence
    for y, mk in [(0.0, "o"), (1.0, "s"), (10.0, "^")]:
        ref = F0 if y == 0 else F_quad(y)
        ns = 2 ** np.arange(3, 13)
        ax[0, 0].loglog(ns, [abs(simpson(k_rho, y, n)[0] - ref) / ref + 1e-17
                             for n in ns], mk + "-", label=f"Simpson, y={y:g}")
        ng = np.array([4, 8, 12, 16, 24, 32, 48, 64, 96, 128])
        ax[0, 0].loglog(ng, [abs(gauss_laguerre(k_rho, y, n)[0] - ref) / ref + 1e-17
                             for n in ng], mk + "--", label=f"Gauss-Laguerre, y={y:g}")
    ax[0, 0].set(xlabel="number of nodes", ylabel="relative error in F(y)",
                 title="Quadrature convergence")

    # (b) energy density relative to a massless species
    a = np.logspace(-6, 0, 400)
    for m in [0.01, 0.05, 0.1, 0.2]:
        y = m * a / KT_NU0
        l, = ax[0, 1].loglog(a, F(y) / F0, label=f"$m_\\nu$ = {m} eV")
        ax[0, 1].loglog(a, 1.5 * zeta(3) * y / F0, ":", color=l.get_color(), lw=0.8)
        ax[1, 0].semilogx(a, G(y) / F(y), color=l.get_color(), label=f"$m_\\nu$ = {m} eV")
    ax[0, 1].set(xlabel="$a$", ylabel=r"$\rho_\nu / \rho_{\nu,\rm massless}$",
                 ylim=(0.8, None), title="dotted: non-relativistic limit")
    ax[1, 0].set(xlabel="$a$", ylabel=r"$w_\nu = P_\nu/\rho_\nu$")

    # (d) effect on the expansion rate
    z = np.logspace(-2, 4, 400)
    a_z = 1 / (1 + z)
    E_ref = E_of_a(a_z, MASS_SETS["massless"])
    for lab, masses in list(MASS_SETS.items())[1:]:
        ax[1, 1].semilogx(z, E_of_a(a_z, masses) / E_ref - 1, label=lab)
    ax[1, 1].set(xlabel="$z$", ylabel=r"$H/H_{\rm massless} - 1$",
                 title=r"fixed $\Omega_{cb}$, flat")
    for axi in ax.flat:
        axi.grid(alpha=0.3, which="both")
        axi.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "massive_neutrinos.png")
    # plt.show()

        # --- (e) validation against astropy ---
    fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4.2))
    print("Comparison with astropy (Komatsu et al. 2011 fitting formula):")
    for lab, masses in MASS_SETS.items():
        z, drho, dE = compare_with_astropy(masses)
        print(f"  {lab:45s} max|d rho/rho| = {np.max(np.abs(drho)):.2e}, "
              f"max|dE/E| = {np.max(np.abs(dE)):.2e}")
        ax2[0].semilogx(z, drho, label=lab)
        ax2[1].semilogx(z, dE, label=lab)
    ax2[0].set(xlabel="$z$", ylabel=r"$\rho_\nu^{\rm mine}/\rho_\nu^{\rm astropy} - 1$",
               title="neutrino density")
    ax2[1].set(xlabel="$z$", ylabel=r"$E^{\rm mine}/E^{\rm astropy} - 1$",
               title="expansion rate")
    for axi in ax2:
        axi.grid(alpha=0.3, which="both")
        axi.axhline(0, color="k", lw=0.5)
        axi.legend(fontsize=7)
    fig2.suptitle("Fermi-Dirac quadrature vs astropy")
    fig2.tight_layout()
    savefig(fig2, "neutrinos_vs_astropy.png")


if __name__ == "__main__":
    main()