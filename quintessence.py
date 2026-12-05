"""
quintessence.py  --  Section 3B: scalar-field dark energy.

Units: 8*pi*G = 1, H0 = 1  ->  critical density today = 3.
Potential: V = V0 exp(-lam*phi).  Thawing initial conditions phi = phidot = 0.
H^2 = (rho_r + rho_m + phidot^2/2 + V) / 3
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import astropy.units as u
from astropy.cosmology import Flatw0waCDM
from common import OMEGA_M, OMEGA_R, OMEGA_DE, BASE, rk4, savefig

N_I = np.log(1e-5)          # start deep in radiation era
LAMBDAS = [0.0, 0.5, 1.0, 1.5]


def V(phi, V0, lam):
    return V0 * np.exp(-lam * phi)


def dVdphi(phi, V0, lam):
    return -lam * V0 * np.exp(-lam * phi)


def background_rhos(N):
    return 3 * OMEGA_R * np.exp(-4 * N), 3 * OMEGA_M * np.exp(-3 * N)


def hubble(N, phi, phidot, V0, lam):
    rho_r, rho_m = background_rhos(N)
    return np.sqrt((rho_r + rho_m + 0.5 * phidot**2 + V(phi, V0, lam)) / 3)


def rhs(N, y, V0, lam):
    phi, phidot = y
    H = hubble(N, phi, phidot, V0, lam)
    return np.array([phidot / H, -3 * phidot - dVdphi(phi, V0, lam) / H])


def integrate(V0, lam, N_end=0.0, n_eval=3000, rtol=1e-10):
    return solve_ivp(rhs, (N_I, N_end), [0.0, 0.0], args=(V0, lam),
                     method="DOP853", rtol=rtol, atol=1e-13,
                     t_eval=np.linspace(N_I, N_end, n_eval))


def rho_phi_today(V0, lam):
    phi, phidot = integrate(V0, lam, n_eval=2).y[:, -1]
    return 0.5 * phidot**2 + V(phi, V0, lam)


def shoot_V0(lam):
    """Find V0 such that rho_phi(N=0) = 3*Omega_DE (flat universe, H(0)=1)."""
    target = 3 * OMEGA_DE
    if lam == 0:
        return target
    f = lambda V0: rho_phi_today(V0, lam) - target
    lo, hi = 0.5 * target, 2 * target   # f(lo) < 0 since rho_phi only decreases
    for _ in range(40):
        if f(hi) > 0:
            break
        hi *= 2
    else:
        raise RuntimeError(f"Could not bracket V0 for lambda = {lam}")
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-12)


def derived(sol, V0, lam):
    N = sol.t
    phi, phidot = sol.y
    a = np.exp(N)
    H = hubble(N, phi, phidot, V0, lam)
    rho_r, rho_m = background_rhos(N)
    K, Vv = 0.5 * phidot**2, V(phi, V0, lam)
    return dict(a=a, z=1 / a - 1, H=H, w=(K - Vv) / (K + Vv),
                Om_r=rho_r / (3 * H**2), Om_m=rho_m / (3 * H**2),
                Om_phi=(K + Vv) / (3 * H**2))


def E_lcdm(a):
    """Reference flat LCDM from astropy (same Om, Or, Ode as this script)."""
    return BASE.efunc(1 / a - 1)


def fit_cpl(a, w, a_min=0.5):
    """Least-squares fit w(a) ~ w0 + wa(1-a) over a >= a_min."""
    m = a >= a_min
    wa, w0 = np.polyfit(1 - a[m], w[m], 1)
    return w0, wa


def convergence_test(lam=1.0):
    V0 = shoot_V0(lam)
    ref = integrate(V0, lam, n_eval=2, rtol=1e-13).y[:, -1]
    f = lambda N, y: rhs(N, y, V0, lam)
    Ns = 2 ** np.arange(6, 14)
    errs = np.array([np.max(np.abs(rk4(f, (N_I, 0.0), np.zeros(2), n)[1][-1] - ref))
                     for n in Ns])
    hs = (0.0 - N_I) / Ns
    good = errs > 1e-12
    slope = np.polyfit(np.log(hs[good][-4:]), np.log(errs[good][-4:]), 1)[0]
    print(f"RK4 order (quintessence, lambda={lam}): {slope:.2f}")
    return hs, errs, slope


def main():
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    cpl_check = []        # (lam, z, relative H error of CPL approximation)
    for lam in LAMBDAS:
        V0 = shoot_V0(lam)
        d = derived(integrate(V0, lam), V0, lam)
        m = d["z"] <= 3
        w0, wa = fit_cpl(d["a"], d["w"])
        print(f"lambda={lam:.1f}: V0={V0:.6f}, w(z=0)={d['w'][-1]:+.4f}, "
              f"CPL fit w0={w0:+.3f}, wa={wa:+.3f}, H(0)={d['H'][-1]:.8f}")
        ref_cpl = Flatw0waCDM(H0=BASE.H0, Om0=BASE.Om0, w0=w0, wa=wa,
                        Tcmb0=BASE.Tcmb0, Neff=BASE.Neff, m_nu=0 * u.eV)
        dH_cpl = d["H"][m] / ref_cpl.efunc(d["z"][m]) - 1
        cpl_check.append((lam, d["z"][m], dH_cpl))
        print(f"  CPL approximation: max|H_quint/H_CPL - 1| (z<3) = "
              f"{np.max(np.abs(dH_cpl)):.2e}")
        line, = ax[0, 0].plot(d["z"][m], d["w"][m], label=fr"$\lambda={lam}$")
        ax[0, 0].plot(d["z"][m], w0 + wa * (1 - d["a"][m]), "--",
                      color=line.get_color(), lw=0.8)
        ax[1, 0].plot(d["z"][m], d["H"][m] / E_lcdm(d["a"][m]) - 1,
                      label=fr"$\lambda={lam}$")
        if lam == 0:
            print(f"  validation: max|H/H_LCDM - 1| = "
                  f"{np.max(np.abs(d['H'] / E_lcdm(d['a']) - 1)):.2e}")
        if lam == 1.0:
            la = np.log10(d["a"])
            ax[0, 1].plot(la, d["Om_r"], label=r"$\Omega_r$")
            ax[0, 1].plot(la, d["Om_m"], label=r"$\Omega_m$")
            ax[0, 1].plot(la, d["Om_phi"], label=r"$\Omega_\phi$")

    ax[0, 0].set(xlabel="$z$", ylabel=r"$w_\phi(z)$",
                 title="solid: numerical, dashed: CPL fit")
    ax[0, 1].set(xlabel=r"$\log_{10} a$", ylabel=r"$\Omega_i$",
                 title=r"density parameters ($\lambda=1$)")
    ax[1, 0].set(xlabel="$z$", ylabel=r"$H/H_{\Lambda CDM} - 1$")

    hs, errs, slope = convergence_test()
    ax[1, 1].loglog(hs, errs, "o-", label=f"RK4 (slope = {slope:.2f})")
    ax[1, 1].loglog(hs, errs[-1] * (hs / hs[-1]) ** 4, "k--", label=r"$\propto h^4$")
    ax[1, 1].set(xlabel=r"step $\Delta N$", ylabel="error vs DOP853 reference")
    for axi in ax.flat:
        axi.grid(alpha=0.3)
        axi.legend(fontsize=8)
    fig.suptitle(r"Quintessence, $V = V_0 e^{-\lambda\phi}$")
    fig.tight_layout()
    savefig(fig, "quintessence.png")

    fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
    for lam, zz, dH in cpl_check:
        ax2.plot(zz, dH, label=fr"$\lambda={lam}$")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set(xlabel="$z$", ylabel=r"$H_{\rm quint}/H_{\rm CPL\ fit} - 1$",
            title="How well does CPL describe quintessence?")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    savefig(fig2, "quintessence_vs_cpl.png")


if __name__ == "__main__":
    main()