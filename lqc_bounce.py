"""
lqc_bounce.py  --  Section 3C: Loop Quantum Cosmology bounce.

Units: 8*pi*G = 1, rho_crit = 1, a = 1 at the bounce.
Constraint:   H^2 = (rho/3)(1 - rho/rho_c)
Evolution:    dH/dt = -(1/2)(1+w) rho (1 - 2 rho/rho_c),  da/dt = aH
Exact solution: a(t) = (1 + X)^{1/(3(1+w))},  X = (3/4)(1+w)^2 rho_c t^2
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from scipy.integrate import solve_ivp
from common import rk4, savefig

RHO_CRIT = 1.0
T_SPAN = (-10.0, 10.0)
T_EVAL = np.linspace(*T_SPAN, 4001)


def rho_of_a(a, w):
    return RHO_CRIT * a ** (-3 * (1 + w))


def rhs_lqc(t, y, w):
    a, H = y
    rho = rho_of_a(a, w)
    return np.array([a * H, -0.5 * (1 + w) * rho * (1 - 2 * rho / RHO_CRIT)])


def analytic_lqc(t, w):
    X = 0.75 * (1 + w) ** 2 * RHO_CRIT * t**2
    return ((1 + X) ** (1 / (3 * (1 + w))),
            0.5 * (1 + w) * RHO_CRIT * t / (1 + X),
            RHO_CRIT / (1 + X))


def analytic_gr(t, w):
    """Classical solution with the same late-time behaviour (singular at t=0)."""
    X = 0.75 * (1 + w) ** 2 * RHO_CRIT * t**2
    a = X ** (1 / (3 * (1 + w)))
    return a, 2 / (3 * (1 + w) * t), rho_of_a(a, w)


def constraint(a, H, w):
    rho = rho_of_a(a, w)
    return H**2 - rho / 3 * (1 - rho / RHO_CRIT)

def bounce_event(t, y, w):
    """Zero when H = 0, which is the bounce (outline Sec. 3C)."""
    return y[1]                 # y = [a, H]

bounce_event.direction = 1      # only trigger when H goes from negative to positive
# terminal stays False (the default), so integration continues through the bounce


def solve_lqc(w, rtol=1e-10):
    a0, H0, _ = analytic_lqc(T_SPAN[0], w)
    return solve_ivp(rhs_lqc, T_SPAN, [a0, H0], args=(w,), method="DOP853",
                     rtol=rtol, atol=1e-13, t_eval=T_EVAL,
                     events=bounce_event)


def solve_naive(w):
    """da/dt = -a sqrt(rho/3 (1 - rho/rho_c)): contracting branch only."""
    def rhs(t, y):
        rho = rho_of_a(y[0], w)
        return np.array([-y[0] * np.sqrt(max(rho / 3 * (1 - rho / RHO_CRIT), 0.0))])
    a0, _, _ = analytic_lqc(T_SPAN[0], w)
    return solve_ivp(rhs, T_SPAN, [a0], method="RK45", rtol=1e-8,
                     atol=1e-12, t_eval=T_EVAL)


def main():
    t_gr = T_EVAL[np.abs(T_EVAL) > 0.05]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for w, name in [(0.0, "dust"), (1 / 3, "radiation")]:
        sol = solve_lqc(w)
        a, H = sol.y
        a_ex, H_ex, _ = analytic_lqc(sol.t, w)
        a_gr, H_gr, rho_gr = analytic_gr(t_gr, w)
        l, = ax[0, 0].plot(sol.t, a, label=f"LQC numeric ({name})")
        ax[0, 0].plot(sol.t, a_ex, "--", color="k", lw=0.8)
        ax[0, 0].plot(t_gr, a_gr, ":", color=l.get_color(), label=f"GR ({name})")
        ax[0, 1].semilogy(sol.t, rho_of_a(a, w) / RHO_CRIT, color=l.get_color(),
                          label=f"LQC ({name})")
        ax[0, 1].semilogy(t_gr, rho_gr / RHO_CRIT, ":", color=l.get_color())
        ax[1, 0].plot(sol.t, H, color=l.get_color(), label=f"LQC ({name})")
        ax[1, 0].plot(t_gr, H_gr, ":", color=l.get_color())
        ax[1, 1].semilogy(sol.t, np.abs(a - a_ex) / a_ex + 1e-18,
                          color=l.get_color(), label=f"rel. error in a ({name})")
        ax[1, 1].semilogy(sol.t, np.abs(constraint(a, H, w)) + 1e-18, "--",
                          color=l.get_color(), label=f"|constraint| ({name})")
        if sol.t_events[0].size == 0:
            raise RuntimeError(f"No bounce detected for {name}")
        t_b = sol.t_events[0][0]           # time of the bounce
        a_b, H_b = sol.y_events[0][0]      # state [a, H] at the bounce
        print(f"{name}: t_b = {t_b:+.2e} (exact 0), "
              f"a_b - 1 = {a_b - 1:+.2e}, "
              f"rho_b/rho_c - 1 = {rho_of_a(a_b, w) / RHO_CRIT - 1:+.2e}")
        ax[0, 0].plot(t_b, a_b, "x", color=l.get_color(), ms=8)   # optional: mark bounce
    ax[0, 0].set(ylabel="$a(t)$", ylim=(0, 5))
    ax[0, 1].set(ylabel=r"$\rho/\rho_{crit}$", ylim=(1e-3, 1e2))
    ax[0, 1].axhline(1, color="k", lw=0.5)
    ax[1, 0].set(ylabel="$H(t)$", ylim=(-0.6, 0.6))
    ax[1, 1].set(ylabel="error / constraint violation")
    for axi in ax.flat:
        axi.set_xlabel(r"$t$ [units of $(8\pi G\rho_c)^{-1/2}$]")
        axi.grid(alpha=0.3)
        axi.legend(fontsize=7)
    fig.suptitle("LQC bounce (solid) vs classical GR singularity (dotted)")
    fig.tight_layout()
    savefig(fig, "lqc_bounce.png")

    # --- naive first-order integration fails at the bounce ---
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
    ax2.plot(T_EVAL, solve_lqc(0.0).y[0], label="2nd-order system (correct)")
    ax2.plot(T_EVAL, solve_naive(0.0).y[0], "--", label=r"1st-order $\sqrt{\ }$ (stuck)")
    ax2.set(xlabel="$t$", ylabel="$a(t)$", title="Why the square-root form fails")
    ax2.grid(alpha=0.3)
    ax2.legend()
    savefig(fig2, "lqc_naive_vs_full.png")

    # --- RK4 convergence through the bounce ---
    w = 0.0
    a_end = analytic_lqc(T_SPAN[1], w)[0]
    a0, H0, _ = analytic_lqc(T_SPAN[0], w)
    Ns = 2 ** np.arange(7, 15)
    errs = np.array([abs(rk4(lambda t, y: rhs_lqc(t, y, w), T_SPAN,
                             np.array([a0, H0]), n)[1][-1, 0] - a_end) for n in Ns])
    hs = (T_SPAN[1] - T_SPAN[0]) / Ns
    good = errs > 1e-13
    slope = np.polyfit(np.log(hs[good][-4:]), np.log(errs[good][-4:]), 1)[0]
    print(f"RK4 order through the bounce: {slope:.2f}")
    fig3, ax3 = plt.subplots(figsize=(6, 4.2))
    ax3.loglog(hs, errs, "o-", label=f"RK4 (slope = {slope:.2f})")
    ax3.loglog(hs, errs[-1] * (hs / hs[-1]) ** 4, "k--", label=r"$\propto h^4$")
    ax3.set(xlabel="step size $h$", ylabel=r"$|a_{num} - a_{exact}|$ at $t=+10$")
    ax3.grid(alpha=0.3, which="both")
    ax3.legend()
    savefig(fig3, "lqc_convergence.png")
    plt.show()


if __name__ == "__main__":
    main()