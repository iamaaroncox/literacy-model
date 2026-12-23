import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

# reading data B: expected days per week 13-year-olds read for fun (NAEP)
B_t = np.array([1984, 1988, 1990, 1992, 1994, 1996, 1999, 2004, 2008, 2012, 2020, 2023, 2025]) - 1984
B_data = np.array([2.68, 2.68, 2.63, 2.75, 2.45, 2.44, 2.28, 2.37, 1.99, 2.06, 1.43, 1.24, 1.23])
# screen data M: hours per day of entertainment screen time, ages 13-18 (Common Sense Media)
M_t = np.array([2015, 2019, 2021]) - 1984
M_data = np.array([6.67, 7.37, 8.65])

# assumed ceilings
K_B = 3.5
K_M = lambda t: 4 + 6 / (1 + np.exp(-0.24 * (t - 28)))
# construct ode
ode = lambda t, x, r1, a1, r2, a2: np.array([r1 * x[0] * (1 - x[0] / K_B) - a1 * x[0] * x[1],
                                             r2 * x[1] * (1 - x[1] / K_M(t)) - a2 * x[0] * x[1]])
# time (years since 1984)
t0, tf = 0, 41
# initial condition
x0 = np.array([2.68, 3.5])


def fit_model():
    '''Find the parameters that best fit the model to the data.'''
    # define func to minimize
    def calc_err(params):
        # solve
        sol = solve_ivp(ode, (t0, tf), x0, t_eval=np.arange(t0, tf + 1), args=tuple(params))
        # return diff
        return np.linalg.norm(sol.y[0][B_t] - B_data) + np.linalg.norm(sol.y[1][M_t] - M_data)

    # initial guess
    p0 = (0.5, 0.05, 0.5, 0.1)
    # minimize params
    r1, a1, r2, a2 = minimize(calc_err, p0, method="Nelder-Mead", bounds=[(0, None)] * 4).x
    return r1, a1, r2, a2


def plot_over_time(params):
    '''Plot the data against B(t) and M(t).'''
    t = np.linspace(t0, tf, 200)
    sol = solve_ivp(ode, (t0, tf), x0, t_eval=t, args=params)
    plt.figure(figsize=(7, 4))
    plt.plot(1984 + B_t, B_data, "o", color="tab:green", label="Reading data")
    plt.plot(1984 + M_t, M_data, "o", color="tab:red", label="Screen data")
    plt.plot(1984 + t, sol.y[0], color="tab:green", label="B(t), days per week")
    plt.plot(1984 + t, sol.y[1], color="tab:red", label="M(t), hours per day")
    plt.xlabel("Year")
    plt.title("Reading for fun vs. screen time")
    plt.legend()
    plt.savefig("over_time.png", dpi=130, bbox_inches="tight")


def plot_phases(params):
    '''Draw five phase plots with K_M frozen at its value in that year, and one at its limit.'''
    r1, a1, r2, a2 = params
    times = np.linspace(t0, tf, 5)
    B, M = np.meshgrid(np.linspace(0, 4, 50), np.linspace(0, 12, 50))
    b, m = np.linspace(0, 4), np.linspace(0, 12)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for i, (ax, t) in enumerate(zip(axes.flat, [*times, np.inf])):
        dB, dM = ode(t, [B, M], *params)
        ax.streamplot(B, M, dB, dM, color="0.75", density=0.8, linewidth=0.7)
        ax.plot(K_B * (1 - a1 * m / r1), m, color="tab:green", label="dB/dt = 0")
        ax.plot(b, K_M(t) * (1 - a2 * b / r2), color="tab:red", label="dM/dt = 0")
        # equilibria: neither, only reading, only screens, both (where the lines cross)
        both = np.linalg.solve([[r1 / K_B, a1], [a2, r2 / K_M(t)]], [r1, r2])
        for x, y in [(0, 0), (K_B, 0), (0, K_M(t)), both]:
            # stable if every eigenvalue of the Jacobian is negative
            J = [[r1 - 2 * r1 * x / K_B - a1 * y, -a1 * x],
                 [-a2 * y, r2 - 2 * r2 * y / K_M(t) - a2 * x]]
            stable = np.linalg.eigvals(J).real.max() < 0
            ax.plot(x, y, "o", markersize=8, markeredgecolor="black", markerfacecolor="black" if stable else "white",
                    clip_on=False, zorder=5, label="Stable equilibrium" if stable else "Unstable equilibrium")
        ax.set(xlim=(0, 4), ylim=(0, 12), xlabel="Reading (days/week)", ylabel="Screens (hours/day)",
               title=f"{int(1984 + t) if i < 5 else 't → ∞'}: $K_M(t)$ = {K_M(t):.1f}")
    # keep one legend entry per label
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend = dict(zip(labels, handles))
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=4, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig("phase_plots.png", dpi=130)


if __name__ == "__main__":
    params = fit_model()
    print("r1 = {:.3f}, a1 = {:.3f}, r2 = {:.3f}, a2 = {:.3f}".format(*params))
    plot_over_time(params)
    plot_phases(params)
