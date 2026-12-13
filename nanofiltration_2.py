import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root, brentq
from multiprocessing import Pool
import matplotlib.pyplot as plt

# ============ constantes y iones (Tabla 1) ============
R, T, F = 8.31446, 298.15, 96485.3
D_inf = np.array([1.334e-9, 2.033e-9, 1.065e-9])          # Na+, Cl-, SO4^2-
r_ion = np.array([0.1832, 0.1202, 0.2294]) * 1e-9
z_i   = np.array([1.0, -1.0, -2.0])
eps   = 78.303 * 8.8542e-12                                 # eps_r * eps_0

# ============ membranas: Tabla 2 (sin estérico) y Tabla 4 (con estérico), superficie PLANA ============
# (r_p [m], lambda/E [m], phi [V])
PARAMS = {
 "NF-45":   {"estérico":    (0.52e-9, 2.97e-6, 0.01131),
             "no estérico": (0.51e-9, 2.81e-6, 0.03333)},
 "HN-7450": {"estérico":    (1.12e-9, 28.93e-6, 0.02799),
             "no estérico": (1.12e-9, 28.70e-6, 0.03987)},
}

def CX_gouy_chapman(phi, r_p, C_NaCl, C_Na2SO4):
    """Ec. (11)-(13) + (12): carga volumétrica de la membrana (mol/m³), superficie plana, mezcla."""
    y = -abs(phi) * F / (R * T)                              # membrana negativa
    s = 0.0
    for c, nup, zp, num, zm in [(C_NaCl, 1, 1, 1, -1), (C_Na2SO4, 2, 1, 1, -2)]:
        s += c * (nup * np.exp(-zp * y) + num * np.exp(-zm * y)) - c * (nup + num)
    q = np.sqrt(2 * eps * R * T * s)                         # C/m²
    return 2 * q / (r_p * F)                                 # C_X = 2q/(r_p F)

def simulate_point(J_v, C_bulk, r_p, lam_E, X_d, steric):
    eta = r_ion / r_p
    Ks  = (1 - eta)**2 if steric else np.ones(3)             # Ec. (15) o Ec. (9)
    al  = (2 - (1 - eta)**2) * (1 - 0.054*eta - 0.988*eta**2 + 0.441*eta**3)
    b   = 1.0 / (1 - 2.3*eta + 1.154*eta**2 + 0.224*eta**3)
    uB  = brentq(lambda u: np.sum(z_i*Ks*C_bulk*np.exp(-z_i*u)) + X_d, -60, 60)
    Cp0 = Ks * C_bulk * np.exp(-z_i * uB)

    def odes(x, C, CP):
        C = np.maximum(C, 1e-12); Ji = J_v * CP
        num = np.sum(b*z_i/D_inf*(al*C*J_v - Ji)); den = np.sum(z_i**2*C)
        dpsi = (R*T/F) * lam_E * num / den
        return lam_E*b/D_inf*(al*C*J_v - Ji) - z_i*C*F/(R*T)*dpsi

    def resid(p):
        cl, so = np.maximum(p, 1e-10); CP = np.array([cl + 2*so, cl, so])
        s = solve_ivp(lambda x, y: odes(x, y, CP), (0, 1), Cp0, method='Radau', rtol=1e-6, atol=1e-9)
        C1 = np.maximum(s.y[:, -1], 1e-12)
        uP = brentq(lambda u: np.sum(z_i*C1/(Ks*np.exp(-z_i*u))), -60, 60)
        Cc = C1 / (Ks*np.exp(-z_i*uP))
        return [Cc[1] - cl, Cc[2] - so]

    g0 = [C_bulk[1]*(1.3 if J_v < 4e-6 else .6), C_bulk[2]*(.05 if J_v < 4e-6 else .02)]
    sol = root(resid, g0, method='hybr'); cl, so = np.maximum(sol.x, 1e-8)
    CP = np.array([cl + 2*so, cl, so])
    return (1 - CP / C_bulk) * 100.0

def _job(args):
    mem, ver, ratio, J = args
    r_p, lam_E, phi = PARAMS[mem][ver]
    c_nacl = 5.0
    C_b = np.array([c_nacl + 2*c_nacl*ratio, c_nacl, c_nacl*ratio])
    X = CX_gouy_chapman(phi, r_p, c_nacl, c_nacl*ratio)
    return simulate_point(J, C_b, r_p, lam_E, -X, ver == "estérico")

if __name__ == "__main__":
    Jgrid = {"NF-45":   np.concatenate([np.linspace(0.1e-6, 1e-6, 20), np.linspace(1.5e-6, 15e-6, 20)]),
             "HN-7450": np.concatenate([np.linspace(0.1e-6, 1e-6, 20), np.linspace(1.5e-6, 7e-6, 20)])}
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    with Pool() as pool:
        for row, ratio in enumerate((5, 10)):                 # fila 0 = Fig. 7, fila 1 = Fig. 8
            for col, mem in enumerate(("HN-7450", "NF-45")):  # columna 0 = (a), 1 = (b)
                ax = axs[row, col]; J = Jgrid[mem]
                for ver, ls in (("estérico", "-"), ("no estérico", "--")):
                    res = np.array(pool.map(_job, [(mem, ver, ratio, j) for j in J]))
                    for k, (lab, c) in enumerate((("Na$^+$", "g"), ("Cl$^-$", "r"), ("SO$_4^{2-}$", "b"))):
                        ax.plot(J*1e6, res[:, k], ls, color=c, lw=1.2,
                                label=f"{lab} ({ver})" if True else None)
                ax.axhline(0, color='k', ls='-.', lw=.8)
                ax.set_title(f"Fig. {7 if ratio == 5 else 8}{'ab'[col]}: {mem}, [SO$_4^{{2-}}$]/[Cl$^-$] = {ratio}", fontsize=10)
                ax.set_xlabel(r"$J_V\times10^6$ (m³/m²·s)"); ax.set_ylabel("Rechazo $R_i$ (%)")
                ax.set_ylim(-200, 100); ax.grid(True, ls='--', alpha=.5)
                if row == 0 and col == 0: ax.legend(fontsize=7, loc='lower right', ncol=2)
    plt.tight_layout(); plt.savefig("figs_7_8.png", dpi=110); plt.show()
