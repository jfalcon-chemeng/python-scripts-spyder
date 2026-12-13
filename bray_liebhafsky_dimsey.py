#!/usr/bin/env python3
"""
Modelo de Bray-Liebhafsky de Dimsey, Forbes, Bassom y Quinn,
Proc. R. Soc. A 480: 20230964 (2024).

Modelo adimensional de 3 variables (ec. 2.1a-c; W es pasivo y se omite):
    dU/dt = R1 V + R3 U - U V - R4 U^2
    dV/dt = Z - R1 V - U V
    dZ/dt = R3 U - (1 + R7) Z

Modelo reducido de 2 variables (aprox. cuasi-estacionaria V ~ Z/(R1+U), ec. 3.1-3.2):
    dU/dt = (R1 - U) Z / (R1 + U) + R3 U - R4 U^2
    dZ/dt = R3 U - (1 + R7) Z

Valores del artículo: R1 = 3.5e-3, R4 = 2.8e-3; R3 y R7 se varían.
(En el pie de la Fig. 5 aparecen R3=2.8e-3, R4=1.7e-3, que parecen una errata:
con R3 tan pequeño no hay oscilaciones; aquí se usa R3 = 1.08, el valor de la Fig. 3.)

Contenido:
  - integración de ambos modelos
  - equilibrio analítico (ec. 2.3)
  - bifurcación de Hopf en R7 y curva R3H(R7)
  - mayor exponente de Lyapunov (método de Benettin con la ecuación variacional)
  - figuras análogas a las Figs. 3, 4 y 5 del artículo
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

R1, R4 = 3.5e-3, 2.8e-3
R3_DEF = 1.08


# --------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------
def rhs3(t, y, R3, R7):
    U, V, Z = y
    return [R1 * V + R3 * U - U * V - R4 * U**2,
            Z - R1 * V - U * V,
            R3 * U - (1 + R7) * Z]


def rhs2(t, y, R3, R7):
    U, Z = y
    return [(R1 - U) * Z / (R1 + U) + R3 * U - R4 * U**2,
            R3 * U - (1 + R7) * Z]


def integrar3(R3, R7, y0=(1.0, 1.0, 1.0), t_fin=500.0, n=5000):
    return solve_ivp(rhs3, (0, t_fin), y0, args=(R3, R7), method="LSODA",
                     t_eval=np.linspace(0, t_fin, n), rtol=1e-10, atol=1e-12)


def integrar2(R3, R7, y0=(1.0, 1.0), t_fin=500.0, n=5000):
    return solve_ivp(rhs2, (0, t_fin), y0, args=(R3, R7), method="LSODA",
                     t_eval=np.linspace(0, t_fin, n), rtol=1e-10, atol=1e-12)


# --------------------------------------------------------------------------
# Equilibrio y Hopf
# --------------------------------------------------------------------------
def equilibrio(R3, R7):
    """Ec. (2.3): (Uss, Vss, Zss)."""
    al = 1 + R7
    F, G, H = R4 * al, R1 * R4 * al - R3 * R7, R1 * R3 * (al + 1)
    U = (-G + np.sqrt(G**2 + 4 * F * H)) / (2 * F)
    Z = R3 * U / al
    V = Z / (R1 + U)
    return U, V, Z


def jacobiano2(R3, R7):
    U, _, Z = equilibrio(R3, R7)
    dfdU = -2 * R1 / (R1 + U) ** 2
    return np.array([[dfdU * Z + R3 - 2 * R4 * U, (R1 - U) / (R1 + U)],
                     [R3, -(1 + R7)]])


def traza(R3, R7):
    return np.trace(jacobiano2(R3, R7))


def hopf_R7(R3=R3_DEF, intervalo=(1e-4, 1.0)):
    """R7 donde la traza del jacobiano se anula (Hopf)."""
    return brentq(lambda r: traza(R3, r), *intervalo)


def hopf_R3(R7, intervalo=(0.3, 3.0)):
    """R3 donde la traza se anula, para un R7 dado."""
    return brentq(lambda r: traza(r, R7), *intervalo)


def autovalores(R3, R7):
    return np.linalg.eigvals(jacobiano2(R3, R7))


# --------------------------------------------------------------------------
# Exponente de Lyapunov (Benettin, modelo de 3 variables)
# --------------------------------------------------------------------------
def _aumentado(t, s, R3, R7):
    y, w = s[:3], s[3:]
    U, V, Z = y
    J = np.array([[R3 - V - 2 * R4 * U, R1 - U, 0.0],
                  [-V, -R1 - U, 1.0],
                  [R3, 0.0, -(1 + R7)]])
    return np.concatenate([rhs3(t, y, R3, R7), J @ w])


def lyapunov(R3, R7, y0=(1.0, 1.0, 1.0), t_trans=500.0, t_fin=5000.0, dt=5.0):
    """Mayor exponente de Lyapunov. Se descarta un transitorio inicial."""
    y = solve_ivp(rhs3, (0, t_trans), y0, args=(R3, R7), method="LSODA",
                  rtol=1e-10, atol=1e-12).y[:, -1]
    w = np.array([1.0, 0.0, 0.0])
    suma, T = 0.0, 0.0
    for _ in range(int(t_fin / dt)):
        s = solve_ivp(_aumentado, (0, dt), np.concatenate([y, w]),
                      args=(R3, R7), method="LSODA", rtol=1e-10, atol=1e-12).y[:, -1]
        y, w = s[:3], s[3:]
        nrm = np.linalg.norm(w)
        suma += np.log(nrm)
        T += dt
        w /= nrm
    return suma / T


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
def fig_hopf():
    """Análoga a la Fig. 4: Zss vs R7 y la bifurcación de Hopf."""
    R7 = np.linspace(0.001, 1.5, 600)
    Zss = np.array([equilibrio(R3_DEF, r)[2] for r in R7])
    estable = np.array([traza(R3_DEF, r) < 0 for r in R7])
    R7H = hopf_R7()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(R7[estable], Zss[estable], "b.", ms=2, label="equilibrio estable")
    ax.plot(R7[~estable], Zss[~estable], "r.", ms=2, label="equilibrio inestable")
    ax.plot(R7H, equilibrio(R3_DEF, R7H)[2], "go", ms=8, label=f"Hopf, R7={R7H:.4f}")
    ax.set_xlabel("R7"); ax.set_ylabel("Z (I$_2$)"); ax.legend()
    ax.set_title(f"Bifurcación de Hopf (R3 = {R3_DEF})")
    fig.tight_layout()
    return fig


def fig_dinamica(R3=R3_DEF, valores_R7=(0.01, 0.03)):
    """Análoga a la Fig. 5: plano de fases y series temporales a ambos lados de Hopf."""
    fig, ax = plt.subplots(3, 2, figsize=(10, 8))
    for j, R7 in enumerate(valores_R7):
        s = integrar2(R3, R7)
        ax[0, j].plot(s.y[0], s.y[1], lw=0.8)
        ax[0, j].plot(*s.y[:, 0], "r*")
        ax[0, j].set_title(f"R7 = {R7}")
        ax[0, j].set_xlabel("U (HIO$_2$)"); ax[0, j].set_ylabel("Z (I$_2$)")
        ax[1, j].plot(s.t, s.y[0]); ax[1, j].set_ylabel("U (HIO$_2$)")
        ax[2, j].plot(s.t, s.y[1]); ax[2, j].set_ylabel("Z (I$_2$)")
        ax[2, j].set_xlabel("tiempo")
    fig.tight_layout()
    return fig


def fig_comparacion(R3=R3_DEF, valores_R7=(0.13, 0.02, 0.01)):
    """Análoga a la Fig. 3: V(t) del modelo completo vs reducido (V=Z/(R1+U))."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, R7 in zip(ax, valores_R7):
        full = integrar3(R3, R7, t_fin=200, n=4000)
        red = integrar2(R3, R7, t_fin=200, n=4000)
        a.plot(full.t, full.y[1], "b", label="4 var. (3 var. efectivas)")
        a.plot(red.t, red.y[1] / (R1 + red.y[0]), "r--", label="reducido + QSSA")
        a.set_title(f"R7 = {R7}"); a.set_xlabel("tiempo"); a.set_ylabel("V (I$^-$)")
    ax[0].legend()
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    R7H = hopf_R7()
    print(f"Hopf (R3={R3_DEF}): R7H = {R7H:.4f}   (artículo: ~0.0254)")
    for R7 in (0.05, 0.1, 0.2):
        print(f"R3H(R7={R7}) = {hopf_R3(R7):.4f}   "
              f"(fórmula lineal del artículo: {3.965 * R7 + 1.014:.4f})")
    print("Equilibrio R7=0.03:", equilibrio(R3_DEF, 0.03))

    # Lyapunov en dos puntos (cortos). Se espera ~0 o negativo, nunca positivo.
    for R3, R7 in ((R3_DEF, 0.01), (R3_DEF, 0.03), (5.0, 0.01), (0.01, 3.0)):
        print(f"lambda(R3={R3}, R7={R7}) = {lyapunov(R3, R7, t_fin=1000):.2e}")

    fig_hopf().savefig("BL_hopf.png", dpi=150)
    fig_dinamica().savefig("BL_dinamica.png", dpi=150)
    fig_comparacion().savefig("BL_comparacion.png", dpi=150)
    plt.show()
