#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejemplo 9.8 (Treybal, Operaciones de Transferencia de Masa)
Rectificación continua metanol (A) - agua (B) a 1 atm, método de Ponchon-Savarit.

Reproduce:
  * Figura 9.27 -> diagrama entalpía-concentración (H vs x, y)
  * Figura 9.28 -> diagrama x-y con las etapas ideales escalonadas

Dependencias: numpy, scipy, matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

# =============================================================================
# 1. DATOS DEL PROBLEMA
# =============================================================================
F_kg = 5000.0                 # kg/h de alimentación
wF, wD, wW = 0.50, 0.95, 0.01 # fracciones masa de metanol: alimentación, destilado, residuo
Mm, Mw = 32.04, 18.02         # pesos moleculares metanol y agua
t0 = 19.69                    # °C, temperatura base para entalpías
R_FACTOR = 1.5                # R = 1.5 Rmin
tF0, tW_out = 26.7, 37.8      # °C: alimentación fría y residuo tras el intercambiador
cpF_book = 3.852              # kJ/kg·K (el libro usa este valor para la alimentación)
cpW_book = 4.179              # kJ/kg·K del residuo

# Equilibrio líquido-vapor metanol-agua a 1 atm (tipo Cornell-Montana / Perry)
x_tab = np.array([0, .02, .04, .06, .08, .10, .15, .20, .30, .40, .50, .60,
                  .70, .80, .90, .95, 1.0])
y_tab = np.array([0, .134, .230, .304, .365, .418, .517, .579, .665, .729,
                  .779, .825, .870, .915, .958, .979, 1.0])
T_tab = np.array([100, 96.4, 93.5, 91.2, 89.3, 87.7, 84.4, 81.7, 78.3, 75.3,
                  73.1, 71.2, 69.3, 67.6, 66.0, 65.0, 64.5])   # °C

# Propiedades térmicas (kJ, kg, K)
cp_m_liq, cp_w_liq = 2.55, 4.187   # capacidades caloríficas líquidas
cp_m_vap, cp_w_vap = 2.583, 2.323  # capacidades caloríficas vapor
lam_m, lam_w = 1046.7, 2314.0      # calores latentes a 78.3 °C (kJ/kg)

# =============================================================================
# 2. FUNCIONES AUXILIARES (equilibrio y entalpías)
# =============================================================================
y_eq  = PchipInterpolator(x_tab, y_tab)    # y*(x)
x_eq  = PchipInterpolator(y_tab, x_tab)    # x*(y)
T_bub = PchipInterpolator(x_tab, T_tab)    # temp. de burbuja (x)
T_dew = PchipInterpolator(y_tab, T_tab)    # temp. de rocío   (y)


def Mpr(x):
    """Peso molecular promedio (kg/kmol)."""
    return x * Mm + (1 - x) * Mw


# --- Calor de solución: x(1-x)[a + b(1-2x)] ajustado a los dos puntos del libro
#     x=0.30 -> -916.5 kJ/kmol sol.   x=0.36 -> -902.5 kJ/kmol sol.
_pts = [(0.30, -916.5), (0.36, -902.5)]
_A = np.array([[1.0, 1 - 2 * x] for x, _ in _pts])
_B = np.array([h / (x * (1 - x)) for x, h in _pts])
HE_a, HE_b = np.linalg.solve(_A, _B)


def dHs(x):
    """Calor integral de solución (kJ/kmol de solución)."""
    return x * (1 - x) * (HE_a + HE_b * (1 - 2 * x))


# --- Cp de la solución líquida: mezcla ideal + término de exceso calibrado
#     para que Cp(x=0.3) = 3.852 kJ/kg·K (valor del libro)
_w3 = 0.3 * Mm / Mpr(0.3)
k_exc = (3.852 - cp_m_liq * _w3 - cp_w_liq * (1 - _w3)) / (_w3 * (1 - _w3))


def cp_liq(x):
    w = x * Mm / Mpr(x)
    return cp_m_liq * w + cp_w_liq * (1 - w) + k_exc * w * (1 - w)


def HL(x):
    """Entalpía del líquido saturado, ec. (9.10) (kJ/kmol)."""
    return cp_liq(x) * (T_bub(x) - t0) * Mpr(x) + dHs(x)


def HG(y):
    """Entalpía del vapor saturado, ec. (9.11) (kJ/kmol)."""
    T = T_dew(y)
    return (y * (cp_m_vap * Mm * (T - t0) + lam_m * Mm)
            + (1 - y) * (cp_w_vap * Mw * (T - t0) + lam_w * Mw))


# =============================================================================
# 3. BALANCES DE MATERIA Y ENERGÍA
# =============================================================================
def molfrac(w):
    return (w / Mm) / (w / Mm + (1 - w) / Mw)


zF, xD, xW = molfrac(wF), molfrac(wD), molfrac(wW)
F = F_kg * wF / Mm + F_kg * (1 - wF) / Mw                 # kmol/h
D = F * (zF - xW) / (xD - xW)                             # ec. (9.75)-(9.76)
W = F - D
D_kg, W_kg = D * Mpr(xD), W * Mpr(xW)

# Temperatura de entrada de la alimentación (intercambio con el residuo)
tF = tF0 + W_kg * cpW_book * (T_bub(xW) - tW_out) / (F_kg * cpF_book)
HF = cpF_book * (tF - t0) * Mpr(zF) + dHs(zF)             # kJ/kmol
HD, HW = HL(xD), HL(xW)
HG1 = HG(xD)

# Reflujo mínimo: línea de unión que pasa por F
def _g(x):
    y = float(y_eq(x)); hl, hg = HL(x), HG(y)
    return (hg - hl) * (zF - x) - (HF - hl) * (y - x)

x_t = brentq(_g, 0.2, 0.7)
y_t = float(y_eq(x_t))
slope_t = (HG(y_t) - HL(x_t)) / (y_t - x_t)
Q_min = HL(x_t) + slope_t * (xD - x_t)                    # Q' mínimo (Δ_Dm)
Rm = (Q_min - HG1) / (HG1 - HD)                           # ec. (9.65)
R = R_FACTOR * Rm

Q1 = HG1 + R * (HG1 - HD)                                 # Q'  (Δ_D)
Qc = D * (Q1 - HD)                                        # kJ/h
Q2 = (F * HF - D * Q1) / W                                # Q'' (Δ_W)
Qb = W * (HW - Q2)                                        # kJ/h


# =============================================================================
# 4. ESCALONAMIENTO PONCHON-SAVARIT
# =============================================================================
def y_next(x, xdelta, Qdelta):
    """y del vapor que se cruza con el líquido x (línea de operación vía Δ)."""
    hl = HL(x)
    s = (Qdelta - hl) / (xdelta - x)
    f = lambda y: HG(y) - hl - s * (y - x)
    return brentq(f, x, 1.0)


def H_feed_line(x):
    """Recta Δ_D - F - Δ_W."""
    return Q2 + (Q1 - Q2) * (x - xW) / (xD - xW)


xs, ys, yn = [], [], []   # x_n, y_n (equilibrio) y y_{n+1} (operación)
usar_D = True
feed_stage = None
y = xD
while len(xs) < 60:
    x = float(x_eq(y))
    xs.append(x); ys.append(y)
    if x <= xW:
        break
    # ¿la línea de unión cruza la recta de alimentación? -> cambiar a Δ_W
    if usar_D:
        s_liq = HL(x) - H_feed_line(x)
        s_vap = HG(y) - H_feed_line(y)
        if s_liq * s_vap <= 0:
            usar_D = False
            feed_stage = len(xs)
    xd_, Qd_ = (xD, Q1) if usar_D else (xW, Q2)
    y = y_next(x, xd_, Qd_)
    yn.append(y)

N_etapas = len(xs)             # incluye el rehervidor
N_platos = N_etapas - 1


def x_ops(x_lo, x_hi, xdelta, Qdelta, n=200):
    xx = np.linspace(x_lo, x_hi, n)
    return xx, np.array([y_next(x, xdelta, Qdelta) for x in xx])


# =============================================================================
# 5. RESULTADOS EN CONSOLA
# =============================================================================
G1 = D * (R + 1); L0 = D * R
print("=" * 60)
print("EJEMPLO 9.8 - METANOL / AGUA (Ponchon-Savarit)")
print("=" * 60)
print(f"F = {F:.1f} kmol/h   zF = {zF:.3f}   xD = {xD:.3f}   xW = {xW:.5f}")
print(f"D = {D:.1f} kmol/h ({D_kg:.0f} kg/h)   W = {W:.1f} kmol/h ({W_kg:.0f} kg/h)")
print(f"tF (entrada a la torre) = {tF:.1f} °C")
print(f"HF = {HF:.0f}   HD = {HD:.0f}   HW = {HW:.0f} kJ/kmol")
print(f"Rmin = {Rm:.3f}   R = {R:.3f}")
print(f"Q' = {Q1:.0f}   Q'' = {Q2:.0f} kJ/kmol")
print(f"Qc = {Qc:,.0f} kJ/h = {Qc/3600:.0f} kW")
print(f"QB = {Qb:,.0f} kJ/h = {Qb/3600:.0f} kW")
print(f"G1 = {G1:.1f} kmol/h   L0 = {L0:.1f} kmol/h")
print(f"Etapas ideales (incl. rehervidor) = {N_etapas} -> {N_platos} platos teóricos")
print(f"Etapa óptima de alimentación = {feed_stage}")
print("=" * 60)

# =============================================================================
# 6. FIGURA 9.27  -  DIAGRAMA ENTALPÍA-CONCENTRACIÓN
# =============================================================================
fig1, ax = plt.subplots(figsize=(8, 10))
xx = np.linspace(0, 1, 400)
ax.plot(xx, HL(xx), "k-", lw=2.2)
ax.plot(xx, HG(xx), "k-", lw=2.2)
ax.text(0.15, HG(0.15) + 2500, r"$H_G$ vs. $y$", fontsize=10)
ax.text(0.50, HL(0.5) - 5000, r"$H_L$ vs. $x$", fontsize=10)

# Líneas de unión (equilibrio) de cada etapa
for xi, yi in zip(xs, ys):
    ax.plot([xi, yi], [HL(xi), HG(yi)], color="0.35", lw=0.8)

# Líneas de operación desde Δ_D y Δ_W (hasta la etapa de alimentación)
for i in range(len(xs) - 1):
    if feed_stage is not None and i + 1 <= feed_stage - 1:
        xd_, Qd_ = xD, Q1
    else:
        xd_, Qd_ = xW, Q2
    ax.plot([xd_, xs[i], yn[i]], [Qd_, HL(xs[i]), HG(yn[i])],
            color="0.5", lw=0.7)

# Recta de alimentación Δ_D - F - Δ_W
ax.plot([xW, xD], [Q2, Q1], "k-", lw=1.0)
# Tie-line de reflujo mínimo extendida hasta Δ_Dm
ax.plot([x_t, xD], [HL(x_t), Q_min], "k-", lw=1.0)
ax.plot([x_t, y_t], [HL(x_t), HG(y_t)], "k-", lw=1.3)

# Líneas verticales de composiciones
for xv in (xD, xW):
    ax.axvline(xv, color="0.6", lw=0.6, ls="--")

# Puntos y etiquetas
pts = {
    r"$\Delta_D$": (xD, Q1, (6, 4)),
    r"$\Delta_{Dm}$": (xD, Q_min, (6, -3)),
    r"$\Delta_W$": (xW, Q2, (6, -3)),
    "F": (zF, HF, (5, -14)),
    "D": (xD, HD, (6, 5)),
    "W": (xW, HW, (-14, 5)),
    r"$G_1$": (xD, HG1, (6, 4)),
}
for name, (px, py, off) in pts.items():
    ax.plot(px, py, "ko", ms=4)
    ax.annotate(name, (px, py), textcoords="offset points", xytext=off, fontsize=11)

ax.set_xlim(0, 1.0)
ax.set_ylim(-46000, 82000)
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.set_xlabel("x, y = fracción mol de metanol")
ax.set_ylabel("Entalpía, kJ/kmol")
ax.grid(True, color="0.8", lw=0.6)
ax.set_title("Figura 9.27  Diagrama de entalpía-concentración para el ejemplo 9.8")
fig1.tight_layout()
fig1.savefig("figura_9_27_entalpia_concentracion.png", dpi=200)

# =============================================================================
# 7. FIGURA 9.28  -  DIAGRAMA x-y CON ETAPAS
# =============================================================================
# Curvas de operación (casi rectas)
xi_start = xs[feed_stage - 1] if feed_stage else 0.3
xopD, yopD = x_ops(max(xs[min(len(xs) - 1, (feed_stage or 5))], 0.2) , xD - 1e-3, xD, Q1)
xopD = np.append(xopD, xD); yopD = np.append(yopD, xD)
xopW, yopW = x_ops(xW + 1e-5, 0.55, xW, Q2)
xopW = np.insert(xopW, 0, xW); yopW = np.insert(yopW, 0, xW)

# Trayectoria escalonada: (xD,xD) -> (x1,y1) -> (x1,y2) -> (x2,y2) ...
px, py = [xD], [xD]
for n in range(len(xs)):
    px.append(xs[n]); py.append(ys[n])
    if n < len(yn):
        px.append(xs[n]); py.append(yn[n])


def dibujar_base(a, lw=1.4):
    a.plot(xx, y_eq(xx), "k-", lw=lw + 0.6)
    a.plot([0, 1], [0, 1], "k-", lw=0.8, color="0.4")
    a.plot(xopD, yopD, "k-", lw=lw)
    a.plot(xopW, yopW, "k-", lw=lw)
    a.plot(px, py, "k-", lw=lw - 0.4)


fig2, ax2 = plt.subplots(figsize=(8, 8))
dibujar_base(ax2)
for xv, lbl in ((xD, r"$x_D$"), (xW, r"$x_W$")):
    ax2.annotate(lbl, (xv, xv), textcoords="offset points", xytext=(6, -12), fontsize=11)

# Números de etapa
xprev = xD
for n in range(len(xs)):
    xm = 0.5 * (xprev + xs[n])
    ax2.text(xm, ys[n] + 0.012, str(n + 1), fontsize=9, ha="center")
    xprev = xs[n]

ax2.set_xlim(0, 1.0); ax2.set_ylim(0, 1.0)
ax2.set_xticks(np.arange(0, 1.01, 0.1)); ax2.set_yticks(np.arange(0, 1.01, 0.1))
ax2.set_xlabel("x = fracción mol de metanol en el líquido")
ax2.set_ylabel("y = fracción mol de metanol en vapor")
ax2.grid(True, color="0.85", lw=0.6)
ax2.set_title("Figura 9.28  Diagrama xy para el ejemplo 9.8")

# Ampliación de la zona de bajas concentraciones (inserto)
axi = ax2.inset_axes([0.58, 0.28, 0.38, 0.38])
dibujar_base(axi, lw=1.2)
axi.set_xlim(0, 0.045); axi.set_ylim(0, 0.07)
axi.set_xticks([0, 0.04]); axi.set_yticks([0, 0.05])
axi.annotate(r"$x_W$", (xW, 0), textcoords="offset points", xytext=(-4, -14), fontsize=9)
xprev = xD
for n in range(len(xs)):
    if xs[n] < 0.045 and ys[n] < 0.07:
        axi.text(0.5 * (max(xprev, 0) + xs[n]) if xprev < 0.045 else xs[n] + 0.002,
                 ys[n] + 0.002, str(n + 1), fontsize=9)
    xprev = xs[n]
axi.grid(True, color="0.85", lw=0.5)
ax2.indicate_inset_zoom(axi, edgecolor="0.5")

fig2.tight_layout()
fig2.savefig("figura_9_28_diagrama_xy.png", dpi=200)

plt.show()
