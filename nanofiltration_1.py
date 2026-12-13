import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar, root
import matplotlib.pyplot as plt

# =============================================================================
# 1. CONSTANTES FÍSICAS Y DE PARÁMETROS (Tabla 1)
# =============================================================================
R = 8.31446          # J / (mol·K)
T = 298.15           # K (25 °C)
F = 96485.3          # C / mol

# Propiedades iónicas: [Na+, Cl-, SO4^2-]
D_inf = np.array([1.334e-9, 2.033e-9, 1.065e-9])  # m²/s
r_ion = np.array([0.1832, 0.1202, 0.2294]) * 1e-9  # m
z_i = np.array([1.0, -1.0, -2.0])                  # Valencias

# =============================================================================
# 2. PARÁMETROS DE LA MEMBRANA (FilmTec NF-45 - Ajuste fino Fig. 5b)
# =============================================================================
# Parámetros de la Tabla 2 (superficie cilíndrica, SIN efecto estérico en la partición)
r_p = 0.47e-9              # Radio de poro (m)  [Tabla 2, cilíndrico]
lambda_over_E = 2.45e-6    # Espesor / contenido de agua (m) [Tabla 2, cilíndrico]
# Comprobación con Darcy (Ec. 3): L_P = r_p²/(8 μ λ/E) -> 12.67e-9 m/s/kPa con μ = 0.89e-3 Pa·s
# CARGA FIJA: el valor 105.05 de la Tabla 2 corresponde a NaCl 1 mol/m³ (r_p=0.51, φ=33.33 mV, flat).
# Con Gouy-Chapman la carga volumétrica CRECE con la concentración de la alimentación. Para la
# alimentación de las Figs. 5-6 (5 mol/m³ NaCl + Na2SO4) la Tabla 3 implica |C_X| ≈ 804 mol/m³
# (K_Na = 53.6 -> C_X = K_Na·C_Na - ...). Se usa ese valor.
X_d = -804.0               # Carga fija de la membrana (mol/m³)
USE_STERIC_PARTITION = False   # False -> Ec. (9) (Tabla 2); True -> Ec. (15) (requiere Tabla 4)

# Factores hidrodinámicos y estéricos
eta = r_ion / r_p
K_steric = (1.0 - eta)**2 if USE_STERIC_PARTITION else np.ones(3)
alpha_i = (2 - (1 - eta)**2) * (1 - 0.054*eta - 0.988*eta**2 + 0.441*eta**3)
b_i = 1.0 / (1 - 2.3*eta + 1.154*eta**2 + 0.224*eta**3)

# =============================================================================
# 3. FUNCIONES AUXILIARES ROBUSTAS
# =============================================================================
def solve_donnan_potential(eval_func, default_bracket=[-15.0, 15.0]):
    """
    Resuelve el potencial de Donnan expandiendo el intervalo si los extremos
    tienen el mismo signo, evitando el ValueError de brentq.
    """
    a, b = default_bracket
    fa, fb = eval_func(a), eval_func(b)
    
    # Expandir bracket si no hay cambio de signo
    factor = 2.0
    for _ in range(10):
        if fa * fb < 0:
            break
        a *= factor
        b *= factor
        fa, fb = eval_func(a), eval_func(b)
        
    if fa * fb >= 0:
        # Fallback a optimización directa si el bracket falla
        sol = root_scalar(eval_func, x0=0.0, method='newton')
        return sol.root
        
    sol = root_scalar(eval_func, bracket=[a, b], method='brentq')
    return sol.root

# =============================================================================
# 4. SIMULACIÓN POR PUNTO DE FLUJO
# =============================================================================
def simulate_point(J_v, C_bulk):
    # 1. Donnan en la entrada (x = 0)
    def donnan_feed(u):
        return np.sum(z_i * K_steric * C_bulk * np.exp(-z_i * u)) + X_d

    u_B = solve_donnan_potential(donnan_feed)
    C_p_0 = K_steric * C_bulk * np.exp(-z_i * u_B)

    # 2. Sistema EDO adimensional (x = z / lambda)
    def odes(x, C_p, C_P_guess):
        C_p_safe = np.maximum(C_p, 1e-12)
        J_i = J_v * C_P_guess
        
        num = np.sum((b_i * z_i / D_inf) * (alpha_i * C_p_safe * J_v - J_i))
        den = np.maximum(np.sum(z_i**2 * C_p_safe), 1e-12)
        dPsi_dx = (R * T / F) * lambda_over_E * num / den
        
        dC_dx = lambda_over_E * (b_i / D_inf) * (alpha_i * C_p_safe * J_v - J_i) - \
                z_i * C_p_safe * (F / (R * T)) * dPsi_dx
        return dC_dx

    # 3. Disparo para concentraciones del permeado
    def residuals(C_P_independent):
        # Asegurar valores positivos razonables
        C_Cl_P = max(C_P_independent[0], 1e-10)
        C_SO4_P = max(C_P_independent[1], 1e-10)
        
        C_Na_P = C_Cl_P + 2.0 * C_SO4_P
        C_P_full = np.array([C_Na_P, C_Cl_P, C_SO4_P])
        
        sol = solve_ivp(
            fun=lambda x, y: odes(x, y, C_P_full),
            t_span=(0, 1),
            y0=C_p_0,
            method='Radau',
            rtol=1e-6,
            atol=1e-9
        )
        
        C_p_1 = np.maximum(sol.y[:, -1], 1e-12)
        
        # Donnan en la salida (x = 1) de forma segura
        def donnan_perm(u):
            return np.sum(z_i * (C_p_1 / (K_steric * np.exp(-z_i * u))))

        u_P = solve_donnan_potential(donnan_perm)
        
        C_P_calc = C_p_1 / (K_steric * np.exp(-z_i * u_P))
        return [C_P_calc[1] - C_Cl_P, C_P_calc[2] - C_SO4_P]

    # Estimación inicial según el nivel de flujo
    init_guess = [C_bulk[1] * 1.3, C_bulk[2] * 0.05] if J_v < 4e-6 else [C_bulk[1] * 0.6, C_bulk[2] * 0.02]
    sol_root = root(residuals, init_guess, method='hybr')
    
    C_Cl_P = max(sol_root.x[0], 1e-6)
    C_SO4_P = max(sol_root.x[1], 1e-6)
    C_Na_P = C_Cl_P + 2.0 * C_SO4_P
    C_P_final = np.array([C_Na_P, C_Cl_P, C_SO4_P])
    
    return (1.0 - C_P_final / C_bulk) * 100.0

# =============================================================================
# 5. SIMULACIÓN Y GRÁFICA
# =============================================================================
C_NaCl_bulk = 5.0
ratio_SO4_Cl = 2.5   # cambiar a 1.0 para la Fig. 5

C_Cl_B = C_NaCl_bulk
C_SO4_B = C_NaCl_bulk * ratio_SO4_Cl
C_Na_B = C_Cl_B + 2.0 * C_SO4_B  
C_bulk = np.array([C_Na_B, C_Cl_B, C_SO4_B])

Jv_range = np.concatenate([
    np.linspace(0.0e-6, 1.0e-6, 10),
    np.linspace(1.2e-6, 16.0e-6, 25)
])

rejections = {"Na": [], "Cl": [], "SO4": []}

for J_v in Jv_range:
    res = simulate_point(J_v, C_bulk)
    rejections["Na"].append(res[0])
    rejections["Cl"].append(res[1])
    rejections["SO4"].append(res[2])

# Graficar
plt.figure(figsize=(8, 6))
plt.plot(Jv_range * 1e6, rejections["SO4"], 'b--', linewidth=1.2, label=r'$SO_4^{2-}$')
plt.plot(Jv_range * 1e6, rejections["Na"], 'g--', linewidth=1.2, label=r'$Na^+$')
plt.plot(Jv_range * 1e6, rejections["Cl"], 'r--', linewidth=1.2, label=r'$Cl^-$')

plt.axhline(0, color='black', linestyle='-.', linewidth=0.8)
plt.axvline(5.0, color='gray', linestyle=':', linewidth=0.8)

plt.ylim(-150, 100)
plt.xlim(0, 16)
plt.title(r'Ion Rejection vs. Solution Flux (FilmTec NF-45, $[SO_4^{2-}]/[Cl^-] = 2.5$)', fontsize=11)
plt.xlabel(r'Solution Flux, $J_V \times 10^6$ ($m^3/m^2 \cdot s$)', fontsize=11)
plt.ylabel(r'Ion Rejection, $R_i$ (%)', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(fontsize=10, loc='lower right')
plt.tight_layout()
plt.show()