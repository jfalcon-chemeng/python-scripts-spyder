import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# =============================================================================
# 1. DATOS EXPERIMENTALES (Tabla E7.1)
# =============================================================================
# Corrida 1
t_run1_y1 = np.array([0, 22, 46, 70, 94, 118, 142, 166, 190], dtype=float)
y1_run1 = np.array([0.40, 0.99, 1.95, 2.52, 3.09, 4.06, 4.48, 4.25, 4.36], dtype=float)

t_run1_y2 = np.array([0, 10, 22, 34, 46, 58, 70, 82, 94, 106, 118, 130, 142, 154, 166, 178, 190], dtype=float)
y2_run1 = np.array([0, 0, 0.0089, 0.0732, 0.1446, 0.523, 0.6854, 1.2566, 1.6118, 1.8243, 2.217, 2.2758, 2.8096, 2.6846, 2.8738, 2.8345, 2.8828], dtype=float)

# Corrida 2
t_run2_y1 = np.array([0, 10, 22, 34, 46, 58, 70, 82, 94, 106, 118, 130, 142, 154, 166, 178, 190], dtype=float)
y1_run2 = np.array([0.18, 0.12, 0.48, 1.46, 1.56, 1.73, 1.99, 2.62, 2.88, 3.43, 3.37, 3.92, 3.96, 3.58, 3.58, 3.34, 3.47], dtype=float)

t_run2_y2 = np.array([0, 10, 22, 34, 46, 58, 70, 82, 94, 106, 118, 130, 142, 154, 166, 178, 190], dtype=float)
y2_run2 = np.array([0, 0, 0.0089, 0.0642, 0.2266, 0.4373, 0.6943, 1.2459, 1.4315, 2.0402, 1.9278, 2.1848, 2.4204, 2.4615, 2.283, 2.7078, 2.6542], dtype=float)

# Agrupando observaciones por variable dependiente:
# t_exp[0] e y_exp[0] -> Variable 1 (Concentración celular, y1)
# t_exp[1] e y_exp[1] -> Variable 2 (Concentración de penicilina, y2)
t_exp = [
    np.concatenate([t_run1_y1, t_run2_y1]),
    np.concatenate([t_run1_y2, t_run2_y2])
]
y_exp = [
    np.concatenate([y1_run1, y1_run2]),
    np.concatenate([y2_run1, y2_run2])
]

# Condiciones Iniciales
x0 = 0.0
y0 = [0.29, 0.0]

# =============================================================================
# 2. CÁLCULO DE PESOS INICIALES A PARTIR DE LAS VARIANZAS EXPERIMENTALES
# =============================================================================
def compute_experimental_weights(t_list, y_list):
    """
    Calcula las varianzas del error experimental a partir de mediciones repetidas
    y retorna los pesos de escala iniciales de forma automatizada.
    """
    variances = []
    
    for t_arr, y_arr in zip(t_list, y_list):
        unique_times = np.unique(t_arr)
        sum_sq_diff = 0.0
        num_groups = 0
        
        for t_val in unique_times:
            # Seleccionar las réplicas en el mismo tiempo t
            y_group = y_arr[t_arr == t_val]
            if len(y_group) > 1:
                mean_y = np.mean(y_group)
                sum_sq_diff += np.sum((y_group - mean_y) ** 2)
            num_groups += 1
            
        # Grados de libertad = Puntos totales - Número de grupos de tiempo
        degrees_of_freedom = len(y_arr) - num_groups
        var_j = sum_sq_diff / degrees_of_freedom
        variances.append(var_j)
        
    variances = np.array(variances)
    
    # Factor s0_sq automático mediante la varianza agrupada del sistema
    s0_sq = (variances[0] * variances[1]) / np.mean(variances)
    weights = s0_sq / variances
    
    return weights, variances

# =============================================================================
# 3. MODELO DE EDOs Y SIMULACIÓN
# =============================================================================
def model_ode(t, y, b):
    """Sistema de EDOs: dy1/dt = b1*y1*(1 - y1/b2), dy2/dt = b3*y1 - b4*y2"""
    y1, y2 = y
    dy1 = b[0] * y1 * (1.0 - y1 / b[1])
    dy2 = b[2] * y1 - b[3] * y2
    return [dy1, dy2]

def simulate_model(b, t_eval_list):
    """Resuelve el sistema de EDOs e interpola predicciones en los tiempos t_exp."""
    t_max = max(np.max(t_eval_list[0]), np.max(t_eval_list[1]))
    
    sol = solve_ivp(
        fun=lambda t, y: model_ode(t, y, b),
        t_span=(x0, t_max),
        y0=y0,
        method='RK23',
        dense_output=True,
        rtol=1e-6, atol=1e-8
    )
    
    y_pred = []
    for var_idx in range(2):
        y_val = sol.sol(t_eval_list[var_idx])[var_idx]
        y_pred.append(y_val)
        
    return y_pred

# =============================================================================
# 4. ALGORITMO DE REGRESIÓN NO LINEAL DE MARQUARDT
# =============================================================================
def calc_weighted_ss(y_e, y_p, weights):
    """Calcula la suma ponderada de residuos al cuadrado (Phi)."""
    ss = 0.0
    for v in range(len(y_e)):
        ss += weights[v] * np.sum((y_e[v] - y_p[v]) ** 2)
    return ss

def calculate_jacobian(b, t_exp, y_pred_base, db_factor=1e-4):
    """Calcula la matriz Jacobiana por diferencias finitas hacia adelante."""
    n_params = len(b)
    n_obs_total = sum(len(y) for y in y_exp)
    J = np.zeros((n_obs_total, n_params))
    
    for j in range(n_params):
        b_step = b.copy()
        delta = max(abs(b[j]) * db_factor, 1e-8)
        b_step[j] += delta
        
        y_pred_step = simulate_model(b_step, t_exp)
        
        row_idx = 0
        for v in range(len(y_exp)):
            diff = (y_pred_step[v] - y_pred_base[v]) / delta
            n_obs = len(diff)
            J[row_idx:row_idx + n_obs, j] = diff
            row_idx += n_obs
            
    return J

def run_marquardt_fit(b_init, max_outer_iter=5, max_inner_iter=20):
    b = np.array(b_init, dtype=float)
    
    # Cálculo dinámico de pesos iniciales según varianzas de mediciones repetidas
    weights, experimental_vars = compute_experimental_weights(t_exp, y_exp)
    
    print("=== INICIANDO REGRESIÓN DE MARQUARDT ===")
    print(f"Varianzas experimentales: s1^2 = {experimental_vars[0]:.6f}, s2^2 = {experimental_vars[1]:.6f}")
    print(f"Pesos iniciales automáticos: w1 = {weights[0]:.4e}, w2 = {weights[1]:.4e}")
    
    for outer_iter in range(1, max_outer_iter + 1):
        print(f"\n--- Iteración de Pesos #{outer_iter} ---")
        print(f"Pesos actuales: w1 = {weights[0]:.4e}, w2 = {weights[1]:.4e}")
        
        lambda_val = 1000.0
        
        for inner_iter in range(1, max_inner_iter + 1):
            y_pred = simulate_model(b, t_exp)
            ss_current = calc_weighted_ss(y_exp, y_pred, weights)
            
            # Jacobiano y vectores ponderados
            J = calculate_jacobian(b, t_exp, y_pred)
            
            res_list = []
            weight_list = []
            for v in range(len(y_exp)):
                res_list.append(y_exp[v] - y_pred[v])
                weight_list.append(np.full_like(y_exp[v], np.sqrt(weights[v])))
            
            r_vec = np.concatenate(res_list)
            W_sqrt = np.diag(np.concatenate(weight_list))
            
            Jw = W_sqrt @ J
            rw = W_sqrt @ r_vec
            
            JTJ = Jw.T @ Jw
            JTr = Jw.T @ rw
            
            # Corrección de Marquardt (JTJ + lambda * I)
            A = JTJ + lambda_val * np.eye(len(b))
            
            try:
                db = np.linalg.solve(A, JTr)
            except np.linalg.LinAlgError:
                break
                
            b_new = b + db
            y_pred_new = simulate_model(b_new, t_exp)
            ss_new = calc_weighted_ss(y_exp, y_pred_new, weights)
            
            if ss_new < ss_current:
                b = b_new
                lambda_val /= 4.0
                print(f"Inner Iter {inner_iter:2d} | SS: {ss_new:.5f} | Lambda: {lambda_val:.4e} | b: {np.round(b, 5)}")
                if np.max(np.abs(db / (b + 1e-12))) < 1e-4:
                    break
            else:
                lambda_val *= 4.0
                
        # ---------------------------------------------------------------------
        # ACTUALIZACIÓN AUTOMÁTICA DE PESOS
        # ---------------------------------------------------------------------
        var_v = []
        for v in range(len(y_exp)):
            df_v = len(y_exp[v]) - 2  # Grados de libertad: n_j - k/v
            var_v.append(np.sum((y_exp[v] - y_pred[v])**2) / df_v)
            
        var_v = np.array(var_v)
        # Re-escalado dinámico según las nuevas varianzas obtenidas del modelo
        s0_sq = (var_v[0] * var_v[1]) / np.mean(var_v)
        weights = s0_sq / var_v

    return b, weights

# =============================================================================
# 5. EJECUCIÓN Y GRAFICADO
# =============================================================================
b_initial = [0.1, 4.0, 0.02, 0.02]

b_opt, weights_opt = run_marquardt_fit(b_initial)

print("\n" + "="*50)
print(" RESULTADOS FINALES DE LOS PARÁMETROS:")
print("="*50)
param_names = [
    "b1 (Tasa crec. celular)",
    "b2 (Capacidad de carga)",
    "b3 (Tasa prod. penicilina)",
    "b4 (Tasa decaimiento)"
]
for name, val in zip(param_names, b_opt):
    print(f"{name:30s}: {val:10.4f}")

# Gráficas
t_fine = np.linspace(0, 200, 200)
sol_fine = solve_ivp(lambda t, y: model_ode(t, y, b_opt), (0, 200), y0, t_eval=t_fine)

fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Células (y1)
axs[0].plot(t_exp[0], y_exp[0], 'o', label='Datos exp.', color='tab:blue')
axs[0].plot(sol_fine.t, sol_fine.y[0], '-', label='Modelo ajustado', color='tab:blue')
axs[0].set_xlabel('Tiempo (horas)')
axs[0].set_ylabel('Conc. Celular (% peso seco)')
axs[0].set_title('Ajuste de Crecimiento Celular (y1)')
axs[0].grid(True)
axs[0].legend()

# Penicilina (y2)
axs[1].plot(t_exp[1], y_exp[1], 's', label='Datos exp.', color='tab:orange')
axs[1].plot(sol_fine.t, sol_fine.y[1], '-', label='Modelo ajustado', color='tab:orange')
axs[1].set_xlabel('Tiempo (horas)')
axs[1].set_ylabel('Conc. Penicilina (unidades/mL)')
axs[1].set_title('Ajuste de Producción de Penicilina (y2)')
axs[1].grid(True)
axs[1].legend()

plt.tight_layout()
plt.show()