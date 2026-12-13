import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

def calcular_d2_d3(n):
    if n < 2:
        raise ValueError("El tamaño de subgrupo 'n' debe ser mayor o igual a 2.")
    
    # Fórmula integral para el valor esperado del rango (d2)
    def integrando_d2(x):
        return 1 - (1 - norm.cdf(x))**n - (norm.cdf(x))**n
    
    d2, _ = quad(integrando_d2, -np.inf, np.inf)
    
    # Fórmula integral para el segundo momento del rango E(R^2)
    def integrando_momento2(x):
        # Integral interna sobre y > x
        def interna(y):
            return 1 - (norm.cdf(y))**n - (1 - norm.cdf(x))**n + (norm.cdf(y) - norm.cdf(x))**n
        val, _ = quad(interna, x, np.inf)
        return val
    
    e_r2, _ = quad(integrando_momento2, -np.inf, np.inf)
    
    # Varianza = E(R^2) - [E(R)]^2 -> d3 es la raíz cuadrada
    varianza = 2 * e_r2 - d2**2
    d3 = np.sqrt(varianza)
    
    return round(d2, 4), round(d3, 4)

# Ejemplo de uso para un n dado
n = 22
d2, d3 = calcular_d2_d3(n)
print(f"Para n = {n} -> d2: {d2}, d3: {d3}")

"""%runfile 'C:/Users/usuario/Documents/Python Scripts/d2_and_d3_SPC.py' --wdir
Para n = 22 -> d2: 3.8194, d3: 0.7199
"""