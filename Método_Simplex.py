from fractions import Fraction
import numpy as np
import pandas as pd


def convertir_a_float(valor_str):
    """
    Convierte una cadena que representa un número entero, decimal o fracción (ej. '1/2', '-3/2')
    a un valor tipo float.
    """
    try:
        return float(Fraction(valor_str))
    except ValueError:
        raise ValueError(
            f"No se pudo interpretar el número o fracción: '{valor_str}'"
        )


def parsear_vector(texto):
    """
    Convierte una cadena en formato tipo vector (ej. '[3, 1/2, 5]')
    en un arreglo de floats en NumPy de 1D.
    """
    texto = texto.replace("[", "").replace("]", "").strip()
    if not texto:
        raise ValueError("El vector no puede estar vacío.")

    # Reemplazar comas, punto y coma por espacios
    texto = texto.replace(";", " ").replace(",", " ")
    valores = [convertir_a_float(x) for x in texto.split()]
    return np.array(valores, dtype=float)


def parsear_matriz(texto):
    """
    Convierte una cadena en formato matricial (ej. '[2, 2, 1/2; -4, -2, -3/2; 1, 2, 1/2]')
    en un arreglo 2D de NumPy admitiendo fracciones.
    """
    texto = texto.replace("[", "").replace("]", "").strip()
    if not texto:
        raise ValueError("La matriz no puede estar vacía.")

    if ";" in texto:
        filas_str = texto.split(";")
    else:
        filas_str = texto.split("\n")

    matriz = []
    for fila in filas_str:
        fila_limpia = fila.replace(",", " ").strip()
        if fila_limpia:
            elementos = [convertir_a_float(x) for x in fila_limpia.split()]
            matriz.append(elementos)

    return np.array(matriz, dtype=float)


def solicitar_datos():
    """Solicita los datos en formato vectorial/matricial al usuario."""
    print("=== RESOLUCIÓN DE PROGRAMACIÓN LINEAL (MÉTODO SIMPLEX) ===\n")
    print("Formatos permitidos para ingreso (acepta enteros, decimales y fracciones):")
    print("  - Vectores: [6, 1, 2] o [1/2, 3, -1/4]")
    print(
        "  - Matrices: [2, 2, 1/2; -4, -2, -3/2; 1, 2, 1/2] (filas separadas por"
        " ';')\n"
    )

    # Función Objetivo
    str_c = input("Ingrese los coeficientes de la Función Objetivo (c): ")
    c = parsear_vector(str_c)

    # Matriz A
    str_A = input("Ingrese la matriz de restricciones (A): ")
    A = parsear_matriz(str_A)

    # Vector b
    str_b = input("Ingrese el vector de términos independientes (b): ")
    b = parsear_vector(str_b)

    # Validaciones de dimensiones
    if A.ndim == 1:
        A = A.reshape(1, -1)

    if A.shape[1] != len(c):
        raise ValueError(
            f"Error de dimensión: A tiene {A.shape[1]} columnas pero c tiene"
            f" {len(c)} elementos."
        )

    if A.shape[0] != len(b):
        raise ValueError(
            f"Error de dimensión: A tiene {A.shape[0]} filas pero b tiene"
            f" {len(b)} elementos."
        )

    # Ajuste para lados derechos negativos (multiplicar fila por -1)
    for i in range(len(b)):
        if b[i] < 0:
            print(
                f"  [Aviso] Fila {i+1}: 'b' negativo detectado. Se invierte el"
                " signo de la restricción."
            )
            A[i, :] = -A[i, :]
            b[i] = -b[i]

    mostrar = (
        input(
            "\n¿Desea ver las tablas Simplex paso a paso en cada iteración?"
            " (s/n): "
        )
        .strip()
        .lower()
    )
    mostrar_pasos = mostrar == "s"

    return c, A, b, mostrar_pasos


def imprimir_tabla(tabla, vars_dec, vars_holgura, vars_basicas, iteracion):
    """Muestra la tabla Simplex formateada utilizando Pandas."""
    columnas = (
        [f"x{i+1}" for i in range(vars_dec)]
        + [f"s{i+1}" for i in range(vars_holgura)]
        + ["LHS (b)"]
    )

    filas_nombres = []
    for var_idx in vars_basicas:
        if var_idx < vars_dec:
            filas_nombres.append(f"x{var_idx + 1}")
        else:
            filas_nombres.append(f"s{var_idx - vars_dec + 1}")

    filas_nombres.append("Z")

    df = pd.DataFrame(tabla, columns=columnas, index=filas_nombres)

    print("\n" + "=" * 55)
    print(f" TABLA SIMPLEX - ITERACIÓN {iteracion}")
    print("=" * 55)
    print(df.round(4).to_string())
    print("=" * 55)


def metodo_simplex(c, A, b, mostrar_pasos=True):
    """
    Resuelve el problema Simplex aplicando la Regla de Bland ante la degeneración.
    """
    m, n = A.shape  # m: número de restricciones, n: número de variables de decisión

    # Estructura de la Tabla Simplex:
    # [ A  | I_m | b ]
    # [ -c |  0  | 0 ]
    tabla = np.zeros((m + 1, n + m + 1))
    tabla[:m, :n] = A
    tabla[:m, n : n + m] = np.eye(m)
    tabla[:m, -1] = b
    tabla[-1, :n] = -c

    # Variables básicas iniciales (s1, s2, ..., sm)
    vars_basicas = list(range(n, n + m))

    iteracion = 0
    if mostrar_pasos:
        imprimir_tabla(tabla, n, m, vars_basicas, iteracion)

    while True:
        fila_z = tabla[-1, :-1]

        # Criterio de optimidad (para maximización)
        if np.all(fila_z >= -1e-9):
            print("\n¡Solución óptima encontrada!")
            break

        # 1. Variable entrante (Regla de Bland: se elige la de menor índice entre los negativos)
        candidatos_entrada = np.where(fila_z < -1e-9)[0]
        col_pivote = candidatos_entrada[0]

        # 2. Variable saliente (Prueba de Razón Mínima)
        columna = tabla[:m, col_pivote]
        rhs = tabla[:m, -1]

        razones = []
        for i in range(m):
            if columna[i] > 1e-9:
                razones.append(rhs[i] / columna[i])
            else:
                razones.append(np.inf)

        min_razon = np.min(razones)

        if min_razon == np.inf:
            print("\n[Error] El problema no tiene solución acotada.")
            return None, None, None

        # Regla de Bland para romper empates por degeneración
        filas_candidatas = np.where(np.abs(np.array(razones) - min_razon) < 1e-9)[
            0
        ]

        if len(filas_candidatas) > 1:
            if mostrar_pasos:
                print(
                    f"\n--> [Aviso de Degeneración]: Empate en razón mínima"
                    f" ({min_razon:.4f}) en filas {filas_candidatas + 1}."
                )
                print(
                    "    Aplicando Regla de Bland para evitar ciclaje..."
                )
            fila_pivote = min(
                filas_candidatas, key=lambda idx: vars_basicas[idx]
            )
        else:
            fila_pivote = filas_candidatas[0]

        # Actualización de la base
        vars_basicas[fila_pivote] = col_pivote

        # 3. Operaciones de Pivoteo (Gauss-Jordan)
        elemento_pivote = tabla[fila_pivote, col_pivote]
        tabla[fila_pivote, :] /= elemento_pivote

        for i in range(m + 1):
            if i != fila_pivote:
                factor = tabla[i, col_pivote]
                tabla[i, :] -= factor * tabla[fila_pivote, :]

        iteracion += 1
        if mostrar_pasos:
            imprimir_tabla(tabla, n, m, vars_basicas, iteracion)

    # Extracción de la solución
    solucion = np.zeros(n + m)
    for i in range(m):
        solucion[vars_basicas[i]] = tabla[i, -1]

    x_sol = solucion[:n]
    s_sol = solucion[n:]
    val_optimo = tabla[-1, -1]

    return x_sol, s_sol, val_optimo


if __name__ == "__main__":
    c, A, b, mostrar_pasos = solicitar_datos()
    x, s, z = metodo_simplex(c, A, b, mostrar_pasos=mostrar_pasos)

    if x is not None:
        print("\n" + "=" * 55)
        print(" RESUMEN DE LA SOLUCIÓN ÓPTIMA")
        print("=" * 55)
        for i, val in enumerate(x):
            print(f"  x{i+1} = {val:.4f}")
        for i, val in enumerate(s):
            print(f"  s{i+1} = {val:.4f} (Holgura)")
        print("-" * 55)
        print(f"  Valor óptimo Z = {z:.4f}")
        print("=" * 55)