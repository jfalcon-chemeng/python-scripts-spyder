"""Método Simplex de dos fases (con regla de Bland).

Resuelve problemas de programación lineal de la forma

    max / min   c · x
    sujeto a    A[i] · x  (<=, >=, =)  b[i]        para cada fila i
                x >= 0

Admite restricciones <=, >= y =, términos independientes negativos,
maximización y minimización, y detecta problemas infactibles, no acotados,
con restricciones redundantes y con múltiples óptimos.

Fase 1: se agregan variables artificiales y se maximiza  W = -(suma de artificiales).
        Si el óptimo de W es 0, existe una solución básica factible; si no, el
        problema es infactible.
Fase 2: se eliminan las artificiales y se optimiza la función objetivo original
        partiendo de la base encontrada en la Fase 1.
"""

from fractions import Fraction

import numpy as np
import pandas as pd

TOL = 1e-9          # tolerancia numérica general
TOL_FASE1 = 1e-7    # tolerancia para decidir si W = 0 al terminar la Fase 1
MAX_ITER = 10_000   # protección contra bucles inesperados

# ----------------------------------------------------------------------
# Lectura y conversión de datos
# ----------------------------------------------------------------------
TIPOS_VALIDOS = {
    "<=": "<=", "=<": "<=", "≤": "<=",
    ">=": ">=", "=>": ">=", "≥": ">=",
    "=": "=", "==": "=",
}


def convertir_a_float(valor_str):
    """Convierte '3', '0.5' o '-3/2' en float."""
    try:
        return float(Fraction(valor_str))
    except (ValueError, ZeroDivisionError):
        raise ValueError(
            f"No se pudo interpretar el número o fracción: '{valor_str}'"
        )


def parsear_vector(texto):
    """Convierte '[3, 1/2, 5]' en un arreglo 1D de NumPy."""
    texto = texto.replace("[", "").replace("]", "").strip()
    if not texto:
        raise ValueError("El vector no puede estar vacío.")
    texto = texto.replace(";", " ").replace(",", " ")
    return np.array([convertir_a_float(x) for x in texto.split()], dtype=float)


def parsear_matriz(texto):
    """Convierte '[2, 2; -4, -2]' (filas separadas por ';' o saltos de línea)."""
    texto = texto.replace("[", "").replace("]", "").strip()
    if not texto:
        raise ValueError("La matriz no puede estar vacía.")
    filas_str = texto.split(";") if ";" in texto else texto.split("\n")
    matriz = []
    for fila in filas_str:
        fila_limpia = fila.replace(",", " ").strip()
        if fila_limpia:
            matriz.append([convertir_a_float(x) for x in fila_limpia.split()])
    return np.array(matriz, dtype=float)


def parsear_tipos(texto, m):
    """Convierte '[<=, >=, =]' en ['<=', '>=', '=']. Vacío -> todas '<='."""
    texto = texto.replace("[", "").replace("]", "").strip()
    if not texto:
        return ["<="] * m
    tokens = texto.replace(";", " ").replace(",", " ").split()
    tipos = []
    for t in tokens:
        if t not in TIPOS_VALIDOS:
            raise ValueError(
                f"Tipo de restricción no válido: '{t}'. Use <=, >= o =."
            )
        tipos.append(TIPOS_VALIDOS[t])
    return tipos


def validar_dimensiones(c, A, b, tipos):
    """Verifica que las dimensiones de c, A, b y tipos sean compatibles."""
    if A.ndim != 2:
        raise ValueError("La matriz A debe ser bidimensional.")
    if c.ndim != 1 or A.shape[1] != len(c):
        raise ValueError(
            f"A tiene {A.shape[1]} columnas pero c tiene {len(c)} elementos."
        )
    if b.ndim != 1 or A.shape[0] != len(b):
        raise ValueError(
            f"A tiene {A.shape[0]} filas pero b tiene {len(b)} elementos."
        )
    if len(tipos) != len(b):
        raise ValueError(
            f"Se dieron {len(tipos)} tipos de restricción para {len(b)} filas."
        )


def solicitar_datos():
    """Pide el problema por consola y devuelve (c, A, b, tipos, objetivo, mostrar)."""
    print("=== PROGRAMACIÓN LINEAL: SIMPLEX DE DOS FASES ===\n")
    print("Formatos (acepta enteros, decimales y fracciones):")
    print("  - Vectores: [6, 1, 2]  o  [1/2, 3, -1/4]")
    print("  - Matrices: [2, 2, 1/2; -4, -2, -3/2]  (filas separadas por ';')")
    print("  - Tipos   : [<=, >=, =]  (Enter = todas '<=')\n")

    objetivo = input("¿Maximizar o minimizar? (max/min) [max]: ").strip().lower()
    objetivo = "min" if objetivo.startswith("min") else "max"

    c = parsear_vector(input("Coeficientes de la función objetivo (c): "))
    A = parsear_matriz(input("Matriz de restricciones (A): "))
    if A.ndim == 1:
        A = A.reshape(1, -1)
    tipos = parsear_tipos(
        input("Tipo de cada restricción [<=, >=, =] (Enter = todas <=): "),
        A.shape[0],
    )
    b = parsear_vector(input("Vector de términos independientes (b): "))

    validar_dimensiones(c, A, b, tipos)

    mostrar = input("\n¿Ver las tablas paso a paso? (s/n): ").strip().lower() == "s"
    return c, A, b, tipos, objetivo, mostrar


# ----------------------------------------------------------------------
# Preparación del problema
# ----------------------------------------------------------------------
def normalizar_problema(c, A, b, tipos, objetivo):
    """Deja b >= 0 (invirtiendo también el sentido de la desigualdad) y
    convierte el problema a maximización.

    Multiplicar una restricción por -1 invierte la desigualdad:
        a·x <= b  (b<0)   <=>   -a·x >= -b
    """
    A, b, tipos = A.astype(float).copy(), b.astype(float).copy(), list(tipos)
    avisos = []
    inverso = {"<=": ">=", ">=": "<=", "=": "="}
    for i in range(len(b)):
        if b[i] < 0:
            A[i, :] = -A[i, :]
            b[i] = -b[i]
            nuevo = inverso[tipos[i]]
            avisos.append(
                f"Fila {i + 1}: b negativo. Se multiplicó por -1 y el sentido "
                f"pasó de '{tipos[i]}' a '{nuevo}'."
            )
            tipos[i] = nuevo
    c_max = c.astype(float) if objetivo == "max" else -c.astype(float)
    return c_max, A, b, tipos, avisos


def construir_tabla(c_max, A, b, tipos):
    """Arma la tabla inicial con holguras (<=), excesos (>=) y artificiales (>=, =).

    Columnas: [ x1..xn | variables de holgura/exceso | artificiales | b ]
    """
    m, n = A.shape
    filas_holg = [i for i, t in enumerate(tipos) if t != "="]
    filas_art = [i for i, t in enumerate(tipos) if t != "<="]
    n_h, n_a = len(filas_holg), len(filas_art)

    T = np.zeros((m + 1, n + n_h + n_a + 1))
    T[:m, :n] = A
    T[:m, -1] = b

    base = []
    for k, i in enumerate(filas_holg):
        T[i, n + k] = 1.0 if tipos[i] == "<=" else -1.0
    for k, i in enumerate(filas_art):
        T[i, n + n_h + k] = 1.0
    for i in range(m):
        if tipos[i] == "<=":
            base.append(n + filas_holg.index(i))
        else:
            base.append(n + n_h + filas_art.index(i))

    nombres = (
        [f"x{j + 1}" for j in range(n)]
        + [f"s{i + 1}" for i in filas_holg]
        + [f"a{i + 1}" for i in filas_art]
    )
    return T, base, nombres, n, n_h, n_a


# ----------------------------------------------------------------------
# Utilidades de tabla
# ----------------------------------------------------------------------
def imprimir_tabla(T, base, nombres, titulo, etiqueta_z):
    columnas = nombres + ["LHS (b)"]
    filas = [nombres[j] for j in base] + [etiqueta_z]
    df = pd.DataFrame(T, columns=columnas, index=filas)
    df_limpio = df.round(4) + 0.0  # elimina signos negativos residuales (-0.0000)
    print("\n" + "=" * 60)
    print(f" {titulo}")
    print("=" * 60)
    print(df_limpio.to_string())
    print("=" * 60)


def pivotear(T, fila, col):
    """Operación de Gauss-Jordan: deja 1 en (fila, col) y 0 en el resto de la columna."""
    T[fila, :] /= T[fila, col]
    for i in range(T.shape[0]):
        if i != fila:
            T[i, :] -= T[i, col] * T[fila, :]


def iterar(T, base, nombres, columnas_permitidas, fase, mostrar):
    """Itera Simplex (maximización, regla de Bland) hasta óptimo o no acotamiento.

    Devuelve ('optimo' | 'no_acotado', número_de_iteraciones).
    """
    m = T.shape[0] - 1
    etiqueta_z = "W" if fase == 1 else "Z"
    iteracion = 0
    while True:
        if iteracion > MAX_ITER:
            raise RuntimeError("Se excedió el número máximo de iteraciones.")

        fila_z = T[-1, :-1]
        candidatos = [j for j in columnas_permitidas if fila_z[j] < -TOL]
        if not candidatos:
            return "optimo", iteracion

        col = min(candidatos)  # Bland: menor índice

        razones = np.full(m, np.inf)
        for i in range(m):
            if T[i, col] > TOL:
                razones[i] = T[i, -1] / T[i, col]
        min_razon = razones.min()
        if np.isinf(min_razon):
            return "no_acotado", iteracion

        empatadas = np.where(np.abs(razones - min_razon) < TOL)[0]
        if len(empatadas) > 1 and mostrar:
            print(
                f"\n--> [Degeneración] Empate en la razón mínima ({min_razon:.4f}) "
                f"en las filas {empatadas + 1}. Regla de Bland aplicada."
            )
        fila = min(empatadas, key=lambda i: base[i])  # Bland en la saliente

        if mostrar:
            print(
                f"\n  Fase {fase}: entra {nombres[col]}, sale {nombres[base[fila]]}"
            )
        base[fila] = col
        pivotear(T, fila, col)
        iteracion += 1
        if mostrar:
            imprimir_tabla(
                T, base, nombres, f"FASE {fase} - ITERACIÓN {iteracion}", etiqueta_z
            )


# ----------------------------------------------------------------------
# Método de dos fases
# ----------------------------------------------------------------------
def simplex_dos_fases(c, A, b, tipos=None, objetivo="max", mostrar_pasos=False):
    """Resuelve el problema y devuelve un diccionario con:

        estado     : 'optimo' | 'infactible' | 'no_acotado'
        x          : valores de las variables de decisión
        holguras   : holgura / exceso de cada restricción (0 si es '=')
        z          : valor óptimo de la función objetivo original
        avisos     : lista de mensajes informativos
        iter_fase1, iter_fase2 : número de iteraciones de cada fase
    """
    c, A, b = np.asarray(c, float), np.asarray(A, float), np.asarray(b, float)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    m, n = A.shape
    tipos = ["<="] * m if tipos is None else list(tipos)
    validar_dimensiones(c, A, b, tipos)

    for t in tipos:
        if t not in ("<=", ">=", "="):
            raise ValueError(f"Tipo de restricción no válido: '{t}'. Use <=, >= o =.")

    objetivo = objetivo.lower()
    if objetivo not in ("max", "min"):
        raise ValueError("objetivo debe ser 'max' o 'min'.")

    c_max, A, b, tipos, avisos = normalizar_problema(c, A, b, tipos, objetivo)
    T, base, nombres, n, n_h, n_a = construir_tabla(c_max, A, b, tipos)
    resultado = dict(
        estado=None, x=None, holguras=None, z=None, avisos=avisos,
        iter_fase1=0, iter_fase2=0, tipos=tipos,
    )
    col_art_ini = n + n_h

    # ---------------- FASE 1 ----------------
    if n_a > 0:
        T[-1, :] = 0.0
        T[-1, col_art_ini:col_art_ini + n_a] = 1.0
        for i in range(m):
            if base[i] >= col_art_ini:
                T[-1, :] -= T[i, :]
        if mostrar_pasos:
            print("\n######## FASE 1: búsqueda de una solución básica factible ########")
            imprimir_tabla(T, base, nombres, "FASE 1 - ITERACIÓN 0", "W")

        _, resultado["iter_fase1"] = iterar(
            T, base, nombres, range(col_art_ini), 1, mostrar_pasos
        )
        if T[-1, -1] < -TOL_FASE1:
            resultado["estado"] = "infactible"
            avisos.append(
                f"Fase 1 terminó con W = {T[-1, -1]:.6g} < 0: las restricciones "
                "son incompatibles."
            )
            return resultado

        # Sacar de la base las artificiales que quedaron en nivel cero.
        filas_borrar = []
        for i in range(m):
            if base[i] >= col_art_ini:
                cols = [j for j in range(col_art_ini) if abs(T[i, j]) > TOL]
                if cols:
                    base[i] = cols[0]
                    pivotear(T, i, cols[0])
                else:
                    filas_borrar.append(i)
        if filas_borrar:
            avisos.append(
                "Restricción(es) redundante(s) detectada(s) en la fila(s) "
                f"{[i + 1 for i in filas_borrar]}; se eliminaron."
            )
            T = np.delete(T, filas_borrar, axis=0)
            base = [bj for k, bj in enumerate(base) if k not in filas_borrar]

        # Eliminar columnas artificiales.
        T = np.delete(T, range(col_art_ini, col_art_ini + n_a), axis=1)
        nombres = nombres[:col_art_ini]

    # ---------------- FASE 2 ----------------
    T[-1, :] = 0.0
    T[-1, :n] = -c_max
    for i, bj in enumerate(base):
        if abs(T[-1, bj]) > 0:
            T[-1, :] -= T[-1, bj] * T[i, :]
    if mostrar_pasos:
        print("\n######## FASE 2: optimización de la función objetivo ########")
        imprimir_tabla(T, base, nombres, "FASE 2 - ITERACIÓN 0", "Z")

    estado, resultado["iter_fase2"] = iterar(
        T, base, nombres, range(len(nombres)), 2, mostrar_pasos
    )
    if estado == "no_acotado":
        resultado["estado"] = "no_acotado"
        return resultado

    # ---------------- Solución ----------------
    sol = np.zeros(len(nombres))
    for i, bj in enumerate(base):
        sol[bj] = T[i, -1]
    x = sol[:n]

    holg = np.zeros(len(tipos))
    for i, t in enumerate(tipos):
        lhs = A[i] @ x
        holg[i] = b[i] - lhs if t == "<=" else (lhs - b[i] if t == ">=" else 0.0)

    no_basicas = [j for j in range(len(nombres)) if j not in base]
    alternativas = [nombres[j] for j in no_basicas if abs(T[-1, j]) < TOL]
    if alternativas:
        avisos.append(
            "Posibles óptimos múltiples: la variable no básica "
            f"{', '.join(alternativas)} tiene costo reducido 0."
        )

    resultado.update(
        estado="optimo", x=x, holguras=holg, z=float(np.dot(c, x))
    )
    return resultado


# ----------------------------------------------------------------------
# Presentación
# ----------------------------------------------------------------------
def imprimir_resultado(res, objetivo):
    for aviso in res["avisos"]:
        print(f"  [Aviso] {aviso}")

    if res["estado"] == "infactible":
        print("\n[Resultado] El problema es INFACTIBLE (no existe región factible).")
        return
    if res["estado"] == "no_acotado":
        print("\n[Resultado] El problema es NO ACOTADO (el objetivo puede mejorar sin límite).")
        return

    print("\n¡Solución óptima encontrada!")
    print("\n" + "=" * 55)
    print(" RESUMEN DE LA SOLUCIÓN ÓPTIMA")
    print("=" * 55)
    for i, val in enumerate(res["x"]):
        print(f"  x{i + 1} = {val + 0.0:.4f}")
    print("-" * 55)
    for i, (val, t) in enumerate(zip(res["holguras"], res["tipos"])):
        etiqueta = {"<=": "holgura", ">=": "exceso", "=": "igualdad"}[t]
        print(f"  Restricción {i + 1} ({t}): {etiqueta} = {val + 0.0:.4f}")
    print("-" * 55)
    nombre = "máximo" if objetivo == "max" else "mínimo"
    print(f"  Valor {nombre} Z = {res['z'] + 0.0:.4f}")
    print(
        f"  Iteraciones: Fase 1 = {res['iter_fase1']}, Fase 2 = {res['iter_fase2']}"
    )
    print("=" * 55)


if __name__ == "__main__":
    try:
        c, A, b, tipos, objetivo, mostrar = solicitar_datos()
        resultado = simplex_dos_fases(c, A, b, tipos, objetivo, mostrar)
        imprimir_resultado(resultado, objetivo)
    except ValueError as err:
        print(f"\n[Error de entrada] {err}")