"""Estimación de constantes de Antoine por contribución de grupos.

Referencia: K. Tochigi, M. Yamagishi, S. Ando, H. Matsuda, K. Kurihara,
"Prediction of Antoine constants using a group contribution method",
Fluid Phase Equilibria 297 (2010) 200-204.

Ecuación:   log10(P [mmHg]) = AntA - AntB / (t [°C] + AntC)

    AntB = B0 + sum(Ni * Bi)                      (Ec. 2)
    AntC = C0 + sum(Ni * Ci)                      (Ec. 3)
    AntA = log10(760) + AntB / (tb + AntC)        (Ec. 4, con Tb experimental)
    AntA = A0 + sum(Ni * Ai)                      (Ec. 5, sin Tb; poco precisa)

Cada grupo se almacena como (Ai, Bi, Ci), en el orden de la Tabla 1.
"""

from __future__ import annotations

import math
import re

P_NORMAL_MMHG = 760.0
MMHG_TO_KPA = 0.133322368

# Valores ilegibles/incompletos en el PDF disponible. Revisar contra el artículo.
#   None -> el valor no se pudo leer: el grupo se rechaza al usarlo.
UNREADABLE = None

# Grupos cuyo parámetro Ci aparece cortado en el PDF (p. ej. "-53." en vez de
# "-53.x"). Se usa el punto medio (.5) y se avisa al usuario cuando se emplean.
TRUNCATED_C = {
    (1, "Naf1"): "-53.x",
    (2, "S"): "-14.x",
    (3, "O=CH"): "-28.x",
    (4, "Naf1"): "-59.x",
    (5, "NCO"): "-96.x",
}

CLASSES = {
    1: {
        "name": "Hidrocarburos saturados, insaturados y aromáticos",
        "const": (6.756, 720.9, 252.7),
        "groups": {
            "CH3": (-0.005, 78.3, -4.8),
            "CH2": (0.026, 69.3, -5.5),
            "CH": (0.025, 61.6, -4.8),
            "C": (0.022, 41.8, -2.9),
            "CH2=": (-0.007, 69.2, -3.7),
            "CH=": (0.035, 80.8, -5.8),
            "C=": (0.050, 61.7, -4.9),
            "=C=": (0.059, 28.0, -6.3),
            "CH#": (0.038, 86.0, -2.3),
            "C#": (0.032, 89.5, -7.7),
            "CH2(Cyc)": (0.015, 87.7, -5.4),
            "CH(Cyc)": (0.007, 59.5, -4.0),
            "C(Cyc)": (-0.015, 7.2, 1.1),
            "CH=(Cyc)": (0.029, 83.3, -4.9),
            "C=(Cyc)": (0.048, 79.9, -7.7),
            "Ph": (0.138, 503.6, -32.5),
            "o-Ph": (0.173, 544.9, -32.9),
            "m-Ph": (0.186, 549.1, -33.6),
            "p-Ph": (0.175, 559.0, -32.3),
            "Naf1": (0.242, 928.9, -53.5),
            "Naf2": (0.259, 975.6, -53.5),
            "H": (0.015, 37.6, 1.9),
        },
    },
    2: {
        "name": "Alcoholes, éteres y compuestos con azufre",
        "const": (6.754, 815.5, 259.6),
        "groups": {
            "CH3": (0.087, 39.4, -9.8),
            "CH2": (0.010, 62.6, -4.4),
            "CH": (-0.088, 62.0, 3.3),
            "C": (-0.262, 31.3, 14.4),
            "CH2=": (0.123, -13.9, -6.1),
            "CH=": (-0.019, 96.9, -5.0),
            "C=": (0.005, 88.1, 2.8),
            "CH#": (0.054, 62.8, 7.4),
            "C#": (0.117, 101.6, -18.6),
            "CH2(Cyc)": (0.030, 71.4, -5.9),
            "CH(Cyc)": (-0.014, 72.6, -0.5),
            "C(Cyc)": (-0.123, 50.9, 4.0),
            "CH=(Cyc)": (0.030, 44.1, -5.0),
            "C=(Cyc)": (0.022, 152.0, 3.3),
            "Ph": (0.215, 448.9, -38.4),
            "o-Ph": (0.068, 436.5, -25.4),
            "m-Ph": (0.075, 489.8, -31.9),
            "p-Ph": (0.211, 474.4, -37.5),
            "Bz": (0.203, 585.0, -37.5),
            "Naf1": (0.187, 850.6, -52.6),
            "Naf2": (0.155, 863.9, -51.6),
            "OH": (0.450, 338.1, -44.9),
            "2OH": (0.434, 293.2, -42.5),
            "3OH": (0.502, 286.1, -44.8),
            "OH(Ph)": (0.310, 306.1, -38.1),
            "O": (0.060, 111.9, -8.8),
            "O(Cyc)": (0.068, 102.7, -10.0),
            "O(Ph)": (-0.027, 186.7, -5.6),
            "SH": (0.093, 257.1, -23.3),
            "S": (-0.022, 230.3, -14.5),
            "S(Cyc)": (0.044, 228.1, -18.9),
            "SS": (0.101, 434.0, -29.6),
        },
    },
    3: {
        "name": "Aldehídos, cetonas, ácidos carboxílicos y ésteres",
        "const": (7.017, 821.8, 259.5),
        "groups": {
            "CH3": (-0.103, 111.4, -2.7),
            "CH2": (0.027, 52.2, -5.3),
            "CH": (0.159, -48.9, -7.3),
            "C": (0.326, -187.8, -14.2),
            "CH2=": (-0.143, 48.6, 0.1),
            "CH=": (0.063, 60.0, -7.9),
            "C=": (0.216, 47.4, -10.0),
            "CH2(Cyc)": (0.022, 65.0, -3.5),
            "CH(Cyc)": (-0.001, 102.0, -9.5),
            "CH=(Cyc)": (-0.012, -55.9, 1.1),
            "C=(Cyc)": (0.294, -122.4, 3.0),
            "Ph": (0.052, 519.5, -35.0),
            "o-Ph": (0.153, 270.5, -26.0),
            "m-Ph": (0.096, 538.8, -38.3),
            "p-Ph": (0.165, 492.5, -33.8),
            "Bz": (-0.237, 442.1, -35.3),
            "Naf1": (0.726, 773.5, -107.3),
            "Naf2": (0.735, 809.8, -102.0),
            "H(C=O)": (-0.138, -33.0, 1.0),
            "O=CH": (-0.005, 263.8, -28.5),
            "C=O": (0.144, 182.7, -28.7),
            "C=O(Cyc)": (-0.197, 305.2, -36.0),
            "C=O(Ph)": (-0.016, 196.7, -15.6),
            "COOH": (0.309, 541.2, -61.3),
            "COOH(Ph)": (0.325, 563.8, -70.7),
            "COOCO": (0.223, 363.0, -44.8),
            "COOCO(Cyc)": (0.068, 920.6, -71.2),
            "COO": (0.224, 246.0, -30.5),
            "COO(Cyc)": (0.004, 628.5, -51.4),
            "COO(Ph)": (0.190, 202.8, -28.4),
        },
    },
    4: {
        "name": "Aminas, nitrilos y nitrocompuestos",
        "const": (6.896, 784.9, 248.4),
        "groups": {
            "CH3": (-0.047, 57.9, 3.2),
            "CH2": (0.012, 67.4, -5.4),
            "CH": (0.106, 58.9, -8.1),
            "C": (-0.011, -103.0, -16.6),
            "CH2=": (-0.095, 0.3, 3.2),
            "CH=": (0.065, 84.9, -2.3),
            "C=": (0.059, -44.6, -11.0),
            "CH#": (-0.003, -71.9, -3.3),
            "C#": (-0.003, -71.9, -3.3),
            "CH2(Cyc)": (-0.023, 61.6, -4.3),
            "CH(Cyc)": (-0.050, 44.2, -4.1),
            "C(Cyc)": (0.219, 151.1, -1.7),
            "CH=(Cyc)": (-0.014, 80.0, -8.2),
            "C=(Cyc)": (0.148, 143.0, -15.5),
            "Ph": (0.079, 524.0, -29.8),
            "o-Ph": (0.183, 598.3, -41.7),
            "m-Ph": (0.415, 605.1, -53.7),
            "p-Ph": (0.159, 599.4, -41.5),
            "Bz": (0.138, 618.5, -33.9),
            "Naf1": (0.107, 1018.6, -59.5),
            "Naf2": (0.106, 1035.9, -60.2),
            "CN": (0.151, 412.6, -30.8),
            "CN(Ph)": (-0.037, 292.3, -7.6),
            "NH2": (0.183, 225.1, -19.0),
            "NH": (0.127, 138.6, -22.7),
            "NH(Cyc)": (0.198, 209.2, -20.4),
            "N": (0.214, 102.5, -23.7),
            "N(Cyc)": (0.187, 178.2, -13.6),
            "NO2": (0.130, 371.0, -33.6),
            "NO2(Ph)": (0.130, 345.8, -25.2),
        },
    },
    5: {
        "name": "Compuestos con grupos complejos",
        "const": (6.300, 1190.8, 187.6),
        "groups": {
            "CH3": (0.262, -51.8, 36.1),
            "CH2": (0.016, 43.3, -3.5),
            "CH": (-0.214, 115.0, -43.9),
            "C": (-0.729, 75.4, -78.6),
            "CH2=": (0.085, 5.8, 11.2),
            "CH=": (0.641, -27.2, -11.5),
            "C=": (-0.556, 33.0, 22.7),
            "CH2(Cyc)": (-0.015, 41.2, -1.8),
            "CH(Cyc)": (0.004, 81.3, 10.4),
            "CH=(Cyc)": (0.128, 59.1, -8.8),
            "C=(Cyc)": (0.043, 19.7, -2.9),
            "Ph": (0.312, 234.0, 14.5),
            "o-Ph": (0.278, 367.3, -37.2),
            "m-Ph": (0.413, 362.7, -53.9),
            "p-Ph": (0.341, 599.7, -55.3),
            "H(N)": (0.828, -10.8, -4.8),
            "H(C=O)": (0.357, -57.2, 31.8),
            "OH": (0.555, 165.7, 0.4),
            "2OH": (0.608, 88.7, 5.4),
            "3OH": (0.517, 75.2, 29.1),
            "PhOH": (0.402, 12.8, 12.8),
            "O": (0.087, 83.1, -17.9),
            "O(Cyc)": (0.392, 42.8, 12.6),
            "O(Ph)": (0.111, 121.9, -18.4),
            "O=CH": (0.238, 147.2, 22.5),
            "C=O": (0.241, 251.1, -31.5),
            "C=O(Ph)": (-0.056, 343.4, -21.0),
            "COOH": (0.667, 332.8, -29.2),
            "COOH(Ph)": (0.535, 157.8, -41.8),
            "COO": (0.146, 212.8, -28.0),
            "COO(Ph)": (-0.078, 251.9, -13.0),
            "CN": (0.633, 327.6, -13.5),
            "NH2": (0.499, 170.5, -2.5),
            "NH": (0.273, 153.1, -39.0),
            "NH(Cyc)": (0.345, -58.2, 5.2),
            "N": (-0.245, 170.3, -54.2),
            "NO2(Ph)": (0.340, 256.7, 9.4),
            "NHCO": (0.348, 576.3, -70.5),
            "NHCO(Cyc)": (1.034, 521.4, -11.0),
            "NCO": (-0.041, 469.9, -96.5),
            "NCO(Cyc)": (0.441, 436.1, -31.2),
        },
    },
    6: {
        "name": "Compuestos halogenados",
        "const": (7.066, 714.8, 238.9),
        "groups": {
            "CH3": (-0.133, 52.5, 2.6),
            "CH2": (0.020, 86.3, -6.0),
            "CH": (0.173, 116.0, -12.3),
            "C": (0.193, 85.4, -13.1),
            "CH2=": (-0.163, 19.7, 4.7),
            "CH=": (0.019, 98.2, -5.9),
            "C=": (0.157, 130.6, -12.2),
            "CH#": (-0.135, 48.1, -4.2),
            "C#": (-0.135, 48.1, -4.2),
            "CH2(Cyc)": (-0.017, 106.3, -4.8),
            "CH(Cyc)": (-0.001, 68.1, -1.6),
            "C(Cyc)": (0.035, 34.6, -3.4),
            "CH(Cyc)=": (-0.111, 128.9, 7.7),
            "C(Cyc)=": (0.126, 156.8, -10.9),
            "Ph": (0.062, 598.9, -25.4),
            "o-Ph": (0.128, 594.6, -37.0),
            "m-Ph": (0.181, 652.8, -32.7),
            "p-Ph": (0.162, 642.1, -33.3),
            "Bz": (0.160, 796.9, -36.5),
            "Naf1": (-0.032, 959.9, -54.9),
            "Naf2": (0.000, 997.6, -46.1),
            "CF3": (-0.117, 16.7, 2.1),
            "CHF2": (-0.056, 101.9, -4.2),
            "CH2F": (-0.043, 134.6, -4.8),
            "CCl3": (-0.050, 415.9, -18.0),
            "CHCl2": (-0.015, 388.8, -14.4),
            "CH2Cl": (-0.062, 261.1, -10.2),
            "CF2": (0.013, 84.5, -4.2),
            "CHF": (0.003, 103.6, -10.8),
            "CCl2": (0.000, 324.2, -24.8),
            "CHCl": (0.032, 235.5, -14.1),
            "CF": (0.145, 142.8, -11.2),
            "CF2Cl": (-0.151, 75.6, -3.5),
            "CFCl2": (0.006, 293.6, -8.2),
            "CFCl": UNREADABLE,  # celda ilegible ("X") en el PDF
            "CF2(Cyc)": (-0.033, 59.7, -1.9),
            "CHF(Cyc)": (-0.012, 97.0, -8.3),
            "CF(Cyc)": (0.110, 90.5, -8.4),
            "CHFCl": (-0.158, 189.8, -9.0),
            "OH": (0.356, 400.8, -28.8),
            "2OH": (0.251, 311.5, -20.9),
            "3OH": (0.627, 366.9, -35.1),
            "PhOH": (0.013, 260.5, -4.5),
            "HalOH": (0.424, 326.2, -32.1),
            "O": (0.119, 133.4, -10.1),
            "O(Cyc)": (0.102, 162.5, -10.7),
            "O(Ph)": (0.147, 181.6, -9.9),
            "O(Hal)": (0.088, 74.6, -9.3),
            "O(Hal-Cyc)": (0.096, 79.0, 0.5),
            "O=CH": (0.111, 229.7, -4.7),
            "C=O": (-0.200, 150.0, -5.2),
            "C=O(Ph)": (0.172, 231.4, -11.7),
            "C=O(Hal)": (0.092, 152.3, -18.7),
            "COOH": (0.462, 709.6, -57.8),
            "COOH(Ph)": (0.336, 570.2, -51.6),
            "COOH(Hal)": (0.306, 526.1, -41.9),
            "COOCO": (0.309, 282.6, -40.2),
            "COO": (0.339, 352.4, -25.7),
            "COO(Hal)": (0.293, 301.6, -25.7),
            "CN": (0.101, 98.4, -19.6),
            "NH2": (0.032, 230.3, -21.4),
            "NH": (-0.156, 115.6, -38.4),
            "NH(Cyc)": (-0.064, -12.0, -15.8),
            "N": (0.235, 137.7, -18.3),
            "N(Cyc)": (0.035, 37.3, -12.2),
            "S(Cyc)": (0.005, 71.6, -0.8),
            "NO2": (-0.070, 123.3, -9.9),
            "NO2(Ph)": (0.042, 333.1, -23.5),
            "F": (-0.131, -64.8, 8.1),
            "Cl": (-0.122, 98.0, -0.6),
            "Br": (-0.062, 214.6, -6.8),
            "I": (-0.099, 345.8, -9.8),
            "H": (-0.119, -62.0, 6.1),
        },
    },
}


# --------------------------------------------------------------------------
# Lógica de cálculo
# --------------------------------------------------------------------------
def parse_groups(text: str, class_id: int):
    """Convierte 'CH3:2 CH2:4 OH' en ({grupo: n}, [errores]).

    Acepta separadores espacio, coma o punto y coma. Si se omite ':n', n = 1.
    La búsqueda de nombres no distingue mayúsculas/minúsculas.
    """
    groups_db = CLASSES[class_id]["groups"]
    lookup = {name.lower(): name for name in groups_db}
    counts: dict[str, int] = {}
    errors: list[str] = []

    for token in filter(None, re.split(r"[,\s;]+", text.strip())):
        name, sep, num = token.rpartition(":")
        if not sep:  # sin ':' -> todo el token es el nombre
            name, num = token, "1"
        canonical = lookup.get(name.lower())
        if canonical is None:
            errors.append(f"Grupo '{name}' no existe en la clase {class_id}.")
            continue
        try:
            n = int(num)
            if n <= 0:
                raise ValueError
        except ValueError:
            errors.append(f"Cantidad inválida en '{token}'.")
            continue
        counts[canonical] = counts.get(canonical, 0) + n
    return counts, errors


def estimate_antoine(class_id: int, counts: dict[str, int], tb_c=None):
    """Devuelve (AntA, AntB, AntC, método_A, advertencias)."""
    cls = CLASSES[class_id]
    A0, B0, C0 = cls["const"]
    sum_a = sum_b = sum_c = 0.0
    warnings: list[str] = []

    for group, n in counts.items():
        params = cls["groups"][group]
        if params is None:
            raise ValueError(
                f"El parámetro de '{group}' (clase {class_id}) no está "
                "disponible en la tabla; complételo desde el artículo."
            )
        a_i, b_i, c_i = params
        sum_a += n * a_i
        sum_b += n * b_i
        sum_c += n * c_i
        if (class_id, group) in TRUNCATED_C:
            warnings.append(
                f"Ci de '{group}' aparece cortado en el PDF "
                f"({TRUNCATED_C[(class_id, group)]}); se usó {c_i}."
            )

    ant_b = B0 + sum_b  # Ec. (2)
    ant_c = C0 + sum_c  # Ec. (3)

    if tb_c is not None:
        denom = tb_c + ant_c
        if denom <= 0:
            raise ValueError(
                f"Tb + AntC = {denom:.2f} <= 0: combinación de Tb y grupos "
                "físicamente inconsistente."
            )
        ant_a = math.log10(P_NORMAL_MMHG) + ant_b / denom  # Ec. (4)
        method = f"Ec. 4, asistido por Tb = {tb_c:.2f} °C"
    else:
        ant_a = A0 + sum_a  # Ec. (5)
        method = "Ec. 5, solo grupos (precisión baja, ~27 % de desviación)"
    return ant_a, ant_b, ant_c, method, warnings


def boiling_point(a: float, b: float, c: float):
    """Tb [°C] a 760 mmHg implícita en las constantes (None si no existe)."""
    delta = a - math.log10(P_NORMAL_MMHG)
    return b / delta - c if delta > 0 else None


def vapor_pressure(a: float, b: float, c: float, t_c: float) -> float:
    """Presión de vapor [mmHg] a t [°C]."""
    if t_c + c <= 0:
        raise ValueError("t + AntC <= 0: temperatura fuera de rango.")
    return 10 ** (a - b / (t_c + c))


# --------------------------------------------------------------------------
# Interfaz de consola
# --------------------------------------------------------------------------
def ask_float(prompt: str):
    try:
        return float(input(prompt).replace(",", "."))
    except ValueError:
        return None


def ask_temperature(prompt: str):
    """Pide una temperatura y la devuelve en °C (None si se omite/inválida)."""
    value = ask_float(prompt)
    if value is None:
        return None
    unit = input("  ¿Unidad? [C/K] (Enter = C): ").strip().lower()
    t_c = value - 273.15 if unit == "k" else value
    if t_c <= -273.15:
        print("  Temperatura por debajo del cero absoluto.")
        return None
    return t_c


def print_groups(class_id: int):
    names = list(CLASSES[class_id]["groups"])
    print(f"\n--- Grupos disponibles (Clase {class_id}) ---")
    for i in range(0, len(names), 4):
        print("  ".join(f"{g:<14}" for g in names[i:i + 4]))
    print("-" * 62)


def main():
    print("=" * 65)
    print("ESTIMACIÓN DE CONSTANTES DE ANTOINE (Tochigi et al., 2010)")
    print("=" * 65)

    print("\nSeleccione la clase del compuesto:")
    for key, cls in CLASSES.items():
        print(f"  [{key}] {cls['name']}")
    try:
        class_id = int(input("\nNúmero de clase (1-6): "))
        if class_id not in CLASSES:
            raise ValueError
    except ValueError:
        print("Clase inválida.")
        return

    print_groups(class_id)
    print("Ingrese los grupos como NOMBRE:CANTIDAD separados por espacio.")
    print("Ejemplo (acetona, clase 3):  CH3:2 C=O:1")

    counts: dict[str, int] = {}
    while not counts:
        counts, errors = parse_groups(input("\nGrupos: "), class_id)
        for err in errors:
            print(f"  ! {err}")
        if not counts:
            print("  No se reconoció ningún grupo válido. Intente de nuevo.")

    print("\n¿Dispone de la temperatura normal de ebullición (Tb)?")
    print("  [1] Sí (AntA por Ec. 4, recomendado)")
    print("  [2] No (AntA por Ec. 5, poca precisión)")
    tb_c = None
    if input("Opción (1/2): ").strip() == "1":
        tb_c = ask_temperature("  Tb: ")
        if tb_c is None:
            print("  Tb no válida: se estimará AntA sin Tb.")

    try:
        a, b, c, method, warnings = estimate_antoine(class_id, counts, tb_c)
    except ValueError as exc:
        print(f"\nError: {exc}")
        return

    print("\n" + "=" * 62)
    print("RESULTADOS  [log10(P/mmHg) = A - B / (t/°C + C)]")
    print("=" * 62)
    print(f"  Grupos : {', '.join(f'{g} x{n}' for g, n in counts.items())}")
    print(f"  AntA   = {a:.5f}   ({method})")
    print(f"  AntB   = {b:.4f}")
    print(f"  AntC   = {c:.4f}")
    print("-" * 62)

    if tb_c is not None:
        print(f"  Tb experimental: {tb_c:.2f} °C ({tb_c + 273.15:.2f} K)")
    else:
        tb_est = boiling_point(a, b, c)
        if tb_est is None:
            print("  Tb estimada: no existe (AntA <= log10(760)).")
        else:
            print(f"  Tb estimada: {tb_est:.2f} °C ({tb_est + 273.15:.2f} K)")
    for w in warnings:
        print(f"  ! {w}")

    t_c = ask_temperature("\nTemperatura para evaluar Psat (Enter para omitir): ")
    if t_c is not None:
        try:
            p = vapor_pressure(a, b, c, t_c)
            print(f"  Psat({t_c:.2f} °C) = {p:.4g} mmHg = {p * MMHG_TO_KPA:.4g} kPa")
        except ValueError as exc:
            print(f"  Error: {exc}")
    print("=" * 62)


if __name__ == "__main__":
    main()
