"""Validación del programa UNIFAC_Method.py con datos experimentales de ELV.

Para cada punto experimental isobárico (x, P) se calcula con UNIFAC:
  * la temperatura de burbuja  T_calc  (ley de Raoult modificada, vapor ideal)
  * la composición del vapor   y_calc
  * (solo binarios con y medido) los coeficientes de actividad, comparando
    gamma_UNIFAC(x, T_exp) con gamma_exp = y P / (x Psat(T_exp)).

Uso:   python UNIFAC_Validation.py            (todos los conjuntos)
       python UNIFAC_Validation.py etoh_h2o_32 (uno solo)
       python UNIFAC_Validation.py --detail    (tabla punto por punto)

FUENTES DE LOS DATOS
  [G12] D. Gao, H. Zhang, P. Lücking, H. Sun, J. Si, D. Zhu, H. Chen, J. Shi,
        J. Thermodyn. 2012, 641251 (acceso abierto, CC BY). Tablas 2, 3 y 5.
        P = 101.325 kPa. Sus y1 de los binarios NO son medidas directas: se
        calcularon a partir de T-p-x-HE por un método indirecto.
  [G18] M. A. Guevara et al., TECCIENCIA 13(24), 17-26, 2018 (acceso abierto),
        Tabla 1 (datos de Voutsas et al., 2011) y Tabla 3 (Antoine).
        Etanol-agua a 13.15, 19.71 y 32.86 kPa, con x, y y T medidos.
"""

from __future__ import annotations

import math
import sys

import UNIFAC_Method as U

# --------------------------------------------------------------------------
# Componentes (subgrupos UNIFAC)
# --------------------------------------------------------------------------
GROUPS = {
    "metanol": {"CH3OH": 1},
    "agua": {"H2O": 1},
    "etanol": {"CH3": 1, "CH2": 1, "OH": 1},
    "ácido acético": {"CH3": 1, "COOH": 1},
}

# Antoine: ("log10K", A, B, C) -> log10 P[kPa] = A - B / (T[K] + C)
#          ("lnC",    A, B, C) -> ln   P[kPa] = A - B / (T[°C] + C)
ANTOINE = {
    # [G12] Tabla 2
    ("metanol", "G12"): ("log10K", 7.19736, 1574.99, -34.29),
    ("agua", "G12"): ("log10K", 7.07404, 1657.46, -46.13),
    ("ácido acético", "G12"): ("log10K", 6.42452, 1479.02, -56.34),
    # [G18] Tabla 3
    ("etanol", "G18"): ("lnC", 16.8958, 3795.170, 230.918),
    ("agua", "G18"): ("lnC", 16.3872, 3885.700, 230.17),
}


def psat_kpa(comp: str, src: str, T: float) -> float:
    form, a, b, c = ANTOINE[(comp, src)]
    if form == "log10K":
        return 10 ** (a - b / (T + c))
    return math.exp(a - b / ((T - 273.15) + c))


# --------------------------------------------------------------------------
# Datos experimentales
# --------------------------------------------------------------------------
# Binarios: filas (x1, T[K], y1).  Ternarios: (x1, x2, x3, T, y1, y2, y3).
MEOH_H2O = [  # [G12] Tabla 3, 101.325 kPa (se omiten los puros)
    (0.0484, 366.00, 0.2704), (0.0539, 365.05, 0.3009),
    (0.0607, 364.40, 0.3213), (0.0696, 363.50, 0.3492),
    (0.0806, 362.25, 0.3866), (0.0911, 361.35, 0.4126),
    (0.1056, 360.05, 0.4492), (0.1197, 359.05, 0.4762),
    (0.1354, 358.60, 0.4885), (0.1436, 358.00, 0.5047),
    (0.1586, 356.95, 0.5323), (0.1815, 355.55, 0.5677),
    (0.2092, 354.35, 0.5969), (0.2202, 354.10, 0.6031),
    (0.2380, 353.25, 0.6237), (0.2648, 352.05, 0.6519),
    (0.2918, 351.35, 0.6681), (0.3166, 350.30, 0.6923),
    (0.3442, 349.05, 0.7197), (0.4015, 347.95, 0.7431),
    (0.4282, 347.90, 0.7443), (0.4644, 347.20, 0.7613),
    (0.5240, 346.20, 0.7860), (0.6091, 344.80, 0.8231),
    (0.6899, 343.31, 0.8633), (0.8213, 341.20, 0.9221),
]

H2O_ACOH = [  # [G12] Tabla 3, x1 = agua, 101.325 kPa
    (0.0665, 387.22, 0.1140), (0.0749, 387.00, 0.1288),
    (0.0855, 386.48, 0.1603), (0.0995, 385.86, 0.1938),
    (0.1507, 384.16, 0.2802), (0.1722, 383.44, 0.3155),
    (0.1926, 382.99, 0.3375), (0.2168, 382.39, 0.3676),
    (0.2502, 381.53, 0.4101), (0.2936, 380.94, 0.4407),
    (0.3303, 380.20, 0.4815), (0.3756, 379.40, 0.5253),
    (0.4465, 378.27, 0.5890), (0.4946, 377.61, 0.6274),
    (0.5615, 376.80, 0.6777), (0.6036, 376.24, 0.7137),
    (0.6517, 375.59, 0.7546), (0.7067, 375.11, 0.7849),
    (0.7507, 374.71, 0.8173), (0.8008, 374.31, 0.8501),
    (0.8723, 373.80, 0.9011), (0.9116, 373.54, 0.9315),
    (0.9546, 373.24, 0.9630),
]

# [G18] Tabla 1: etanol (1) + agua (2); filas (x1, T[K], y1)
ETOH_H2O_13 = [
    (0.117, 313.71, 0.461), (0.241, 310.70, 0.567), (0.383, 309.53, 0.632),
    (0.492, 308.82, 0.668), (0.590, 308.36, 0.714), (0.656, 308.10, 0.737),
    (0.771, 307.70, 0.812), (0.840, 307.54, 0.855), (0.864, 307.56, 0.874),
    (0.897, 307.51, 0.904), (0.908, 307.46, 0.910), (0.911, 307.50, 0.914),
    (0.934, 307.48, 0.934), (0.947, 307.45, 0.947), (0.971, 307.44, 0.969),
]
ETOH_H2O_19 = [  # se omite (0.805, 316.26, 0.828): T incoherente en la tabla
    (0.076, 323.53, 0.407), (0.141, 320.52, 0.510), (0.260, 318.05, 0.592),
    (0.390, 317.04, 0.632), (0.499, 316.35, 0.679), (0.599, 315.90, 0.706),
    (0.688, 315.55, 0.760), (0.799, 315.29, 0.826), (0.841, 315.19, 0.854),
    (0.883, 315.15, 0.888), (0.913, 315.16, 0.915), (0.931, 315.13, 0.932),
    (0.945, 315.13, 0.945), (0.960, 315.14, 0.957), (0.964, 315.14, 0.964),
]
ETOH_H2O_32 = [
    (0.063, 335.16, 0.356), (0.104, 332.54, 0.463), (0.150, 330.96, 0.494),
    (0.248, 329.26, 0.556), (0.454, 326.77, 0.662), (0.581, 326.10, 0.696),
    (0.657, 325.89, 0.732), (0.760, 325.67, 0.792), (0.839, 325.53, 0.850),
    (0.854, 325.51, 0.868), (0.913, 325.46, 0.913), (0.931, 325.43, 0.931),
    (0.932, 325.42, 0.934), (0.965, 325.45, 0.963),
]

# [G12] Tabla 5: metanol (1) + agua (2) + ácido acético (3), 101.325 kPa
TERN = [
    (0.7919, 0.2080, 0.0001, 341.08, 0.9108, 0.0870, 0.0022),
    (0.7502, 0.1967, 0.0531, 342.79, 0.9024, 0.0882, 0.0094),
    (0.6923, 0.1816, 0.1261, 344.60, 0.8886, 0.0872, 0.0242),
    (0.6623, 0.1841, 0.1536, 345.45, 0.8783, 0.0910, 0.0307),
    (0.5917, 0.1645, 0.2438, 348.36, 0.8561, 0.0895, 0.0544),
    (0.4619, 0.4554, 0.0827, 349.12, 0.7566, 0.2242, 0.0191),
    (0.4122, 0.3196, 0.2682, 350.38, 0.7339, 0.1929, 0.0732),
    (0.5333, 0.1483, 0.3184, 350.67, 0.8338, 0.0881, 0.0781),
    (0.4263, 0.4203, 0.1534, 351.53, 0.7359, 0.2254, 0.0387),
    (0.4946, 0.1375, 0.3679, 351.93, 0.8167, 0.0869, 0.0964),
    (0.3166, 0.4774, 0.2060, 352.84, 0.6481, 0.2893, 0.0627),
    (0.3959, 0.3903, 0.2138, 353.19, 0.7162, 0.2258, 0.0580),
    (0.2537, 0.5812, 0.1651, 354.90, 0.5880, 0.3565, 0.0555),
    (0.2148, 0.6454, 0.1398, 356.16, 0.5479, 0.4013, 0.0508),
    (0.1750, 0.4020, 0.4230, 363.36, 0.4673, 0.3513, 0.1814),
    (0.0585, 0.9055, 0.0360, 364.18, 0.2965, 0.6797, 0.0238),
    (0.1563, 0.3589, 0.4848, 365.42, 0.4367, 0.3420, 0.2213),
    (0.0478, 0.9228, 0.0294, 366.09, 0.2627, 0.7164, 0.0209),
    (0.1413, 0.3246, 0.5341, 366.99, 0.4109, 0.3321, 0.2570),
    (0.0404, 0.9348, 0.0248, 367.10, 0.2359, 0.7454, 0.0187),
    (0.0350, 0.9435, 0.0215, 367.41, 0.2142, 0.7689, 0.0169),
    (0.1290, 0.2963, 0.5747, 368.56, 0.3888, 0.3218, 0.2895),
    (0.0241, 0.9592, 0.0167, 368.82, 0.1626, 0.8230, 0.0144),
    (0.0203, 0.9657, 0.0140, 369.63, 0.1425, 0.8449, 0.0126),
    (0.0175, 0.9704, 0.0121, 370.14, 0.1266, 0.8622, 0.0112),
    (0.0154, 0.9740, 0.0106, 370.54, 0.1141, 0.8759, 0.0100),
    (0.0884, 0.2313, 0.6803, 371.87, 0.3017, 0.3004, 0.3979),
    (0.0779, 0.2038, 0.7183, 373.44, 0.2771, 0.2814, 0.4415),
    (0.0690, 0.1805, 0.7505, 375.20, 0.2548, 0.2629, 0.4822),
    (0.0625, 0.1635, 0.7740, 375.65, 0.2376, 0.2480, 0.5144),
    (0.0413, 0.1802, 0.7785, 379.37, 0.1656, 0.2871, 0.5473),
    (0.0359, 0.1567, 0.8074, 379.87, 0.1486, 0.2617, 0.5897),
    (0.0314, 0.1369, 0.8317, 381.03, 0.1338, 0.2380, 0.6282),
    (0.0280, 0.1222, 0.8498, 381.64, 0.1220, 0.2192, 0.6588),
]


def _binary(rows):
    return [((x1, 1 - x1), T, (y1, 1 - y1)) for x1, T, y1 in rows]


def _ternary(rows):
    return [((a, b, c), T, (d, e, f)) for a, b, c, T, d, e, f in rows]


DATASETS = {
    "meoh_h2o": {
        "title": "Binario metanol(1) + agua(2), 101.325 kPa  [G12]",
        "comps": ["metanol", "agua"], "src": "G12", "P": 101.325,
        "rows": _binary(MEOH_H2O), "gamma_test": True,
    },
    "etoh_h2o_13": {
        "title": "Binario etanol(1) + agua(2), 13.15 kPa  [G18]",
        "comps": ["etanol", "agua"], "src": "G18", "P": 13.15,
        "rows": _binary(ETOH_H2O_13), "gamma_test": True,
    },
    "etoh_h2o_19": {
        "title": "Binario etanol(1) + agua(2), 19.71 kPa  [G18]",
        "comps": ["etanol", "agua"], "src": "G18", "P": 19.71,
        "rows": _binary(ETOH_H2O_19), "gamma_test": True,
    },
    "etoh_h2o_32": {
        "title": "Binario etanol(1) + agua(2), 32.86 kPa  [G18]",
        "comps": ["etanol", "agua"], "src": "G18", "P": 32.86,
        "rows": _binary(ETOH_H2O_32), "gamma_test": True,
    },
    "h2o_acoh": {
        "title": "Binario agua(1) + ácido acético(2), 101.325 kPa  [G12] "
                 "(asociación: prueba exigente)",
        "comps": ["agua", "ácido acético"], "src": "G12", "P": 101.325,
        "rows": _binary(H2O_ACOH), "gamma_test": False,
    },
    "tern_meoh_h2o_acoh": {
        "title": "TERNARIO metanol(1) + agua(2) + ácido acético(3), "
                 "101.325 kPa  [G12]",
        "comps": ["metanol", "agua", "ácido acético"], "src": "G12",
        "P": 101.325, "rows": _ternary(TERN), "gamma_test": False,
    },
}


# --------------------------------------------------------------------------
# Cálculos
# --------------------------------------------------------------------------
def bubble_T(mols, comps, src, x, P, lo=250.0, hi=480.0):
    """Temperatura de burbuja por bisección y composición del vapor."""
    def total(T):
        g = U.unifac(mols, list(x), T)["gamma"]
        ps = [psat_kpa(c, src, T) for c in comps]
        return [xi * gi * pi for xi, gi, pi in zip(x, g, ps)]

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sum(total(mid)) > P:
            hi = mid
        else:
            lo = mid
    T = 0.5 * (lo + hi)
    parts = total(T)
    return T, [p / sum(parts) for p in parts]


def evaluate(key, detail=False):
    ds = DATASETS[key]
    comps, src, P = ds["comps"], ds["src"], ds["P"]
    mols = [GROUPS[c] for c in comps]
    nc = len(comps)
    dT, dy, dg = [], [[] for _ in range(nc)], [[] for _ in range(nc)]

    print("\n" + "=" * 78)
    print(ds["title"])
    print("=" * 78)
    if detail:
        head = "  x1     T_exp   T_calc    dT  |" + "".join(
            f"  y{i + 1}_exp y{i + 1}_cal" for i in range(nc - 1))
        if ds["gamma_test"]:
            head += " | g1_exp g1_cal g2_exp g2_cal"
        print(head)

    for x, T_exp, y_exp in ds["rows"]:
        T_calc, y_calc = bubble_T(mols, comps, src, x, P)
        dT.append(T_calc - T_exp)
        for i in range(nc):
            dy[i].append(y_calc[i] - y_exp[i])
        line = f"{x[0]:6.4f} {T_exp:8.2f} {T_calc:8.2f} {T_calc - T_exp:+6.2f}  |"
        line += "".join(f"  {y_exp[i]:6.4f} {y_calc[i]:6.4f}"
                        for i in range(nc - 1))
        if ds["gamma_test"]:
            g_u = U.unifac(mols, list(x), T_exp)["gamma"]
            g_e = [y_exp[i] * P / (x[i] * psat_kpa(comps[i], src, T_exp))
                   for i in range(nc)]
            for i in range(nc):
                dg[i].append(g_u[i] / g_e[i] - 1.0)
            line += " | " + " ".join(f"{g_e[i]:6.3f} {g_u[i]:6.3f}"
                                     for i in range(nc))
        if detail:
            print(line)

    n = len(dT)
    mad = lambda v: sum(abs(a) for a in v) / len(v)
    print(f"  Puntos: {n}")
    print(f"  T:  desviación media absoluta = {mad(dT):.2f} K   "
          f"(sesgo medio {sum(dT) / n:+.2f} K,  máx. {max(map(abs, dT)):.2f} K)")
    for i in range(nc):
        print(f"  y{i + 1}: desviación media absoluta = {mad(dy[i]):.4f}")
    if ds["gamma_test"]:
        for i in range(nc):
            print(f"  gamma{i + 1}: desviación relativa media = "
                  f"{100 * mad(dg[i]):.1f} %")
    return mad(dT)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    detail = "--detail" in sys.argv
    keys = args or list(DATASETS)
    for k in keys:
        if k not in DATASETS:
            print(f"Conjunto desconocido '{k}'. Opciones: {', '.join(DATASETS)}")
            return
    for k in keys:
        evaluate(k, detail)
    print()


if __name__ == "__main__":
    main()
