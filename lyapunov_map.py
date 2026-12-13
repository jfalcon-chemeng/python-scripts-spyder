#!/usr/bin/env python3
"""
Mapa del mayor exponente de Lyapunov en el plano R3-R7 (análogo a la Fig. 1 de
Dimsey et al., Proc. R. Soc. A 480: 20230964, 2024) para el modelo de 3 variables.

Usa lyapunov() de bray_liebhafsky_dimsey.py (método de Benettin) y
multiprocessing para repartir los puntos de la malla entre los núcleos.
Guarda la malla en lyapunov_map.npz para no recalcular.

Uso:  python lyapunov_map.py [N]      (N = puntos por eje, por defecto 31)
"""
import sys, time
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool
from bray_liebhafsky_dimsey import lyapunov

T_TRANS, T_FIN, DT = 300.0, 600.0, 10.0


def punto(args):
    R3, R7 = args
    try:
        return lyapunov(R3, R7, t_trans=T_TRANS, t_fin=T_FIN, dt=DT)
    except Exception:
        return np.nan


def calcular(N=31, R3max=3.0, R7max=3.0):
    R7 = np.linspace(0.02, R7max, N)
    R3 = np.linspace(0.02, R3max, N)
    pares = [(r3, r7) for r3 in R3 for r7 in R7]
    t0 = time.time()
    with Pool() as p:
        lam = np.array(p.map(punto, pares, chunksize=4)).reshape(N, N)
    print(f"{N*N} puntos en {time.time()-t0:.0f} s")
    np.savez("lyapunov_map.npz", R3=R3, R7=R7, lam=lam)
    return R3, R7, lam


def graficar(R3, R7, lam, archivo="BL_lyapunov_map.png"):
    fig, ax = plt.subplots(figsize=(7, 5))
    pc = ax.pcolormesh(R7, R3, lam, shading="auto", cmap="jet_r")
    fig.colorbar(pc, label="mayor exponente de Lyapunov")
    ax.set_xlabel("R7"); ax.set_ylabel("R3")
    ax.set_title(f"max λ = {np.nanmax(lam):.2e}, min λ = {np.nanmin(lam):.2f}")
    fig.tight_layout(); fig.savefig(archivo, dpi=150)
    print(f"max lambda = {np.nanmax(lam):.3e}; puntos con lambda > 1e-2: "
          f"{(lam > 1e-2).sum()}")


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 31
    graficar(*calcular(N))
