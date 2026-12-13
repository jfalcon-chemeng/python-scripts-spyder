import numpy as np
import matplotlib.pyplot as plt


def F4(t, x):
    """Sistema de EDOs del cometa Halley alrededor del Sol.
    Coordenadas en UA, tiempo en años, GM = 4*pi^2."""
    m = 4 * np.pi**2
    r = np.sqrt(x[0]**2 + x[1]**2 + x[2]**2)
    xp = np.empty(6)
    xp[0:3] = x[3:6]
    xp[3:6] = -m * x[0:3] / r**3
    return xp


def rng_ktt_fn_f4(t, x, t1, n):
    """Runge-Kutta de 4to orden con paso fijo h = (t1 - t)/n."""
    x = np.asarray(x, dtype=float).copy()
    h = (t1 - t) / n
    T = np.empty(n + 1)
    X = np.empty((n + 1, 6))
    T[0] = t
    X[0] = x
    for i in range(1, n + 1):
        k1 = F4(t, x)
        k2 = F4(t + h / 2, x + h * k1 / 2)
        k3 = F4(t + h / 2, x + h * k2 / 2)
        k4 = F4(t + h, x + h * k3)
        k = (k1 + 2 * k2 + 2 * k3 + k4) / 6
        t = t + h
        x = x + h * k
        T[i] = t
        X[i] = x
    return T, X


if __name__ == "__main__":
    x0 = [0.325514, -0.459460, 0.166229, -9.096111, -6.916686, -1.305721]
    T, X = rng_ktt_fn_f4(0, x0, 200, 30000)
    R = np.sqrt(X[:, 0]**2 + X[:, 1]**2 + X[:, 2]**2)

    # Figura 1: trayectoria (vista XY, como en tu plot3 visto desde arriba)
    fig1 = plt.figure(figsize=(7, 6))
    ax = fig1.add_subplot(111)
    ax.plot(X[:, 0], X[:, 1], "b", linewidth=2, label="Trayectoria del cometa Halley")
    ax.plot(0, 0, "ko", mfc="none", markersize=8)
    ax.set_xlabel("X [UA]")
    ax.set_ylabel("Y [UA]")
    ax.legend()
    ax.grid(True)

    # Figura 2: distancia al Sol vs tiempo
    fig2 = plt.figure(figsize=(7, 6))
    ax2 = fig2.add_subplot(111)
    ax2.plot(T, R, "r", linewidth=2, label="Proximidad al Sol vs Tiempo")
    ax2.set_xlabel("T [year]")
    ax2.set_ylabel("Distancia desde el Sol [UA]")
    ax2.legend()
    ax2.grid(True)

    plt.show()