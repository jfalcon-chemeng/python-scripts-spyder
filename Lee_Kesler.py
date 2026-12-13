1.2import math

# ============================================================
# Lee-Kesler (1975) - Constantes (Tabla D.1 del Appendix D)
# ============================================================
CONSTANTS = {
    'simple': {
        'b1': 0.1181193, 'b2': 0.265728,  'b3': 0.154790, 'b4': 0.030323,
        'c1': 0.0236744, 'c2': 0.0186984, 'c3': 0.0,      'c4': 0.042724,
        'd1': 0.155488e-4, 'd2': 0.623689e-4,
        'beta': 0.65392, 'gamma': 0.060167
    },
    'ref': {   # n-octano
        'b1': 0.2026579, 'b2': 0.331511,  'b3': 0.027655, 'b4': 0.203488,
        'c1': 0.0313385, 'c2': 0.0503618, 'c3': 0.016901, 'c4': 0.041577,
        # d2: el Appendix D imprime 0.0740366; el articulo original/VBA usa 0.0740336.
        # La diferencia afecta solo ~1e-5 en los resultados.
        'd1': 0.48736e-4, 'd2': 0.0740336e-4,
        'beta': 1.226, 'gamma': 0.03754
    }
}
OMEGA_R = 0.3978


# ------------------------------------------------------------
# Nucleo de calculo
# ------------------------------------------------------------
def _virial_terms(Tr, k):
    B = k['b1'] - k['b2']/Tr - k['b3']/Tr**2 - k['b4']/Tr**3
    C = k['c1'] - k['c2']/Tr + k['c3']/Tr**3
    D = k['d1'] + k['d2']/Tr
    return B, C, D


def _f(Vr, Tr, Pr, k, B, C, D):
    """f(Vr) = 0  <=>  Ec. (D.3)"""
    g = k['gamma']
    e = math.exp(-g/Vr**2)
    return (1.0 + B/Vr + C/Vr**2 + D/Vr**5
            + k['c4']/(Tr**3*Vr**2)*(k['beta'] + g/Vr**2)*e
            - Pr*Vr/Tr)


def _bisect(fun, a, b, fa, fb):
    for _ in range(200):
        m = 0.5*(a + b)
        fm = fun(m)
        if fa*fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
        if abs(b - a) < 1e-15*max(1.0, abs(m)):
            break
    return 0.5*(a + b)


def _all_roots(Tr, Pr, k):
    """Todas las raices Vr>0 de f(Vr)=0 (barrido logaritmico + biseccion)."""
    B, C, D = _virial_terms(Tr, k)
    fun = lambda v: _f(v, Tr, Pr, k, B, C, D)
    v_min, v_max = 1e-4, max(50.0, 10.0*Tr/Pr)
    N = 6000
    r = (v_max/v_min)**(1.0/N)
    roots = []
    v0 = v_min
    f0 = fun(v0)
    for _ in range(N):
        v1 = v0*r
        f1 = fun(v1)
        if f0 == 0.0:
            roots.append(v0)
        elif f0*f1 < 0:
            roots.append(_bisect(fun, v0, v1, f0, f1))
        v0, f0 = v1, f1
    return roots


def _properties(Vr, Tr, Pr, k):
    """Z, HR/(R Tc), SR/R, ln(phi) - ecuaciones analiticas integradas."""
    B, C, D = _virial_terms(Tr, k)
    c4, beta, gamma = k['c4'], k['beta'], k['gamma']
    Z = Pr*Vr/Tr
    e = math.exp(-gamma/Vr**2)

    dB = k['b2']/Tr**2 + 2.0*k['b3']/Tr**3 + 3.0*k['b4']/Tr**4
    dC = k['c2']/Tr**2 - 3.0*k['c3']/Tr**4
    dD = -k['d2']/Tr**2

    I = beta + 1.0 - (beta + 1.0 + gamma/Vr**2)*e
    E = c4/(2.0*gamma*Tr**3)*I

    HR_RTc = Tr*(Z - 1.0 - Tr*dB/Vr - Tr*dC/(2.0*Vr**2) - Tr*dD/(5.0*Vr**5) + 3.0*E)
    ln_phi = Z - 1.0 - math.log(Z) + B/Vr + C/(2.0*Vr**2) + D/(5.0*Vr**5) + E
    SR_R = HR_RTc/Tr - ln_phi
    return Z, HR_RTc, SR_R, ln_phi


def _calor_residual(Vr, Tr, k):
    """Residuales de capacidad calorifica de UN fluido (simple o referencia) en (Tr, Vr):
         (Cv - Cv*)/R   Ec. (13)   a T y V constantes
         (Cp - Cp*)/R   Ec. (14)   a T y P constantes, con (dPr/dTr)_Vr y (dPr/dVr)_Tr de las Ecs. (15) y (16)
    Nota sobre la Ec. (15): en el articulo impreso los terminos de c y d aparecen divididos entre
    2*Vr^2 y 5*Vr^5. Esos denominadores no satisfacen la ecuacion de estado (se comprobo por
    diferencias finitas); aqui se usa la derivada correcta, sin ellos.
    Cp diverge en el punto critico: si (dPr/dVr) ~ 0 se devuelve inf."""
    B, C, D = _virial_terms(Tr, k)
    c4, beta, gamma = k['c4'], k['beta'], k['gamma']
    e = math.exp(-gamma/Vr**2)
    I = beta + 1.0 - (beta + 1.0 + gamma/Vr**2)*e
    E = c4/(2.0*gamma*Tr**3)*I
    cv = (2.0*(k['b3'] + 3.0*k['b4']/Tr)/(Tr**2*Vr)
          - 3.0*k['c3']/(Tr**3*Vr**2) - 6.0*E)                                    # Ec. (13)
    dPdT = (1.0/Vr)*(1.0 + (k['b1'] + k['b3']/Tr**2 + 2.0*k['b4']/Tr**3)/Vr
                     + (k['c1'] - 2.0*k['c3']/Tr**3)/Vr**2 + k['d1']/Vr**5
                     - 2.0*c4/(Tr**3*Vr**2)*(beta + gamma/Vr**2)*e)                 # Ec. (15)
    dPdV = -(Tr/Vr**2)*(1.0 + 2.0*B/Vr + 3.0*C/Vr**2 + 6.0*D/Vr**5
                        + c4/(Tr**3*Vr**2)*(3.0*beta + (5.0 - 2.0*(beta + gamma/Vr**2))
                                            * (gamma/Vr**2))*e)                     # Ec. (16)
    cp = cv - 1.0 - Tr*dPdT**2/dPdV if dPdV < -1e-12 else float('inf')             # Ec. (14)
    return cv, cp


def _n(x, w=10, d=4):
    """Formato numerico tolerante a inf / nan (Cp en el punto critico)."""
    if math.isfinite(x):
        return f"{x:<{w}.{d}f}"
    return f"{('inf' if x == float('inf') else 'n/d'):<{w}}"


def compute_fluid(Tr, Pr, k, fase='auto'):
    """
    fase = 'auto'    -> si hay 3 raices, elige la de menor ln(phi)
                        (criterio termodinamico de equilibrio)
           'liquido' -> raiz de menor Vr
           'vapor'   -> raiz de mayor Vr
    Devuelve (Z, HR/RTc, SR/R, ln_phi, Vr, n_raices)
    """
    roots = _all_roots(Tr, Pr, k)
    if not roots:
        raise RuntimeError(f"Sin raiz para Tr={Tr}, Pr={Pr}")
    if len(roots) == 1:
        Vr = roots[0]
    elif fase == 'liquido':
        Vr = min(roots)
    elif fase == 'vapor':
        Vr = max(roots)
    else:
        cand = [min(roots), max(roots)]
        Vr = min(cand, key=lambda v: _properties(v, Tr, Pr, k)[3])
    return _properties(Vr, Tr, Pr, k) + (Vr, len(roots))


def lee_kesler_exacto(Tr, Pr, omega, fase='auto', verbose=True):
    Z0, H0, S0, lnphi0, Vs, n0 = compute_fluid(Tr, Pr, CONSTANTS['simple'], fase)
    Zr, Hr, Sr, lnphir, Vf, nr = compute_fluid(Tr, Pr, CONSTANTS['ref'], fase)
    CV0, CP0 = _calor_residual(Vs, Tr, CONSTANTS['simple'])
    CVr, CPr = _calor_residual(Vf, Tr, CONSTANTS['ref'])
    CV1, CP1 = (CVr - CV0)/OMEGA_R, (CPr - CP0)/OMEGA_R
    CV, CP = CV0 + omega*CV1, CP0 + omega*CP1

    Z1 = (Zr - Z0)/OMEGA_R
    H1 = (Hr - H0)/OMEGA_R
    S1 = (Sr - S0)/OMEGA_R
    lnphi1 = (lnphir - lnphi0)/OMEGA_R

    Z = Z0 + omega*Z1
    H = H0 + omega*H1
    S = S0 + omega*S1
    lnphi = lnphi0 + omega*lnphi1
    phi0, phi1, phi = math.exp(lnphi0), math.exp(lnphi1), math.exp(lnphi)

    if verbose:
        print("="*67)
        print(f" RESULTADOS SMITH, VAN NESS & ABBOTT (Tr={Tr}, Pr={Pr}, w={omega})")
        print("="*67)
        print(f"{'Propiedad':<30} | {'Y(0)':<10} | {'Y(1)':<10} | {'Total':<10}")
        print("-"*67)
        print(f"{'Z (Tablas E.1-E.4)':<30} | {Z0:<10.4f} | {Z1:<10.4f} | {Z:<10.4f}")
        print(f"{'HR/(R*Tc) (Tablas E.5-E.8)':<30} | {H0:<10.4f} | {H1:<10.4f} | {H:<10.4f}")
        print(f"{'SR/R (Tablas E.9-E.12)':<30} | {S0:<10.4f} | {S1:<10.4f} | {S:<10.4f}")
        print(f"{'phi (Tablas E.13-E.16)':<30} | {phi0:<10.4f} | {phi1:<10.4f} | {phi:<10.4f}")
        print(f"{'ln(phi)':<30} | {lnphi0:<10.5f} | {lnphi1:<10.5f} | {lnphi:<10.5f}")
        print(f"{'(Cv-Cv*)/R   Ec.(13)':<30} | {_n(CV0)} | {_n(CV1)} | {_n(CV)}")
        print(f"{'(Cp-Cp*)/R   Ec.(14)':<30} | {_n(CP0)} | {_n(CP1)} | {_n(CP)}")
        print("-"*67)
        if n0 > 1 or nr > 1:
            print(f"Nota: hay 3 raices (fluido simple: {n0}, referencia: {nr}); "
                  f"fase = '{fase}'.")
    return dict(Z0=Z0, Z1=Z1, Z=Z, H0=H0, H1=H1, H=H, S0=S0, S1=S1, S=S,
                phi0=phi0, phi1=phi1, phi=phi,
                lnphi0=lnphi0, lnphi1=lnphi1, lnphi=lnphi,
                CV0=CV0, CV1=CV1, CV=CV, CP0=CP0, CP1=CP1, CP=CP)


def tabla_E(propiedad, Tr_list, Pr_list, fase='auto'):
    """Rejilla Tr x Pr de Y(0) o Y(1) para comparar con el Apendice E.
       propiedad: 'Z0','Z1','H0','H1','S0','S1','phi0','phi1','CV0','CV1','CP0','CP1'"""
    print(f"\n{propiedad}   (filas: Tr, columnas: Pr)")
    print(f"{'Tr':>6} " + " ".join(f"{p:>9g}" for p in Pr_list))
    for Tr in Tr_list:
        fila = []
        for Pr in Pr_list:
            try:
                v = lee_kesler_exacto(Tr, Pr, 0.0, fase, False)[propiedad]
                fila.append(f"{v:>9.4f}")
            except Exception:
                fila.append(f"{'--':>9}")
        print(f"{Tr:>6g} " + " ".join(fila))


# ------------------------------------------------------------
# Fases: siempre se reportan LIQUIDO y VAPOR (cuando existen)
# ------------------------------------------------------------
VR_CRIT = {'simple': 0.291, 'ref': 0.256}   # Vr critico de cada ecuacion


def _fases_fluido(Tr, Pr, k, nombre):
    """Raices liquida / vapor / estable de UN fluido (simple o referencia)."""
    roots = _all_roots(Tr, Pr, k)
    if not roots:
        raise RuntimeError(f"Sin raiz para Tr={Tr}, Pr={Pr}")
    if len(roots) >= 2:
        liq, vap = min(roots), max(roots)
        est = liq if _properties(liq, Tr, Pr, k)[3] <= _properties(vap, Tr, Pr, k)[3] else vap
    else:
        r = roots[0]
        liq, vap = (r, None) if r < VR_CRIT[nombre] else (None, r)
        est = r
    return dict(liq=liq, vap=vap, est=est, n=len(roots))


def _ensamblar(Tr, Pr, w, Vs, Vr_):
    Z0, H0, S0, lnphi0 = _properties(Vs, Tr, Pr, CONSTANTS['simple'])
    Zr, Hr, Sr, lnphir = _properties(Vr_, Tr, Pr, CONSTANTS['ref'])
    Z1, H1 = (Zr - Z0)/OMEGA_R, (Hr - H0)/OMEGA_R
    S1, l1 = (Sr - S0)/OMEGA_R, (lnphir - lnphi0)/OMEGA_R
    cv0, cp0 = _calor_residual(Vs, Tr, CONSTANTS['simple'])
    cvr, cpr = _calor_residual(Vr_, Tr, CONSTANTS['ref'])
    cv1, cp1 = (cvr - cv0)/OMEGA_R, (cpr - cp0)/OMEGA_R
    return dict(CV0=cv0, CV1=cv1, CV=cv0 + w*cv1, CP0=cp0, CP1=cp1, CP=cp0 + w*cp1, Z0=Z0, Z1=Z1, Z=Z0 + w*Z1, H0=H0, H1=H1, H=H0 + w*H1,
                S0=S0, S1=S1, S=S0 + w*S1, lnphi0=lnphi0, lnphi1=l1,
                lnphi=lnphi0 + w*l1, phi0=math.exp(lnphi0), phi1=math.exp(l1),
                phi=math.exp(lnphi0 + w*l1))


def _imprimir(Tr, Pr, w, r, titulo):
    print("\n" + "="*67)
    print(f" {titulo}")
    print(f" (Tr={Tr}, Pr={Pr}, w={w})")
    print("="*67)
    print(f"{'Propiedad':<30} | {'Y(0)':<10} | {'Y(1)':<10} | {'Total':<10}")
    print("-"*67)
    print(f"{'Z (Tablas E.1-E.4)':<30} | {r['Z0']:<10.4f} | {r['Z1']:<10.4f} | {r['Z']:<10.4f}")
    print(f"{'HR/(R*Tc) (Tablas E.5-E.8)':<30} | {r['H0']:<10.4f} | {r['H1']:<10.4f} | {r['H']:<10.4f}")
    print(f"{'SR/R (Tablas E.9-E.12)':<30} | {r['S0']:<10.4f} | {r['S1']:<10.4f} | {r['S']:<10.4f}")
    print(f"{'phi (Tablas E.13-E.16)':<30} | {r['phi0']:<10.4f} | {r['phi1']:<10.4f} | {r['phi']:<10.4f}")
    print(f"{'ln(phi)':<30} | {r['lnphi0']:<10.5f} | {r['lnphi1']:<10.5f} | {r['lnphi']:<10.5f}")
    print(f"{'(Cv-Cv*)/R   Ec.(13)':<30} | {_n(r['CV0'])} | {_n(r['CV1'])} | {_n(r['CV'])}")
    print(f"{'(Cp-Cp*)/R   Ec.(14)':<30} | {_n(r['CP0'])} | {_n(r['CP1'])} | {_n(r['CP'])}")
    print("-"*67)


def calcular_fases(Tr, Pr, w):
    fs = _fases_fluido(Tr, Pr, CONSTANTS['simple'], 'simple')
    fr = _fases_fluido(Tr, Pr, CONSTANTS['ref'], 'ref')
    est = _ensamblar(Tr, Pr, w, fs['est'], fr['est'])

    if Tr >= 1.0:
        _imprimir(Tr, Pr, w, est, "FLUIDO (fase unica, Tr >= 1)")
        return

    lab = lambda f: 'liq' if f['est'] == f['liq'] else 'vap'
    ls, lr = lab(fs), lab(fr)
    nombres = {'liq': 'LIQUIDO', 'vap': 'VAPOR'}

    for clave in ('liq', 'vap'):
        if fs[clave] is not None and fr[clave] is not None:
            r = _ensamblar(Tr, Pr, w, fs[clave], fr[clave])
            estable = (ls == clave and lr == clave)
            marca = "ESTABLE" if estable else "METAESTABLE"
            _imprimir(Tr, Pr, w, r, f"FASE {nombres[clave]} - {marca}")
        else:
            faltan = [n for n, f in (('fluido simple', fs), ('fluido de referencia', fr))
                      if f[clave] is None]
            print("\n" + "="*67)
            print(f" FASE {nombres[clave]}: no existe solucion "
                  f"({' y '.join(faltan)} sin raiz {nombres[clave].lower()}).")
            print("="*67)
            for nom, f, k in (('fluido simple', fs, CONSTANTS['simple']),
                              ('fluido de referencia', fr, CONSTANTS['ref'])):
                if f[clave] is not None:
                    Zp, _, _, lp = _properties(f[clave], Tr, Pr, k)
                    print(f"  (El {nom} si la tiene: Z = {Zp:.4f}, phi = {math.exp(lp):.4f})")

    if ls != lr:
        _imprimir(Tr, Pr, w, est,
                  f"FASE MIXTA (simple: {nombres[ls].lower()}, referencia: {nombres[lr].lower()})"
                  " - la que usa la Tabla E")
        print("Zona entre las curvas de saturacion del fluido simple y del de referencia:\n"
              "cada fluido se toma en su propia fase estable.")
    else:
        print(f"\nFase estable (la que aparece en la Tabla E): {nombres[ls]}")


# ------------------------------------------------------------
# Interfaz con el usuario
# ------------------------------------------------------------
def pedir_numero(mensaje, positivo=True):
    while True:
        txt = input(mensaje).strip().replace(',', '.')
        try:
            x = float(txt)
        except ValueError:
            print("  -> Valor no valido. Escriba un numero (ej. 1.20).")
            continue
        if positivo and x <= 0:
            print("  -> Debe ser un numero mayor que cero.")
            continue
        return x


def main():
    print("="*67)
    print("  CORRELACION GENERALIZADA DE LEE-KESLER (Smith, Van Ness & Abbott)")
    print("="*67)
    while True:
        print()
        Tr = pedir_numero("Temperatura reducida Tr      : ")
        Pr = pedir_numero("Presion reducida     Pr      : ")
        w = pedir_numero("Factor acentrico      w       : ", positivo=False)

        if not (0.3 <= Tr <= 4.0 and 0.01 <= Pr <= 10.0):
            print("  Aviso: fuera del rango de las tablas (Tr 0.3-4.0, Pr 0.01-10); "
                  "el resultado es una extrapolacion.")
        try:
            calcular_fases(Tr, Pr, w)
        except Exception as err:
            print(f"  Error de calculo: {err}")

        otra = input("\n¿Calcular otro punto? (s/n): ").strip().lower()
        if not otra.startswith('s'):
            print("Fin.")
            break


if __name__ == "__main__":
    main()
