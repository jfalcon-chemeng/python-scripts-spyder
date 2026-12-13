# -*- coding: utf-8 -*-
"""
COMPARADOR DE PROPIEDADES RESIDUALES  (Z, Vr, HR/(R*Tc), SR/R, phi)
Modelos: van der Waals, Soave-Redlich-Kwong, Peng-Robinson,
         Virial truncado (B, C; Meng et al. 2004) y Lee-Kesler (1975).

 - Indica el estado de la sustancia (liquido comprimido, vapor sobrecalentado,
   saturacion, supercritico...) usando la presion de saturacion de
   Dong-Lienhard (la misma de tu VBA).
 - En saturacion muestra DOS tablas: liquido y vapor.
 - Solo usa el modulo estandar 'math' (funciona en Pydroid 3).
"""
import math

TOL_SAT = 0.005          # |Pr/Psat - 1| < 0.5 %  => se considera saturacion
OMEGA_R = 0.3978

# ============================================================
# 1. LEE-KESLER  (Tabla D.1)
# ============================================================
LK = {
    'simple': {'b1': 0.1181193, 'b2': 0.265728, 'b3': 0.154790, 'b4': 0.030323,
               'c1': 0.0236744, 'c2': 0.0186984, 'c3': 0.0, 'c4': 0.042724,
               'd1': 0.155488e-4, 'd2': 0.623689e-4,
               'beta': 0.65392, 'gamma': 0.060167},
    'ref':    {'b1': 0.2026579, 'b2': 0.331511, 'b3': 0.027655, 'b4': 0.203488,
               'c1': 0.0313385, 'c2': 0.0503618, 'c3': 0.016901, 'c4': 0.041577,
               'd1': 0.48736e-4, 'd2': 0.0740336e-4,
               'beta': 1.226, 'gamma': 0.03754}}


def _lk_terms(Tr, k):
    B = k['b1'] - k['b2']/Tr - k['b3']/Tr**2 - k['b4']/Tr**3
    C = k['c1'] - k['c2']/Tr + k['c3']/Tr**3
    D = k['d1'] + k['d2']/Tr
    return B, C, D


def _lk_f(Vr, Tr, Pr, k, B, C, D):
    g = k['gamma']
    e = math.exp(-g/Vr**2)
    return (1.0 + B/Vr + C/Vr**2 + D/Vr**5
            + k['c4']/(Tr**3*Vr**2)*(k['beta'] + g/Vr**2)*e - Pr*Vr/Tr)


def _bisect(fun, a, b, fa):
    for _ in range(200):
        m = 0.5*(a + b)
        fm = fun(m)
        if fa*fm <= 0:
            b = m
        else:
            a, fa = m, fm
        if abs(b - a) < 1e-15*max(1.0, abs(m)):
            break
    return 0.5*(a + b)


def _lk_roots(Tr, Pr, k):
    B, C, D = _lk_terms(Tr, k)
    fun = lambda v: _lk_f(v, Tr, Pr, k, B, C, D)
    v_min, v_max, N = 1e-4, max(50.0, 10.0*Tr/Pr), 6000
    r = (v_max/v_min)**(1.0/N)
    roots, v0 = [], v_min
    f0 = fun(v0)
    for _ in range(N):
        v1 = v0*r
        f1 = fun(v1)
        if f0*f1 < 0:
            roots.append(_bisect(fun, v0, v1, f0))
        v0, f0 = v1, f1
    return roots


def _lk_props(Vr, Tr, Pr, k):
    B, C, D = _lk_terms(Tr, k)
    c4, beta, gamma = k['c4'], k['beta'], k['gamma']
    Z = Pr*Vr/Tr
    e = math.exp(-gamma/Vr**2)
    dB = k['b2']/Tr**2 + 2*k['b3']/Tr**3 + 3*k['b4']/Tr**4
    dC = k['c2']/Tr**2 - 3*k['c3']/Tr**4
    dD = -k['d2']/Tr**2
    I = beta + 1.0 - (beta + 1.0 + gamma/Vr**2)*e
    E = c4/(2.0*gamma*Tr**3)*I
    H = Tr*(Z - 1.0 - Tr*dB/Vr - Tr*dC/(2*Vr**2) - Tr*dD/(5*Vr**5) + 3.0*E)
    lnphi = Z - 1.0 - math.log(Z) + B/Vr + C/(2*Vr**2) + D/(5*Vr**5) + E
    S = H/Tr - lnphi
    return Z, H, S, lnphi


def _lk_pick(roots, Tr, Pr, k, modo):
    if len(roots) == 1:
        return roots[0]
    if modo == 'liq':
        return min(roots)
    if modo == 'vap':
        return max(roots)
    return min((min(roots), max(roots)),
               key=lambda v: _lk_props(v, Tr, Pr, k)[3])


def lee_kesler(Tr, Pr, w):
    """Devuelve dict con 'estable', 'liq', 'vap' (o None) y 'n' (raices)."""
    rs = _lk_roots(Tr, Pr, LK['simple'])
    rr = _lk_roots(Tr, Pr, LK['ref'])
    if not rs or not rr:
        raise RuntimeError("Lee-Kesler: sin raiz")

    def total(modo):
        vs = _lk_pick(rs, Tr, Pr, LK['simple'], modo)
        vr = _lk_pick(rr, Tr, Pr, LK['ref'], modo)
        Z0, H0, S0, L0 = _lk_props(vs, Tr, Pr, LK['simple'])
        Zr, Hr, Sr, Lr = _lk_props(vr, Tr, Pr, LK['ref'])
        f = w/OMEGA_R
        Z, H, S, L = (Z0 + f*(Zr - Z0), H0 + f*(Hr - H0),
                      S0 + f*(Sr - S0), L0 + f*(Lr - L0))
        return dict(Z=Z, Vr=Z*Tr/Pr, H=H, S=S, lnphi=L)

    n = max(len(rs), len(rr))
    est = total('auto')
    if n > 1:
        liq, vap = total('liq'), total('vap')
        if abs(est['Z'] - liq['Z']) < 1e-12:
            est = liq
        elif abs(est['Z'] - vap['Z']) < 1e-12:
            est = vap          # si no coincide: fases mixtas entre las dos saturaciones
        return dict(estable=est, liq=liq, vap=vap, n=n)
    return _asignar_unica(est, 0.29, n)


# ============================================================
# 2. ECUACIONES CUBICAS (VdW, SRK, PR)
# ============================================================
def _alpha_vdw(Tr, w):
    return 1.0, 0.0


def _alpha_srk(Tr, w):
    k = 0.48 + 1.574*w - 0.176*w**2
    s = math.sqrt(Tr)
    return (1 + k*(1 - s))**2, k*(k*s - k - 1)/s


def _alpha_pr(Tr, w):
    k = 0.37464 + 1.5422*w - 0.26992*w**2
    s = math.sqrt(Tr)
    return (1 + k*(1 - s))**2, k*(k*s - k - 1)/s


_r2 = math.sqrt(2.0)
_pr_om = ((3/32)*(16*_r2 + 13)**(1/3) - (3/32)*(16*_r2 - 13)**(1/3) - 1/32)
_pr_ps = ((15/512)*(16*_r2 + 13)**(2/3) + (27/256)*(16*_r2 + 13)**(1/3)
          + (15/512)*(16*_r2 - 13)**(2/3) - (27/256)*(16*_r2 - 13)**(1/3) - 59/512)

EOS = {
    'VdW': dict(om=1/8, ps=27/64, eps=0.0, sig=0.0, alpha=_alpha_vdw, Zc=3/8),
    'SRK': dict(om=(2**(1/3) - 1)/3, ps=(1 + 2**(1/3) + 2**(2/3))/9,
                eps=0.0, sig=1.0, alpha=_alpha_srk, Zc=1/3),
    'PR':  dict(om=_pr_om, ps=_pr_ps, eps=1 - _r2, sig=1 + _r2,
                alpha=_alpha_pr, Zc=0.3074),
}


def _cbrt(x):
    return math.copysign(abs(x)**(1.0/3.0), x)


def _cubic_roots(c2, c1, c0):
    """Raices reales de Z^3 + c2 Z^2 + c1 Z + c0 = 0 (mismo metodo del VBA)."""
    Q1 = (c2*c2 - 3*c1)/9
    Q2 = (2*c2**3 - 9*c1*c2 + 27*c0)/54
    m = Q2*Q2 - Q1**3
    if m < 0:
        th = math.acos(max(-1.0, min(1.0, Q2/Q1**1.5)))
        s = -2*math.sqrt(Q1)
        return sorted(s*math.cos((th + 2*math.pi*j)/3) - c2/3 for j in (0, 1, -1))
    sm = math.sqrt(m)
    return [_cbrt(-Q2 + sm) + _cbrt(-Q2 - sm) - c2/3]


def candidatos_cubica(nombre, Tr, Pr, w):
    p = EOS[nombre]
    Om, Ps, eps, sig = p['om'], p['ps'], p['eps'], p['sig']
    al, dal = p['alpha'](Tr, w)
    b = Om*Pr/Tr
    q = Ps*al/(Om*Tr)
    c2 = b*(eps + sig - 1) - 1
    c1 = b*(b*(sig*eps - eps - sig) + q - sig - eps)
    c0 = -b**2*(q + (1 + b)*sig*eps)
    out = []
    for Z in _cubic_roots(c2, c1, c0):
        if Z - b <= 1e-12:
            continue
        if eps == sig:
            I = b/(Z + sig*b)
        else:
            I = math.log((Z + sig*b)/(Z + eps*b))/(sig - eps)
        Hrt = Z - 1 + I*(Ps/Om)*(dal - al/Tr)          # HR/(R T)
        SR = math.log(Z - b) + I*(Ps/Om)*dal           # SR/R
        out.append(dict(Z=Z, Vr=Z*Tr/Pr, H=Hrt*Tr, S=SR, lnphi=Hrt - SR))
    return out


# ============================================================
# 3. VIRIAL TRUNCADO (B, C) - correlacion de Meng et al. (2004)
# ============================================================
def candidatos_virial(Tr, Pr, w, pol, mr):
    a = b = Db = 0.0
    if pol == 1:        # polar sin halogenos
        a = -3.0309e-6*mr**2 + 9.503e-11*mr**4 - 1.2469e-15*mr**6
        b = mr**4*(2.0243 - 0.085902/Tr)*1e-10
        Db = mr**4*(0.085902/Tr**2)*1e-10
    elif pol == 2:      # polar con halogenos
        a = -1.1524e-6*mr**2 + 7.2238e-11*mr**4 - 1.8701e-15*mr**6
        b = mr**4*(2.0243 - 0.085902/Tr)*1e-10
        Db = mr**4*(0.085902/Tr**2)*1e-10

    B0 = 0.13356 - 0.30252/Tr - 0.15668/Tr**2 - 0.00724/Tr**3 - 0.00022/Tr**8
    B1 = 0.17404 - 0.15581/Tr + 0.38183/Tr**2 - 0.44044/Tr**3 - 0.00541/Tr**8
    B = B0 + w*B1 + a/Tr**6
    dB0 = 0.30252/Tr**2 + 2*0.15668/Tr**3 + 3*0.00724/Tr**4 + 8*0.00022/Tr**9
    dB1 = 0.15581/Tr**2 - 2*0.38183/Tr**3 + 3*0.44044/Tr**4 + 8*0.00541/Tr**9
    dB = dB0 + w*dB1 - 6*a/Tr**7

    c0, c1 = 0.005476, 0.0936
    C0 = 1094.051 - 3334.145/Tr**0.1 + 3389.848/Tr**0.2 - 1149.58/Tr**0.3
    C = c0 + (C0 + b)*(B - c1)**2
    dC0 = 3334.145*0.1/Tr**1.1 - 3389.848*0.2/Tr**1.2 + 1149.58*0.3/Tr**1.3
    dC = (dC0 + Db)*(B - c1)**2 + 2*(C0 + b)*(B - c1)*dB

    a0 = B*Pr/Tr
    a1 = C*(Pr/Tr)**2
    out = []
    for Z in _cubic_roots(-1.0, -a0, -a1):          # Z^3 - Z^2 - a0 Z - a1 = 0
        if Z <= 1e-9:
            continue
        rho = Pr/(Z*Tr)
        Hrt = (B - Tr*dB)*rho + (C - 0.5*Tr*dC)*rho**2
        SR = math.log(Z) - ((B + Tr*dB)*rho + 0.5*(C + Tr*dC)*rho**2)
        out.append(dict(Z=Z, Vr=Z*Tr/Pr, H=Hrt*Tr, S=SR, lnphi=Hrt - SR))
    return out


# ============================================================
# 4. FASES, SATURACION Y ESTADO
# ============================================================
def _asignar_unica(c, Vc, n):
    """Una sola raiz: se clasifica como liquida o vapor segun Vr vs Vr critico."""
    if c['Vr'] < Vc:
        return dict(estable=c, liq=c, vap=None, n=n)
    return dict(estable=c, liq=None, vap=c, n=n)


def _por_fases(cands, Vc):
    if not cands:
        raise RuntimeError("sin raiz fisica")
    if len(cands) == 1:
        return _asignar_unica(cands[0], Vc, 1)
    liq, vap = cands[0], cands[-1]
    est = liq if liq['lnphi'] <= vap['lnphi'] else vap
    return dict(estable=est, liq=liq, vap=vap, n=len(cands))


def psat_dong_lienhard(Tr, w):
    L0 = 5.3727*(1 - 1/Tr)
    L1 = 7.49408 - 11.18177*Tr**3 + 3.68769*Tr**6 + 17.92998*math.log(Tr)
    return math.exp(L0 + w*L1)


def clasificar(Tr, Pr, w):
    """Devuelve (texto_estado, es_saturacion, Psat_o_None, fase_esperada)."""
    eq = lambda x, y: abs(x - y) < 1e-9
    if eq(Tr, 1) and eq(Pr, 1):
        return "Fluido en el punto critico", False, None, None
    if Tr > 1 and not eq(Tr, 1):
        if eq(Pr, 1):
            return "Gas a presion critica", False, None, None
        return ("Fluido supercritico" if Pr > 1 else "Gas supercritico"), False, None, None
    if eq(Tr, 1):
        return ("Liquido a temperatura critica" if Pr > 1
                else "Gas a temperatura critica"), False, None, None
    # Tr < 1
    if Pr >= 1:
        return ("Liquido a presion critica" if eq(Pr, 1)
                else "Liquido comprimido"), False, None, 'liq'
    ps = psat_dong_lienhard(Tr, w)
    if abs(Pr/ps - 1) < TOL_SAT:
        return "SATURACION (equilibrio liquido-vapor)", True, ps, None
    if Pr > ps:
        return "Liquido comprimido (subenfriado)", False, ps, 'liq'
    return "Vapor sobrecalentado", False, ps, 'vap'


# ============================================================
# 5. EVALUACION Y PRESENTACION
# ============================================================
SIN_RAIZ = dict(estable=None, liq=None, vap=None, n=0)


def evaluar_todos(Tr, Pr, w, pol, mr):
    """Un modelo que falla (p.ej. virial en liquido denso) no detiene a los demas."""
    calculos = {
        'VdW': lambda: _por_fases(candidatos_cubica('VdW', Tr, Pr, w), EOS['VdW']['Zc']),
        'SRK': lambda: _por_fases(candidatos_cubica('SRK', Tr, Pr, w), EOS['SRK']['Zc']),
        'PR': lambda: _por_fases(candidatos_cubica('PR', Tr, Pr, w), EOS['PR']['Zc']),
        'Virial B-C': lambda: _por_fases(candidatos_virial(Tr, Pr, w, pol, mr), 0.29),
        'Lee-Kesler': lambda: lee_kesler(Tr, Pr, w),
    }
    res = {}
    for nom, f in calculos.items():
        try:
            res[nom] = f()
        except Exception:
            res[nom] = dict(SIN_RAIZ)
    return res


def _fmt_phi(lnphi):
    try:
        v = math.exp(lnphi)
    except OverflowError:
        return f"{'inf':>8}"
    return f"{v:>8.4f}" if v >= 1e-3 else f"{v:>8.1e}"


def _etq_fase(res, clave, Tr):
    """Etiqueta de fase que corresponde a la fila estable."""
    if Tr >= 1:
        return 'flu'
    est = res['estable']
    if est is None:
        return 'sin raiz'
    if res['liq'] is est:
        return 'liq'
    if res['vap'] is est:
        return 'vap'
    return 'mix'


def imprimir_tabla(titulo, filas):
    """filas: lista de (nombre, props|None, etiqueta_fase, marca)"""
    ancho = 74
    print("\n" + "="*ancho)
    print(f" {titulo}")
    print("="*ancho)
    print(f"{'Modelo':<11}| {'Z':>7} | {'Vr':>8} | {'HR/(R*Tc)':>9} | "
          f"{'SR/R':>8} | {'phi':>8} | Fase")
    print("-"*ancho)
    for nom, p, fase, marca in filas:
        if p is None:
            print(f"{nom:<11}| {'--':>7} | {'--':>8} | {'--':>9} | {'--':>8} | "
                  f"{'--':>8} | {fase}")
        else:
            print(f"{nom+marca:<11}| {p['Z']:>7.4f} | {p['Vr']:>8.4f} | "
                  f"{p['H']:>9.4f} | {p['S']:>8.4f} | {_fmt_phi(p['lnphi'])} | {fase}")
    print("-"*ancho)


def mostrar(Tr, Pr, w, pol, mr, modo):
    estado, sat, ps, esperada = clasificar(Tr, Pr, w)
    print("\n" + "#"*74)
    print(f"  Tr = {Tr:g}   Pr = {Pr:g}   w = {w:g}")
    print(f"  ESTADO: {estado}")
    if ps is not None:
        print(f"  Pr_sat(Tr) (Dong-Lienhard) = {ps:.5g}")
    print("#"*74)

    res = evaluar_todos(Tr, Pr, w, pol, mr)
    orden = ['VdW', 'SRK', 'PR', 'Virial B-C', 'Lee-Kesler']
    usado = {'virial': False}

    def marca(n, p, fase):
        if n == 'Virial B-C' and p is not None and fase == 'liq':
            usado['virial'] = True
            return '*'
        return ''

    if sat or (modo == 'ambas' and Tr < 1):
        suf = ' (saturado)' if sat else ' (una de ellas puede ser metaestable)'
        for clave, nombre in (('liq', 'LIQUIDO' + suf), ('vap', 'VAPOR' + suf)):
            filas = []
            for n in orden:
                p = res[n][clave]
                filas.append((n, p, clave if p else 'sin raiz', marca(n, p, clave)))
            imprimir_tabla(f"FASE {nombre}", filas)
        sin = [n for n in orden if res[n]['n'] == 1]
        if sin:
            print("Nota: " + ", ".join(sin) + " solo tiene UNA raiz fisica a estas "
                  "condiciones (no hay\n      coexistencia liquido-vapor segun ese modelo).")
        print("Nota: la raiz intermedia (inestable) se descarta; las raices liquida y\n"
              "      vapor son las de menor y mayor Z. Pr es el de referencia\n"
              "      (Dong-Lienhard), no la Psat propia de cada modelo.")
    else:
        filas = []
        for n in orden:
            if modo in ('liq', 'vap'):
                p = res[n][modo]
                filas.append((n, p, modo if p else 'sin raiz', marca(n, p, modo)))
            else:
                p = res[n]['estable']
                fz = _etq_fase(res[n], n, Tr)
                filas.append((n, p, fz, marca(n, p, fz)))
        tit = {'liq': 'RAIZ LIQUIDA', 'vap': 'RAIZ VAPOR'}.get(modo, 'FASE ESTABLE DE CADA MODELO')
        imprimir_tabla(tit, filas)
        if esperada and modo == 'auto':
            dif = [n for n in orden
                   if _etq_fase(res[n], n, Tr) not in (esperada, 'mix', 'sin raiz')]
            if dif:
                print(f"AVISO: segun la referencia el estado es '{esperada}', pero "
                      f"{', '.join(dif)}\n       predice(n) la otra fase como estable "
                      f"(su Psat propia difiere). Use la opcion 'l' o 'v'\n"
                      f"       para forzar la fase.")
    print("Vr = Pc*V/(R*Tc).  HR/(R*Tc) y SR/R: residuales a T y P dados.")
    sr = [n for n in orden if res[n]['n'] == 0]
    if sr:
        print("Sin raiz fisica (Z>0 / V>b): " + ", ".join(sr) + ". El modelo no puede "
              "representar este estado.")
    if usado['virial']:
        print("* El virial truncado (B, C) no representa liquidos densos; la raiz\n"
              "  'liquida' es solo referencial.")


# ============================================================
# 6. INTERFAZ
# ============================================================
def pedir_numero(msg, positivo=True):
    while True:
        t = input(msg).strip().replace(',', '.')
        try:
            x = float(t)
        except ValueError:
            print("  -> Valor no valido.")
            continue
        if positivo and x <= 0:
            print("  -> Debe ser mayor que cero.")
            continue
        return x


def pedir_Pr(Tr):
    while True:
        t = input("Presion reducida     Pr  (o 'sat' para saturacion): ").strip().lower().replace(',', '.')
        if t in ('sat', 's'):
            if Tr >= 1:
                print("  -> No hay saturacion para Tr >= 1.")
                continue
            return None
        try:
            x = float(t)
        except ValueError:
            print("  -> Valor no valido.")
            continue
        if x <= 0:
            print("  -> Debe ser mayor que cero.")
            continue
        return x


def main():
    print("="*74)
    print("  COMPARADOR: VdW - SRK - PR - Virial - Lee-Kesler  (Smith, Van Ness)")
    print("="*74)
    while True:
        print()
        Tr = pedir_numero("Temperatura reducida Tr: ")
        Pr = pedir_Pr(Tr)
        w = pedir_numero("Factor acentrico      w : ", positivo=False)
        if Pr is None:
            Pr = psat_dong_lienhard(Tr, w)
            print(f"  -> Pr = Pr_sat(Tr) = {Pr:.6g}  (Dong-Lienhard)")

        pol, mr = 0, 0.0
        t = input("Virial - polaridad [Enter = no polar | 1 = polar sin halogenos | "
                  "2 = polar con halogenos]: ").strip()
        if t in ('1', '2'):
            pol = int(t)
            mr = pedir_numero("  Momento dipolar reducido m_r: ", positivo=False)

        modo = 'auto'
        _, sat, _, _ = clasificar(Tr, Pr, w)
        if Tr < 1 and not sat:
            t = input("Fase [Enter = estable de cada modelo | l = liquido | v = vapor | "
                      "a = ambas]: ").strip().lower()
            modo = {'l': 'liq', 'v': 'vap', 'a': 'ambas'}.get(t[:1], 'auto')

        try:
            mostrar(Tr, Pr, w, pol, mr, modo)
        except Exception as e:
            print(f"  Error de calculo: {e}")

        if not input("\n¿Calcular otro punto? (s/n): ").strip().lower().startswith('s'):
            print("Fin.")
            break


if __name__ == "__main__":
    main()
