1# -*- coding: utf-8 -*-
"""
PRESION / TEMPERATURA DE SATURACION PROPIA DE CADA MODELO
Modelos: van der Waals, Soave-Redlich-Kwong, Peng-Robinson,
         Virial truncado (B, C; Meng et al. 2004) y Lee-Kesler (1975).

Criterio de equilibrio liquido-vapor: igualdad de fugacidades
        ln(phi_liquido) = ln(phi_vapor)     a la misma T y P.

 - Si usted conoce Tr  -> se calcula Pr_sat de cada modelo.
 - Si usted conoce Pr  -> se calcula Tr_sat de cada modelo.
Se compara con la correlacion de Dong-Lienhard (la de su VBA).
Solo usa el modulo estandar 'math' (funciona en Pydroid 3).
"""
import math

OMEGA_R = 0.3978
LK_N = 2500          # puntos del barrido de raices de Lee-Kesler (velocidad/precision)

# ------------------------------------------------------------
# Lee-Kesler
# ------------------------------------------------------------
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
    v_min, v_max, N = 1e-4, max(50.0, 10.0*Tr/Pr), LK_N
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
    return Z, H, lnphi


def liqvap_lk(Tr, Pr, w):
    rs, rr = _lk_roots(Tr, Pr, LK['simple']), _lk_roots(Tr, Pr, LK['ref'])
    if len(rs) < 2 or len(rr) < 2:
        return None
    f = w/OMEGA_R

    def total(pick):
        Z0, H0, L0 = _lk_props(pick(rs), Tr, Pr, LK['simple'])
        Zr, Hr, Lr = _lk_props(pick(rr), Tr, Pr, LK['ref'])
        Z = Z0 + f*(Zr - Z0)
        return dict(Z=Z, Vr=Z*Tr/Pr, H=H0 + f*(Hr - H0), lnphi=L0 + f*(Lr - L0))
    return total(min), total(max)


# ------------------------------------------------------------
# Ecuaciones cubicas
# ------------------------------------------------------------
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
EOS = {
    'VdW': dict(om=1/8, ps=27/64, eps=0.0, sig=0.0, alpha=_alpha_vdw),
    'SRK': dict(om=(2**(1/3) - 1)/3, ps=(1 + 2**(1/3) + 2**(2/3))/9,
                eps=0.0, sig=1.0, alpha=_alpha_srk),
    'PR':  dict(om=(3/32)*(16*_r2 + 13)**(1/3) - (3/32)*(16*_r2 - 13)**(1/3) - 1/32,
                ps=(15/512)*(16*_r2 + 13)**(2/3) + (27/256)*(16*_r2 + 13)**(1/3)
                   + (15/512)*(16*_r2 - 13)**(2/3) - (27/256)*(16*_r2 - 13)**(1/3) - 59/512,
                eps=1 - _r2, sig=1 + _r2, alpha=_alpha_pr),
}


def _cbrt(x):
    return math.copysign(abs(x)**(1.0/3.0), x)


def _cubic_roots(c2, c1, c0):
    Q1 = (c2*c2 - 3*c1)/9
    Q2 = (2*c2**3 - 9*c1*c2 + 27*c0)/54
    m = Q2*Q2 - Q1**3
    if m < 0:
        th = math.acos(max(-1.0, min(1.0, Q2/Q1**1.5)))
        s = -2*math.sqrt(Q1)
        return sorted(s*math.cos((th + 2*math.pi*j)/3) - c2/3 for j in (0, 1, -1))
    sm = math.sqrt(m)
    return [_cbrt(-Q2 + sm) + _cbrt(-Q2 - sm) - c2/3]


def liqvap_cubica(nombre, Tr, Pr, w):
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
        I = b/(Z + sig*b) if eps == sig else math.log((Z + sig*b)/(Z + eps*b))/(sig - eps)
        Hrt = Z - 1 + I*(Ps/Om)*(dal - al/Tr)
        SR = math.log(Z - b) + I*(Ps/Om)*dal
        out.append(dict(Z=Z, Vr=Z*Tr/Pr, H=Hrt*Tr, lnphi=Hrt - SR))
    return (out[0], out[-1]) if len(out) >= 2 else None


# ------------------------------------------------------------
# Virial truncado (B, C) - Meng et al.
# ------------------------------------------------------------
def liqvap_virial(Tr, Pr, w, pol, mr):
    a = b = Db = 0.0
    if pol == 1:
        a = -3.0309e-6*mr**2 + 9.503e-11*mr**4 - 1.2469e-15*mr**6
        b = mr**4*(2.0243 - 0.085902/Tr)*1e-10
        Db = mr**4*(0.085902/Tr**2)*1e-10
    elif pol == 2:
        a = -1.1524e-6*mr**2 + 7.2238e-11*mr**4 - 1.8701e-15*mr**6
        b = mr**4*(2.0243 - 0.085902/Tr)*1e-10
        Db = mr**4*(0.085902/Tr**2)*1e-10
    B0 = 0.13356 - 0.30252/Tr - 0.15668/Tr**2 - 0.00724/Tr**3 - 0.00022/Tr**8
    B1 = 0.17404 - 0.15581/Tr + 0.38183/Tr**2 - 0.44044/Tr**3 - 0.00541/Tr**8
    B = B0 + w*B1 + a/Tr**6
    dB = (0.30252/Tr**2 + 2*0.15668/Tr**3 + 3*0.00724/Tr**4 + 8*0.00022/Tr**9
          + w*(0.15581/Tr**2 - 2*0.38183/Tr**3 + 3*0.44044/Tr**4 + 8*0.00541/Tr**9)
          - 6*a/Tr**7)
    c0, c1 = 0.005476, 0.0936
    C0 = 1094.051 - 3334.145/Tr**0.1 + 3389.848/Tr**0.2 - 1149.58/Tr**0.3
    C = c0 + (C0 + b)*(B - c1)**2
    dC0 = 3334.145*0.1/Tr**1.1 - 3389.848*0.2/Tr**1.2 + 1149.58*0.3/Tr**1.3
    dC = (dC0 + Db)*(B - c1)**2 + 2*(C0 + b)*(B - c1)*dB
    out = []
    for Z in _cubic_roots(-1.0, -B*Pr/Tr, -C*(Pr/Tr)**2):
        if Z <= 1e-9:
            continue
        rho = Pr/(Z*Tr)
        Hrt = (B - Tr*dB)*rho + (C - 0.5*Tr*dC)*rho**2
        SR = math.log(Z) - ((B + Tr*dB)*rho + 0.5*(C + Tr*dC)*rho**2)
        out.append(dict(Z=Z, Vr=Z*Tr/Pr, H=Hrt*Tr, lnphi=Hrt - SR))
    return (out[0], out[-1]) if len(out) >= 2 else None


# ------------------------------------------------------------
# Referencia: Dong-Lienhard
# ------------------------------------------------------------
def psat_dl(Tr, w):
    L0 = 5.3727*(1 - 1/Tr)
    L1 = 7.49408 - 11.18177*Tr**3 + 3.68769*Tr**6 + 17.92998*math.log(Tr)
    return math.exp(L0 + w*L1)


def tsat_dl(Pr, w):
    a, b = 0.2, 0.999999
    for _ in range(100):
        m = 0.5*(a + b)
        if psat_dl(m, w) < Pr:
            a = m
        else:
            b = m
    return 0.5*(a + b)


# ------------------------------------------------------------
# Solucion de ln(phi_L) = ln(phi_V)
# ------------------------------------------------------------
def _cruce(g, xs, geometrico):
    """Barre xs buscando un cambio de signo de g y lo refina por biseccion."""
    prev = None
    for x in xs:
        v = g(x)
        if v is None:
            prev = None
            continue
        if v == 0:
            return x
        if prev is not None and prev[1]*v < 0:
            a, fa, b = prev[0], prev[1], x
            for _ in range(80):
                m = math.sqrt(a*b) if geometrico else 0.5*(a + b)
                fm = g(m)
                if fm is None:
                    return None
                if fa*fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
                if abs(b - a) < 1e-12*abs(m):
                    break
            return math.sqrt(a*b) if geometrico else 0.5*(a + b)
        prev = (x, v)
    return None


def resolver(modelo, modo, valor, w, pol, mr, guess):
    """modo 'P': valor=Tr, devuelve Pr_sat ; modo 'T': valor=Pr, devuelve Tr_sat."""
    def lv(Tr, Pr):
        if modelo in EOS:
            return liqvap_cubica(modelo, Tr, Pr, w)
        if modelo == 'Virial B-C':
            return liqvap_virial(Tr, Pr, w, pol, mr)
        return liqvap_lk(Tr, Pr, w)

    if modo == 'P':
        g = lambda P: (None if (r := lv(valor, P)) is None
                       else r[1]['lnphi'] - r[0]['lnphi'])
        ventanas = [[guess*1.2**k for k in range(-25, 11)],
                    [guess*1.25**k for k in range(-70, 20)]]
        geo = True
    else:
        g = lambda T: (None if (r := lv(T, valor)) is None
                       else r[1]['lnphi'] - r[0]['lnphi'])
        ventanas = [[min(0.9995, max(0.25, guess + 0.01*k)) for k in range(-20, 16)],
                    [0.2 + 0.005*k for k in range(0, 160)]]
        geo = False

    for xs in ventanas:
        xs = sorted(set(xs))
        x = _cruce(g, xs, geo)
        if x is not None:
            T, P = (valor, x) if modo == 'P' else (x, valor)
            L, V = lv(T, P)
            return dict(x=x, T=T, P=P, L=L, V=V)
    return None


# ------------------------------------------------------------
# Interfaz
# ------------------------------------------------------------
MODELOS = ['VdW', 'SRK', 'PR', 'Virial B-C', 'Lee-Kesler']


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


def pedir_opcional(msg):
    while True:
        t = input(msg).strip().replace(',', '.')
        if t == '':
            return None
        try:
            x = float(t)
            if x > 0:
                return x
        except ValueError:
            pass
        print("  -> Valor no valido (Enter para omitir).")


def fmt(v, n=5):
    return f"{v:.{n}g}" if v >= 1e-3 else f"{v:.3e}"


def calcular(modo, valor, w, pol, mr, Tc, Pc):
    guess = psat_dl(valor, w) if modo == 'P' else tsat_dl(valor, w)
    ref = guess
    nombre = 'Pr_sat' if modo == 'P' else 'Tr_sat'
    dato = f"Tr = {valor:g}" if modo == 'P' else f"Pr = {valor:g}"

    print("\n" + "#"*72)
    print(f"  {dato}    w = {w:g}")
    print(f"  Referencia Dong-Lienhard:  {nombre} = {fmt(ref, 6)}")
    print("#"*72)

    res = {}
    for m in MODELOS:
        try:
            res[m] = resolver(m, modo, valor, w, pol, mr, guess)
        except Exception:
            res[m] = None

    print(f"\n{'Modelo':<11}| {nombre:>11} | {'Dif DL %':>8} | {'phi_sat':>8} | "
          f"{'dHvap/(R*Tc)':>12}")
    print("-"*62)
    for m in MODELOS:
        r = res[m]
        if r is None:
            print(f"{m:<11}| {'sin coexistencia':^43}")
            continue
        dif = 100*(r['x'] - ref)/ref
        dH = r['V']['H'] - r['L']['H']
        mk = '*' if m == 'Virial B-C' else ''
        print(f"{m+mk:<11}| {fmt(r['x'], 6):>11} | {dif:>+8.2f} | "
              f"{math.exp(r['L']['lnphi']):>8.4f} | {dH:>12.4f}")
    print("-"*62)

    print(f"\n{'Modelo':<11}| {'Z liq':>7} | {'Z vap':>7} | {'Vr liq':>7} | {'Vr vap':>7}"
          f" | {'Tr_sat':>7} | {'Pr_sat':>8}")
    print("-"*68)
    for m in MODELOS:
        r = res[m]
        if r is None:
            continue
        print(f"{m:<11}| {r['L']['Z']:>7.4f} | {r['V']['Z']:>7.4f} | "
              f"{r['L']['Vr']:>7.4f} | {r['V']['Vr']:>7.3f} | {r['T']:>7.4f} | "
              f"{fmt(r['P'], 5):>8}")
    print("-"*68)
    print("phi_sat: coeficiente de fugacidad comun a liquido y vapor (igualdad de fugacidades).")
    print("dHvap/(R*Tc) = HR(vapor) - HR(liquido) a T,P de saturacion.")
    if res['Virial B-C'] is not None:
        print("* El virial truncado no representa el liquido: su 'saturacion' no es fisica.")
    if any(res[m] is None for m in MODELOS):
        print("'sin coexistencia': el modelo no tiene raices liquida y vapor a esa condicion.")

    if Tc or Pc:
        print("\nValores absolutos:")
        for m in MODELOS:
            r = res[m]
            if r is None:
                continue
            partes = []
            if Tc:
                partes.append(f"T = {r['T']*Tc:.3f} K")
            if Pc:
                partes.append(f"P = {r['P']*Pc:.5g} (misma unidad que Pc)")
            print(f"  {m:<11}: " + "   ".join(partes))


def main():
    print("="*72)
    print("  SATURACION PROPIA DE CADA MODELO: VdW - SRK - PR - Virial - Lee-Kesler")
    print("="*72)
    while True:
        print()
        op = ""
        while op not in ('1', '2'):
            op = input("¿Que dato conoce?  1 = temperatura (Tr)  |  2 = presion (Pr): ").strip()
        if op == '1':
            while True:
                valor = pedir_numero("Temperatura reducida Tr (0.3 - 0.999): ")
                if valor < 1:
                    break
                print("  -> Para Tr >= 1 no hay saturacion.")
            modo = 'P'
        else:
            while True:
                valor = pedir_numero("Presion reducida Pr (< 1): ")
                if valor < 1:
                    break
                print("  -> Para Pr >= 1 no hay saturacion.")
            modo = 'T'
        w = pedir_numero("Factor acentrico w: ", positivo=False)

        pol, mr = 0, 0.0
        t = input("Virial - polaridad [Enter = no polar | 1 = polar sin halogenos | "
                  "2 = polar con halogenos]: ").strip()
        if t in ('1', '2'):
            pol = int(t)
            mr = pedir_numero("  Momento dipolar reducido m_r: ", positivo=False)

        print("Valores absolutos (opcional, Enter para omitir):")
        Tc = pedir_opcional("  Tc [K]: ")
        Pc = pedir_opcional("  Pc [MPa, bar, atm...]: ")

        print("\nCalculando (Lee-Kesler puede tardar unos segundos)...")
        try:
            calcular(modo, valor, w, pol, mr, Tc, Pc)
        except Exception as e:
            print(f"  Error de calculo: {e}")

        if not input("\n¿Calcular otro punto? (s/n): ").strip().lower().startswith('s'):
            print("Fin.")
            break


if __name__ == "__main__":
    main()
