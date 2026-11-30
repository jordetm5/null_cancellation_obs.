#!/usr/bin/env python3
"""
01_symbolic_identities.py
Verificación simbólica exacta (SymPy) de:
  1. Cancelación nula T_{mu nu} T^{mu nu} = T = 0 para fotones reales (s=1) de polarización arbitraria.
  2. Cancelación exacta de términos 1/f en Schwarzschild (3+1) para modos puramente salientes (s=0, 1).
  3. Razón de promedio de fase 48/40 = 6/5 entre fotones (Delta T = 0) y escalares (beta = alpha/4).
  4. Reducción angular bilocal M(r_H, r_H) = (1/8) \int_0^2 dx x^5 K_L(r_H x) y límite L >> r_H (4/3 K_L(0)).
"""
import sympy as sp


def verify_maxwell_null_cancellation():
    E1r, E1i, E2r, E2i = sp.symbols("E1r E1i E2r E2i", real=True)
    E = sp.Matrix([E1r + sp.I * E1i, E2r + sp.I * E2i, 0])
    n = sp.Matrix([0, 0, 1])
    B = n.cross(E)

    F = sp.Matrix([
        [0, -E[0], -E[1], -E[2]],
        [E[0], 0, B[2], -B[1]],
        [E[1], -B[2], 0, B[0]],
        [E[2], B[1], -B[0], 0],
    ])
    eta = sp.diag(-1, 1, 1, 1)
    Fc = F.conjugate()
    F_up = eta * F * eta
    F2 = sp.simplify(sum(Fc[a, b] * F_up[a, b] for a in range(4) for b in range(4)))

    T_dn = sp.zeros(4, 4)
    for m in range(4):
        for nu in range(4):
            s = sum(Fc[m, a] * eta[a, a] * F[nu, a] + F[m, a] * eta[a, a] * Fc[nu, a] for a in range(4))
            T_dn[m, nu] = sp.simplify(s - sp.Rational(1, 2) * eta[m, nu] * F2)

    T_up = sp.simplify(eta * T_dn * eta)
    u = 2 * (E1r**2 + E1i**2 + E2r**2 + E2i**2)
    q = sp.Matrix([1, 0, 0, 1])
    T_tr = sp.simplify(sum(eta[m, m] * T_dn[m, m] for m in range(4)))
    T_sq = sp.simplify(sum(T_dn[m, nu] * T_up[m, nu] for m in range(4) for nu in range(4)))

    assert sp.simplify(T_up - u * (q * q.T)) == sp.zeros(4, 4)
    assert F2 == 0 and T_tr == 0 and T_sq == 0
    print("[OK] 1. Maxwell s=1 (polarización compleja arbitraria): Delta T^{mu nu} = u q^mu q^nu, T = T_{ab}T^{ab} = 0.")


def verify_double_null_cancellation():
    dur, dui, dvr, dvi, Cr, Ci = sp.symbols("dur dui dvr dvi Cr Ci", real=True)
    f = sp.Symbol("f", positive=True)
    du = dur + sp.I * dui
    dv = dvr + sp.I * dvi
    W = Cr + sp.I * Ci
    sf = sp.sqrt(f)

    # Fotón de paridad impar en tétrada ortonormal: U = F_{03}, V = F_{13}, W = F_{23}
    U = (du + dv) / sf
    V = (dv - du) / sf
    T00 = sp.simplify(U * sp.conjugate(U) + V * sp.conjugate(V) + W * sp.conjugate(W))
    T11 = sp.simplify(U * sp.conjugate(U) + V * sp.conjugate(V) - W * sp.conjugate(W))
    T22 = sp.simplify(U * sp.conjugate(U) - V * sp.conjugate(V) + W * sp.conjugate(W))
    T33 = sp.simplify(-U * sp.conjugate(U) + V * sp.conjugate(V) + W * sp.conjugate(W))
    T01 = sp.simplify(U * sp.conjugate(V) + sp.conjugate(U) * V)
    T02 = sp.simplify(U * sp.conjugate(W) + sp.conjugate(U) * W)
    T12 = sp.simplify(V * sp.conjugate(W) + sp.conjugate(V) * W)

    Tsq = sp.expand(T00**2 + T11**2 + T22**2 + T33**2 - 2 * T01**2 - 2 * T02**2 + 2 * T12**2)
    Tsq_closed = (
        (32 / f**2) * ((dur**2 + dui**2) * (dvr**2 + dvi**2) + (dur * dvr + dui * dvi) ** 2)
        - (32 / f) * (dur * Cr + dui * Ci) * (dvr * Cr + dvi * Ci)
        + 4 * (Cr**2 + Ci**2) ** 2
    )
    assert sp.simplify(Tsq - Tsq_closed) == 0
    # Modo puramente saliente (dv = 0): todo término 1/f y 1/f^2 desaparece exactamente
    Tsq_out = sp.simplify(Tsq_closed.subs({dvr: 0, dvi: 0}))
    assert sp.simplify(Tsq_out - 4 * (Cr**2 + Ci**2) ** 2) == 0
    print("[OK] 2. Fotón (3+1) Schwarzschild: todos los términos 1/f y 1/f^2 cancelan exactamente para dv=0.")


def verify_phase_average_ratio():
    Ra, Rb, phi = sp.symbols("Ra Rb phi", positive=True, real=True)
    A = Ra
    B = Rb * (sp.cos(phi) + sp.I * sp.sin(phi))
    v0, v1 = A + B, B - A

    # Escalar (3+1) con beta = alpha/4
    vdot = sp.simplify(-v0 * sp.conjugate(v0) + v1 * sp.conjugate(v1))
    T00 = sp.simplify(2 * v0 * sp.conjugate(v0) + vdot)
    T01 = sp.simplify(v0 * sp.conjugate(v1) + sp.conjugate(v0) * v1)
    T11 = sp.simplify(2 * v1 * sp.conjugate(v1) - vdot)
    T22 = T33 = -vdot
    Ttr = sp.simplify(-T00 + T11 + T22 + T33)
    Tsq_sc = sp.simplify(T00**2 - 2 * T01**2 + T11**2 + T22**2 + T33**2 - sp.Rational(1, 4) * Ttr**2)
    avg_sc = sp.simplify(sp.integrate(Tsq_sc, (phi, 0, 2 * sp.pi)) / (2 * sp.pi))

    # Fotón (3+1) con Delta T = 0 (W = 0 en el límite del stretched horizon)
    Tsq_ph = sp.simplify(32 * Ra**2 * Rb**2 * (sp.cos(phi) ** 2 + 1))
    avg_ph = sp.simplify(sp.integrate(Tsq_ph, (phi, 0, 2 * sp.pi)) / (2 * sp.pi))

    ratio = sp.simplify(avg_ph / avg_sc)
    assert avg_sc == 40 * Ra**2 * Rb**2
    assert avg_ph == 48 * Ra**2 * Rb**2
    assert ratio == sp.Rational(6, 5)
    print(f"[OK] 3. Promedio de fase en el stretched horizon: fotón = {avg_ph}, escalar = {avg_sc}, razón = {ratio}.")


def verify_thin_shell_integral():
    alpha, x = sp.symbols("alpha x", positive=True)
    I_alpha = sp.integrate(sp.Rational(1, 2) * sp.sin(alpha) * (1 - sp.cos(alpha)) ** 2, (alpha, 0, sp.pi))
    I_x = sp.integrate(sp.Rational(1, 8) * x**5, (x, 0, 2))
    assert I_alpha == sp.Rational(4, 3) and I_x == sp.Rational(4, 3)
    ligo_ratio = I_x / 2  # onda estacionaria LIGO tiene factor 2 K_L(0)
    assert ligo_ratio == sp.Rational(2, 3)
    print(f"[OK] 4. Cáscara delgada bilocal: integral L >> r_H = {I_x} K_L(0), cociente vs LIGO = {ligo_ratio}.")


if __name__ == "__main__":
    verify_maxwell_null_cancellation()
    verify_double_null_cancellation()
    verify_phase_average_ratio()
    verify_thin_shell_integral()