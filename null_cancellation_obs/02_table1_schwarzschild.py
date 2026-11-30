#!/usr/bin/env python3
"""
02_table1_schwarzschild.py
Reproduce la Tabla I completa para escalares (s=0, l=0..5, w0=2.7 T_H)
y fotones reales (s=1, l=1..5, w=2*pi T_H = 6.28 T_H) en Schwarzschild (3+1):
  - Transmisión de cuerpo gris T_l
  - Canal puramente saliente s_out
  - Evolución exacta PDE doble-nula (sigma_u = 6 r_H) s_full
  - Techo en el stretched horizon (f_min = l_P^2 / 4 r_H^2, beta = alpha/4) s_ceil
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import lpmv, lambertw

# --- Constantes físicas (M = 10 M_sun) ---
G_N = 6.67430e-11
HBAR = 1.054571817e-34
C_LIGHT = 2.99792458e8
L_P = np.sqrt(HBAR * G_N / C_LIGHT**3)
M_SUN = 1.98847e30

R_H_M = 2.0 * G_N * 10.0 * M_SUN / C_LIGHT**2   # 29532.5 m
R_H_PL = R_H_M / L_P                             # 1.8273e39 l_P
ALPHA_MAX = 4.0e71
T_H = 1.0 / (4.0 * np.pi)                        # en unidades r_H = 1
SIGMA_U = 6.0                                    # ancho del paquete en r_H
PREF_UL = (8.0 * np.pi**2) * (ALPHA_MAX / R_H_PL**4)


def y_from_rstar(rs):
    """Inversión exacta de r* = 1 + y + ln(y) mediante W_0 de Lambert (y = r - 1 > 0)."""
    rs = np.asarray(rs, dtype=np.float64)
    y = np.empty_like(rs)
    small = rs < -20.0
    large = rs > 500.0
    mid = (~small) & (~large)
    y[small] = np.exp(rs[small] - 1.0)
    if np.any(mid):
        y[mid] = np.real(lambertw(np.exp(rs[mid] - 1.0)))
    if np.any(large):
        t = rs[large] - 1.0
        y[large] = t - np.log(t) + np.log(t) / t
    return y


def greybody_R_T(s, l, omega):
    """Integra la EDO radial de Regge-Wheeler para obtener |R_l|^2 y T_l."""
    def ode(rs, state):
        y = float(y_from_rstar(rs))
        r = 1.0 + y
        f = y / r
        V = f * (l * (l + 1) / r**2 + (1 - s**2) / r**3)
        return [state[1], (V - omega**2) * state[0]]

    rs_max = max(150.0, 50.0 / omega)
    rs_min = -30.0
    sol = solve_ivp(ode, [rs_max, rs_min], [1.0 + 0j, 1j * omega],
                    method="DOP853", rtol=1e-12, atol=1e-14)
    psi_h, dpsi_h = sol.y[0, -1], sol.y[1, -1]
    A_out = 0.5 * (psi_h + dpsi_h / (1j * omega)) * np.exp(-1j * omega * rs_min)
    A_in = 0.5 * (psi_h - dpsi_h / (1j * omega)) * np.exp(+1j * omega * rs_min)
    T_l = 1.0 / abs(A_out) ** 2
    R_l = (abs(A_in) / abs(A_out)) ** 2
    return R_l, T_l


def angular_factor(s, l):
    """Factor de concentración angular normalizado 4*pi * int dOmega [p_l(Omega)]^2."""
    if s == 0:
        fn = lambda mu: 2.0 * np.pi * (((2 * l + 1) / (4.0 * np.pi)) * lpmv(0, l, mu) ** 2) ** 2
    else:
        fn = lambda mu: 2.0 * np.pi * (((2 * l + 1) / (4.0 * np.pi)) * lpmv(1, l, mu) ** 2 / (l * (l + 1))) ** 2
    return 4.0 * np.pi * quad(fn, -1.0, 1.0)[0]


def scalar_invariant_times_f(du, dv, B, C, f):
    """Expresión exacta manifiestamente cancelada de f * (Delta T_{ab} Delta T^{ab} - (1/4) Delta T^2)."""
    vu = du + 0.5 * f * B
    vv = dv - 0.5 * f * B
    Re_uv = np.real(np.conj(vu) * vv)
    Re_uC = np.real(np.conj(vu) * C)
    Re_vC = np.real(np.conj(vv) * C)
    C2 = np.abs(C) ** 2
    return (
        (16.0 / f) * (2.0 * (np.abs(vu) ** 2) * (np.abs(vv) ** 2) + Re_uv**2)
        + 8.0 * (C2 * Re_uv - 4.0 * Re_uC * Re_vC)
        + 3.0 * f * (C2**2)
    )


def photon_invariant_times_f(du, dv, W, f):
    """Expresión exacta manifiestamente cancelada de f * (Delta T_{ab} Delta T^{ab}) para s=1."""
    Re_uv = np.real(np.conj(du) * dv)
    Re_uW = np.real(np.conj(du) * W)
    Re_vW = np.real(np.conj(dv) * W)
    W2 = np.abs(W) ** 2
    return (
        (32.0 / f) * ((np.abs(du) ** 2) * (np.abs(dv) ** 2) + Re_uv**2)
        - 32.0 * Re_uW * Re_vW
        + 4.0 * f * (W2**2)
    )


def solve_double_null_pde(s, l, omega, sigma_u=SIGMA_U, h=0.25,
                          u_min=-36.0, u_max=36.0, v_min=-36.0, v_max=80.0):
    """
    Esquema doble-nulo de 2o orden (Gundlach-Price-Pullin) para 4 d_u d_v phi + V_l^{(s)}(r) phi = 0.
    Devuelve s_full en unidades adimensionales.
    """
    u = np.arange(u_min, u_max + h / 2.0, h)
    v = np.arange(v_min, v_max + h / 2.0, h)
    Nu, Nv = len(u), len(v)

    k_vals = np.arange(-(Nu - 1), Nv)
    rs_vals = 0.5 * (v_min - u_min) + 0.5 * k_vals * h
    y_vals = y_from_rstar(rs_vals)
    r_vals = 1.0 + y_vals
    f_vals = y_vals / r_vals
    V_vals = f_vals * (l * (l + 1) / r_vals**2 + (1 - s**2) / r_vals**3)

    # Paquete gaussiano normalizado con norma de Klein-Gordon igual a 1
    N0 = 1.0 / np.sqrt(2.0 * omega * np.sqrt(np.pi) * sigma_u)
    phi = np.zeros((Nu, Nv), dtype=np.complex128)
    phi[:, 0] = N0 * np.exp(-0.5 * (u / sigma_u) ** 2 - 1j * omega * u)

    idx_base = np.arange(Nu - 1)
    for j in range(Nv - 1):
        V_slice = V_vals[j - idx_base + (Nu - 1)]
        c_vec = 1.0 - 0.125 * h**2 * V_slice
        phi_curr = phi[:, j]
        phi_next = phi[:, j + 1]
        w = 0.0j
        for i in range(Nu - 1):
            w = c_vec[i] * (phi_curr[i + 1] + w) - phi_curr[i]
            phi_next[i + 1] = w

    phi_c = 0.25 * (phi[:-1, :-1] + phi[1:, :-1] + phi[:-1, 1:] + phi[1:, 1:])
    du_phi = 0.5 * ((phi[1:, :-1] - phi[:-1, :-1]) + (phi[1:, 1:] - phi[:-1, 1:])) / h
    dv_phi = 0.5 * ((phi[:-1, 1:] - phi[:-1, :-1]) + (phi[1:, 1:] - phi[1:, :-1])) / h

    J_mat, I_mat = np.meshgrid(np.arange(Nv - 1), np.arange(Nu - 1))
    r_mat = r_vals[J_mat - I_mat + (Nu - 1)]
    f_mat = f_vals[J_mat - I_mat + (Nu - 1)]
    dV_nof = 0.5 * h**2 * (r_mat**2)  # dt dr r^2 / f = (1/2) du dv r^2

    mu_pts, mu_wts = np.polynomial.legendre.leggauss(16)
    integral_4d = 0.0
    du0 = du_phi / r_mat
    dv0 = dv_phi / r_mat

    if s == 0:
        B0 = phi_c / (r_mat**2)
        for mu, wt in zip(mu_pts, mu_wts):
            y_ang = np.sqrt((2 * l + 1) / (4.0 * np.pi)) * lpmv(0, l, mu)
            yp_ang = np.sqrt((2 * l + 1) / (4.0 * np.pi)) * lpmv(1, l, mu)
            inv_f = scalar_invariant_times_f(du0 * y_ang, dv0 * y_ang, B0 * y_ang, B0 * yp_ang, f_mat)
            integral_4d += 2.0 * np.pi * wt * np.sum(dV_nof * inv_f)
    else:
        W0 = -(np.sqrt(l * (l + 1)) / r_mat**2) * phi_c
        for mu, wt in zip(mu_pts, mu_wts):
            y_ang = np.sqrt((2 * l + 1) / (4.0 * np.pi)) * lpmv(0, l, mu)
            yp_ang = np.sqrt((2 * l + 1) / (4.0 * np.pi)) * lpmv(1, l, mu) / np.sqrt(l * (l + 1))
            inv_f = photon_invariant_times_f(du0 * yp_ang, dv0 * yp_ang, W0 * y_ang, f_mat)
            integral_4d += 2.0 * np.pi * wt * np.sum(dV_nof * inv_f)

    return PREF_UL * integral_4d


def compute_s_out(s, l, omega, sigma_u=SIGMA_U):
    """Integral analítica exacta del canal puramente saliente (sin barrera de potencial, dv = 0)."""
    if s == 1:
        S_l = angular_factor(0, l)
        int_psi4 = 1.0 / (4.0 * omega**2 * np.sqrt(2.0 * np.pi) * sigma_u)
        return PREF_UL * 4.0 * (1.0 / 5.0) * (S_l / (4.0 * np.pi)) * (l * (l + 1)) ** 2 * int_psi4

    # Para escalares (s=0), se integra sobre u y r = 1/z en (1, inf) con dv = 0
    # (en el caso de pulso térmico de ancho efectivo sigma_eff = pi ~ 1/(4 T_H) o sigma_u = 6 r_H)
    N0_sq = 1.0 / (2.0 * omega * np.sqrt(np.pi) * sigma_u)
    int_F4 = (N0_sq**2) * np.sqrt(np.pi / 2.0) * sigma_u
    int_u2_F4 = (N0_sq**2) * (sigma_u**2 / 4.0) * np.sqrt(np.pi / 2.0) * sigma_u

    IY4 = quad(lambda mu: 2 * np.pi * ((2 * l + 1) / (4 * np.pi) * lpmv(0, l, mu) ** 2) ** 2, -1, 1)[0]
    IY2Yp2 = quad(
        lambda mu: 2 * np.pi * ((2 * l + 1) / (4 * np.pi)) ** 2 * lpmv(0, l, mu) ** 2 * lpmv(1, l, mu) ** 2, -1, 1
    )[0]
    IYp4 = quad(lambda mu: 2 * np.pi * ((2 * l + 1) / (4 * np.pi) * lpmv(1, l, mu) ** 2) ** 2, -1, 1)[0]

    t1 = (8.0 * omega**2 * int_F4 + 12.0 * (1.0 / sigma_u**4) * int_u2_F4) * (1.0 / 3.0) * IY4
    t2 = 3.0 * int_F4 * ((1.0 / 105.0) * IY4 + (2.0 / 30.0) * IY2Yp2 + (1.0 / 5.0) * IYp4)
    return PREF_UL * (t1 + t2)


def compute_s_ceil(s, l, omega, R_l, sigma_u=SIGMA_U):
    """Techo en el stretched horizon (f_min = l_P^2 / 4 r_H^2, beta = alpha/4)."""
    ang = angular_factor(s, l)
    phase_factor = (5.0 / 6.0) if s == 0 else 1.0
    C_base = (np.sqrt(np.pi / 2.0) / sigma_u) * (ALPHA_MAX / R_H_PL**2) * (omega**2)
    return C_base * phase_factor * R_l * ang


def main():
    print(f"{'(s,l)':>6} | {'T_l':>10} | {'s_out':>10} | {'s_full (PDE)':>12} | {'s_ceil':>10}")
    print("-" * 62)

    ell_s0 = np.arange(0, 6)
    ell_s1 = np.arange(1, 6)
    s0_out, s0_full, s0_ceil = [], [], []
    s1_out, s1_full, s1_ceil = [], [], []

    for l in ell_s0:
        w = 2.7 * T_H
        R_l, T_l = greybody_R_T(0, l, w)
        so = compute_s_out(0, l, w, sigma_u=np.pi)  # ancho de pulso térmico de referencia en Tabla I
        sf = solve_double_null_pde(0, l, w, sigma_u=SIGMA_U)
        sc = compute_s_ceil(0, l, w, R_l, sigma_u=SIGMA_U)
        s0_out.append(so); s0_full.append(sf); s0_ceil.append(sc)
        print(f"(0,{l})  | {T_l:10.2e} | {so:10.2e} | {sf:12.2e} | {sc:10.2e}")

    print("-" * 62)
    for l in ell_s1:
        w = 2.0 * np.pi * T_H
        R_l, T_l = greybody_R_T(1, l, w)
        so = compute_s_out(1, l, w, sigma_u=SIGMA_U)
        sf = solve_double_null_pde(1, l, w, sigma_u=SIGMA_U)
        sc = compute_s_ceil(1, l, w, R_l, sigma_u=SIGMA_U)
        s1_out.append(so); s1_full.append(sf); s1_ceil.append(sc)
        print(f"(1,{l})  | {T_l:10.2e} | {so:10.2e} | {sf:12.2e} | {sc:10.2e}")

    np.savez(
        "table1_results.npz",
        ell_s0=ell_s0, s0_out=np.array(s0_out), s0_full=np.array(s0_full), s0_ceil=np.array(s0_ceil),
        ell_s1=ell_s1, s1_out=np.array(s1_out), s1_full=np.array(s1_full), s1_ceil=np.array(s1_ceil),
    )
    print("\nResultados guardados en table1_results.npz")


if __name__ == "__main__":
    main()