#!/usr/bin/env python3
"""
03_smeared_kernels_fig1.py
Calcula las curvas de exclusión para núcleos suavizados espacialmente (Ec. S18)
con cierre experimental LPF + 87Rb + 87Sr + Advanced LIGO, y genera la Fig. 1
(fig1_master_exclusion.pdf / .png).
"""
import os
import numpy as np
import matplotlib.pyplot as plt

# --- Constantes físicas (M = 10 M_sun) ---
G_N = 6.67430e-11
HBAR = 1.054571817e-34
C_LIGHT = 2.99792458e8
M_SUN = 1.98847e30

r_H = 2.0 * G_N * 10.0 * M_SUN / C_LIGHT**2       # 29532.5 m
T_H_J = HBAR * C_LIGHT / (4.0 * np.pi * r_H)
T_w = HBAR / T_H_J                                 # 4*pi*r_H / c = 1.2379e-3 s
dE_H = 2.7 * T_H_J
ALPHA_MAX = 4.0e71
R_LPF = 0.046                                      # 46 mm masa de prueba de LISA Pathfinder
K_MAX_LPF = 1.0 / R_LPF

# Cotas experimentales asintóticas (L -> inf)
S_LIGO_ASYMP = 5.48e-46
S_SR87_ASYMP = 1.61e-29


def W_fourier(k, L, family):
    """Factor de forma W(k; L) en el espacio de momentos."""
    kl = k * L
    if family == "gauss":
        return np.exp(-0.5 * np.minimum(kl**2, 700.0))
    n = {"n1": 1, "n2": 2, "n3": 3}[family]
    return (1.0 + kl**2) ** (-n)


def M_thin_shell(L, rH, family):
    """Forma cerrada exacta de M(r_H, r_H) = (1/8) \int_0^2 dx x^5 K_L(r_H x) [m^-3]."""
    if family == "gauss":
        u = np.sqrt(2.0) * rH / L
        Iu = np.where(u > 30.0, 1.0, 1.0 - 0.5 * np.exp(-np.minimum(u**2, 700.0)) * (u**4 + 2 * u**2 + 2))
        return (2.0 * np.pi) ** (-1.5) * (L**3 / rH**6) * Iu
    if family == "n1":
        u = 2.0 * rH / L
        e = np.exp(-np.minimum(u, 700.0))
        Iu = np.where(u > 50.0, 24.0, 24.0 - e * (u**4 + 4 * u**3 + 12 * u**2 + 24 * u + 24))
        return (L**3 / (32.0 * np.pi * rH**6)) * Iu
    if family == "n2":
        u = 2.0 * rH / L
        e = np.exp(-np.minimum(u, 700.0))
        Iu = np.where(u > 50.0, 120.0, 120.0 - e * (u**5 + 5 * u**4 + 20 * u**3 + 60 * u**2 + 120 * u + 120))
        return (L**3 / (64.0 * np.pi * rH**6)) * Iu
    if family == "n3":
        u = 2.0 * rH / L
        e = np.exp(-np.minimum(u, 700.0))
        I5 = np.where(u > 50.0, 120.0, 120.0 - e * (u**5 + 5 * u**4 + 20 * u**3 + 60 * u**2 + 120 * u + 120))
        I6 = np.where(u > 50.0, 720.0, 720.0 - e * (u**6 + 6 * u**5 + 30 * u**4 + 120 * u**3 + 360 * u**2 + 720 * u + 720))
        return (L**3 / (256.0 * np.pi * rH**6)) * (I5 + I6)
    raise ValueError(f"Familia desconocida: {family}")


def K_L_zero(L, family):
    """Valor K_L(0) para la normalización monopolar en el límite L >> L_exp."""
    if family == "gauss":
        return (2.0 * np.pi * L**2) ** (-1.5)
    if family == "n2":
        return 1.0 / (8.0 * np.pi * L**3)
    if family == "n3":
        return 1.0 / (32.0 * np.pi * L**3)
    # Para Yukawa (n=1), K_L(r) ~ 1/(4 pi L^2 r) se regulariza en la escala de la cavidad LIGO
    L_arm = 4000.0
    return 1.0 / (4.0 * np.pi * L**2 * L_arm)


def compute_exclusion_curves():
    L_over_rH = np.logspace(-9, 1, 800)
    L_grid = L_over_rH * r_H
    pref_SI = 8.0 * np.pi**2 * (G_N**2 / C_LIGHT**7) * T_w * (dE_H**2)

    curves = {}
    for fam in ("gauss", "n1", "n2", "n3"):
        M_val = M_thin_shell(L_grid, r_H, fam)
        # Rama 1: cota LPF + interferometría (alpha_0 <= alpha_max / W(k_max; L))
        W_val = np.maximum(W_fourier(K_MAX_LPF, L_grid, fam), 1e-300)
        s_lpf = pref_SI * (ALPHA_MAX / W_val) * M_val
        # Rama 2: cota monopolar de LIGO 4 km (en el límite macroscópico s_H -> 5.48e-46)
        s_ligo = S_LIGO_ASYMP * (M_val / ((4.0 / 3.0) * K_L_zero(L_grid, fam)))
        curves[fam] = np.minimum(s_lpf, s_ligo)
    return L_over_rH, curves


def load_panel_b_data():
    if os.path.exists("table1_results.npz"):
        d = np.load("table1_results.npz")
        return (d["ell_s0"], d["s0_out"], d["s0_full"], d["s0_ceil"],
                d["ell_s1"], d["s1_full"], d["s1_ceil"])
    # Valores de respaldo idénticos a la Tabla I si se ejecuta de forma aislada
    ell_s0 = np.array([0, 1, 2, 3, 4, 5])
    s0_out = np.array([3.82e-86, 5.50e-85, 4.97e-84, 2.18e-83, 6.52e-83, 1.56e-82])
    s0_full = np.array([2.31e-83, 2.52e-82, 8.72e-82, 1.91e-81, 3.40e-81, 5.35e-81])
    s0_ceil = np.array([5.93e-10, 1.72e-9, 2.05e-9, 2.26e-9, 2.41e-9, 2.53e-9])
    ell_s1 = np.array([1, 2, 3, 4, 5])
    s1_full = np.array([2.24e-83, 2.09e-82, 6.10e-82, 1.22e-81, 2.04e-81])
    s1_ceil = np.array([3.96e-9, 8.90e-9, 1.00e-8, 1.09e-8, 1.16e-8])
    return ell_s0, s0_out, s0_full, s0_ceil, ell_s1, s1_full, s1_ceil


def plot_fig1():
    L_over_rH, curves = compute_exclusion_curves()
    ell_s0, s0_out, s0_full, s0_ceil, ell_s1, s1_full, s1_ceil = load_panel_b_data()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(12.4, 4.75), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.18,
                          left=0.072, right=0.985, top=0.77, bottom=0.145)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    C_RED, C_BLUE, C_BEXCL = "#A61C24", "#125E9B", "#6F9DC2"
    C_GREEN, C_ORANGE, C_PURPLE = "#147A53", "#D95F02", "#6A51A3"
    C_BROWN, C_MAG = "#8C510A", "#C51B7D"

    # --- Panel (a) ---
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(1e-9, 1e1); ax1.set_ylim(1e-103, 1e8)

    L_lpf_cut = 0.391 / r_H
    ax1.fill_between([L_lpf_cut, 1e1], 1e-103, 1.0, color="#EAECEF", alpha=0.68, zorder=0)
    ax1.plot([L_lpf_cut, L_lpf_cut], [1e-103, 1.0], color="#555555", lw=0.95, ls=":", zorder=2)
    ax1.axhspan(1.0, 1e8, color="#F9D6D8", alpha=0.70, zorder=1)

    ax1.axhline(1.0, color=C_RED, lw=1.7, ls="--", zorder=4)
    ax1.axhline(5.93e-10, color="#333333", lw=1.05, ls="-.", zorder=3)
    ax1.axhline(S_SR87_ASYMP, color=C_BROWN, lw=1.0, ls=":", zorder=3)
    ax1.axhline(S_LIGO_ASYMP, color=C_RED, lw=1.2, ls="--", alpha=0.85, zorder=3)
    ax1.axhline(2.31e-83, color="#2D3748", lw=0.95, ls=":", zorder=3)

    mask_viab = L_over_rH <= L_lpf_cut
    mask_excl = L_over_rH >= L_lpf_cut

    ax1.plot(L_over_rH[mask_viab], curves["gauss"][mask_viab], color=C_BLUE, lw=2.3, zorder=6,
             label=r"Gaussian $e^{-k^2 L^2/2}$ (LPF-viable)")
    ax1.plot(L_over_rH[mask_excl], curves["gauss"][mask_excl], color=C_BEXCL, lw=1.9, ls="--", zorder=5,
             label=r"Gaussian (excluded by LPF)")
    ax1.plot(L_over_rH, curves["n1"], color=C_GREEN, lw=2.1, zorder=6,
             label=r"Yukawa / $1/\sigma^2$ ($n=1$)")
    ax1.plot(L_over_rH, curves["n2"], color=C_ORANGE, lw=2.1, zorder=6,
             label=r"Exponential / $1/\sigma^3$ ($n=2$)")
    ax1.plot(L_over_rH, curves["n3"], color=C_PURPLE, lw=1.8, ls="-.", zorder=5,
             label=r"Power-law ($n=3$)")

    ax1.text(2.0e-9, 2.2e2,
             r"Purification threshold $s=1$  ($I(R:h)\sim S_{\mathrm{rad}}\approx 1.57\times 10^{79}\ \mathrm{nats}$)",
             fontsize=8.1, fontweight="bold", color=C_RED, va="bottom", ha="left", zorder=7)
    ax1.text(2.0e-9, 5.5e-9,
             r"Planck stretched-horizon ceiling ($\ell=0,\,f_{\min}=l_P^2/4r_H^2$): $s\leq 5.9\times 10^{-10}$",
             fontsize=7.6, color="#222222", va="bottom", ha="left",
             bbox=dict(boxstyle="square,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.72), zorder=7)
    ax1.text(2.0e-9, 1.3e-27,
             r"$^{87}\mathrm{Sr}$ clock ($L\to\infty$): $s\leq 1.6\times 10^{-29}$",
             fontsize=7.7, color=C_BROWN, va="bottom", ha="left", zorder=7)
    ax1.text(2.0e-9, 4.0e-44,
             r"LIGO $4\,\mathrm{km}$ ($L\to\infty$): $s\leq 5.5\times 10^{-46}$",
             fontsize=7.7, color=C_RED, va="bottom", ha="left", zorder=7)
    ax1.text(2.6e-5, 1.8e-37,
             "Gaussian excluded by LPF + trade-off\n" + r"($L\geq 0.39\,\mathrm{m}$ for $k_{\max}=1/R_{\mathrm{LPF}}$)",
             fontsize=7.6, color="#4A5568", va="center", ha="left", zorder=7)
    ax1.annotate(r"$3+1$ PDE ($s=0,1$): $s\leq 2.3\times 10^{-83}$",
                 xy=(7.0e-9, 2.31e-83), xytext=(2.2e-9, 2.5e-65),
                 fontsize=7.6, color="#1A365D", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#1A365D", lw=0.95), zorder=7)

    x_gap = 0.22
    ax1.annotate("", xy=(x_gap, 0.7), xytext=(x_gap, 8.0e-46),
                 arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.4), zorder=7)
    ax1.text(x_gap * 1.45, 2.5e-22, r"$\geq 45$ orders" + "\n" + r"below $s=1$",
             fontsize=8.2, fontweight="bold", color=C_RED, ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="none", alpha=0.80), zorder=7)

    leg1 = ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
                      framealpha=0.96, fontsize=7.6, handlelength=2.1, borderpad=0.45, labelspacing=0.30)
    leg1.set_zorder(9)

    ax1.set_xlabel(r"Correlation range $L / r_H \quad (M = 10\,M_\odot,\ r_H = 29.53\,\mathrm{km})$", fontsize=9.8, labelpad=5)
    ax1.set_ylabel(r"Integrated primary decoherence $s_{\mathrm{prim}}$", fontsize=9.8, labelpad=4)
    ax1.set_xticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1e1])
    ax1.set_yticks([1e-100, 1e-80, 1e-60, 1e-40, 1e-20, 1e0])
    ax1.tick_params(labelsize=8.8)
    ax1.grid(True, which="major", ls=":", lw=0.5, color="#CBD5E1", alpha=0.8)

    ax1_top = ax1.twiny()
    ax1_top.set_xscale("log")
    ax1_top.set_xlim(1e-9 * r_H, 1e1 * r_H)
    ax1_top.set_xticks([1e-4, 1e-2, 1e0, 1e2, 1e4])
    ax1_top.set_xlabel(r"Physical range $L\;[\mathrm{m}]$", fontsize=9.2, labelpad=5, color="#222222")
    ax1_top.tick_params(labelsize=8.5)

    # --- Panel (b) ---
    ax2.set_yscale("log")
    ax2.set_xlim(-0.4, 5.45); ax2.set_ylim(1e-103, 1e8)
    ax2.axhspan(1.0, 1e8, color="#F9D6D8", alpha=0.70, zorder=1)
    ax2.axhline(1.0, color=C_RED, lw=1.7, ls="--", zorder=4)
    ax2.text(2.5, 2.2e2, r"Purification threshold $s=1$",
             fontsize=8.1, fontweight="bold", color=C_RED, ha="center", va="bottom", zorder=7)

    ax2.plot(ell_s1, s1_ceil, color="#4A5568", lw=1.4, ls=":", marker="v", ms=5.5, zorder=5,
             label=r"Photon ($s=1$) horizon ceiling")
    ax2.plot(ell_s0, s0_ceil, color="#1A202C", lw=1.5, ls="-", marker="s", ms=5.2, zorder=5,
             label=r"Scalar ($s=0$) horizon ceiling")
    ax2.plot(ell_s0, s0_full, color="#0B5D3B", lw=1.7, ls="-", marker="o", ms=5.4, zorder=6,
             label=r"Scalar PDE (barrier + $\sigma_u = 6\,r_H$)")
    ax2.plot(ell_s1, s1_full, color="#0E7490", lw=1.6, ls="--", marker="D", ms=4.8, zorder=6,
             label=r"Photon PDE ($\omega = 6.28\,T_H,\ \Delta T = 0$)")
    ax2.plot(ell_s0, s0_out, color="#68A389", lw=1.2, ls=":", marker="^", ms=4.6, zorder=5,
             label=r"Purely outgoing (no barrier)")

    ax2.scatter([0, 0], [3.23e-27, 1.52e-70], s=60, marker="D", c=C_MAG,
                edgecolors="#3B0726", linewidths=0.9, zorder=8,
                label=r"Secondary $s_{\mathrm{sec}}^{(\ell=0)}$ (unitary, $\Delta I = 0$)")

    ax2.annotate(r"$s_{\mathrm{sec}}(H_0^{-1}) \leq 3.2\times 10^{-27}$ (unitary, $\Delta I = 0$)",
                 xy=(0.08, 3.23e-27), xytext=(1.05, 8e-23),
                 fontsize=7.6, color="#831843", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#831843", lw=0.95), zorder=7)
    ax2.annotate(r"$s_{\mathrm{sec}}(r_H) \leq 1.5\times 10^{-70}$",
                 xy=(0.08, 1.52e-70), xytext=(1.05, 8e-68),
                 fontsize=7.6, color="#831843", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#831843", lw=0.95), zorder=7)

    ax2.text(0.50, 0.035,
             r"ADM recoil $s_{\mathrm{ADM}}(\Delta t_{\mathrm{emit}})\leq 4.7\times 10^{-84}$; minimal $(D_2^{-1})_{C'}$ preserves $\ell=0$",
             transform=ax2.transAxes, fontsize=7.2, color="#2D3748", ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#CBD5E1", alpha=0.95, lw=0.8), zorder=8)

    leg2 = ax2.legend(loc="center right", bbox_to_anchor=(0.985, 0.50), frameon=True,
                      facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.96,
                      fontsize=7.5, handlelength=2.1, borderpad=0.45, labelspacing=0.30)
    leg2.set_zorder(9)

    ax2.set_xlabel(r"Angular momentum multipole $\ell$", fontsize=9.8, labelpad=5)
    ax2.set_ylabel(r"Decoherence exponent $s$", fontsize=9.8, labelpad=3)
    ax2.set_xticks([0, 1, 2, 3, 4, 5])
    ax2.set_yticks([1e-100, 1e-80, 1e-60, 1e-40, 1e-20, 1e0])
    ax2.tick_params(labelsize=8.8)
    ax2.grid(True, which="major", ls=":", lw=0.5, color="#CBD5E1", alpha=0.8)

    pos1, pos2 = ax1.get_position(), ax2.get_position()
    fig.text(0.5 * (pos1.x0 + pos1.x1), 0.905,
             "(a) Macroscopic-range and long-tail closure",
             ha="center", va="bottom", fontsize=10.4, fontweight="bold", color="#111827")
    fig.text(0.5 * (pos2.x0 + pos2.x1), 0.905,
             r"(b) Ultralocal $3+1$ Schwarzschild ($s=0,1$) & secondary channel",
             ha="center", va="bottom", fontsize=10.4, fontweight="bold", color="#111827")

    plt.savefig("fig1_master_exclusion.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.savefig("fig1_master_exclusion.png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("[OK] Fig. 1 exportada a fig1_master_exclusion.pdf y fig1_master_exclusion.png")


if __name__ == "__main__":
    plot_fig1()