#!/usr/bin/env python3
"""
04_information_and_secondary_bounds.py
Verificación de las cotas globales de información (Sec. S8), relajación de LIGO (Sec. S6)
y consistencia numérica con el texto principal y la Fig. 1.
"""
import numpy as np

G_N = 6.67430e-11
HBAR = 1.054571817e-34
C_LIGHT = 2.99792458e8
M_P = np.sqrt(HBAR * C_LIGHT / G_N)
M_SUN = 1.98847e30


def main():
    M = 10.0 * M_SUN
    M_Pl = M / M_P
    S_BH = 4.0 * np.pi * M_Pl**2                 # nats
    S_rad = 1.50 * S_BH                          # Page (1976): S_rad ~ 1.50 S_BH

    # 1. Cota global de información acumulada 
    I_total_bound = 1.41e38                      # nats (acumulado sobre evaporación)
    ratio_S8B = I_total_bound / S_rad

    # 2. Cota de LIGO y relajación factor 8 
    s_ligo_base = 5.48e-46                       # s_LIGO <= 1/8
    s_ligo_relaxed = 8.0 * s_ligo_base           # s_LIGO <= 1

    # 3. Cota por modo / regla de la cadena condicional I(R:h)/S_rad
    # Para un modo térmico con s << 1, la información registrada está acotada por h_2(s) ~ -s ln s
    ent_per_quantum = 2.944                      # nats promedio por cuanto térmico
    I_over_Srad_chain = (-s_ligo_base * np.log(s_ligo_base)) / ent_per_quantum

    print("=== Auditoría global de entropía e información (M = 10 M_sun) ===")
    print(f"S_BH                    = {S_BH:.3e} nats")
    print(f"S_rad (1.50 * S_BH)     = {S_rad:.3e} nats  [Texto principal, S8.B y Fig. 1(a)]")
    print(f"I_tot / S_rad (S8.B)    = {ratio_S8B:.2e}      [Pág. 5: 9.0e-42 S_rad]")
    print(f"s_prim (LIGO, s<=1/8)   = {s_ligo_base:.2e}")
    print(f"s_prim (LIGO, s<=1, 8x) = {s_ligo_relaxed:.2e}      [Sec. S6 ítem 3: 4.38e-45]")
    print(f"I(R:h) / S_rad (chain)  = {I_over_Srad_chain:.2e}      [Abstract & Cover Letter: 1.94e-44]")


if __name__ == "__main__":
    main()