# Null Cancellation Obstructs Metric Recording of Hawking Radiation in Covariant Classical-Quantum Gravity

Numerical and symbolic verification suite accompanying the manuscript:

> **Null Cancellation Obstructs Metric Recording of Hawking Radiation in Covariant Classical-Quantum Gravity**  
> Jorge Meza-Domínguez and Tonatiuh Matos  
> *Departamento de Física, Centro de Investigación y de Estudios Avanzados del Instituto Politécnico Nacional (Cinvestav-IPN), Mexico City, Mexico*  
> Preprint: `arXiv:2612.XXXXX` (submitted to *Physical Review Letters*)

## Overview

This repository provides a self-contained Python pipeline to reproduce all algebraic identities, exact $(3+1)$ Schwarzschild double-null PDE integrations (**Table I**), spatially smeared kernel exclusion bounds (**Fig. 1**), and global information-theoretic audits reported in the main Letter and Supplemental Material.

In any manifestly covariant, derivative-free bilinear Wheeler–DeWitt classical-quantum (CQ) coupling built solely from the spacetime metric, exact null cancellation ($T_{\mu\nu}T^{\mu\nu} = T = 0$) suppresses the metric recording of outgoing Hawking quanta far below the $s = 1$ threshold required for classical registration—both in the ultralocal limit ($L = 0$) and across all finite correlation ranges ($L > 0$).

## Repository Structure

```text
null_cancellation_obs/
├── README.md
├── LICENSE
├── requirements.txt
├── run_all.py                             # Master script executing the full pipeline
├── 01_symbolic_identities.py              # Exact SymPy proofs (null cancellation, phase averages, thin-shell reduction)
├── 02_table1_schwarzschild.py             # Greybody T_l, (3+1) double-null PDE, s_out, and stretched-horizon ceilings (Table I)
├── 03_smeared_kernels_fig1.py             # Smeared-kernel closure (L > 0) and Fig. 1 generation (PDF & PNG)
└── 04_information_and_secondary_bounds.py # Global evaporation entropy, chain-rule I(R:h)/S_rad, and SM Sec. S6/S8 checks