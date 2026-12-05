#!/usr/bin/env python3
import subprocess
import sys

SCRIPTS = [
    "01_symbolic_identities.py",
    "02_table1_schwarzschild.py",
    "03_smeared_kernels_fig1.py",
    "04_information_and_secondary_bounds.py",
]

for script in SCRIPTS:
    print(f"\n{'=' * 70}\nEjecutando {script}...\n{'=' * 70}")
    subprocess.run([sys.executable, script], check=True)

print("\n[COMPLETO] Todos los cálculos simbólicos, Tabla I, Fig. 1 y cotas verificados.")