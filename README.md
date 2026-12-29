<img width="1840" height="768" alt="sweep_validation" src="https://github.com/user-attachments/assets/67d39e5a-0db9-401b-842d-daf0a2fe5ef9" />


https://github.com/user-attachments/assets/9d333ba9-5fd6-4efb-8283-e28a7833b21a

\# Axisymmetric Taylor Slug Hydrodynamics in Basilisk (`v1.0-hydrodynamics`)



Pure VOF hydrodynamic benchmark of co-current upward Taylor slug flow in a vertical \*\*3.8 mm ID\*\* tube, replicating the fluid properties and operating point of \*\*Rohilla et al. (2024)\*\* (\*Chem. Eng. Sci.\* 283, 119388).



!\[Validation of U\_b vs V\_tp and transition parameter J](sweep\_validation.png)



\## Visuals

\- \*\*`taylor\_bubble.mp4`:\*\* Transient rise (`t = 0 → 0.40 s`) showing full-tube Poiseuille flow (radially stretched for readability), true `1:1` scale bubble \& Taylor vortex streamlines (`ψ`), and live `U\_b(t)` settling. \*(Plotted `ny = 48` grid is coarser than the \~15.7 µm liquid film.)\*

\- \*\*`taylor\_vortex.png`:\*\* High-resolution steady-state flow field snapshot at `t = 0.40 s`.



!\[Steady-state Taylor vortex streamlines](taylor\_vortex.png)



\## Scope \& Honest Limitations

\- \*\*Included (`v1.0`):\*\* Axisymmetric two-phase VOF with gravity (`g = -9.81 m/s²`, `ρ\_l = 1004.5 kg/m³`, `μ\_l = 1.118 mPa·s`, `σ = 0.075 N/m`, `ρ\_g = 1.4 kg/m³`, `μ\_g = 2.04×10⁻⁵ Pa·s`), dynamic Poiseuille inlet (`u.n\[left] = 2 \* V\_tp \* (1 - (y/R)²)`), verification suite, and a 5-point `V\_g` sweep at fixed `V\_l = 0.0160 m/s`.

\- \*\*Deferred (`v2.0`):\*\* Dissolved-O₂ species-transport scalar (`Sc ≈ 530`, requiring far finer interfacial boundary-layer resolution than momentum).

\- \*\*Single bubble vs. bubble train:\*\* At `Bo\_D ≈ 1.89`, surface tension strongly suppresses isolated buoyant drift; simulated single bubbles match the experimental `dU\_b/dV\_tp` slope closely (`0.9967` vs. `0.971` in Eq. 8) while sitting \*\*−5.57% to −9.96%\*\* below the experimental bubble-train correlation.

\- \*\*Paper audit note:\*\* Rohilla et al. (2024) contains an internal sign-convention flip for `J = 2 - U\_b/V\_l` between pp. 2–3 (`J > 0` recirculation) and pp. 8–10, 14 (`J < 0` recirculation); regime text labels are omitted pending author confirmation.



\## Verification Summary (`L9` Production Baseline)

| Case | `U\_b` (m/s) | `% vs L9` | `J` | `L/D` | Film (µm) | `z\_nose` (mm) |

| :--- | :---: | :---: | :---: | :---: | :---: | :---: |

| Baseline (`L9`) | 0.02889 | +0.00% | +0.1942 | 1.20 | 15.7 | 21.50 |

| `check\_L8` | 0.02889 | +0.00% | +0.1942 | 1.18 | 17.4 | 21.50 |

| `check\_L10` | 0.02899 | +0.35% | +0.1878 | 1.20 | 14.2 | 21.60 |

| `check\_long` | 0.02895 | +0.20% | +0.1906 | 2.15 | 13.3 | 23.80 |

| `check\_dt` | 0.02890 | +0.01% | +0.1939 | 1.20 | 15.7 | 21.50 |



\## 1D `V\_g` Sweep Results (`V\_l = 0.0160 m/s`, `t = 0.252–0.400 s` mean)

\- \*\*OLS fit:\*\* `U\_b = 0.9967 \* V\_tp + 0.00024 m/s`

\- \*\*`J = 0` crossover (`U\_b = 2 \* V\_l`):\*\* `V\_tp = 3.19 cm/s` (`V\_g = 1.59 cm/s`)



| `V\_g` (m/s) | `V\_tp` (m/s) | `U\_b` (m/s) | `std` (m/s) | `U\_b / V\_tp` | `J = 2 - U\_b/V\_l` | Eq. 8 (m/s) | `% vs Eq. 8` |

| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |

| 0.0070 | 0.0230 | 0.02317 | 0.00005 | 1.0074 | +0.5519 | 0.02573 | -9.96% |

| 0.0101 | 0.0261 | 0.02630 | 0.00004 | 1.0075 | +0.3565 | 0.02874 | -8.51% |

| 0.0128 | 0.0288 | 0.02889 | 0.00003 | 1.0032 | +0.1942 | 0.03136 | -7.88% |

| 0.0169 | 0.0329 | 0.03302 | 0.00004 | 1.0036 | -0.0636 | 0.03535 | -6.59% |

| 0.0209 | 0.0369 | 0.03704 | 0.00004 | 1.0039 | -0.3153 | 0.03923 | -5.57% |



\## Reproducing in WSL

```bash

qcc -O2 -Wall -disable-dimensions taylor\_slug.c -o taylor\_slug -lm

taskset -c 0 ./taylor\_slug > results.txt 2> diag.txt

python3 compare\_checks.py

python3 plot\_sweep.py

```



\*Note: `render\_movie.py` renders `taylor\_bubble.mp4` from periodic binary snapshots (`movie\_run/frames/`), omitted here to keep the repository lightweight.\*

