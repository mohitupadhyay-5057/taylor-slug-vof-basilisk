import os
import re
import numpy as np
import matplotlib.pyplot as plt

V_L = 0.0160
MU_L = 1.118e-3
SIGMA = 0.075

cases = [
    (0.0070, "sweep/vg_0070/results.txt"),
    (0.0101, "sweep/vg_0101/results.txt"),
    (0.0128, "results.txt"),  # completed baseline
    (0.0169, "sweep/vg_0169/results.txt"),
    (0.0209, "sweep/vg_0209/results.txt"),
]

# Rohilla et al. (2024) Table 2 subset (V_tp, U_b) in m/s
exp_vtp = np.array([
    0.0253, 0.0262, 0.0269, 0.0290, 0.0293, 0.0307, 0.0320, 0.0326,
    0.0320, 0.0328, 0.0332, 0.0340, 0.0332, 0.0352, 0.0357, 0.0367,
    0.0386, 0.0387, 0.0385
])
exp_ub = np.array([
    0.0283, 0.0284, 0.0279, 0.0330, 0.0325, 0.0338, 0.0348, 0.0359,
    0.0342, 0.0333, 0.0372, 0.0376, 0.0346, 0.0369, 0.0372, 0.0403,
    0.0413, 0.0397, 0.0418
])

vtp_sim, ub_sim, j_sim, vg_sim = [], [], [], []
print(f"{'V_g (m/s)':<10} {'V_tp (m/s)':<11} {'U_b (m/s)':<11} {'U_b/V_tp':<10} {'J (2-Ub/Vl)':<12} {'Eq.8 (m/s)':<11} {'%vsEq8'}")
print("-" * 78)

for vg, path in cases:
    if not os.path.exists(path):
        print(f"{vg:<10.4f} MISSING ({path})")
        continue
    ub_vals, j_vals = [], []
    with open(path, "r") as fh:
        for line in fh:
            m = re.search(r"t=([0-9.eE+-]+).*?U_b=([0-9.eE+-]+).*?J=([0-9.eE+-]+)", line)
            if m:
                tv, ubv, jv = map(float, m.groups())
                if tv >= 0.25:
                    ub_vals.append(ubv)
                    j_vals.append(jv)
    vtp = V_L + vg
    ub = float(np.mean(ub_vals))
    jv = float(np.mean(j_vals))
    eq8 = 0.971 * vtp + 0.0034
    pct = (ub - eq8) / eq8 * 100.0
    vg_sim.append(vg)
    vtp_sim.append(vtp)
    ub_sim.append(ub)
    j_sim.append(jv)
    print(f"{vg:<10.4f} {vtp:<11.4f} {ub:<11.5f} {ub/vtp:<10.4f} {jv:<+12.4f} {eq8:<11.5f} {pct:<+.2f}%")

vtp_sim = np.array(vtp_sim)
ub_sim = np.array(ub_sim)
j_sim = np.array(j_sim)

# Correlations from Rohilla et al. (2024) p. 7
vtp_line = np.linspace(0.022, 0.040, 200)
eq8_line = 0.971 * vtp_line + 0.0034
ca_line = MU_L * vtp_line / SIGMA
liu_line = vtp_line / (1.0 - 0.61 * (ca_line ** 0.33))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)

# Panel 1: U_b vs V_tp
ax1.scatter(exp_vtp * 1e2, exp_ub * 1e2, color="#dc2626", s=34, alpha=0.85, zorder=3,
            label="Rohilla et al. (2024) Table 2 (n = 19)")
ax1.plot(vtp_line * 1e2, eq8_line * 1e2, "--", color="#dc2626", linewidth=1.4,
         label="Eq. (8) ref.: 0.971 V_tp + 0.0034")
ax1.plot(vtp_line * 1e2, liu_line * 1e2, "-", color="#2563eb", linewidth=1.5,
         label="Liu et al. (2005) ref.")
ax1.plot(vtp_sim * 1e2, ub_sim * 1e2, "o-", color="#0f172a", markersize=6.5, linewidth=2.0,
         zorder=5, label="Basilisk VOF (L9, single bubble)")
ax1.set_xlabel("Two-phase superficial velocity $V_{tp}$ (cm/s)", fontsize=10)
ax1.set_ylabel("Bubble velocity $U_b$ (cm/s)", fontsize=10)
ax1.set_title("$U_b$ vs. $V_{tp}$ Validation ($V_l = 1.60$ cm/s)", fontsize=11, weight="bold")
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8.2, loc="upper left")

# Panel 2: J = 2 - U_b / V_l vs V_tp
ax2.plot(vtp_sim * 1e2, j_sim, "o-", color="#0f172a", markersize=6.5, linewidth=2.0,
         label="Basilisk VOF: $J = 2 - U_b/V_l$")
ax2.axhline(0.0, color="#16a34a", linestyle="--", linewidth=1.4, label="$J = 0$ ($U_b = 2V_l$)")
ax2.set_xlabel("Two-phase superficial velocity $V_{tp}$ (cm/s)", fontsize=10)
ax2.set_ylabel("Flow regime parameter $J = 2 - U_b/V_l$", fontsize=10)
ax2.set_title("Transition Parameter $J$ Across $V_g$ Sweep", fontsize=11, weight="bold")
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=8.5, loc="upper right")

ax2.text(
    0.03, 0.05,
    "Ref. note: Rohilla et al. (2024) flips J signs\n(pp. 2-3 vs. pp. 8-10, 14); labels omitted.",
    transform=ax2.transAxes,
    fontsize=7.6,
    color="#334155",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
)
fig.tight_layout()
fig.savefig("sweep_validation.png", dpi=160)
print("\nSaved sweep_validation.png")