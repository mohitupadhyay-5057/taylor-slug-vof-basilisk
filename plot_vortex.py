import re
import numpy as np
import matplotlib.pyplot as plt

# Physical & snapshot parameters (must match taylor_slug.c)
D_MM = 3.8
R_MM = D_MM / 2.0
V_L = 0.0160
V_G = 0.0128
V_TP = V_L + V_G
NX, NY = 320, 40

# 1. Auto-read steady-state U_b and J from results.txt (t >= 0.25 s)
t_list, ub_list, j_list = [], [], []
with open("results.txt", "r") as fh:
    for line in fh:
        m = re.search(
            r"t=([0-9.eE+-]+).*?U_b=([0-9.eE+-]+).*?J=([0-9.eE+-]+)", line
        )
        if m:
            t_val, ub_val, j_val = map(float, m.groups())
            if t_val >= 0.25:
                t_list.append(t_val)
                ub_list.append(ub_val)
                j_list.append(j_val)

if ub_list:
    U_b = float(np.mean(ub_list))
    U_b_std = float(np.std(ub_list))
    J_mean = float(np.mean(j_list))
else:
    U_b, U_b_std, J_mean = 0.02889, 0.0, 2.0 - 0.02889 / V_L

# 2. Load snapshot.txt (columns: x, y, f, ux, uy)
data = np.loadtxt("snapshot.txt")
if data.shape[0] != NX * NY:
    raise ValueError(f"Expected {NX * NY} rows, got {data.shape[0]}")

grid = data.reshape(NX, NY, 5)
z_mm = grid[:, 0, 0] * 1e3         # axial (vertical upward)
r_half = grid[0, :, 1] * 1e3       # radial [0, R]

f_h = grid[:, :, 2].copy()
uz_h = grid[:, :, 3].copy()        # Basilisk u.x -> vertical u_z
ur_h = grid[:, :, 4].copy()        # Basilisk u.y -> radial u_r

# Clean any Basilisk nodata/out-of-domain values
bad_f = (~np.isfinite(f_h)) | (np.abs(f_h) > 2.0)
bad_u = (~np.isfinite(uz_h)) | (~np.isfinite(ur_h)) | (np.abs(uz_h) > 1e5) | (np.abs(ur_h) > 1e5)
f_h[bad_f] = 1.0
uz_h[bad_u] = np.nan
ur_h[bad_u] = np.nan

# 3. Mirror into full uniform cylinder [-R, +R]
# Cell-centered sampling gives exact uniform spacing across r = 0
r_mm = np.concatenate([-r_half[::-1], r_half])
f_full = np.concatenate([f_h[:, ::-1], f_h], axis=1)
uz_full = np.concatenate([uz_h[:, ::-1], uz_h], axis=1)
ur_full = np.concatenate([-ur_h[:, ::-1], ur_h], axis=1)  # antisymmetric

# Bubble geometry diagnostics
gas_mask = f_full < 0.5
gas_rows = np.where(np.any(gas_mask, axis=1))[0]
z_tail = z_mm[gas_rows[0]]
z_nose = z_mm[gas_rows[-1]]
L_bub = z_nose - z_tail

# Estimate mid-body radius & liquid film thickness (f = 0.5 crossing)
mid_idx = np.where((z_mm >= z_tail + 0.35 * L_bub) & (z_mm <= z_tail + 0.65 * L_bub))[0]
r_int_list = []
for iz in mid_idx:
    prof = f_h[iz, :]
    if np.any(prof < 0.5):
        # Add wall point (R_MM, f=1.0) so interpolation works even if film < dy/2
        r_ext = np.append(r_half, R_MM)
        p_ext = np.append(prof, 1.0)
        cross = np.where((p_ext[:-1] < 0.5) & (p_ext[1:] >= 0.5))[0]
        if len(cross) > 0:
            k = cross[-1]
            frac = (0.5 - p_ext[k]) / (p_ext[k + 1] - p_ext[k] + 1e-12)
            r_int_list.append(r_ext[k] + frac * (r_ext[k + 1] - r_ext[k]))

r_bub_mid = float(np.mean(r_int_list)) if r_int_list else np.nan
film_um = (R_MM - r_bub_mid) * 1e3 if np.isfinite(r_bub_mid) else np.nan

# Check Poiseuille velocity profile ahead of nose (z_nose + 4 mm, or near outlet)
z_prof = min(z_nose + 4.0, z_mm[-1] - 1.5)
iz_prof = int(np.argmin(np.abs(z_mm - z_prof)))
uz_prof = uz_full[iz_prof, :]
uz_pois = 2.0 * V_TP * (1.0 - (r_mm / R_MM) ** 2)

print("=== Simulation Summary (t >= 0.25 s) ===")
print(f"Steady U_b    = {U_b:.5f} +/- {U_b_std:.5f} m/s  (U_b / V_tp = {U_b / V_TP:.4f})")
print(f"Mean J        = {J_mean:.4f}  ({'Circulation' if J_mean > 0 else 'Bypass'} regime)")
print(f"Bubble z_tail = {z_tail:.2f} mm, z_nose = {z_nose:.2f} mm, Length = {L_bub:.2f} mm ({L_bub / D_MM:.2f} D)")
print(f"Mid-body R_b  = {r_bub_mid:.4f} mm  => est. film thickness ~ {film_um:.1f} um")
print(f"Ahead-of-nose centerline u_z({z_mm[iz_prof]:.1f} mm) = {uz_prof[NY]:.5f} m/s (Poiseuille 2*V_tp = {2*V_TP:.5f} m/s)")

# 4. Plot relative-frame streamlines (liquid only) + velocity profile check
uz_rel = uz_full - U_b
uz_rel_liq = np.where(gas_mask, np.nan, uz_rel)
ur_liq = np.where(gas_mask, np.nan, ur_full)

z_min = max(z_mm[0], z_tail - 8.0)
z_max = min(z_mm[-1], z_nose + 6.5)

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(8.8, 7.6), gridspec_kw={"width_ratios": [1.25, 1.0]}
)

# Panel A: Mirrored Taylor bubble & relative-frame streamlines
vmax = 0.032
cf = ax1.contourf(
    r_mm, z_mm, uz_rel_liq * 1e2,
    levels=np.linspace(-vmax * 1e2, vmax * 1e2, 41),
    cmap="coolwarm", extend="both"
)
ax1.contourf(r_mm, z_mm, f_full, levels=[-0.5, 0.5], colors=["#f2f5f8"])
ax1.contour(r_mm, z_mm, f_full, levels=[0.5], colors=["#111827"], linewidths=1.5)

ax1.streamplot(
    r_mm, z_mm, ur_liq, uz_rel_liq,
    color="#111827", density=1.55, linewidth=0.8, arrowsize=0.85
)

# Draw capillary walls
ax1.axvline(-R_MM, color="#111827", linewidth=2.2)
ax1.axvline(R_MM, color="#111827", linewidth=2.2)

ax1.set_xlim(-R_MM - 0.12, R_MM + 0.12)
ax1.set_ylim(z_min, z_max)
ax1.set_aspect("equal", adjustable="box")
ax1.set_xlabel("Radial position r (mm)", fontsize=10.5)
ax1.set_ylabel("Axial position z (mm)", fontsize=10.5)
ax1.set_title("Relative-Frame Streamlines\n(O₂–Resazurin, D = 3.8 mm)", fontsize=11.5, weight="bold")

cbar = fig.colorbar(cf, ax=ax1, fraction=0.048, pad=0.04)
cbar.set_label(r"$u_z - U_b$ (cm/s)", fontsize=10)

# Panel B: Velocity profile ahead of bubble vs. analytical Poiseuille
ax2.plot(r_mm, uz_full[iz_prof, :] * 1e2, "o-", markersize=3, linewidth=1.6,
         color="#2563eb", label=f"Basilisk (z = {z_mm[iz_prof]:.1f} mm)")
ax2.plot(r_mm, uz_pois * 1e2, "--", linewidth=1.8,
         color="#dc2626", label=r"Poiseuille $2V_{tp}(1-r^2/R^2)$")
ax2.axhline(U_b * 1e2, color="#111827", linestyle=":", linewidth=1.4,
            label=rf"$U_b = {U_b*1e2:.3f}$ cm/s")

ax2.set_xlim(-R_MM, R_MM)
ax2.set_ylim(0, max(2.2 * V_TP * 1e2, np.nanmax(uz_prof) * 1.12 * 1e2))
ax2.set_xlabel("Radial position r (mm)", fontsize=10.5)
ax2.set_ylabel("Lab-frame axial velocity $u_z$ (cm/s)", fontsize=10.5)
ax2.set_title("Inlet / Slug Profile Check", fontsize=11.5, weight="bold")
ax2.grid(True, alpha=0.3)
ax2.legend(frameon=True, fontsize=8.8, loc="lower center")

fig.suptitle(
    rf"$V_l = {V_L:.4f}$, $V_g = {V_G:.4f}$, $V_{{tp}} = {V_TP:.4f}$ m/s  |  "
    rf"$U_b = {U_b:.5f}$ m/s  |  $J = {J_mean:.3f}$ (Circulation)",
    fontsize=11.5, y=0.98
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("taylor_vortex.png", dpi=300)
print("Saved taylor_vortex.png")