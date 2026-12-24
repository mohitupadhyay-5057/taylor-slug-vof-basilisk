import os
import re
import numpy as np

V_L = 0.0160
V_G = 0.0128
V_TP = V_L + V_G
D_MM = 3.8
R_MM = D_MM / 2.0

cases = [
    ("Baseline (L9)", "results.txt", "snapshot.txt"),
    ("check_L8",      "checks/check_L8/results.txt",   "checks/check_L8/snapshot.txt"),
    ("check_L10",     "checks/check_L10/results.txt",  "checks/check_L10/snapshot.txt"),
    ("check_long",    "checks/check_long/results.txt", "checks/check_long/snapshot.txt"),
    ("check_dt",      "checks/check_dt/results.txt",   "checks/check_dt/snapshot.txt"),
]

def read_case(res_path, snap_path):
    if not os.path.exists(res_path):
        return None
    r_eff = np.nan
    done = False
    t_vals, ub_vals, j_vals, xn_vals = [], [], [], []
    with open(res_path, "r") as fh:
        for line in fh:
            if "Done! Saved snapshot.txt" in line:
                done = True
            mr = re.search(r"R_eff=([0-9.eE+-]+)", line)
            if mr:
                r_eff = float(mr.group(1))
            m = re.search(
                r"t=([0-9.eE+-]+).*?x_nose=([0-9.eE+-]+).*?U_b=([0-9.eE+-]+).*?J=([0-9.eE+-]+)",
                line
            )
            if m:
                tv, xnv, ubv, jv = map(float, m.groups())
                if tv >= 0.25:
                    t_vals.append(tv)
                    xn_vals.append(xnv)
                    ub_vals.append(ubv)
                    j_vals.append(jv)

    L_over_D = np.nan
    film_um = np.nan
    if os.path.exists(snap_path):
        data = np.loadtxt(snap_path)
        nx = np.unique(data[:, 0]).size
        ny = np.unique(data[:, 1]).size
        if nx * ny == data.shape[0]:
            grid = data.reshape(nx, ny, 5)
            z_mm = grid[:, 0, 0] * 1e3
            r_half = grid[0, :, 1] * 1e3
            f_h = np.where(np.isfinite(grid[:, :, 2]) & (np.abs(grid[:, :, 2]) <= 2.0),
                           grid[:, :, 2], 1.0)
            gas_rows = np.where(np.any(f_h < 0.5, axis=1))[0]
            if gas_rows.size > 0:
                z_tail, z_nose = z_mm[gas_rows[0]], z_mm[gas_rows[-1]]
                L_bub = z_nose - z_tail
                L_over_D = L_bub / D_MM
                mid_idx = np.where((z_mm >= z_tail + 0.35 * L_bub) & (z_mm <= z_tail + 0.65 * L_bub))[0]
                r_ints = []
                r_ext = np.append(r_half, R_MM)
                for iz in mid_idx:
                    p_ext = np.append(f_h[iz, :], 1.0)
                    cross = np.where((p_ext[:-1] < 0.5) & (p_ext[1:] >= 0.5))[0]
                    if cross.size > 0:
                        k = cross[-1]
                        frac = (0.5 - p_ext[k]) / (p_ext[k + 1] - p_ext[k] + 1e-12)
                        r_ints.append(r_ext[k] + frac * (r_ext[k + 1] - r_ext[k]))
                if r_ints:
                    film_um = (R_MM - float(np.mean(r_ints))) * 1e3

    return {
        "done": done,
        "r_eff": r_eff,
        "ub": float(np.mean(ub_vals)) if ub_vals else np.nan,
        "ub_std": float(np.std(ub_vals)) if ub_vals else np.nan,
        "j": float(np.mean(j_vals)) if j_vals else np.nan,
        "x_nose_end": xn_vals[-1] * 1e3 if xn_vals else np.nan,
        "L_D": L_over_D,
        "film_um": film_um,
    }

print(f"{'Case':<15} {'Done':<5} {'U_b (m/s)':<11} {'%vsL9':<8} {'J':<8} {'L/D':<6} {'film(um)':<9} {'z_nose(mm)'}")
print("-" * 78)

base_ub = np.nan
for name, rp, sp in cases:
    res = read_case(rp, sp)
    if res is None:
        print(f"{name:<15} MISSING")
        continue
    if name.startswith("Baseline"):
        base_ub = res["ub"]
    pct = ((res["ub"] - base_ub) / base_ub * 100.0) if np.isfinite(base_ub) and np.isfinite(res["ub"]) else np.nan
    print(f"{name:<15} {'Yes' if res['done'] else 'No':<5} {res['ub']:<11.5f} {pct:<+8.2f} "
          f"{res['j']:<8.4f} {res['L_D']:<6.2f} {res['film_um']:<9.1f} {res['x_nose_end']:.2f}")

print("\nPass criteria before launching sweep:")
print("  - check_L10 vs L9 : |%diff| <= 2.0%  (and trending closer to Bretherton ~0.02924 m/s)")
print("  - check_long vs L9: |%diff| <= 2.0%")
print("  - check_dt vs L9  : |%diff| <= 0.5%")
print("  - z_nose at t=0.4s: <= 25 mm (leaves >= 5.4 mm / ~1.4D outlet clearance)")