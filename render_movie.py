import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import animation

FRAME_DIR = "movie_run/frames"
RES_FILE = "movie_run/results.txt"
OUT_MP4 = "taylor_bubble.mp4"

# Load metadata
with open(os.path.join(FRAME_DIR, "meta.txt")) as fh:
    parts = fh.readline().split()
nx, ny = int(parts[0]), int(parts[1])
L_DOMAIN, R_TUBE, V_l, V_g, V_tp = map(float, parts[2:])

# Load frame index log
log_data = np.loadtxt(os.path.join(FRAME_DIR, "frames_log.txt"))
if log_data.ndim == 1:
    log_data = log_data[None, :]
f_ids = log_data[:, 0].astype(int)
f_times = log_data[:, 1]
f_xc = log_data[:, 2]
f_xnose = log_data[:, 3]

# Load solver log for exact U_b(t) and J(t)
t_res, ub_res, j_res = [], [], []
with open(RES_FILE) as fh:
    for line in fh:
        m = re.search(r"t=([0-9.eE+-]+).*?U_b=([0-9.eE+-]+).*?J=([0-9.eE+-]+)", line)
        if m:
            t_res.append(float(m.group(1)))
            ub_res.append(float(m.group(2)))
            j_res.append(float(m.group(3)))
t_res = np.array(t_res)
ub_res = np.array(ub_res)
j_res = np.array(j_res)

# Grid coordinates (vertical tube: z upward, r radial)
z_m = (np.arange(nx) + 0.5) * (L_DOMAIN / nx)
r_m = (np.arange(ny) + 0.5) * (R_TUBE / ny)
z_mm = z_m * 1e3
r_mm = r_m * 1e3
r_full = np.concatenate([-r_mm[::-1], r_mm])
R_mm = R_TUBE * 1e3
L_mm = L_DOMAIN * 1e3

# Reference scales
vmax_uz_cm = 2.0 * V_tp * 100.0
eq8_cm = (0.971 * V_tp + 0.0034) * 100.0
psi_scale = 0.125 * V_tp * (R_TUBE ** 2)
pos_levels = np.array([0.03, 0.08, 0.16, 0.28, 0.42, 0.58, 0.76]) * psi_scale
neg_levels = np.array([-0.35, -0.18, -0.08, -0.03]) * psi_scale

def load_frame(fid):
    raw = np.fromfile(os.path.join(FRAME_DIR, f"frame_{fid:04d}.bin"), dtype=np.float32)
    raw = raw.reshape(nx, ny, 3)
    f_fld = np.clip(np.nan_to_num(raw[:, :, 0], nan=1.0), 0.0, 1.0)
    uz = np.nan_to_num(raw[:, :, 1], nan=0.0)
    return f_fld, uz

def compute_psi(uz, ub_now):
    # Exact axisymmetric Stokes streamfunction in bubble frame: psi = int_0^r r'(u_z - U_b) dr'
    integrand = r_m[None, :] * (uz - ub_now)
    r_ext = np.concatenate([[0.0], r_m])
    int_ext = np.concatenate([np.zeros((nx, 1)), integrand], axis=1)
    psi = np.cumsum(0.5 * (int_ext[:, :-1] + int_ext[:, 1:]) * np.diff(r_ext)[None, :], axis=1)
    return psi

# Figure setup: 1440 x 768 px (even dimensions for H.264 yuv420p)
fig = plt.figure(figsize=(10.5, 7.0), dpi=120, facecolor="white")
gs = fig.add_gridspec(
    2, 3,
    width_ratios=[0.90, 1.25, 1.85],
    height_ratios=[1.15, 0.85],
    hspace=0.36, wspace=0.36,
    left=0.075, right=0.965, top=0.815, bottom=0.175
)

ax1 = fig.add_subplot(gs[:, 0])
ax2 = fig.add_subplot(gs[:, 1])
ax3 = fig.add_subplot(gs[0, 2])
ax4 = fig.add_subplot(gs[1, 2])

# Persistent colorbars aligned under ax1 and ax2
p1 = ax1.get_position()
p2 = ax2.get_position()
cax1 = fig.add_axes([p1.x0, 0.055, p1.width, 0.022])
cax2 = fig.add_axes([p2.x0, 0.055, p2.width, 0.022])

sm1 = plt.cm.ScalarMappable(norm=plt.Normalize(0.0, vmax_uz_cm), cmap="viridis")
cb1 = fig.colorbar(sm1, cax=cax1, orientation="horizontal")
cb1.set_label("Axial velocity $u_z$ (cm/s)", fontsize=8.5, labelpad=2)
cb1.ax.tick_params(labelsize=7.5)

sm2 = plt.cm.ScalarMappable(norm=plt.Normalize(-3.0, 3.0), cmap="RdBu_r")
cb2 = fig.colorbar(sm2, cax=cax2, orientation="horizontal")
cb2.set_label("$u_z - U_b$ (cm/s, left half)", fontsize=8.5, labelpad=2)
cb2.ax.tick_params(labelsize=7.5)

fig.suptitle(
    "Axisymmetric Taylor Slug Flow — Basilisk VOF (L9, 3.8 mm ID Tube)",
    fontsize=13, weight="bold", color="#0f172a", y=0.960
)
fig.text(
    0.5, 0.916,
    f"$V_l = {V_l*100:.2f}$ cm/s  |  $V_g = {V_g*100:.2f}$ cm/s  |  "
    f"$V_{{tp}} = {V_tp*100:.2f}$ cm/s  |  Rohilla et al. (2024)  |  film ~15.7 µm (sub-grid in plot)",
    ha="center", fontsize=9.2, color="#475569"
)

def draw_frame(idx):
    fid = f_ids[idx]
    t = f_times[idx]
    xc_mm = f_xc[idx] * 1e3
    xn_mm = f_xnose[idx] * 1e3

    ub_now = float(np.interp(t, t_res, ub_res))
    j_now = float(np.interp(t, t_res, j_res))
    f_fld, uz = load_frame(fid)
    f_full = np.concatenate([f_fld[:, ::-1], f_fld], axis=1)
    uz_cm_full = np.concatenate([uz[:, ::-1], uz], axis=1) * 100.0
    urel_cm = (uz - ub_now) * 100.0
    psi = compute_psi(uz, ub_now)
    psi_masked = np.ma.masked_where(f_fld < 0.35, psi)

    # Zoom window (13 mm tall, clamped within domain)
    win_h = 10.5
    z_lo = max(0.0, xc_mm - 4.0)
    z_hi = z_lo + win_h
    if z_hi > L_mm:
        z_hi = L_mm
        z_lo = max(0.0, z_hi - win_h)

    # Panel 1: Full vertical tube
    ax1.clear()
    ax1.pcolormesh(r_full, z_mm, uz_cm_full, cmap="viridis",
                   vmin=0.0, vmax=vmax_uz_cm, shading="gouraud", rasterized=True)
    ax1.contourf(r_full, z_mm, f_full, levels=[-0.5, 0.5], colors=["#f8fafc"], zorder=4)
    ax1.contour(r_full, z_mm, f_full, levels=[0.5], colors=["#0f172a"], linewidths=1.1, zorder=5)
    rect = patches.Rectangle((-R_mm, z_lo), 2 * R_mm, z_hi - z_lo,
                             linewidth=1.3, edgecolor="#facc15", facecolor="none",
                             linestyle="--", zorder=6)
    ax1.add_patch(rect)
    ax1.set_xlim(-R_mm, R_mm)
    ax1.set_ylim(0.0, L_mm)
    ax1.set_xlabel("$r$ (mm)", fontsize=9)
    ax1.set_ylabel("Axial position $z$ (mm)", fontsize=9)
    ax1.set_title("Full Tube\n(radial magnified)", fontsize=9.5, weight="bold")
    ax1.tick_params(labelsize=8)

    # Panel 2: Zoomed bubble frame (left: u_z - U_b, right: psi streamlines)
    ax2.clear()
    ax2.set_facecolor("#f8fafc")
    ax2.pcolormesh(-r_mm[::-1], z_mm, urel_cm[:, ::-1], cmap="RdBu_r",
                   vmin=-3.0, vmax=3.0, shading="gouraud", rasterized=True)
    ax2.contour(r_mm, z_mm, psi_masked, levels=pos_levels,
                colors=["#0f172a"], linewidths=0.85, zorder=2)
    ax2.contour(r_mm, z_mm, psi_masked, levels=neg_levels,
                colors=["#dc2626"], linewidths=0.75, linestyles="dashed", zorder=2)
    ax2.contour(r_mm, z_mm, psi_masked, levels=[0.0],
                colors=["#475569"], linewidths=0.9, linestyles="dotted", zorder=2)
    ax2.contourf(r_full, z_mm, f_full, levels=[-0.5, 0.5], colors=["#ffffff"], zorder=4)
    ax2.contour(r_full, z_mm, f_full, levels=[0.5], colors=["#0f172a"], linewidths=1.8, zorder=5)
    ax2.axvline(0.0, color="#64748b", lw=0.75, ls="--", zorder=3)
    ax2.axvline(-R_mm, color="#0f172a", lw=2.2, zorder=6)
    ax2.axvline(R_mm, color="#0f172a", lw=2.2, zorder=6)
    ax2.text(-R_mm * 0.5, z_lo + 0.30, "$u_z-U_b$", ha="center", va="bottom",
             fontsize=6.8, weight="bold", color="#0f172a",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=7)
    ax2.text(R_mm * 0.5, z_lo + 0.30, "$\\psi$", ha="center", va="bottom",
             fontsize=7.2, weight="bold", color="#0f172a",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=7)
    ax2.set_xlim(-R_mm, R_mm)
    ax2.set_ylim(z_lo, z_hi)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel("$r$ (mm)", fontsize=9)
    ax2.set_ylabel("Axial position $z$ (mm)", fontsize=9)
    ax2.set_title("True 1:1 Scale\n(rel. vel. | Taylor vortex)", fontsize=9.5, weight="bold")
    ax2.tick_params(labelsize=8)

    # Panel 3: Live U_b(t) settling curve
    ax3.clear()
    mask = t_res <= t + 1e-6
    if np.any(mask):
        ax3.plot(t_res[mask], ub_res[mask] * 100.0, color="#0f172a", lw=2.0, label="$U_b(t)$ Basilisk")
        ax3.scatter([t_res[mask][-1]], [ub_res[mask][-1] * 100.0], color="#dc2626", s=38, zorder=5)
    ax3.axhline(V_tp * 100.0, color="#64748b", ls="--", lw=1.2, label=f"$V_{{tp}} = {V_tp*100:.2f}$ cm/s")
    ax3.axhline(eq8_cm, color="#2563eb", ls=":", lw=1.4, label=f"Eq. (8) ref. $= {eq8_cm:.2f}$ cm/s")
    ax3.set_xlim(0.0, 0.405)
    ax3.set_ylim(1.5, 4.0)
    ax3.set_xlabel("Time $t$ (s)", fontsize=9)
    ax3.set_ylabel("$U_b$ (cm/s)", fontsize=9)
    ax3.set_title("Bubble Velocity Settling", fontsize=9.5, weight="bold")
    ax3.grid(True, alpha=0.28)
    ax3.axvspan(0.0, 0.05, color="#e2e8f0", alpha=0.55, zorder=0)
    ax3.text(0.055, 3.80, "t < 0.05 s:\ninit. relaxation", fontsize=6.6, color="#475569", va="top")
    ax3.legend(fontsize=7.3, loc="lower right")
    ax3.tick_params(labelsize=8)

    # Panel 4: Live metrics readout card
    ax4.clear()
    ax4.axis("off")
    ax4.add_patch(patches.FancyBboxPatch(
        (0.02, 0.04), 0.96, 0.92,
        boxstyle="round,pad=0.03,rounding_size=0.04",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2,
        transform=ax4.transAxes
    ))
    txt = (
        f"Live State  (frame {idx+1}/{len(f_ids)})\n"
        f"──────────────────────────\n"
        f"t            = {t:6.3f} s\n"
        f"U_b          = {ub_now*100:6.3f} cm/s\n"
        f"U_b / V_tp   = {ub_now/V_tp:6.4f}\n"
        f"J (2-Ub/Vl)  = {j_now:+6.4f}\n"
        f"z_nose       = {xn_mm:6.2f} mm\n"
        f"──────────────────────────\n"
        f"Isolated bubble · L9 mesh"
    )
    ax4.text(0.09, 0.50, txt, transform=ax4.transAxes,
             va="center", ha="left", fontsize=9.2,
             family="monospace", color="#0f172a")

ani = animation.FuncAnimation(fig, draw_frame, frames=len(f_ids), interval=62, blit=False)
writer = animation.FFMpegWriter(
    fps=16,
    codec="libx264",
    bitrate=-1,
    extra_args=["-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
)
print(f"Rendering {len(f_ids)} frames to {OUT_MP4} ...")
ani.save(OUT_MP4, writer=writer, dpi=120)
print(f"Done! Saved {OUT_MP4}")
