#define FILTERED 1
#include "axi.h"
#include "navier-stokes/centered.h"
#include "two-phase.h"
#include "tension.h"

#define D_TUBE   3.8e-3
#define R_TUBE   (D_TUBE/2.)
#define RHO_L    1004.5
#define MU_L     1.118e-3
#define RHO_G    1.4
#define MU_G     2.04e-5
#define SIGMA    0.075
#define GRAVITY  9.81

// Operating point (edit these two lines for each Vg, Vl sweep)
double V_l = 0.0160;
double V_g = 0.0128;
double V_tp;

// 8*D = 16*R aligns y = R_TUBE exactly with a grid face for levels >= 5
#define L_DOMAIN (8.0 * D_TUBE)
#define L_BUBBLE (1.8 * D_TUBE)
#define R_BUBBLE (0.75 * R_TUBE)

int maxlevel = 10;
int minlevel = 5;

u.n[left]   = dirichlet(2.*V_tp*(1. - sq(y/R_TUBE)));
u.t[left]   = dirichlet(0.);
p[left]     = neumann(0.);
f[left]     = 1.;

u.n[right]  = neumann(0.);
u.t[right]  = neumann(0.);
p[right]    = dirichlet(0.);

u.n[top]    = dirichlet(0.);
u.t[top]    = dirichlet(0.);
f[top]      = 1.;  // Hydrophilic glass wall (complete wetting)

int main() {
  V_tp = V_l + V_g;
  size (L_DOMAIN);
  origin (0., 0.);
  init_grid (1 << minlevel);

  rho1 = RHO_L;  mu1 = MU_L;
  rho2 = RHO_G;  mu2 = MU_G;
  f.sigma = SIGMA;

  DT = 5e-6;
  CFL = 0.25;
  TOLERANCE = 1e-4;

  const face vector g[] = {-GRAVITY, 0.};
  a = g;

  run();
}

event init (t = 0) {
  mask (y > R_TUBE ? top : none);

  double x_center = 2.0 * D_TUBE;
  double half_cyl = (L_BUBBLE - 2.*R_BUBBLE) / 2.;

  // Refine around initial bubble before fraction()
  refine (y < R_TUBE && x > x_center - 0.8*L_BUBBLE && x < x_center + 0.8*L_BUBBLE && level < maxlevel);

  fraction (f, sqrt(sq(max(fabs(x - x_center) - half_cyl, 0.)) + sq(y)) - R_BUBBLE);

  foreach() {
    u.x[] = 2.*V_tp*(1. - sq(y/R_TUBE));
    u.y[] = 0.;
  }

  // Verify exact wall alignment and effective inlet velocity
  double r_eff = 0.;
  foreach (reduction(max:r_eff))
    if (y + Delta/2. > r_eff) r_eff = y + Delta/2.;
  double V_inlet_eff = V_tp * (2. - sq(r_eff / R_TUBE));

  fprintf (stdout, "# CHECK: R_TUBE=%.6f  R_eff=%.6f  V_tp=%.5f  V_inlet_eff=%.5f\n",
           R_TUBE, r_eff, V_tp, V_inlet_eff);
  fflush (stdout);
}

event adapt (i++) {
  adapt_wavelet ({f, u.x, u.y}, (double[]){1e-2, 1e-3, 1e-3}, maxlevel, minlevel);
}

event diag (i++) {
  double umax = 0., xm = 0., ym = 0.;
  foreach() {
    double m = sqrt(sq(u.x[]) + sq(u.y[]));
    if (m > umax) {
      umax = m;
      xm = x;
      ym = y;
    }
  }
  if (i <= 45 || dt < 1e-6 || i % 500 == 0) {
    fprintf (stderr, "DIAG i=%d t=%.6g dt=%.3e umax=%.3e at (%.5f,%.5f) mgp.i=%d resa=%.2e\n",
             i, t, dt, umax, xm, ym, mgp.i, mgp.resa);
    fflush (stderr);
  }
}

event logfile (i += 250) {
  double x_b = 0., vol_g = 0., x_nose = 0.;

  foreach (reduction(+:x_b) reduction(+:vol_g) reduction(max:x_nose)) {
    double g_frac = (1. - f[]) * dv();
    x_b += x * g_frac;
    vol_g += g_frac;
    if (f[] < 0.5 && x > x_nose)
      x_nose = x;
  }

  static double x_prev = 0., t_prev = 0.;
  double x_c = (vol_g > 0.) ? x_b / vol_g : 0.;

  if (i > 0 && t > t_prev && vol_g > 0.) {
    double U_b = (x_c - x_prev) / (t - t_prev);
    double J_val = 2.0 - (U_b / V_l);
    double u_rel_0 = 2.0 * V_tp - U_b;

    fprintf (stdout, "i=%d  t=%.4f  x_nose=%.4f  U_b=%.5f  V_tp=%.5f  J=%.4f  u_rel_0=%.5f\n",
             i, t, x_nose, U_b, V_tp, J_val, u_rel_0);
    fflush (stdout);
  }

  x_prev = x_c;
  t_prev = t;
}

event end (t = 0.4) {
  // Export uniform half-tube field snapshot for Python streamline plotting
  FILE * fp = fopen ("snapshot.txt", "w");
  if (fp) {
    int nx = 512, ny = 64;
    double dx = L_DOMAIN / nx, dy = R_TUBE / ny;
    for (int ii = 0; ii < nx; ii++) {
      double xx = (ii + 0.5) * dx;
      for (int jj = 0; jj < ny; jj++) {
        double yy = (jj + 0.5) * dy;
        fprintf (fp, "%g %g %g %g %g\n",
                 xx, yy, interpolate (f, xx, yy),
                 interpolate (u.x, xx, yy), interpolate (u.y, xx, yy));
      }
    }
    fclose (fp);
    fprintf (stdout, "Done! Saved snapshot.txt\n");
  } else {
    fprintf (stderr, "Warning: could not open snapshot.txt for writing\n");
  }
  fflush (stdout);
}