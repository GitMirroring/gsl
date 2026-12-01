/* regls/curve_common.c
 *
 * Copyright (C) 2026 Patrick Alken
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or (at
 * your option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
 */


/*
 * Private routines shared by curve.c and curvec.c (included by both): the
 * L-curve and its curvature, GCV and the marginal likelihood as functions
 * of the spectrum of the standard form (spectrum.c), and their optima on a
 * grid of lambda values
 */

/* criterion to minimize, as a function of lambda */
typedef double (*regls_criterion) (const double lambda, const void * params, const regls_spectrum * sp);

typedef struct
{
  gsl_regls_noise_type noise;
  double sigma;
} ml_params;

static int regls_curve_lambda_grid (gsl_vector * lambda, const regls_spectrum * sp);
static int regls_curve_lcurve (const gsl_vector * lambda, gsl_vector * rnorm, gsl_vector * snorm,
                               const regls_spectrum * sp);
static int regls_curve_kappa (const gsl_vector * lambda, gsl_vector * kappa, const regls_spectrum * sp);
static int regls_curve_corner (const gsl_vector * lambda, double * lambda_corner, int * edge,
                               const regls_spectrum * sp);
static int regls_curve_gcv (const gsl_vector * lambda, gsl_vector * G, const regls_spectrum * sp);
static int regls_curve_gcv_min (const gsl_vector * lambda, double * lambda_min, double * G_min,
                                int * edge, const regls_spectrum * sp);
static int regls_curve_ml (const gsl_regls_noise_type noise, const double sigma,
                           const gsl_vector * lambda, gsl_vector * logml, const regls_spectrum * sp);
static int regls_curve_ml_max (const gsl_regls_noise_type noise, const double sigma,
                               const gsl_vector * lambda, double * lambda_max, double * logml_max,
                               int * edge, const regls_spectrum * sp);
static void regls_scales (const regls_spectrum * sp, double * bscale, double * xscale);
static void regls_lcurve_norms (const double lambda, double * rnorm, double * snorm,
                                const regls_spectrum * sp);
static int check_grid (const gsl_vector * lambda);
static int check_noise (const gsl_regls_noise_type noise, const double sigma);
static int regls_optimize (regls_criterion f, const void * params, const gsl_vector * lambda,
                           double * lambda0, double * f0, int * edge, const regls_spectrum * sp);
static double regls_curvature (const double lambda, const regls_spectrum * sp);
static double crit_curvature (const double lambda, const void * params, const regls_spectrum * sp);
static double regls_gcv_root (const double lambda, const void * params, const regls_spectrum * sp);
static double regls_logml (const double lambda, const ml_params * mp, const regls_spectrum * sp);
static double crit_ml (const double lambda, const void * params, const regls_spectrum * sp);

static int
regls_curve_lambda_grid (gsl_vector * lambda, const regls_spectrum * sp)
{
  const size_t n = lambda->size;

  if (n < 2)
    {
      GSL_ERROR ("lambda must have at least 2 points", GSL_EBADLEN);
    }
  else
    {
      const double smax = gsl_vector_get (sp->S, 0);
      double smin = smax;
      size_t i;

      if (!(smax > 0.0))
        {
          GSL_ERROR ("standard form matrix is zero", GSL_EDOM);
        }

      for (i = 0; i < sp->ns; ++i)
        {
          const double si = gsl_vector_get (sp->S, i);
          if (si > 0.0)
            smin = si;
        }

      smin = GSL_MAX (smin, 16.0 * GSL_DBL_EPSILON * smax);

      /* all the singular values equal (to rounding, e.g. a double singular
         value of the real form of a complex problem): three decades */
      if (smin >= (1.0 - 64.0 * GSL_DBL_EPSILON) * smax)
        smin = 1.0e-3 * smax;

      for (i = 0; i < n; ++i)
        {
          const double t = (double) i / (n - 1.0);
          gsl_vector_set (lambda, i, smin * pow (smax / smin, t));
        }

      return GSL_SUCCESS;
    }
}

static int
regls_curve_lcurve (const gsl_vector * lambda, gsl_vector * rnorm, gsl_vector * snorm,
                    const regls_spectrum * sp)
{
  if (rnorm->size != lambda->size || snorm->size != lambda->size)
    {
      GSL_ERROR ("rnorm and snorm must have the length of lambda", GSL_EBADLEN);
    }
  else
    {
      size_t i;

      for (i = 0; i < lambda->size; ++i)
        {
          double r, s;

          regls_lcurve_norms (gsl_vector_get (lambda, i), &r, &s, sp);
          gsl_vector_set (rnorm, i, r);
          gsl_vector_set (snorm, i, s);
        }

      return GSL_SUCCESS;
    }
}

static int
regls_curve_kappa (const gsl_vector * lambda, gsl_vector * kappa, const regls_spectrum * sp)
{
  int status;

  if (kappa->size != lambda->size)
    {
      GSL_ERROR ("kappa must have the length of lambda", GSL_EBADLEN);
    }
  else
    {
      size_t i;

      status = check_grid (lambda);
      if (status)
        return status;

      for (i = 0; i < lambda->size; ++i)
        gsl_vector_set (kappa, i, regls_curvature (gsl_vector_get (lambda, i), sp));

      return GSL_SUCCESS;
    }
}

static int
regls_curve_corner (const gsl_vector * lambda, double * lambda_corner, int * edge,
                    const regls_spectrum * sp)
{
  double k;

  return regls_optimize (crit_curvature, NULL, lambda, lambda_corner, &k, edge, sp);
}

static int
regls_curve_gcv (const gsl_vector * lambda, gsl_vector * G, const regls_spectrum * sp)
{
  if (G->size != lambda->size)
    {
      GSL_ERROR ("G must have the length of lambda", GSL_EBADLEN);
    }
  else
    {
      size_t i;

      for (i = 0; i < lambda->size; ++i)
        {
          const double g = regls_gcv_root (gsl_vector_get (lambda, i), NULL, sp);
          gsl_vector_set (G, i, g * g);
        }

      return GSL_SUCCESS;
    }
}

static int
regls_curve_gcv_min (const gsl_vector * lambda, double * lambda_min, double * G_min,
                     int * edge, const regls_spectrum * sp)
{
  int status;

  /* the minimum of sqrt(G), whose values do not underflow for small residuals */
  {
    double g = 0.0;

    status = regls_optimize (regls_gcv_root, NULL, lambda, lambda_min, &g, edge, sp);
    *G_min = g * g;

    return status;
  }
}

static int
regls_curve_ml (const gsl_regls_noise_type noise, const double sigma,
                const gsl_vector * lambda, gsl_vector * logml, const regls_spectrum * sp)
{
  int status;
  ml_params mp;

  if (logml->size != lambda->size)
    {
      GSL_ERROR ("logml must have the length of lambda", GSL_EBADLEN);
    }

  status = check_noise (noise, sigma);
  if (status)
    return status;

  status = check_grid (lambda);
  if (status)
    return status;

  mp.noise = noise;
  mp.sigma = sigma;

  {
    size_t i;

    for (i = 0; i < lambda->size; ++i)
      gsl_vector_set (logml, i, regls_logml (gsl_vector_get (lambda, i), &mp, sp));
  }

  return GSL_SUCCESS;
}

static int
regls_curve_ml_max (const gsl_regls_noise_type noise, const double sigma,
                    const gsl_vector * lambda, double * lambda_max, double * logml_max,
                    int * edge, const regls_spectrum * sp)
{
  int status;
  ml_params mp;
  double f;

  status = check_noise (noise, sigma);
  if (status)
    return status;

  mp.noise = noise;
  mp.sigma = sigma;

  status = regls_optimize (crit_ml, &mp, lambda, lambda_max, &f, edge, sp);
  *logml_max = -f;

  return status;
}

/*
regls_scales()
  Scales of the sums of squares below, which are accumulated in scaled
form so that no scaling of the data or of the matrices can overflow or
underflow them:

  bscale = max (rho, max_i |beta_i|)
  xscale = max_{s_i > 0} |beta_i / s_i|
*/

static void
regls_scales (const regls_spectrum * sp, double * bscale, double * xscale)
{
  double bs = sp->rho, xs = 0.0;
  size_t i;

  for (i = 0; i < sp->ns; ++i)
    {
      const double si = gsl_vector_get (sp->S, i);
      const double bi = fabs (gsl_vector_get (sp->beta, i));

      bs = GSL_MAX (bs, bi);

      if (si > 0.0)
        xs = GSL_MAX (xs, bi / si);
    }

  *bscale = bs;
  *xscale = xs;
}

/* rnorm = ||y - X x|| and snorm = ||L (x - x0)|| of the solution for lambda */
static void
regls_lcurve_norms (const double lambda, double * rnorm, double * snorm, const regls_spectrum * sp)
{
  double bscale, xscale, r2 = 0.0, e2 = 0.0;
  size_t i;

  regls_scales (sp, &bscale, &xscale);

  if (bscale > 0.0)
    r2 = (sp->rho / bscale) * (sp->rho / bscale);

  for (i = 0; i < sp->ns; ++i)
    {
      const double si = gsl_vector_get (sp->S, i);
      const double bi = gsl_vector_get (sp->beta, i);
      double f, g;

      regls_filter (si, lambda, &f, &g);

      if (bscale > 0.0)
        {
          const double ri = g * (bi / bscale);
          r2 += ri * ri;
        }

      if (si > 0.0 && xscale > 0.0)
        {
          const double xi = f * ((bi / si) / xscale);
          e2 += xi * xi;
        }
    }

  *rnorm = bscale * sqrt (r2);
  *snorm = xscale * sqrt (e2);
}

static int
check_grid (const gsl_vector * lambda)
{
  size_t i;

  for (i = 0; i < lambda->size; ++i)
    {
      if (!(gsl_vector_get (lambda, i) > 0.0))
        {
          GSL_ERROR ("lambda values must be positive", GSL_EDOM);
        }
    }

  return GSL_SUCCESS;
}

static int
check_noise (const gsl_regls_noise_type noise, const double sigma)
{
  if (noise != GSL_REGLS_NOISE_KNOWN && noise != GSL_REGLS_NOISE_PROFILE)
    {
      GSL_ERROR ("unknown noise model", GSL_EINVAL);
    }
  else if (noise == GSL_REGLS_NOISE_KNOWN && !(sigma > 0.0))
    {
      GSL_ERROR ("sigma must be positive", GSL_EDOM);
    }

  return GSL_SUCCESS;
}

/*
regls_optimize()
  Minimize a criterion over lambda: the best value on the grid, refined by
a golden section search in log(lambda) between its neighbours

Inputs: f       - criterion
        params  - parameters of f
        lambda  - grid, increasing, length >= 3
        lambda0 - (output) minimizer
        f0      - (output) minimum
        edge    - (output) 0 if the minimum is inside the grid, -1 / +1 if it
                  is at its first / last point (the criterion still decreases
                  there; the grid does not bracket the optimum)
        w       - workspace
*/

static int
regls_optimize (regls_criterion f, const void * params, const gsl_vector * lambda,
                double * lambda0, double * f0, int * edge, const regls_spectrum * sp)
{
  const size_t n = lambda->size;
  const double gr = 0.5 * (sqrt (5.0) - 1.0);
  size_t i, ibest = 0;
  double best = GSL_POSINF;
  int status;

  if (n < 3)
    {
      GSL_ERROR ("lambda grid must have at least 3 points", GSL_EBADLEN);
    }

  status = check_grid (lambda);
  if (status)
    return status;

  for (i = 1; i < n; ++i)
    {
      if (!(gsl_vector_get (lambda, i) > gsl_vector_get (lambda, i - 1)))
        {
          GSL_ERROR ("lambda grid must be increasing", GSL_EINVAL);
        }
    }

  for (i = 0; i < n; ++i)
    {
      const double fi = f (gsl_vector_get (lambda, i), params, sp);

      if (fi < best)
        {
          best = fi;
          ibest = i;
        }
    }

  if (!(best < GSL_POSINF))
    {
      GSL_ERROR ("criterion is not finite on the lambda grid", GSL_EDOM);
    }

  if (ibest == 0 || ibest == n - 1)
    {
      *edge = (ibest == 0) ? -1 : 1;
      *lambda0 = gsl_vector_get (lambda, ibest);
      *f0 = best;
      return GSL_SUCCESS;
    }

  /* golden section search in t = log(lambda) on [t_{i-1}, t_{i+1}] */
  {
    double a = log (gsl_vector_get (lambda, ibest - 1));
    double b = log (gsl_vector_get (lambda, ibest + 1));
    double c = b - gr * (b - a);
    double d = a + gr * (b - a);
    double fc = f (exp (c), params, sp);
    double fd = f (exp (d), params, sp);
    size_t iter;

    for (iter = 0; iter < 100 && fabs (b - a) > 1.0e-10 * (1.0 + fabs (a)); ++iter)
      {
        if (fc < fd)
          {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = f (exp (c), params, sp);
          }
        else
          {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = f (exp (d), params, sp);
          }
      }

    if (fc < fd && fc < best)
      {
        *lambda0 = exp (c);
        *f0 = fc;
      }
    else if (fd < best)
      {
        *lambda0 = exp (d);
        *f0 = fd;
      }
    else
      {
        *lambda0 = gsl_vector_get (lambda, ibest);
        *f0 = best;
      }

    *edge = 0;
  }

  return GSL_SUCCESS;
}

/*
regls_curvature()
  Curvature of the L-curve (log ||y - X x||, log ||L (x - x0)||) at lambda > 0,
positive at the corner

Notes:
1) The curve is parametrized by t = log(lambda) (the curvature does not
depend on the parametrization, and the derivatives with respect to t do not
depend on the scale of lambda). With g = 1 - f,

  f' = df/dt = -2 f g,   f'' = 4 f g (g - f)

and the derivatives of r2 = ||y - X x||^2 and e2 = ||L (x - x0)||^2 are

  r2'  = -2 sum g f' beta^2,   r2'' = 2 sum (f'^2 - g f'') beta^2
  e2'  =  2 sum f f' xi^2,     e2'' = 2 sum (f'^2 + f f'') xi^2

with xi = beta / s. The curve (X, Y) = (log(r2), log(e2)) / 2 has curvature
(X' Y'' - X'' Y') / (X'^2 + Y'^2)^(3/2).

2) Only the ratios r2'/r2, r2''/r2, e2'/e2 and e2''/e2 are needed, so beta
and xi are scaled (regls_scales())
*/

static double
regls_curvature (const double lambda, const regls_spectrum * sp)
{
  double bscale, xscale;
  double r2, e2 = 0.0, dr2 = 0.0, de2 = 0.0, ddr2 = 0.0, dde2 = 0.0;
  double X1, X2, Y1, Y2;
  size_t i;

  regls_scales (sp, &bscale, &xscale);

  if (!(bscale > 0.0 && xscale > 0.0))
    return GSL_NAN;

  r2 = (sp->rho / bscale) * (sp->rho / bscale);

  for (i = 0; i < sp->ns; ++i)
    {
      const double si = gsl_vector_get (sp->S, i);
      const double bi = gsl_vector_get (sp->beta, i) / bscale;
      const double b2 = bi * bi;

      if (si > 0.0)
        {
          const double xi = (gsl_vector_get (sp->beta, i) / si) / xscale;
          const double xi2 = xi * xi;
          double f, g, f1, f2;

          regls_filter (si, lambda, &f, &g);
          f1 = -2.0 * f * g;
          f2 = 4.0 * f * g * (g - f);

          r2 += g * g * b2;
          e2 += f * f * xi2;
          dr2 += -2.0 * g * f1 * b2;
          ddr2 += 2.0 * (f1 * f1 - g * f2) * b2;
          de2 += 2.0 * f * f1 * xi2;
          dde2 += 2.0 * (f1 * f1 + f * f2) * xi2;
        }
      else
        {
          r2 += b2;
        }
    }

  if (!(r2 > 0.0 && e2 > 0.0))
    return GSL_NAN;

  X1 = 0.5 * dr2 / r2;
  X2 = 0.5 * ddr2 / r2 - 0.5 * (dr2 / r2) * (dr2 / r2);
  Y1 = 0.5 * de2 / e2;
  Y2 = 0.5 * dde2 / e2 - 0.5 * (de2 / e2) * (de2 / e2);

  return (X1 * Y2 - X2 * Y1) / pow (X1 * X1 + Y1 * Y1, 1.5);
}

static double
crit_curvature (const double lambda, const void * params, const regls_spectrum * sp)
{
  const double k = regls_curvature (lambda, sp);
  (void) params;
  return gsl_isnan (k) ? GSL_POSINF : -k;
}

/*
regls_gcv_root()
  sqrt(G(lambda)), G(lambda) = ||y - X x||^2 / (M - trace(H))^2; +Inf if
M <= trace(H)
*/

static double
regls_gcv_root (const double lambda, const void * params, const regls_spectrum * sp)
{
  const double den = (double) sp->M - regls_trace (lambda, sp);
  double rnorm, snorm;

  (void) params;

  if (!(den > 0.0))
    return GSL_POSINF;

  regls_lcurve_norms (lambda, &rnorm, &snorm, sp);

  return rnorm / den;
}

/*
regls_logml()
  Log marginal likelihood log N(y | lambda) of the Gaussian model

  y = X x + e,  e ~ N(0, sigma^2 I),  L (x - x0) ~ N(0, sigma^2 / lambda^2 I)

With Meff = M - nnull data dimensions (the null space of L has a flat prior
and is integrated out, as in REML), and in the SVD of the standard form,

  -2 log N = sum_{s_i>0} [ beta_i^2 lambda^2 / (sigma^2 (lambda^2 + s_i^2))
                           + log((lambda^2 + s_i^2) / lambda^2) ]
             + (sum_{s_i=0} beta_i^2 + rho^2) / sigma^2 + Meff log(2 pi sigma^2)

For GSL_REGLS_NOISE_PROFILE, sigma^2 is replaced by its maximum likelihood
estimate Q / Meff, where Q = ||y - X x||^2 + lambda^2 ||L (x - x0)||^2 is the
sum of the first and third terms for sigma = 1. With nnull > 0 the value is
defined up to a constant independent of lambda.

For a complex problem (sp->cplx) the noise and the prior are circular
complex Gaussian, E|e_i|^2 = sigma^2: the likelihood is that of the real
problem of twice the size with noise variance sigma^2 / 2, and

  -log N = sum_{s_i>0} [ |beta_i|^2 lambda^2 / (sigma^2 (lambda^2 + s_i^2))
                         + log((lambda^2 + s_i^2) / lambda^2) ]
           + (sum_{s_i=0} |beta_i|^2 + rho^2) / sigma^2 + Meff log(pi sigma^2)

with the same estimate Q / Meff of sigma^2 for GSL_REGLS_NOISE_PROFILE
*/

static double
regls_logml (const double lambda, const ml_params * mp, const regls_spectrum * sp)
{
  const double Meff = (double) sp->M - (double) sp->nnull;
  const double c = sp->cplx ? 1.0 : 0.5;              /* -log N = (1/c) * ... */
  const double ln2pi = sp->cplx ? log (M_PI) : log (2.0 * M_PI);
  double bscale, xscale, Q = 0.0, logdet = 0.0;
  size_t i;

  /* Q / bscale^2 and the log determinant, from the ratios of lambda and s_i */
  regls_scales (sp, &bscale, &xscale);

  if (bscale > 0.0)
    Q = (sp->rho / bscale) * (sp->rho / bscale);

  for (i = 0; i < sp->ns; ++i)
    {
      const double si = gsl_vector_get (sp->S, i);
      const double bi = (bscale > 0.0) ? gsl_vector_get (sp->beta, i) / bscale : 0.0;

      if (si > 0.0)
        {
          double f, g;

          regls_filter (si, lambda, &f, &g);
          Q += bi * bi * g;

          /* log((lambda^2 + s^2) / lambda^2) = -log(g) */
          if (lambda <= si)
            {
              const double q = lambda / si;
              logdet += gsl_log1p (q * q) - 2.0 * log (q);
            }
          else
            {
              const double p = si / lambda;
              logdet += gsl_log1p (p * p);
            }
        }
      else
        {
          Q += bi * bi;
        }
    }

  if (mp->noise == GSL_REGLS_NOISE_KNOWN)
    {
      const double bs = bscale / mp->sigma;
      return -c * (bs * bs * Q + logdet + Meff * (ln2pi + 2.0 * log (mp->sigma)));
    }
  else
    {
      if (!(Q > 0.0 && Meff > 0.0))
        return GSL_NAN;

      return -c * (Meff * (ln2pi - log (Meff) + 2.0 * log (bscale) + log (Q)) + Meff + logdet);
    }
}

static double
crit_ml (const double lambda, const void * params, const regls_spectrum * sp)
{
  const double l = regls_logml (lambda, (const ml_params *) params, sp);
  return gsl_isnan (l) ? GSL_POSINF : -l;
}
