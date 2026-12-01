/* regls/spectrum.c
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
 * Private routines shared by the real and complex regularized least
 * squares (included by common.c and commonc.c): the singular values s_i
 * of the standard form matrix and the magnitudes |beta_i| of the
 * coefficients of its right hand side, of which the regularized solutions'
 * residual and solution norms, the trace of the influence matrix and the
 * criteria for lambda (curve_common.c) are functions
 *
 * With filter factors f_i = s_i^2 / (s_i^2 + lambda^2),
 *
 *   ||y - X x||^2      = sum ((1 - f_i) |beta_i|)^2 + rho^2
 *   ||L (x - x0)||^2   = sum (f_i |beta_i| / s_i)^2
 *   trace of influence = sum f_i + nnull
 */

typedef struct
{
  size_t M;              /* number of data rows */
  size_t ns;             /* number of standard form parameters */
  size_t nnull;          /* dimension of the null space of L */
  double rho;            /* residual norm outside the reduced system */
  const gsl_vector * S;  /* singular values, length >= ns */
  const gsl_vector * beta; /* beta_i (real problem) or |beta_i| (complex), length >= ns */
  int cplx;              /* 1 for a complex problem (marginal likelihood) */
} regls_spectrum;

static void regls_filter (const double s, const double lambda, double * f, double * g);
static double regls_trace (const double lambda, const regls_spectrum * sp);

/*
regls_filter()
  Filter factor f = s^2 / (s^2 + lambda^2) and g = 1 - f, from the ratio of
lambda and s: no overflow or underflow of the squares for any scale of the
problem, and g without cancellation. f = 0 for s = 0.
*/

static void
regls_filter (const double s, const double lambda, double * f, double * g)
{
  if (s == 0.0)
    {
      *f = 0.0;
      *g = 1.0;
    }
  else if (lambda <= s)
    {
      const double q = lambda / s;
      const double d = 1.0 + q * q;

      *f = 1.0 / d;
      *g = q * q / d;
    }
  else
    {
      const double p = s / lambda;
      const double d = 1.0 + p * p;

      *f = p * p / d;
      *g = 1.0 / d;
    }
}

/* trace of the influence matrix, sum f_i + nnull */
static double
regls_trace (const double lambda, const regls_spectrum * sp)
{
  double sum = (double) sp->nnull;
  size_t i;

  for (i = 0; i < sp->ns; ++i)
    {
      double f, g;

      regls_filter (gsl_vector_get (sp->S, i), lambda, &f, &g);
      sum += f;
    }

  return sum;
}
