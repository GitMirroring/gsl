/* linalg/householdercomplex_common.c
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
 * Complex Householder routines shared by several files of the linalg
 * module; this file is included by them
 */

#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_blas.h>

/*
householder_complex_transform()
  Compute a complex Householder reflector H = I - tau v v^H, v = [ 1 ; u ],
such that

H^H [ alpha ] = [ beta ]
    [   x   ]   [   0  ]

with beta real

Inputs: alpha - on input, first element alpha; on output, beta
        x     - on input, the other elements x (may be NULL for a vector of
                length 1); on output, u
Return: tau

Notes:
1) tau = 0 (H = I) when x = 0 and alpha is real; otherwise
beta = -sign(Re alpha) || [ alpha ; x ] ||, tau = (beta - alpha) / beta and
u = x / (alpha - beta), with 1 <= Re(tau) <= 2 and |tau - 1| <= 1 (the
convention of LAPACK ZLARFG)

2) If |beta| is below DBL_MIN / DBL_EPSILON, alpha and x are scaled up by
powers of 2 (at most 20 times) until it is not, and beta is scaled back
at the end, so that u is accurate and 1/(alpha - beta) does not overflow
for tiny (subnormal) data
*/

static gsl_complex
householder_complex_transform (gsl_complex * alpha, gsl_vector_complex * x)
{
  const double safmin = GSL_DBL_MIN / GSL_DBL_EPSILON;
  const double rsafmn = 1.0 / safmin;
  double ar = GSL_REAL (*alpha);
  double ai = GSL_IMAG (*alpha);
  double xnorm = (x != NULL) ? gsl_blas_dznrm2 (x) : 0.0;
  double beta;
  gsl_complex tau, s;
  int knt = 0;

  if (xnorm == 0.0 && ai == 0.0)
    {
      return GSL_COMPLEX_ZERO; /* H = I */
    }

  beta = -((ar >= 0.0) ? 1.0 : -1.0) * gsl_hypot3 (ar, ai, xnorm);

  if (fabs (beta) < safmin)
    {
      /* scale up, so that beta and 1/(alpha - beta) are accurate */
      do
        {
          ++knt;

          if (x != NULL)
            gsl_blas_zdscal (rsafmn, x);

          beta *= rsafmn;
          ar *= rsafmn;
          ai *= rsafmn;
        }
      while (fabs (beta) < safmin && knt < 20);

      xnorm = (x != NULL) ? gsl_blas_dznrm2 (x) : 0.0;
      beta = -((ar >= 0.0) ? 1.0 : -1.0) * gsl_hypot3 (ar, ai, xnorm);
    }

  GSL_SET_COMPLEX (&tau, (beta - ar) / beta, -ai / beta);

  /* u = x / (alpha - beta); |alpha - beta| >= |beta| >= safmin */
  if (x != NULL)
    {
      GSL_SET_COMPLEX (&s, ar - beta, ai);
      gsl_blas_zscal (gsl_complex_inverse (s), x);
    }

  /* undo the scaling of beta */
  while (knt-- > 0)
    beta *= safmin;

  GSL_SET_COMPLEX (alpha, beta, 0.0);

  return tau;
}
