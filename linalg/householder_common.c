/* linalg/householder_common.c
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
 * Real Householder routines shared by several files of the linalg module;
 * this file is included by them (householdercomplex_common.c has the
 * complex ones)
 */

#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_blas.h>

/*
householder_transform()
  Compute a Householder reflector H = I - tau v v^T, v = [ 1 ; u ], such
that

H [ alpha ] = [ beta ]
  [   x   ]   [   0  ]

Inputs: alpha - on input, first element alpha; on output, beta
        x     - on input, the other elements x (may be NULL for a vector of
                length 1); on output, u
Return: tau

Notes:
1) tau = 0 (H = I) when x = 0; otherwise beta = -sign(alpha) ||[alpha ; x]||,
tau = (beta - alpha) / beta and u = x / (alpha - beta), with 1 <= tau <= 2

2) If |beta| is below DBL_MIN / DBL_EPSILON, alpha and x are scaled up by
powers of 2 (at most 20 times) until it is not, and beta is scaled back
at the end, so that u is accurate and 1/(alpha - beta) does not overflow
for tiny (subnormal) data (as LAPACK DLARFG)
*/

static double
householder_transform (double * alpha, gsl_vector * x)
{
  const double safmin = GSL_DBL_MIN / GSL_DBL_EPSILON;
  const double rsafmn = 1.0 / safmin;
  double a = *alpha;
  double xnorm = (x != NULL) ? gsl_blas_dnrm2 (x) : 0.0;
  double beta, tau;
  int knt = 0;

  if (xnorm == 0.0)
    {
      return 0.0; /* H = I */
    }

  beta = -((a >= 0.0) ? 1.0 : -1.0) * gsl_hypot (a, xnorm);

  if (fabs (beta) < safmin)
    {
      /* scale up, so that beta and 1/(alpha - beta) are accurate */
      do
        {
          ++knt;
          gsl_blas_dscal (rsafmn, x);
          beta *= rsafmn;
          a *= rsafmn;
        }
      while (fabs (beta) < safmin && knt < 20);

      xnorm = gsl_blas_dnrm2 (x);
      beta = -((a >= 0.0) ? 1.0 : -1.0) * gsl_hypot (a, xnorm);
    }

  tau = (beta - a) / beta;

  /* u = x / (alpha - beta); |alpha - beta| >= |beta| >= safmin */
  gsl_blas_dscal (1.0 / (a - beta), x);

  /* undo the scaling of beta */
  while (knt-- > 0)
    beta *= safmin;

  *alpha = beta;

  return tau;
}
