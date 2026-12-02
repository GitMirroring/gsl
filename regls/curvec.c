/* regls/curvec.c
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
 * Choice of the regularization parameter of a complex problem: the
 * functions of curve.c, on the spectrum of the complex standard form
 * (curve_common.c)
 */

#include <config.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_tsqr.h>
#include <gsl/gsl_regls.h>

#include "commonc.c"
#include "curve_common.c"

/*
gsl_regls_complex_lambda_grid()
  Logarithmically spaced values of lambda from the smallest positive
singular value of the standard form (at least 16 eps s_max) to s_max

Inputs: lambda - (output) grid, length n >= 2
        w      - workspace
*/

int
gsl_regls_complex_lambda_grid (gsl_vector * lambda, gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_lambda_grid (lambda, &sp);
}

/*
gsl_regls_complex_lcurve()
  L-curve: residual and solution norms of the regularized solutions

Inputs: lambda - values of lambda >= 0
        rnorm  - (output) residual norms ||y - X x||
        snorm  - (output) solution norms ||L (x - x0)||
        w      - workspace
*/

int
gsl_regls_complex_lcurve (const gsl_vector * lambda, gsl_vector * rnorm, gsl_vector * snorm,
                          gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_lcurve (lambda, rnorm, snorm, &sp);
}

int
gsl_regls_complex_lcurve_curvature (const gsl_vector * lambda, gsl_vector * kappa,
                                    gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_kappa (lambda, kappa, &sp);
}

/*
gsl_regls_complex_lcurve_corner()
  Corner of the L-curve: the lambda of maximum curvature, searched on the
grid (increasing, at least 3 points) and refined between its neighbours

Inputs: lambda        - grid
        lambda_corner - (output) lambda at the corner
        edge          - (output) 0, or -1 / +1 if the maximum is at the first /
                        last grid point
        w             - workspace
*/

int
gsl_regls_complex_lcurve_corner (const gsl_vector * lambda, double * lambda_corner, int * edge,
                                 gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_corner (lambda, lambda_corner, edge, &sp);
}

int
gsl_regls_complex_gcv_curve (const gsl_vector * lambda, gsl_vector * G,
                             gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_gcv (lambda, G, &sp);
}

/*
gsl_regls_complex_gcv_min()
  Minimum of the GCV function (grid increasing, at least 3 points)

Inputs: lambda     - grid
        lambda_min - (output) lambda at the minimum
        G_min      - (output) minimum value
        edge       - (output) 0, or -1 / +1 if the minimum is at the first /
                     last grid point
        w          - workspace
*/

int
gsl_regls_complex_gcv_min (const gsl_vector * lambda, double * lambda_min, double * G_min,
                           int * edge, gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_gcv_min (lambda, lambda_min, G_min, edge, &sp);
}

/*
gsl_regls_complex_ml_curve()
  Log marginal likelihood for each lambda > 0

Inputs: noise  - GSL_REGLS_NOISE_KNOWN (noise standard deviation sigma) or
                 GSL_REGLS_NOISE_PROFILE (sigma estimated; the sigma argument
                 is ignored)
        sigma  - noise standard deviation
        lambda - values of lambda
        logml  - (output) log N(y | lambda)
        w      - workspace
*/

int
gsl_regls_complex_ml_curve (const gsl_regls_noise_type noise, const double sigma,
                            const gsl_vector * lambda, gsl_vector * logml, gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_ml (noise, sigma, lambda, logml, &sp);
}

/*
gsl_regls_complex_ml_max()
  Maximum of the marginal likelihood (grid increasing, at least 3 points)

Inputs: noise      - noise model (see gsl_regls_complex_ml_curve())
        sigma      - noise standard deviation (GSL_REGLS_NOISE_KNOWN)
        lambda     - grid
        lambda_max - (output) lambda at the maximum
        logml_max  - (output) maximum value
        edge       - (output) 0, or -1 / +1 if the maximum is at the first /
                     last grid point: the data do not determine lambda in
                     the range of the grid
        w          - workspace
*/

int
gsl_regls_complex_ml_max (const gsl_regls_noise_type noise, const double sigma,
                          const gsl_vector * lambda, double * lambda_max, double * logml_max,
                          int * edge, gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_ml_max (noise, sigma, lambda, lambda_max, logml_max, edge, &sp);
}

/*
gsl_regls_complex_discrep()
  Regularization parameter of the discrepancy principle: the lambda at
which the residual norm of the regularized solution equals tau * delta

Inputs: delta  - norm of the noise in the data (e.g. sigma sqrt(M))
        tau    - safety factor, typically 1 to 1.1
        lambda - (output) regularization parameter, 0 if the solution
                 without regularization already has a residual norm of at
                 least tau * delta
        w      - workspace

Return: GSL_SUCCESS, or GSL_EINVAL if tau * delta is not smaller than the
residual norm as lambda -> infinity
*/

int
gsl_regls_complex_discrep (const double delta, const double tau, double * lambda, gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);

  return regls_curve_discrep (delta, tau, lambda, &sp);
}
