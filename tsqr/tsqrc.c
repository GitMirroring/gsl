/* tsqr/tsqrc.c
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
 * Sequential TSQR of a complex least squares system: the complex version
 * of tsqr.c, which describes the method. The rows [ A_i B_i ] are folded
 * into the (N+k)-by-(N+k) upper triangular factor
 *
 * R~ = [ R  Q^H B ] N
 *      [ 0   R_r  ] k
 *
 * with gsl_linalg_complex_QR_UR_decomp(), blocked.
 */

#include <config.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_tsqr.h>

/* columns per panel of the blocked QR factorizations */
#define TSQR_NB 32

gsl_tsqr_complex_workspace *
gsl_tsqr_complex_alloc (const size_t N, const size_t k)
{
  gsl_tsqr_complex_workspace * w;

  if (N == 0)
    {
      GSL_ERROR_NULL ("N must be a positive integer", GSL_EINVAL);
    }

  w = calloc (1, sizeof (gsl_tsqr_complex_workspace));
  if (w == NULL)
    {
      GSL_ERROR_NULL ("failed to allocate workspace", GSL_ENOMEM);
    }

  w->N = N;
  w->k = k;

  w->R = gsl_matrix_complex_calloc (N + k, N + k);
  if (w->R == NULL)
    {
      gsl_tsqr_complex_free (w);
      GSL_ERROR_NULL ("failed to allocate R matrix", GSL_ENOMEM);
    }

  w->T = gsl_matrix_complex_alloc (GSL_MIN (N + k, TSQR_NB), N + k);
  if (w->T == NULL)
    {
      gsl_tsqr_complex_free (w);
      GSL_ERROR_NULL ("failed to allocate T matrix", GSL_ENOMEM);
    }

  w->work = gsl_vector_alloc (6 * N);
  if (w->work == NULL)
    {
      gsl_tsqr_complex_free (w);
      GSL_ERROR_NULL ("failed to allocate work vector", GSL_ENOMEM);
    }

  w->nrows = 0;

  return w;
}

void
gsl_tsqr_complex_free (gsl_tsqr_complex_workspace * w)
{
  if (w == NULL)
    return;

  if (w->R)
    gsl_matrix_complex_free (w->R);

  if (w->T)
    gsl_matrix_complex_free (w->T);

  if (w->work)
    gsl_vector_free (w->work);

  free (w);
}

int
gsl_tsqr_complex_reset (gsl_tsqr_complex_workspace * w)
{
  gsl_matrix_complex_set_zero (w->R);
  w->nrows = 0;
  return GSL_SUCCESS;
}

/*
gsl_tsqr_complex_accumulate()
  Fold a block of rows [ A B ] into the factor

Inputs: AB - n-by-(N+k) matrix of the rows [ A B ]; destroyed on output
        w  - workspace

Return: success/error
*/

int
gsl_tsqr_complex_accumulate (gsl_matrix_complex * AB, gsl_tsqr_complex_workspace * w)
{
  const size_t pk = w->N + w->k;

  if (AB->size2 != pk)
    {
      GSL_ERROR ("AB must have N + k columns", GSL_EBADLEN);
    }
  else
    {
      int status = gsl_linalg_complex_QR_UR_decomp (w->R, AB, w->T);

      if (status)
        return status;

      w->nrows += AB->size1;

      return GSL_SUCCESS;
    }
}

/*
gsl_tsqr_complex_merge()
  Fold the factor of w2 into that of w1: w1 then holds the factor of the
rows of both, and w2 is reset

Inputs: w1 - workspace
        w2 - workspace of the same N and k

Return: success/error
*/

int
gsl_tsqr_complex_merge (gsl_tsqr_complex_workspace * w1, gsl_tsqr_complex_workspace * w2)
{
  if (w1->N != w2->N || w1->k != w2->k)
    {
      GSL_ERROR ("workspaces must have the same N and k", GSL_EBADLEN);
    }
  else if (w1 == w2)
    {
      GSL_ERROR ("workspaces must be different", GSL_EINVAL);
    }
  else
    {
      int status = gsl_linalg_complex_QR_UU_decomp (w1->R, w2->R, w1->T);

      if (status)
        return status;

      w1->nrows += w2->nrows;

      return gsl_tsqr_complex_reset (w2);
    }
}

/*
gsl_tsqr_complex_set()
  Set the factor, e.g. one saved from a previous accumulation

Inputs: R     - (N+k)-by-(N+k) upper triangular factor; the strict lower
                triangle is not referenced
        nrows - number of rows it was accumulated from
        w     - workspace

Return: success/error
*/

int
gsl_tsqr_complex_set (const gsl_matrix_complex * R, const size_t nrows, gsl_tsqr_complex_workspace * w)
{
  if (R->size1 != w->R->size1 || R->size2 != w->R->size2)
    {
      GSL_ERROR ("R must be (N+k)-by-(N+k)", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_complex_set_zero (w->R);
      gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, w->R, R);
      w->nrows = nrows;
      return GSL_SUCCESS;
    }
}

/* the (N+k)-by-(N+k) factor; zero below the diagonal */
const gsl_matrix_complex *
gsl_tsqr_complex_matrix_ptr (const gsl_tsqr_complex_workspace * w)
{
  return w->R;
}

size_t
gsl_tsqr_complex_nrows (const gsl_tsqr_complex_workspace * w)
{
  return w->nrows;
}

/* residual norm of the least squares solution of right hand side i < k */
double
gsl_tsqr_complex_rnorm (const size_t i, const gsl_tsqr_complex_workspace * w)
{
  if (i >= w->k)
    {
      GSL_ERROR_VAL ("right hand side index must be less than k", GSL_EINVAL, GSL_NAN);
    }
  else
    {
      gsl_vector_complex_const_view c = gsl_matrix_complex_const_subcolumn (w->R, w->N + i, w->N, i + 1);
      return gsl_blas_dznrm2 (&c.vector);
    }
}

/*
gsl_tsqr_complex_solve()
  Least squares solution of A x = B(:,i): R x = (Q^H B)(:,i)

Inputs: i     - right hand side, i < k
        x     - (output) solution, length N
        rnorm - (output) residual norm || B(:,i) - A x ||
        w     - workspace

Return: success/error

Notes:
1) R must be nonsingular: GSL_ESING is returned if fewer than N rows were
accumulated or R has a zero diagonal element. An ill-conditioned R gives an
inaccurate solution; regularized solutions are computed from the factor
with gsl_regls
*/

int
gsl_tsqr_complex_solve (const size_t i, gsl_vector_complex * x, double * rnorm, const gsl_tsqr_complex_workspace * w)
{
  const size_t N = w->N;

  if (i >= w->k)
    {
      GSL_ERROR ("right hand side index must be less than k", GSL_EINVAL);
    }
  else if (x->size != N)
    {
      GSL_ERROR ("x must have length N", GSL_EBADLEN);
    }
  else if (w->nrows < N)
    {
      GSL_ERROR ("fewer rows than parameters, R is singular", GSL_ESING);
    }
  else
    {
      gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (w->R, 0, 0, N, N);
      gsl_vector_complex_const_view c = gsl_matrix_complex_const_subcolumn (w->R, N + i, 0, N);
      size_t j;

      for (j = 0; j < N; ++j)
        {
          const gsl_complex Rjj = gsl_matrix_complex_get (&R.matrix, j, j);

          if (GSL_REAL (Rjj) == 0.0 && GSL_IMAG (Rjj) == 0.0)
            {
              GSL_ERROR ("R is singular", GSL_ESING);
            }
        }

      gsl_vector_complex_memcpy (x, &c.vector);
      gsl_blas_ztrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &R.matrix, x);

      *rnorm = gsl_tsqr_complex_rnorm (i, w);

      return GSL_SUCCESS;
    }
}

/*
gsl_tsqr_complex_rcond()
  Estimate of the reciprocal condition number of R in the 1-norm (that of
A up to a factor of order N in the 2-norm)

Inputs: rcond - (output) 1 / (||R||_1 ||R^{-1}||_1); 0 if fewer than N rows
                were accumulated or R is singular
        w     - workspace

Return: success/error
*/

int
gsl_tsqr_complex_rcond (double * rcond, gsl_tsqr_complex_workspace * w)
{
  if (w->nrows < w->N)
    {
      *rcond = 0.0;
      return GSL_SUCCESS;
    }
  else
    {
      gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (w->R, 0, 0, w->N, w->N);

      return gsl_linalg_complex_tri_rcond (CblasUpper, &R.matrix, rcond, w->work);
    }
}
