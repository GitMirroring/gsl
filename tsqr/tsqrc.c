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

static int tsqr_fold (gsl_matrix_complex * AB, gsl_tsqr_complex_workspace * w);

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
      int status = tsqr_fold (AB, w);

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
      const size_t n = w1->N + w1->k;
      int status;

      if (w1->nrows >= n)
        {
          status = gsl_linalg_complex_QR_UU_decomp (w1->R, w2->R, w1->T);
        }
      else
        {
          /* w1 has fewer rows than columns: fold the nonzero rows of the
             factor of w2 as a block of rows, which keeps the rows of w1
             below its number of rows exactly zero */
          const size_t r2 = GSL_MIN (w2->nrows, n);
          gsl_matrix_complex_view B = gsl_matrix_complex_submatrix (w2->R, 0, 0, r2, n);

          status = (r2 > 0) ? tsqr_fold (&B.matrix, w1) : GSL_SUCCESS;
        }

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
        nrows - number of rows it was accumulated from; if nrows < N+k,
                rows nrows to N+k-1 are taken as zero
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
      const size_t n = w->N + w->k;

      gsl_matrix_complex_set_zero (w->R);
      gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, w->R, R);

      /* the factor of fewer than N+k rows has zero rows below them */
      if (nrows < n)
        {
          gsl_matrix_complex_view Z = gsl_matrix_complex_submatrix (w->R, nrows, 0, n - nrows, n);
          gsl_matrix_complex_set_zero (&Z.matrix);
        }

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

/********************************************************
 *                 INTERNAL ROUTINES                     *
 ********************************************************/

/*
tsqr_fold()
  Fold the rows AB into the factor of w (w->nrows is not updated)

If at least N+k rows have been accumulated, the rows are folded with the
triangle-on-top QR decomposition. Otherwise the factor R (r = w->nrows) is
upper trapezoidal, with exactly zero rows r to N+k-1, and the triangle-on-
top QR decomposition would build Householder reflectors from the rounding
errors left in the columns past the data, giving spurious nonzero rows of
the size of eps ||A|| cond(A). Instead:

1. the first r columns of [ R(0:r,0:r) ; AB(:,0:r) ] are factored by the
   triangle-on-top QR decomposition, and its block reflector Q1 is applied
   to the trailing columns [ R(0:r,r:) ; AB(:,r:) ];
2. the remaining rows AB(:,r:) are factored by a plain Householder QR
   decomposition (of a wide matrix if m < N+k-r), and its upper trapezoid
   R2 becomes rows r to r+min(m,N+k-r)-1 of the factor:

  Q^H [ R ; AB ] = [ R11 R12 ; 0 R2 ]

so that the rows below the number of rows stay exactly zero (and a zero
or dependent leading column only moves data to later rows). The block
reflector product uses T(0:nb,r:) as workspace.

Inputs: AB - m-by-(N+k) rows; destroyed on output
        w  - workspace
*/

static int
tsqr_fold (gsl_matrix_complex * AB, gsl_tsqr_complex_workspace * w)
{
  const size_t n = w->N + w->k;
  const size_t m = AB->size1;
  const size_t r = w->nrows;
  const size_t nc = n - r;
  int status;

  if (r >= n)
    return gsl_linalg_complex_QR_UR_decomp (w->R, AB, w->T);

  if (m == 0)
    return GSL_SUCCESS;

  /* 1. the first r columns, and Q1^H applied to the trailing ones */
  if (r > 0)
    {
      const size_t nb = GSL_MIN (w->T->size1, r);
      gsl_matrix_complex_view R11 = gsl_matrix_complex_submatrix (w->R, 0, 0, r, r);
      gsl_matrix_complex_view A1 = gsl_matrix_complex_submatrix (AB, 0, 0, m, r);
      gsl_matrix_complex_view T1 = gsl_matrix_complex_submatrix (w->T, 0, 0, nb, r);
      gsl_matrix_complex_view B1 = gsl_matrix_complex_submatrix (w->R, 0, r, r, nc);
      gsl_matrix_complex_view B2 = gsl_matrix_complex_submatrix (AB, 0, r, m, nc);
      size_t j;

      status = gsl_linalg_complex_QR_UR_decomp (&R11.matrix, &A1.matrix, &T1.matrix);
      if (status)
        return status;

      /*
       * Q1 = Q_1 Q_2 ... with Q_j = I - [ I ; V_j ] T_j [ I ; V_j ]^H, the
       * identity in rows j:j+pj of R: apply Q_1^H first,
       *
       * W = T_j^H (B1_j + V_j^H B2),  B1_j -= W,  B2 -= V_j W
       */
      for (j = 0; j < r; j += nb)
        {
          const size_t pj = GSL_MIN (nb, r - j);
          gsl_matrix_complex_view Vj = gsl_matrix_complex_submatrix (&A1.matrix, 0, j, m, pj);
          gsl_matrix_complex_view Tj = gsl_matrix_complex_submatrix (w->T, 0, j, pj, pj);
          gsl_matrix_complex_view B1j = gsl_matrix_complex_submatrix (&B1.matrix, j, 0, pj, nc);
          gsl_matrix_complex_view Wj = gsl_matrix_complex_submatrix (w->T, 0, r, pj, nc);

          gsl_matrix_complex_memcpy (&Wj.matrix, &B1j.matrix);
          gsl_blas_zgemm (CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &Vj.matrix, &B2.matrix, GSL_COMPLEX_ONE, &Wj.matrix);
          gsl_blas_ztrmm (CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &Tj.matrix, &Wj.matrix);
          gsl_matrix_complex_sub (&B1j.matrix, &Wj.matrix);
          gsl_blas_zgemm (CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &Vj.matrix, &Wj.matrix, GSL_COMPLEX_ONE, &B2.matrix);
        }
    }

  /* 2. plain QR decomposition of the remaining rows in the trailing columns */
  {
    gsl_matrix_complex_view B2 = gsl_matrix_complex_submatrix (AB, 0, r, m, nc);
    const size_t nrow = GSL_MIN (m, nc);
    size_t i;

    if (m >= nc)
      {
        gsl_matrix_complex_view T2 = gsl_matrix_complex_submatrix (w->T, 0, 0, GSL_MIN (w->T->size1, nc), nc);
        status = gsl_linalg_complex_QR_decomp_r (&B2.matrix, &T2.matrix);
      }
    else
      {
        gsl_vector_complex_view tau = gsl_matrix_complex_subrow (w->T, 0, 0, nc);
        status = gsl_linalg_complex_QR_decomp (&B2.matrix, &tau.vector);
      }

    if (status)
      return status;

    for (i = 0; i < nrow; ++i)
      {
        gsl_vector_complex_view dst = gsl_matrix_complex_subrow (w->R, r + i, r + i, nc - i);
        gsl_vector_complex_const_view src = gsl_matrix_complex_const_subrow (&B2.matrix, i, i, nc - i);

        gsl_vector_complex_memcpy (&dst.vector, &src.vector);
      }
  }

  return GSL_SUCCESS;
}
