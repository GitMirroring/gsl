/* regls/regls.c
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
 * Regularized linear least squares,
 *
 *   min_x || y - X x ||^2 + lambda^2 || L (x - x0) ||^2,
 *
 * on the reduced system (R, z, rho, M) of the M data rows:
 *
 *   || y - X x ||^2 = || z - R x ||^2 + rho^2
 *
 * with R upper triangular (from gsl_tsqr, or computed here from a dense X).
 * The regularization matrix L can be chosen after the data are
 * accumulated; only its N-by-N triangular factor is kept, so L may have
 * any number of rows, and any rank.
 *
 * A solution for a given lambda is computed from the triangular factor of
 *
 *   [ R         zeff ]
 *   [ lambda L   0   ]
 *
 * (blocked QR, gsl_linalg_QR_UR_decomp()), which also gives the covariance
 * matrix. The choice of lambda (curve.c), the degrees of freedom and the
 * truncated SVD solution use the Tikhonov standard form of the problem
 * (common.c) and the singular values of its matrix, computed once per L
 * and right hand side; the residual and solution norms, the L-curve, GCV
 * and the marginal likelihood are then cheap functions of the singular
 * values s_i and the coefficients beta_i = u_i^T ys of the standard form
 * right hand side. The singular vectors are computed only for the
 * truncated SVD solution, and for a system whose triangular factor is
 * numerically singular (e.g. lambda = 0 with fewer data than parameters),
 * where the solution of minimum norm || L (x - x0) || is returned.
 */

#include <config.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_permutation.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_tsqr.h>
#include <gsl/gsl_regls.h>

#include "common.c"

/* rows per block of the blocked QR reductions */
#define REGLS_BLOCK_ROWS 256

/* columns per panel of the blocked QR factorizations */
#define REGLS_NB 32

static int regls_alloc_L (gsl_regls_workspace * w);
static int regls_alloc_rhs (const size_t k, gsl_regls_workspace * w);
static int regls_fold (const size_t n, const size_t j0, gsl_matrix * S, const size_t m,
                       gsl_regls_workspace * w);
static int regls_reduce (const gsl_matrix * X, const gsl_vector * y, const gsl_vector * weights,
                         const double rho, gsl_regls_workspace * w);
static int regls_factor (const double lambda, gsl_regls_workspace * w);
static int regls_solve_svd (const double lambda, const double tol, gsl_vector * x, size_t * rank,
                            gsl_regls_workspace * w);
static int regls_backtransform (const gsl_vector * xs, gsl_vector * x, gsl_regls_workspace * w);
static int regls_norms (const gsl_vector * x, double * rnorm, double * snorm,
                        gsl_regls_workspace * w);

gsl_regls_workspace *
gsl_regls_alloc (const size_t N)
{
  gsl_regls_workspace * w;

  if (N == 0)
    {
      GSL_ERROR_NULL ("N must be a positive integer", GSL_EINVAL);
    }

  w = calloc (1, sizeof (gsl_regls_workspace));
  if (w == NULL)
    {
      GSL_ERROR_NULL ("failed to allocate workspace", GSL_ENOMEM);
    }

  w->N = N;

  w->R = gsl_matrix_calloc (N, N);
  w->z = gsl_vector_calloc (N);
  w->Ldiag = gsl_vector_alloc (N);
  w->x0 = gsl_vector_calloc (N);
  w->zeff = gsl_vector_alloc (N);
  w->hz = gsl_vector_alloc (N);
  w->S = gsl_vector_alloc (N);
  w->beta = gsl_vector_alloc (N);
  w->W = gsl_matrix_alloc (N + 1, N + 1);
  w->T = gsl_matrix_alloc (GSL_MIN (REGLS_NB, N + 1), N + 1);
  w->SVwork = gsl_matrix_alloc (REGLS_NB, 6 * N + 3);
  w->AB = gsl_matrix_alloc (REGLS_BLOCK_ROWS, N + 1);
  w->work = gsl_vector_alloc (N);
  w->work2 = gsl_vector_alloc (N);
  w->work3 = gsl_vector_alloc (3 * N);

  if (w->R == NULL || w->z == NULL || w->Ldiag == NULL || w->x0 == NULL || w->zeff == NULL ||
      w->hz == NULL || w->S == NULL || w->beta == NULL || w->W == NULL || w->T == NULL ||
      w->AB == NULL || w->SVwork == NULL || w->work == NULL || w->work2 == NULL || w->work3 == NULL)
    {
      gsl_regls_free (w);
      GSL_ERROR_NULL ("failed to allocate workspace", GSL_ENOMEM);
    }

  /* the matrices of a general L and of the singular vectors are allocated when needed */

  w->L_type = GSL_REGLS_L_IDENTITY;
  w->ns = N;
  w->nnull = 0;
  w->nrhs = 1;
  w->irhs = 0;
  w->krhs = 1;

  return w;
}

void
gsl_regls_free (gsl_regls_workspace * w)
{
  if (w == NULL)
    return;

  if (w->R) gsl_matrix_free (w->R);
  if (w->z) gsl_vector_free (w->z);
  if (w->Ldiag) gsl_vector_free (w->Ldiag);
  if (w->L) gsl_matrix_free (w->L);
  if (w->x0) gsl_vector_free (w->x0);
  if (w->K) gsl_matrix_free (w->K);
  if (w->Ktau) gsl_vector_free (w->Ktau);
  if (w->KT) gsl_matrix_free (w->KT);
  if (w->perm) gsl_permutation_free (w->perm);
  if (w->H) gsl_matrix_free (w->H);
  if (w->Htau) gsl_vector_free (w->Htau);
  if (w->zeff) gsl_vector_free (w->zeff);
  if (w->hz) gsl_vector_free (w->hz);
  if (w->V) gsl_matrix_free (w->V);
  if (w->S) gsl_vector_free (w->S);
  if (w->beta) gsl_vector_free (w->beta);
  if (w->W) gsl_matrix_free (w->W);
  if (w->T) gsl_matrix_free (w->T);
  if (w->SVwork) gsl_matrix_free (w->SVwork);
  if (w->Z) gsl_matrix_free (w->Z);
  if (w->rhos) gsl_vector_free (w->rhos);
  if (w->HZ) gsl_matrix_free (w->HZ);
  if (w->Beta) gsl_matrix_free (w->Beta);
  if (w->AB) gsl_matrix_free (w->AB);
  if (w->tq) gsl_tsqr_free (w->tq);
  if (w->work) gsl_vector_free (w->work);
  if (w->work2) gsl_vector_free (w->work2);
  if (w->work3) gsl_vector_free (w->work3);

  free (w);
}

/*
gsl_regls_set_reduced()
  Set the reduced least squares system

Inputs: R   - m-by-N matrix, any m (e.g. the triangular factor of the
              data). If it is not upper triangular with m <= N, it is
              reduced to that form
        z   - right hand side, length m
        rho - norm of the residual not represented by (R, z), >= 0
        M   - number of data rows
        w   - workspace

Return: success/error
*/

int
gsl_regls_set_reduced (const gsl_matrix * R, const gsl_vector * z, const double rho,
                       const size_t M, gsl_regls_workspace * w)
{
  const size_t m = R->size1;
  const size_t N = w->N;

  if (R->size2 != N)
    {
      GSL_ERROR ("R must have N columns", GSL_EBADLEN);
    }
  else if (m == 0)
    {
      GSL_ERROR ("R must have at least one row", GSL_EBADLEN);
    }
  else if (z->size != m)
    {
      GSL_ERROR ("z must have the rows of R", GSL_EBADLEN);
    }
  else if (!(rho >= 0.0))
    {
      GSL_ERROR ("rho must be non-negative", GSL_EDOM);
    }
  else
    {
      int triangular = (m <= N);
      size_t i, j;

      for (i = 1; i < m && triangular; ++i)
        {
          for (j = 0; j < GSL_MIN (i, N); ++j)
            {
              if (gsl_matrix_get (R, i, j) != 0.0)
                {
                  triangular = 0;
                  break;
                }
            }
        }

      if (triangular)
        {
          gsl_matrix_view R1 = gsl_matrix_submatrix (w->R, 0, 0, m, N);
          gsl_vector_view z1 = gsl_vector_subvector (w->z, 0, m);

          gsl_matrix_set_zero (w->R);
          gsl_vector_set_zero (w->z);
          gsl_matrix_memcpy (&R1.matrix, R);
          gsl_vector_memcpy (&z1.vector, z);

          w->rho = rho;
        }
      else
        {
          int status = regls_reduce (R, z, NULL, rho, w);

          if (status)
            return status;
        }

      w->M = M;
      w->nrhs = 1;
      w->irhs = 0;
      w->set = 1;
      w->sf_valid = 0;
      w->svd_valid = 0;
      w->fac_valid = 0;

      return GSL_SUCCESS;
    }
}

/*
gsl_regls_set_tsqr()
  Set the reduced system of a TSQR accumulation

Inputs: t - TSQR workspace of N parameters and k right hand sides
        i - active right hand side, i < k
        w - workspace

Return: success/error

Notes:
1) All k right hand sides are stored: gsl_regls_select_rhs() changes the
active one without setting the system again, and the singular values and
the coefficients beta are computed once, for all of them
*/

int
gsl_regls_set_tsqr (const gsl_tsqr_workspace * t, const size_t i, gsl_regls_workspace * w)
{
  if (t->N != w->N)
    {
      GSL_ERROR ("TSQR workspace must have N parameters", GSL_EBADLEN);
    }
  else if (i >= t->k)
    {
      GSL_ERROR ("right hand side index must be less than k", GSL_EINVAL);
    }
  else
    {
      const size_t N = w->N;
      const size_t k = t->k;
      const gsl_matrix * Rt = gsl_tsqr_matrix_ptr (t);
      gsl_matrix_const_view R = gsl_matrix_const_submatrix (Rt, 0, 0, N, N);
      gsl_vector_const_view z = gsl_matrix_const_subcolumn (Rt, N + i, 0, N);
      int status;
      size_t j;

      if (k > 1)
        {
          status = regls_alloc_rhs (k, w);
          if (status)
            return status;
        }

      status = gsl_regls_set_reduced (&R.matrix, &z.vector, gsl_tsqr_rnorm (i, t), gsl_tsqr_nrows (t), w);
      if (status)
        return status;

      if (k > 1)
        {
          for (j = 0; j < k; ++j)
            {
              gsl_vector_const_view zj = gsl_matrix_const_subcolumn (Rt, N + j, 0, N);
              gsl_vector_view Zj = gsl_matrix_column (w->Z, j);

              gsl_vector_memcpy (&Zj.vector, &zj.vector);
              gsl_vector_set (w->rhos, j, gsl_tsqr_rnorm (j, t));
            }

          w->nrhs = k;
          w->irhs = i;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_regls_select_rhs()
  Change the active right hand side of a system set by
gsl_regls_set_tsqr()

Inputs: i - right hand side, i < gsl_regls_nrhs()
        w - workspace

Return: success/error

Notes:
1) The standard form, the singular values and the coefficients beta of
all the right hand sides are kept; only the triangular factor of a
solution is computed again
*/

int
gsl_regls_select_rhs (const size_t i, gsl_regls_workspace * w)
{
  if (!w->set)
    {
      GSL_ERROR ("no least squares system has been set", GSL_EINVAL);
    }
  else if (i >= w->nrhs)
    {
      GSL_ERROR ("right hand side index must be less than the number of right hand sides", GSL_EINVAL);
    }
  else
    {
      if (i != w->irhs)
        {
          w->irhs = i;
          w->fac_valid = 0;
          regls_active_rhs (w);
        }

      return GSL_SUCCESS;
    }
}

/* number of right hand sides of the system (1 unless set by gsl_regls_set_tsqr()) */
size_t
gsl_regls_nrhs (const gsl_regls_workspace * w)
{
  return w->nrhs;
}

/*
gsl_regls_set_dense()
  Set the least squares system from the data X, y

Inputs: X       - M-by-N matrix (any M, also M < N)
        y       - right hand side, length M
        weights - weights w_i >= 0 of the rows (minimize sum w_i r_i^2), or NULL;
                  rows of zero weight are not counted as data rows
        w       - workspace

Return: success/error

Notes:
1) The rows are reduced in blocks (blocked QR): X and y are not modified,
and no M-by-N storage is needed
*/

int
gsl_regls_set_dense (const gsl_matrix * X, const gsl_vector * y, const gsl_vector * weights,
                     gsl_regls_workspace * w)
{
  const size_t M = X->size1;

  if (X->size2 != w->N)
    {
      GSL_ERROR ("X must have N columns", GSL_EBADLEN);
    }
  else if (y->size != M)
    {
      GSL_ERROR ("y must have the rows of X", GSL_EBADLEN);
    }
  else if (weights != NULL && weights->size != M)
    {
      GSL_ERROR ("weights must have the rows of X", GSL_EBADLEN);
    }
  else
    {
      size_t Mpos = M, i;
      int status;

      if (weights != NULL)
        {
          Mpos = 0;

          for (i = 0; i < M; ++i)
            {
              const double wi = gsl_vector_get (weights, i);

              if (!(wi >= 0.0))
                {
                  GSL_ERROR ("weights must be non-negative", GSL_EDOM);
                }

              if (wi > 0.0)
                ++Mpos;
            }
        }

      status = regls_reduce (X, y, weights, 0.0, w);
      if (status)
        return status;

      w->M = Mpos;
      w->nrhs = 1;
      w->irhs = 0;
      w->set = 1;
      w->sf_valid = 0;
      w->svd_valid = 0;
      w->fac_valid = 0;

      return GSL_SUCCESS;
    }
}

int
gsl_regls_set_L_identity (gsl_regls_workspace * w)
{
  w->L_type = GSL_REGLS_L_IDENTITY;
  w->ns = w->N;
  w->nnull = 0;
  w->K_valid = 0;
  w->sf_valid = 0;
  w->svd_valid = 0;
  w->fac_valid = 0;
  return GSL_SUCCESS;
}

/*
gsl_regls_set_L_diag()
  L = diag(d), d_i >= 0. Parameters with d_i = 0 are not regularized; the
data must determine them
*/

int
gsl_regls_set_L_diag (const gsl_vector * d, gsl_regls_workspace * w)
{
  const size_t N = w->N;
  size_t nzero = 0, i;

  if (d->size != N)
    {
      GSL_ERROR ("d must have length N", GSL_EBADLEN);
    }

  for (i = 0; i < N; ++i)
    {
      const double di = gsl_vector_get (d, i);

      if (!(di >= 0.0))
        {
          GSL_ERROR ("diagonal of L must be non-negative", GSL_EDOM);
        }

      if (di == 0.0)
        ++nzero;
    }

  if (nzero == N)
    {
      GSL_ERROR ("regularization matrix is zero", GSL_EINVAL);
    }
  else if (nzero == 0)
    {
      gsl_vector_memcpy (w->Ldiag, d);
      w->L_type = GSL_REGLS_L_DIAG;
      w->ns = N;
      w->nnull = 0;
    }
  else
    {
      /* singular: a general matrix of the N - nzero rows d_i e_i^T, d_i > 0 */
      int status = regls_alloc_L (w);
      size_t m = 0;

      if (status)
        return status;

      /* the triangular factor is diag(d); L^T is kept in K for the standard
         form (regls_stdform_L()) */
      gsl_matrix_set_zero (w->L);
      gsl_matrix_set_zero (w->K);

      for (i = 0; i < N; ++i)
        {
          const double di = gsl_vector_get (d, i);

          gsl_matrix_set (w->L, i, i, di);

          if (di > 0.0)
            gsl_matrix_set (w->K, i, m++, di);
        }

      w->Lrows = N - nzero;
      w->L_type = GSL_REGLS_L_MATRIX;
    }

  w->K_valid = 0;
  w->sf_valid = 0;
  w->svd_valid = 0;
  w->fac_valid = 0;

  return GSL_SUCCESS;
}

/*
gsl_regls_set_L()
  Set a general P-by-N regularization matrix, of any P >= 1 and any rank

Notes:
1) Only the N-by-N triangular factor of L is stored (|| L x || is the same)

2) The components of x in the null space of L are not regularized; the
data must determine them (null(X) and null(L) must intersect only in 0),
otherwise the functions using L return GSL_ESING
*/

int
gsl_regls_set_L (const gsl_matrix * L, gsl_regls_workspace * w)
{
  const size_t P = L->size1;
  const size_t N = w->N;

  if (L->size2 != N)
    {
      GSL_ERROR ("L must have N columns", GSL_EBADLEN);
    }
  else if (P == 0)
    {
      GSL_ERROR ("L must have at least one row", GSL_EBADLEN);
    }
  else
    {
      int status = regls_alloc_L (w);
      double lmax = 0.0;
      size_t i;

      if (status)
        return status;

      /* any change to L invalidates what was computed from it */
      w->L_type = GSL_REGLS_L_IDENTITY;
      w->ns = N;
      w->nnull = 0;
      w->K_valid = 0;
      w->sf_valid = 0;
      w->svd_valid = 0;
      w->fac_valid = 0;

      gsl_matrix_set_zero (w->L);

      for (i = 0; i < P; i += REGLS_BLOCK_ROWS)
        {
          const size_t m = GSL_MIN (REGLS_BLOCK_ROWS, P - i);
          gsl_matrix_const_view Li = gsl_matrix_const_submatrix (L, i, 0, m, N);
          gsl_matrix_view blk = gsl_matrix_submatrix (w->AB, 0, 0, m, N);

          gsl_matrix_memcpy (&blk.matrix, &Li.matrix);

          status = regls_fold (N, 0, w->L, m, w);
          if (status)
            return status;
        }

      for (i = 0; i < N; ++i)
        lmax = GSL_MAX (lmax, fabs (gsl_matrix_get (w->L, i, i)));

      if (!(lmax > 0.0))
        {
          GSL_ERROR ("regularization matrix is zero", GSL_EINVAL);
        }

      /* P < N rows: L^T is kept in K for the standard form (regls_stdform_L()) */
      if (P < N)
        {
          gsl_matrix_view K1 = gsl_matrix_submatrix (w->K, 0, 0, N, P);
          gsl_matrix_transpose_memcpy (&K1.matrix, L);
        }

      w->Lrows = GSL_MIN (P, N);
      w->L_type = GSL_REGLS_L_MATRIX;

      return GSL_SUCCESS;
    }
}

/*
gsl_regls_L_deriv()
  Difference operator of order k on a regular grid, the discrete
approximation of the k-th derivative (up to a factor h^k): row i of the
(N-k)-by-N matrix L has the entries

  L(i, i+j) = (-1)^(k-j) binomial(k, j),  j = 0, ..., k

(k = 1: [ -1 1 ], k = 2: [ 1 -2 1 ]); k = 0 gives the identity

Inputs: k - order
        L - (output) (N-k)-by-N matrix, N > k

Return: success/error

Notes:
1) The coefficients are computed exactly in double precision for k <= 54
*/

int
gsl_regls_L_deriv (const size_t k, gsl_matrix * L)
{
  const size_t N = L->size2;

  if (N <= k)
    {
      GSL_ERROR ("L must have more columns than the order k", GSL_EBADLEN);
    }
  else if (L->size1 != N - k)
    {
      GSL_ERROR ("L must be (N-k)-by-N", GSL_EBADLEN);
    }
  else
    {
      double c = (k % 2 == 0) ? 1.0 : -1.0; /* (-1)^k binomial(k, 0) */
      size_t j;

      gsl_matrix_set_zero (L);

      for (j = 0; j <= k; ++j)
        {
          gsl_vector_view d = gsl_matrix_superdiagonal (L, j);

          gsl_vector_set_all (&d.vector, c);

          /* (-1)^(k-j-1) binomial(k, j+1) */
          c = -c * (double) (k - j) / (double) (j + 1);
        }

      return GSL_SUCCESS;
    }
}

/* prior mean x0 (NULL: x0 = 0) */
int
gsl_regls_set_prior (const gsl_vector * x0, gsl_regls_workspace * w)
{
  if (x0 == NULL)
    {
      w->prior = 0;
      gsl_vector_set_zero (w->x0);
    }
  else if (x0->size != w->N)
    {
      GSL_ERROR ("x0 must have length N", GSL_EBADLEN);
    }
  else
    {
      w->prior = 1;
      gsl_vector_memcpy (w->x0, x0);
    }

  /* the standard form matrix does not depend on x0 */
  w->svd_valid = 0;
  w->fac_valid = 0;

  return GSL_SUCCESS;
}

/*
gsl_regls_solve()
  Tikhonov regularized solution for lambda >= 0

Inputs: lambda - regularization parameter (0: least squares solution, of
                 minimum norm ||L (x - x0)|| if it is not unique)
        x      - (output) solution, length N
        rnorm  - (output) residual norm ||y - X x||
        snorm  - (output) solution norm ||L (x - x0)||
        w      - workspace

Return: success/error; GSL_ESING if the data do not determine the null
space of L

Notes:
1) The solution is computed from the triangular factor of
[ R zeff ; lambda L 0 ] (no SVD). If the factor is numerically singular,
the solution is computed from the SVD of the standard form, in which the
singular values below the numerical rank are discarded
*/

int
gsl_regls_solve (const double lambda, gsl_vector * x, double * rnorm, double * snorm,
                 gsl_regls_workspace * w)
{
  const size_t N = w->N;

  if (x->size != N)
    {
      GSL_ERROR ("x must have length N", GSL_EBADLEN);
    }
  else if (!(lambda >= 0.0))
    {
      GSL_ERROR ("lambda must be non-negative", GSL_EDOM);
    }
  else if (!w->set)
    {
      GSL_ERROR ("no least squares system has been set", GSL_EINVAL);
    }
  else
    {
      int status = regls_factor (lambda, w);

      if (status)
        return status;

      if (!w->fac_singular)
        {
          gsl_matrix_const_view Rf = gsl_matrix_const_submatrix (w->W, 0, 0, N, N);
          gsl_vector_const_view c = gsl_matrix_const_subcolumn (w->W, N, 0, N);

          gsl_vector_memcpy (x, &c.vector);
          gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &Rf.matrix, x);

          if (w->prior)
            gsl_vector_add (x, w->x0);
        }
      else
        {
          size_t rank;

          status = regls_solve_svd (lambda, 0.0, x, &rank, w);
          if (status)
            return status;
        }

      return regls_norms (x, rnorm, snorm, w);
    }
}

/*
gsl_regls_tsvd()
  Truncated SVD solution (of the standard form problem): the components of
singular values s_i > tol * s_max

Inputs: tol   - relative tolerance, >= 0
        x     - (output) solution, length N
        rnorm - (output) residual norm
        snorm - (output) solution norm ||L (x - x0)||
        rank  - (output) number of components used
        w     - workspace

Return: success/error
*/

int
gsl_regls_tsvd (const double tol, gsl_vector * x, double * rnorm, double * snorm,
                size_t * rank, gsl_regls_workspace * w)
{
  if (x->size != w->N)
    {
      GSL_ERROR ("x must have length N", GSL_EBADLEN);
    }
  else if (!(tol >= 0.0))
    {
      GSL_ERROR ("tol must be non-negative", GSL_EDOM);
    }
  else
    {
      int status = regls_solve_svd (0.0, tol, x, rank, w);

      if (status)
        return status;

      return regls_norms (x, rnorm, snorm, w);
    }
}

/* effective number of parameters: trace of the influence matrix, sum f_i + nnull */
int
gsl_regls_dof (const double lambda, double * dof, gsl_regls_workspace * w)
{
  int status = regls_prepare (0, w);
  regls_spectrum sp;

  if (status)
    return status;

  regls_get_spectrum (w, &sp);
  *dof = regls_trace (lambda, &sp);

  return GSL_SUCCESS;
}

/*
gsl_regls_covar()
  C = (R^T R + lambda^2 L^T L)^{-1}, the covariance matrix of x for unit
noise variance (the posterior covariance of the Gaussian model of the
marginal likelihood); multiply by sigma^2 for noise of variance sigma^2

Inputs: lambda - regularization parameter, >= 0
        C      - (output) N-by-N covariance matrix
        w      - workspace

Return: success/error; GSL_ESING if R^T R + lambda^2 L^T L is numerically
singular

Notes:
1) C = Rf^{-1} Rf^{-T} with the triangular factor Rf of [ R ; lambda L ],
that of gsl_regls_solve() for the same lambda: the normal equations
matrix is not formed
*/

int
gsl_regls_covar (const double lambda, gsl_matrix * C, gsl_regls_workspace * w)
{
  const size_t N = w->N;

  if (C->size1 != N || C->size2 != N)
    {
      GSL_ERROR ("C must be N-by-N", GSL_EBADLEN);
    }
  else if (!(lambda >= 0.0))
    {
      GSL_ERROR ("lambda must be non-negative", GSL_EDOM);
    }
  else if (!w->set)
    {
      GSL_ERROR ("no least squares system has been set", GSL_EINVAL);
    }
  else
    {
      int status = regls_factor (lambda, w);

      if (status)
        return status;

      if (w->fac_singular)
        {
          GSL_ERROR ("R^T R + lambda^2 L^T L is singular", GSL_ESING);
        }
      else
        {
          gsl_matrix_const_view Rf = gsl_matrix_const_submatrix (w->W, 0, 0, N, N);

          /* C = (Rf^T Rf)^{-1}: Rf^T is a Cholesky-type factor */
          gsl_matrix_transpose_tricpy (CblasUpper, CblasNonUnit, C, &Rf.matrix);

          return gsl_linalg_cholesky_invert (C);
        }
    }
}

/*
gsl_regls_resolution()
  Model resolution matrix

  Rm = (R^T R + lambda^2 L^T L)^{-1} R^T R = C R^T R

which maps the true parameters to the expected regularized solution,
E[x] = Rm x_true + (I - Rm) x0

Inputs: lambda - regularization parameter, >= 0
        Rm     - (output) N-by-N resolution matrix
        w      - workspace

Return: success/error; GSL_ESING if R^T R + lambda^2 L^T L is numerically
singular

Notes:
1) Rm = Rf^{-1} Rf^{-T} R^T R with the triangular factor Rf of
[ R ; lambda L ] of gsl_regls_solve() (reused for the same lambda), computed
in place by two triangular solves and a triangular product, without the
cancellation of I - lambda^2 C L^T L for large lambda
2) trace(Rm) is the effective number of parameters (gsl_regls_dof())
*/

int
gsl_regls_resolution (const double lambda, gsl_matrix * Rm, gsl_regls_workspace * w)
{
  const size_t N = w->N;

  if (Rm->size1 != N || Rm->size2 != N)
    {
      GSL_ERROR ("Rm must be N-by-N", GSL_EBADLEN);
    }
  else if (!(lambda >= 0.0))
    {
      GSL_ERROR ("lambda must be non-negative", GSL_EDOM);
    }
  else if (!w->set)
    {
      GSL_ERROR ("no least squares system has been set", GSL_EINVAL);
    }
  else
    {
      int status = regls_factor (lambda, w);

      if (status)
        return status;

      if (w->fac_singular)
        {
          GSL_ERROR ("R^T R + lambda^2 L^T L is singular", GSL_ESING);
        }
      else
        {
          gsl_matrix_const_view Rf = gsl_matrix_const_submatrix (w->W, 0, 0, N, N);

          /* Rm := R^T (lower triangular) */
          gsl_matrix_set_zero (Rm);
          gsl_matrix_transpose_tricpy (CblasUpper, CblasNonUnit, Rm, w->R);

          /* Rm := Rf^{-T} R^T, then Rm := Rm R, then Rm := Rf^{-1} Rm */
          gsl_blas_dtrsm (CblasLeft, CblasUpper, CblasTrans, CblasNonUnit, 1.0, &Rf.matrix, Rm);
          gsl_blas_dtrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, w->R, Rm);
          gsl_blas_dtrsm (CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, &Rf.matrix, Rm);

          return GSL_SUCCESS;
        }
    }
}

/* the singular values of the standard form matrix, length nparams */
int
gsl_regls_svals (gsl_vector * s, gsl_regls_workspace * w)
{
  int status = regls_prepare (0, w);

  if (status)
    return status;
  else if (s->size != w->ns)
    {
      GSL_ERROR ("s must have length gsl_regls_nparams()", GSL_EBADLEN);
    }
  else
    {
      gsl_vector_const_view S = gsl_vector_const_subvector (w->S, 0, w->ns);
      gsl_vector_memcpy (s, &S.vector);
      return GSL_SUCCESS;
    }
}

/* the coefficients beta_i = u_i^T ys of the standard form (Picard plot), length nparams */
int
gsl_regls_picard (gsl_vector * beta, gsl_regls_workspace * w)
{
  int status = regls_prepare (0, w);

  if (status)
    return status;
  else if (beta->size != w->ns)
    {
      GSL_ERROR ("beta must have length gsl_regls_nparams()", GSL_EBADLEN);
    }
  else
    {
      gsl_vector_const_view b = gsl_vector_const_subvector (w->beta, 0, w->ns);
      gsl_vector_memcpy (beta, &b.vector);
      return GSL_SUCCESS;
    }
}

/*
gsl_regls_nparams()
  Number of parameters of the standard form: the rank of L (N for L = I or
a diagonal L with d_i > 0); 0 on error

Notes:
1) For a general L this computes its rank (a QR decomposition of L^T), not
the singular values
*/

size_t
gsl_regls_nparams (gsl_regls_workspace * w)
{
  if (w->L_type == GSL_REGLS_L_MATRIX)
    {
      if (regls_stdform_L (w))
        return 0;
    }

  return w->ns;
}

int
gsl_regls_smax (double * smax, gsl_regls_workspace * w)
{
  int status = regls_prepare (0, w);

  if (status)
    return status;

  *smax = gsl_vector_get (w->S, 0);

  return GSL_SUCCESS;
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/* allocate the matrices of a general L (if not yet allocated) */
static int
regls_alloc_L (gsl_regls_workspace * w)
{
  const size_t N = w->N;

  if (w->L != NULL)
    return GSL_SUCCESS;

  w->L = gsl_matrix_calloc (N, N);
  w->K = gsl_matrix_alloc (N, N);
  w->Ktau = gsl_vector_alloc (N);
  w->KT = gsl_matrix_alloc (GSL_MIN (REGLS_NB, N), N);
  w->perm = gsl_permutation_alloc (N);
  w->H = gsl_matrix_alloc (N, N);
  w->Htau = gsl_vector_alloc (N);

  if (w->L == NULL || w->K == NULL || w->Ktau == NULL || w->KT == NULL || w->perm == NULL ||
      w->H == NULL || w->Htau == NULL)
    {
      if (w->L) gsl_matrix_free (w->L);
      if (w->K) gsl_matrix_free (w->K);
      if (w->Ktau) gsl_vector_free (w->Ktau);
      if (w->KT) gsl_matrix_free (w->KT);
      if (w->perm) gsl_permutation_free (w->perm);
      if (w->H) gsl_matrix_free (w->H);
      if (w->Htau) gsl_vector_free (w->Htau);

      w->L = NULL;
      w->K = NULL;
      w->Ktau = NULL;
      w->KT = NULL;
      w->perm = NULL;
      w->H = NULL;
      w->Htau = NULL;

      GSL_ERROR ("failed to allocate regularization matrix", GSL_ENOMEM);
    }

  return GSL_SUCCESS;
}

/* allocate the storage of k right hand sides (if not yet large enough) */
static int
regls_alloc_rhs (const size_t k, gsl_regls_workspace * w)
{
  const size_t N = w->N;

  if (w->Z != NULL && w->krhs >= k)
    return GSL_SUCCESS;

  if (w->Z) gsl_matrix_free (w->Z);
  if (w->rhos) gsl_vector_free (w->rhos);
  if (w->HZ) gsl_matrix_free (w->HZ);
  if (w->Beta) gsl_matrix_free (w->Beta);
  if (w->SVwork) gsl_matrix_free (w->SVwork);

  w->Z = gsl_matrix_alloc (N, k);
  w->rhos = gsl_vector_alloc (k);
  w->HZ = gsl_matrix_alloc (N, k);
  w->Beta = gsl_matrix_alloc (N, k);
  w->SVwork = gsl_matrix_alloc (REGLS_NB, 6 * N + 2 + k);

  if (w->Z == NULL || w->rhos == NULL || w->HZ == NULL || w->Beta == NULL || w->SVwork == NULL)
    {
      /* the workspace remains valid for one right hand side */
      if (w->Z) gsl_matrix_free (w->Z);
      if (w->rhos) gsl_vector_free (w->rhos);
      if (w->HZ) gsl_matrix_free (w->HZ);
      if (w->Beta) gsl_matrix_free (w->Beta);
      if (w->SVwork) gsl_matrix_free (w->SVwork);

      w->Z = NULL;
      w->rhos = NULL;
      w->HZ = NULL;
      w->Beta = NULL;
      w->SVwork = gsl_matrix_alloc (REGLS_NB, 6 * N + 3);
      w->krhs = 1;
      w->nrhs = 1;
      w->irhs = 0;
      w->set = 0;

      GSL_ERROR ("failed to allocate right hand sides", GSL_ENOMEM);
    }

  w->krhs = k;

  return GSL_SUCCESS;
}

/*
regls_fold()
  Fold the first m rows of the block w->AB into the triangular matrix S:

  S(j0:n,j0:n) := triangular factor of [ S(j0:n,j0:n) ; AB(0:m,0:n-j0) ]

Inputs: n  - order of S (N or N+1)
        j0 - first column: the rows of the block are zero in columns
             0 to j0-1 of S, and are stored without them
        S  - n-by-n upper triangular matrix
        m  - number of rows of the block
        w  - workspace
*/

static int
regls_fold (const size_t n, const size_t j0, gsl_matrix * S, const size_t m,
            gsl_regls_workspace * w)
{
  const size_t nc = n - j0;
  gsl_matrix_view S1 = gsl_matrix_submatrix (S, j0, j0, nc, nc);
  gsl_matrix_view blk = gsl_matrix_submatrix (w->AB, 0, 0, m, nc);
  gsl_matrix_view T = gsl_matrix_submatrix (w->T, 0, 0, GSL_MIN (w->T->size1, nc), nc);

  return gsl_linalg_QR_UR_decomp (&S1.matrix, &blk.matrix, &T.matrix);
}

/*
regls_reduce()
  Reduce the rows sqrt(weights) [ X y ] to the triangular system (w->R,
w->z, w->rho)

Inputs: X       - m-by-N matrix
        y       - right hand side, length m
        weights - weights >= 0 of the rows, or NULL
        rho     - norm of a residual not represented by (X, y)
        w       - workspace
*/

static int
regls_reduce (const gsl_matrix * X, const gsl_vector * y, const gsl_vector * weights,
              const double rho, gsl_regls_workspace * w)
{
  const size_t N = w->N;
  const size_t m = X->size1;
  size_t i, j;

  w->fac_valid = 0;

  /* the rows are folded with gsl_tsqr, which keeps the factor of fewer
     rows than columns exactly zero below them */
  if (w->tq == NULL)
    {
      w->tq = gsl_tsqr_alloc (N, 1);
      if (w->tq == NULL)
        {
          GSL_ERROR ("failed to allocate TSQR workspace", GSL_ENOMEM);
        }
    }

  gsl_tsqr_reset (w->tq);

  for (i = 0; i < m; i += REGLS_BLOCK_ROWS)
    {
      const size_t mb = GSL_MIN (REGLS_BLOCK_ROWS, m - i);
      gsl_matrix_view blk = gsl_matrix_submatrix (w->AB, 0, 0, mb, N + 1);
      int status;

      for (j = 0; j < mb; ++j)
        {
          gsl_vector_const_view xr = gsl_matrix_const_row (X, i + j);
          gsl_vector_view br = gsl_matrix_subrow (w->AB, j, 0, N);
          const double sw = (weights != NULL) ? sqrt (gsl_vector_get (weights, i + j)) : 1.0;

          gsl_vector_memcpy (&br.vector, &xr.vector);
          gsl_vector_scale (&br.vector, sw);
          gsl_matrix_set (w->AB, j, N, sw * gsl_vector_get (y, i + j));
        }

      status = gsl_tsqr_accumulate (&blk.matrix, w->tq);
      if (status)
        return status;
    }

  {
    const gsl_matrix * Rt = gsl_tsqr_matrix_ptr (w->tq);
    gsl_matrix_const_view R = gsl_matrix_const_submatrix (Rt, 0, 0, N, N);
    gsl_vector_const_view z = gsl_matrix_const_subcolumn (Rt, N, 0, N);

    gsl_matrix_set_zero (w->R);
    gsl_matrix_tricpy (CblasUpper, CblasNonUnit, w->R, &R.matrix);
    gsl_vector_memcpy (w->z, &z.vector);
    w->rho = gsl_hypot (rho, gsl_tsqr_rnorm (0, w->tq));
  }

  return GSL_SUCCESS;
}

/*
regls_factor()
  Triangular factor of

  [ R         zeff ]  N
  [ lambda L   0   ]

in w->W (if not already valid for this lambda): W(0:N,0:N) = Rf and
W(0:N,N) = Qf^T [ zeff ; 0 ], so that dx = Rf^{-1} W(0:N,N). Sets
w->fac_singular if Rf is numerically singular.
*/

static int
regls_factor (const double lambda, gsl_regls_workspace * w)
{
  const size_t N = w->N;

  if (w->fac_valid && w->fac_lambda == lambda)
    return GSL_SUCCESS;

  w->fac_valid = 0;

  /* zeff = z - R x0 */
  gsl_vector_memcpy (w->zeff, w->z);
  if (w->prior)
    gsl_blas_dgemv (CblasNoTrans, -1.0, w->R, w->x0, 1.0, w->zeff);

  {
    gsl_matrix_view Rf = gsl_matrix_submatrix (w->W, 0, 0, N, N);
    gsl_vector_view c = gsl_matrix_subcolumn (w->W, N, 0, N);
    size_t i, j;

    gsl_matrix_set_zero (w->W);
    gsl_matrix_tricpy (CblasUpper, CblasNonUnit, &Rf.matrix, w->R);
    gsl_vector_memcpy (&c.vector, w->zeff);

    /*
     * fold the rows of lambda L, which is upper triangular: rows i0 to
     * i0+m-1 are zero in columns 0 to i0-1, and are folded into the
     * trailing part of the factor only
     */
    if (lambda > 0.0)
      {
        size_t i0;

        for (i0 = 0; i0 < N; i0 += REGLS_BLOCK_ROWS)
          {
            const size_t m = GSL_MIN (REGLS_BLOCK_ROWS, N - i0);
            const size_t nc = N + 1 - i0;
            gsl_matrix_view blk = gsl_matrix_submatrix (w->AB, 0, 0, m, nc);
            int status;

            gsl_matrix_set_zero (&blk.matrix);

            for (i = 0; i < m; ++i)
              {
                if (w->L_type == GSL_REGLS_L_IDENTITY)
                  {
                    gsl_matrix_set (&blk.matrix, i, i, lambda);
                  }
                else if (w->L_type == GSL_REGLS_L_DIAG)
                  {
                    gsl_matrix_set (&blk.matrix, i, i, lambda * gsl_vector_get (w->Ldiag, i0 + i));
                  }
                else
                  {
                    for (j = i; j < N - i0; ++j)
                      gsl_matrix_set (&blk.matrix, i, j, lambda * gsl_matrix_get (w->L, i0 + i, i0 + j));
                  }
              }

            status = regls_fold (N + 1, i0, w->W, m, w);
            if (status)
              return status;
          }
      }

    /* numerically singular? */
    {
      double rcond = 0.0;
      int singular = 0;

      for (i = 0; i < N; ++i)
        {
          if (gsl_matrix_get (&Rf.matrix, i, i) == 0.0)
            singular = 1;
        }

      if (!singular)
        {
          int status = gsl_linalg_tri_rcond (CblasUpper, &Rf.matrix, &rcond, w->work3);

          if (status)
            return status;
        }

      w->fac_singular = (singular || !(rcond > N * GSL_DBL_EPSILON));
    }
  }

  w->fac_lambda = lambda;
  w->fac_valid = 1;

  return GSL_SUCCESS;
}

/*
regls_solve_svd()
  Solution from the SVD of the standard form: the components of singular
values s_i > tol * s_max, with filter factors s_i^2 / (s_i^2 + lambda^2)

Inputs: lambda - regularization parameter
        tol    - relative tolerance of the singular values
        x      - (output) solution, length N
        rank   - (output) number of components used
        w      - workspace
*/

static int
regls_solve_svd (const double lambda, const double tol, gsl_vector * x, size_t * rank,
                 gsl_regls_workspace * w)
{
  int status;

  if (!w->set)
    {
      GSL_ERROR ("no least squares system has been set", GSL_EINVAL);
    }

  if (w->V == NULL)
    {
      w->V = gsl_matrix_alloc (w->N, w->N);
      if (w->V == NULL)
        {
          GSL_ERROR ("failed to allocate singular vectors", GSL_ENOMEM);
        }
    }

  status = regls_prepare (1, w);
  if (status)
    return status;

  {
    const size_t ns = w->ns;
    gsl_vector_view xs = gsl_vector_subvector (w->work2, 0, ns);
    gsl_vector_view c = gsl_vector_subvector (w->work, 0, ns);
    gsl_matrix_const_view V = gsl_matrix_const_submatrix (w->V, 0, 0, ns, ns);
    const double smax = gsl_vector_get (w->S, 0);
    size_t i, k = 0;

    /* c_i = f_i beta_i / s_i, xs = V c */
    for (i = 0; i < ns; ++i)
      {
        const double si = gsl_vector_get (w->S, i);
        double ci = 0.0;

        if (si > 0.0 && si > tol * smax)
          {
            double f, g;

            regls_filter (si, lambda, &f, &g);
            ci = f * gsl_vector_get (w->beta, i) / si;
            ++k;
          }

        gsl_vector_set (&c.vector, i, ci);
      }

    gsl_blas_dgemv (CblasNoTrans, 1.0, &V.matrix, &c.vector, 0.0, &xs.vector);

    *rank = k;

    return regls_backtransform (&xs.vector, x, w);
  }
}

/*
regls_backtransform()
  Solution x of the general form problem from the standard form solution
xs (length ns; may be a view of w->work2)
*/

static int
regls_backtransform (const gsl_vector * xs, gsl_vector * x, gsl_regls_workspace * w)
{
  if (w->L_type == GSL_REGLS_L_IDENTITY)
    {
      gsl_vector_memcpy (x, xs);
    }
  else if (w->L_type == GSL_REGLS_L_DIAG)
    {
      gsl_vector_memcpy (x, xs);
      gsl_vector_div (x, w->Ldiag);
    }
  else if (w->sf_full)
    {
      /* dx = L^{-1} xs */
      gsl_vector_memcpy (x, xs);
      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, w->L, x);
    }
  else
    {
      const size_t N = w->N;
      const size_t r = w->ns;
      const size_t nnull = w->nnull;
      gsl_matrix_const_view G = gsl_matrix_const_submatrix (w->K, 0, 0, r, r);
      gsl_matrix_const_view K1 = gsl_matrix_const_submatrix (w->K, 0, 0, N, w->nK);
      gsl_vector_const_view tau = gsl_vector_const_subvector (w->Ktau, 0, w->nK);
      gsl_matrix_const_view B1 = gsl_matrix_const_submatrix (w->H, 0, 0, nnull, r);
      gsl_matrix_const_view To = gsl_matrix_const_submatrix (w->H, 0, r, nnull, nnull);
      gsl_vector_const_view c1 = gsl_vector_const_subvector (w->hz, 0, nnull);
      gsl_vector_view u = gsl_vector_subvector (x, 0, r);
      gsl_vector_view wo = gsl_vector_subvector (x, r, nnull);
      int status;

      /* w_o = T_o^{-1} (c_1 - B_1 xs) */
      gsl_vector_memcpy (&wo.vector, &c1.vector);
      gsl_blas_dgemv (CblasNoTrans, -1.0, &B1.matrix, xs, 1.0, &wo.vector);
      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &To.matrix, &wo.vector);

      /* u = G^{-1} xs, dx = K [ u ; w_o ] */
      gsl_vector_memcpy (&u.vector, xs);
      gsl_blas_dtrsv (CblasUpper, w->G_trans ? CblasTrans : CblasNoTrans, CblasNonUnit, &G.matrix, &u.vector);

      status = gsl_linalg_QR_Qvec (&K1.matrix, &tau.vector, x);
      if (status)
        return status;
    }

  if (w->prior)
    gsl_vector_add (x, w->x0);

  return GSL_SUCCESS;
}

/* rnorm = ||y - X x||, snorm = ||L (x - x0)|| of a solution x */
static int
regls_norms (const gsl_vector * x, double * rnorm, double * snorm, gsl_regls_workspace * w)
{
  /* residual of the reduced system */
  gsl_vector_memcpy (w->work, w->z);
  gsl_blas_dgemv (CblasNoTrans, -1.0, w->R, x, 1.0, w->work);
  *rnorm = gsl_hypot (gsl_blas_dnrm2 (w->work), w->rho);

  /* x - x0 */
  gsl_vector_memcpy (w->work, x);
  if (w->prior)
    gsl_vector_sub (w->work, w->x0);

  if (w->L_type == GSL_REGLS_L_DIAG)
    gsl_vector_mul (w->work, w->Ldiag);
  else if (w->L_type == GSL_REGLS_L_MATRIX)
    gsl_blas_dtrmv (CblasUpper, CblasNoTrans, CblasNonUnit, w->L, w->work);

  *snorm = gsl_blas_dnrm2 (w->work);

  return GSL_SUCCESS;
}
