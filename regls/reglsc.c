/* regls/reglsc.c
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
 * Complex regularized linear least squares,
 *
 *   min_x || y - X x ||^2 + lambda^2 || L (x - x0) ||^2,
 *
 * with complex X, y, L, x0 and x and real lambda: the methods of regls.c,
 * with conjugate transposes. The singular values, the norms and the
 * criteria for lambda are real; the criteria are computed by the same code
 * as for real problems (curve_common.c), from the singular values and the
 * magnitudes of the coefficients beta.
 */

#include <config.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_permutation.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_tsqr.h>
#include <gsl/gsl_regls.h>

#include "commonc.c"

/* rows per block of the blocked QR reductions */
#define REGLS_BLOCK_ROWS 256

/* columns per panel of the blocked QR factorizations */
#define REGLS_NB 32

static int regls_alloc_L (gsl_regls_complex_workspace * w);
static int regls_alloc_rhs (const size_t k, gsl_regls_complex_workspace * w);
static int regls_fold (const size_t n, const size_t j0, gsl_matrix_complex * S, const size_t m,
                       gsl_regls_complex_workspace * w);
static int regls_reduce (const gsl_matrix_complex * X, const gsl_vector_complex * y, const gsl_vector * weights,
                         const double rho, gsl_regls_complex_workspace * w);
static int regls_factor (const double lambda, gsl_regls_complex_workspace * w);
static int regls_solve_svd (const double lambda, const double tol, gsl_vector_complex * x, size_t * rank,
                            gsl_regls_complex_workspace * w);
static int regls_backtransform (const gsl_vector_complex * xs, gsl_vector_complex * x,
                                gsl_regls_complex_workspace * w);
static int regls_norms (const gsl_vector_complex * x, double * rnorm, double * snorm,
                        gsl_regls_complex_workspace * w);

gsl_regls_complex_workspace *
gsl_regls_complex_alloc (const size_t N)
{
  gsl_regls_complex_workspace * w;

  if (N == 0)
    {
      GSL_ERROR_NULL ("N must be a positive integer", GSL_EINVAL);
    }

  w = calloc (1, sizeof (gsl_regls_complex_workspace));
  if (w == NULL)
    {
      GSL_ERROR_NULL ("failed to allocate workspace", GSL_ENOMEM);
    }

  w->N = N;

  w->R = gsl_matrix_complex_calloc (N, N);
  w->z = gsl_vector_complex_calloc (N);
  w->Ldiag = gsl_vector_alloc (N);
  w->x0 = gsl_vector_complex_calloc (N);
  w->zeff = gsl_vector_complex_alloc (N);
  w->hz = gsl_vector_complex_alloc (N);
  w->S = gsl_vector_alloc (N);
  w->beta = gsl_vector_complex_alloc (N);
  w->babs = gsl_vector_alloc (N);
  w->W = gsl_matrix_complex_alloc (N + 1, N + 1);
  w->T = gsl_matrix_complex_alloc (GSL_MIN (REGLS_NB, N + 1), N + 1);
  w->SVwork = gsl_matrix_complex_alloc (REGLS_NB, 6 * N + 3);
  w->AB = gsl_matrix_complex_alloc (REGLS_BLOCK_ROWS, N + 1);
  w->work = gsl_vector_complex_alloc (N);
  w->work2 = gsl_vector_complex_alloc (N);
  w->rwork = gsl_vector_alloc (6 * N);

  if (w->R == NULL || w->z == NULL || w->Ldiag == NULL || w->x0 == NULL || w->zeff == NULL ||
      w->hz == NULL || w->S == NULL || w->beta == NULL || w->babs == NULL || w->W == NULL ||
      w->T == NULL || w->AB == NULL || w->SVwork == NULL || w->work == NULL || w->work2 == NULL ||
      w->rwork == NULL)
    {
      gsl_regls_complex_free (w);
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
gsl_regls_complex_free (gsl_regls_complex_workspace * w)
{
  if (w == NULL)
    return;

  if (w->R) gsl_matrix_complex_free (w->R);
  if (w->z) gsl_vector_complex_free (w->z);
  if (w->Ldiag) gsl_vector_free (w->Ldiag);
  if (w->L) gsl_matrix_complex_free (w->L);
  if (w->x0) gsl_vector_complex_free (w->x0);
  if (w->K) gsl_matrix_complex_free (w->K);
  if (w->KT) gsl_matrix_complex_free (w->KT);
  if (w->perm) gsl_permutation_free (w->perm);
  if (w->H) gsl_matrix_complex_free (w->H);
  if (w->Htau) gsl_vector_complex_free (w->Htau);
  if (w->zeff) gsl_vector_complex_free (w->zeff);
  if (w->hz) gsl_vector_complex_free (w->hz);
  if (w->V) gsl_matrix_complex_free (w->V);
  if (w->S) gsl_vector_free (w->S);
  if (w->beta) gsl_vector_complex_free (w->beta);
  if (w->babs) gsl_vector_free (w->babs);
  if (w->W) gsl_matrix_complex_free (w->W);
  if (w->T) gsl_matrix_complex_free (w->T);
  if (w->SVwork) gsl_matrix_complex_free (w->SVwork);
  if (w->Z) gsl_matrix_complex_free (w->Z);
  if (w->rhos) gsl_vector_free (w->rhos);
  if (w->HZ) gsl_matrix_complex_free (w->HZ);
  if (w->Beta) gsl_matrix_complex_free (w->Beta);
  if (w->AB) gsl_matrix_complex_free (w->AB);
  if (w->tq) gsl_tsqr_complex_free (w->tq);
  if (w->work) gsl_vector_complex_free (w->work);
  if (w->work2) gsl_vector_complex_free (w->work2);
  if (w->rwork) gsl_vector_free (w->rwork);

  free (w);
}

/* the reduced system: see gsl_regls_set_reduced() */
int
gsl_regls_complex_set_reduced (const gsl_matrix_complex * R, const gsl_vector_complex * z, const double rho,
                               const size_t M, gsl_regls_complex_workspace * w)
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
              const gsl_complex rij = gsl_matrix_complex_get (R, i, j);

              if (GSL_REAL (rij) != 0.0 || GSL_IMAG (rij) != 0.0)
                {
                  triangular = 0;
                  break;
                }
            }
        }

      if (triangular)
        {
          gsl_matrix_complex_view R1 = gsl_matrix_complex_submatrix (w->R, 0, 0, m, N);
          gsl_vector_complex_view z1 = gsl_vector_complex_subvector (w->z, 0, m);

          gsl_matrix_complex_set_zero (w->R);
          gsl_vector_complex_set_zero (w->z);
          gsl_matrix_complex_memcpy (&R1.matrix, R);
          gsl_vector_complex_memcpy (&z1.vector, z);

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

/* the reduced system of a complex TSQR accumulation: see gsl_regls_set_tsqr() */
int
gsl_regls_complex_set_tsqr (const gsl_tsqr_complex_workspace * t, const size_t i,
                            gsl_regls_complex_workspace * w)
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
      const gsl_matrix_complex * Rt = gsl_tsqr_complex_matrix_ptr (t);
      gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (Rt, 0, 0, N, N);
      gsl_vector_complex_const_view z = gsl_matrix_complex_const_subcolumn (Rt, N + i, 0, N);
      int status;
      size_t j;

      if (k > 1)
        {
          status = regls_alloc_rhs (k, w);
          if (status)
            return status;
        }

      status = gsl_regls_complex_set_reduced (&R.matrix, &z.vector, gsl_tsqr_complex_rnorm (i, t),
                                              gsl_tsqr_complex_nrows (t), w);
      if (status)
        return status;

      if (k > 1)
        {
          for (j = 0; j < k; ++j)
            {
              gsl_vector_complex_const_view zj = gsl_matrix_complex_const_subcolumn (Rt, N + j, 0, N);
              gsl_vector_complex_view Zj = gsl_matrix_complex_column (w->Z, j);

              gsl_vector_complex_memcpy (&Zj.vector, &zj.vector);
              gsl_vector_set (w->rhos, j, gsl_tsqr_complex_rnorm (j, t));
            }

          w->nrhs = k;
          w->irhs = i;
        }

      return GSL_SUCCESS;
    }
}

/* change the active right hand side: see gsl_regls_select_rhs() */
int
gsl_regls_complex_select_rhs (const size_t i, gsl_regls_complex_workspace * w)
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

size_t
gsl_regls_complex_nrhs (const gsl_regls_complex_workspace * w)
{
  return w->nrhs;
}

/* the system from the data X, y with real weights: see gsl_regls_set_dense() */
int
gsl_regls_complex_set_dense (const gsl_matrix_complex * X, const gsl_vector_complex * y,
                             const gsl_vector * weights, gsl_regls_complex_workspace * w)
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
gsl_regls_complex_set_L_identity (gsl_regls_complex_workspace * w)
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

/* L = diag(d), d_i >= 0 real: see gsl_regls_set_L_diag() */
int
gsl_regls_complex_set_L_diag (const gsl_vector * d, gsl_regls_complex_workspace * w)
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

      /* the triangular factor is diag(d); L^H is kept in K for the standard
         form (regls_stdform_L()) */
      gsl_matrix_complex_set_zero (w->L);
      gsl_matrix_complex_set_zero (w->K);

      for (i = 0; i < N; ++i)
        {
          const double di = gsl_vector_get (d, i);

          gsl_matrix_complex_set (w->L, i, i, gsl_complex_rect (di, 0.0));

          if (di > 0.0)
            gsl_matrix_complex_set (w->K, i, m++, gsl_complex_rect (di, 0.0));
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

/* a general P-by-N complex regularization matrix: see gsl_regls_set_L() */
int
gsl_regls_complex_set_L (const gsl_matrix_complex * L, gsl_regls_complex_workspace * w)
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

      gsl_matrix_complex_set_zero (w->L);

      for (i = 0; i < P; i += REGLS_BLOCK_ROWS)
        {
          const size_t m = GSL_MIN (REGLS_BLOCK_ROWS, P - i);
          gsl_matrix_complex_const_view Li = gsl_matrix_complex_const_submatrix (L, i, 0, m, N);
          gsl_matrix_complex_view blk = gsl_matrix_complex_submatrix (w->AB, 0, 0, m, N);

          gsl_matrix_complex_memcpy (&blk.matrix, &Li.matrix);

          status = regls_fold (N, 0, w->L, m, w);
          if (status)
            return status;
        }

      for (i = 0; i < N; ++i)
        lmax = GSL_MAX (lmax, gsl_complex_abs (gsl_matrix_complex_get (w->L, i, i)));

      if (!(lmax > 0.0))
        {
          GSL_ERROR ("regularization matrix is zero", GSL_EINVAL);
        }

      /* P < N rows: L^H is kept in K for the standard form (regls_stdform_L()) */
      if (P < N)
        {
          gsl_matrix_complex_view K1 = gsl_matrix_complex_submatrix (w->K, 0, 0, N, P);
          gsl_matrix_complex_conjtrans_memcpy (&K1.matrix, L);
        }

      w->Lrows = GSL_MIN (P, N);
      w->L_type = GSL_REGLS_L_MATRIX;

      return GSL_SUCCESS;
    }
}

/* prior mean x0 (NULL: x0 = 0) */
int
gsl_regls_complex_set_prior (const gsl_vector_complex * x0, gsl_regls_complex_workspace * w)
{
  if (x0 == NULL)
    {
      w->prior = 0;
      gsl_vector_complex_set_zero (w->x0);
    }
  else if (x0->size != w->N)
    {
      GSL_ERROR ("x0 must have length N", GSL_EBADLEN);
    }
  else
    {
      w->prior = 1;
      gsl_vector_complex_memcpy (w->x0, x0);
    }

  /* the standard form matrix does not depend on x0 */
  w->svd_valid = 0;
  w->fac_valid = 0;

  return GSL_SUCCESS;
}

/* Tikhonov regularized solution for lambda >= 0: see gsl_regls_solve() */
int
gsl_regls_complex_solve (const double lambda, gsl_vector_complex * x, double * rnorm, double * snorm,
                         gsl_regls_complex_workspace * w)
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
          gsl_matrix_complex_const_view Rf = gsl_matrix_complex_const_submatrix (w->W, 0, 0, N, N);
          gsl_vector_complex_const_view c = gsl_matrix_complex_const_subcolumn (w->W, N, 0, N);

          gsl_vector_complex_memcpy (x, &c.vector);
          gsl_blas_ztrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &Rf.matrix, x);

          if (w->prior)
            gsl_vector_complex_add (x, w->x0);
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

/* truncated SVD solution: see gsl_regls_tsvd() */
int
gsl_regls_complex_tsvd (const double tol, gsl_vector_complex * x, double * rnorm, double * snorm,
                        size_t * rank, gsl_regls_complex_workspace * w)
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
gsl_regls_complex_dof (const double lambda, double * dof, gsl_regls_complex_workspace * w)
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
gsl_regls_complex_covar()
  C = (R^H R + lambda^2 L^H L)^{-1}, the covariance matrix of x for unit
noise variance E|e_i|^2 = 1: see gsl_regls_covar()

Notes:
1) C = Rf^{-1} Rf^{-H} with the triangular factor Rf of [ R ; lambda L ]
*/

int
gsl_regls_complex_covar (const double lambda, gsl_matrix_complex * C, gsl_regls_complex_workspace * w)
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
          GSL_ERROR ("R^H R + lambda^2 L^H L is singular", GSL_ESING);
        }
      else
        {
          gsl_matrix_complex_const_view Rf = gsl_matrix_complex_const_submatrix (w->W, 0, 0, N, N);

          /* C = (Rf^H Rf)^{-1}: Rf^H is a Cholesky factor */
          gsl_matrix_complex_conjtrans_tricpy (CblasUpper, CblasNonUnit, C, &Rf.matrix);

          return gsl_linalg_complex_cholesky_invert (C);
        }
    }
}

/*
gsl_regls_complex_resolution()
  Model resolution matrix

  Rm = (R^H R + lambda^2 L^H L)^{-1} R^H R = C R^H R

which maps the true parameters to the expected regularized solution,
E[x] = Rm x_true + (I - Rm) x0

Inputs: lambda - regularization parameter, >= 0
        Rm     - (output) N-by-N resolution matrix
        w      - workspace

Return: success/error; GSL_ESING if R^H R + lambda^2 L^H L is numerically
singular

Notes:
1) Rm = Rf^{-1} Rf^{-H} R^H R with the triangular factor Rf of
[ R ; lambda L ] of gsl_regls_complex_solve() (reused for the same lambda), computed
in place by two triangular solves and a triangular product, without the
cancellation of I - lambda^2 C L^H L for large lambda
2) trace(Rm) is the effective number of parameters (gsl_regls_complex_dof())
*/

int
gsl_regls_complex_resolution (const double lambda, gsl_matrix_complex * Rm, gsl_regls_complex_workspace * w)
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
          GSL_ERROR ("R^H R + lambda^2 L^H L is singular", GSL_ESING);
        }
      else
        {
          gsl_matrix_complex_const_view Rf = gsl_matrix_complex_const_submatrix (w->W, 0, 0, N, N);

          /* Rm := R^H (lower triangular) */
          gsl_matrix_complex_set_zero (Rm);
          gsl_matrix_complex_conjtrans_tricpy (CblasUpper, CblasNonUnit, Rm, w->R);

          /* Rm := Rf^{-H} R^H, then Rm := Rm R, then Rm := Rf^{-1} Rm */
          gsl_blas_ztrsm (CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &Rf.matrix, Rm);
          gsl_blas_ztrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, w->R, Rm);
          gsl_blas_ztrsm (CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, &Rf.matrix, Rm);

          return GSL_SUCCESS;
        }
    }
}

/* the singular values of the standard form matrix, length nparams */
int
gsl_regls_complex_svals (gsl_vector * s, gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);

  if (status)
    return status;
  else if (s->size != w->ns)
    {
      GSL_ERROR ("s must have length gsl_regls_complex_nparams()", GSL_EBADLEN);
    }
  else
    {
      gsl_vector_const_view S = gsl_vector_const_subvector (w->S, 0, w->ns);
      gsl_vector_memcpy (s, &S.vector);
      return GSL_SUCCESS;
    }
}

/* the magnitudes |beta_i| = |u_i^H ys| of the coefficients of the standard form (Picard plot) */
int
gsl_regls_complex_picard (gsl_vector * beta, gsl_regls_complex_workspace * w)
{
  int status = regls_prepare (0, w);

  if (status)
    return status;
  else if (beta->size != w->ns)
    {
      GSL_ERROR ("beta must have length gsl_regls_complex_nparams()", GSL_EBADLEN);
    }
  else
    {
      gsl_vector_const_view b = gsl_vector_const_subvector (w->babs, 0, w->ns);
      gsl_vector_memcpy (beta, &b.vector);
      return GSL_SUCCESS;
    }
}

/* number of parameters of the standard form, the rank of L; 0 on error */
size_t
gsl_regls_complex_nparams (gsl_regls_complex_workspace * w)
{
  if (w->L_type == GSL_REGLS_L_MATRIX)
    {
      if (regls_stdform_L (w))
        return 0;
    }

  return w->ns;
}

int
gsl_regls_complex_smax (double * smax, gsl_regls_complex_workspace * w)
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
regls_alloc_L (gsl_regls_complex_workspace * w)
{
  const size_t N = w->N;

  if (w->L != NULL)
    return GSL_SUCCESS;

  w->L = gsl_matrix_complex_calloc (N, N);
  w->K = gsl_matrix_complex_alloc (N, N);
  w->KT = gsl_matrix_complex_alloc (GSL_MIN (REGLS_NB, N), N);
  w->perm = gsl_permutation_alloc (N);
  w->H = gsl_matrix_complex_alloc (N, N);
  w->Htau = gsl_vector_complex_alloc (N);

  if (w->L == NULL || w->K == NULL || w->KT == NULL || w->perm == NULL || w->H == NULL || w->Htau == NULL)
    {
      if (w->L) gsl_matrix_complex_free (w->L);
      if (w->K) gsl_matrix_complex_free (w->K);
      if (w->KT) gsl_matrix_complex_free (w->KT);
      if (w->perm) gsl_permutation_free (w->perm);
      if (w->H) gsl_matrix_complex_free (w->H);
      if (w->Htau) gsl_vector_complex_free (w->Htau);

      w->L = NULL;
      w->K = NULL;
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
regls_alloc_rhs (const size_t k, gsl_regls_complex_workspace * w)
{
  const size_t N = w->N;

  if (w->Z != NULL && w->krhs >= k)
    return GSL_SUCCESS;

  if (w->Z) gsl_matrix_complex_free (w->Z);
  if (w->rhos) gsl_vector_free (w->rhos);
  if (w->HZ) gsl_matrix_complex_free (w->HZ);
  if (w->Beta) gsl_matrix_complex_free (w->Beta);
  if (w->SVwork) gsl_matrix_complex_free (w->SVwork);

  w->Z = gsl_matrix_complex_alloc (N, k);
  w->rhos = gsl_vector_alloc (k);
  w->HZ = gsl_matrix_complex_alloc (N, k);
  w->Beta = gsl_matrix_complex_alloc (N, k);
  w->SVwork = gsl_matrix_complex_alloc (REGLS_NB, 6 * N + 2 + k);

  if (w->Z == NULL || w->rhos == NULL || w->HZ == NULL || w->Beta == NULL || w->SVwork == NULL)
    {
      /* the workspace remains valid for one right hand side */
      if (w->Z) gsl_matrix_complex_free (w->Z);
      if (w->rhos) gsl_vector_free (w->rhos);
      if (w->HZ) gsl_matrix_complex_free (w->HZ);
      if (w->Beta) gsl_matrix_complex_free (w->Beta);
      if (w->SVwork) gsl_matrix_complex_free (w->SVwork);

      w->Z = NULL;
      w->rhos = NULL;
      w->HZ = NULL;
      w->Beta = NULL;
      w->SVwork = gsl_matrix_complex_alloc (REGLS_NB, 6 * N + 3);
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
*/

static int
regls_fold (const size_t n, const size_t j0, gsl_matrix_complex * S, const size_t m,
            gsl_regls_complex_workspace * w)
{
  const size_t nc = n - j0;
  gsl_matrix_complex_view S1 = gsl_matrix_complex_submatrix (S, j0, j0, nc, nc);
  gsl_matrix_complex_view blk = gsl_matrix_complex_submatrix (w->AB, 0, 0, m, nc);
  gsl_matrix_complex_view T = gsl_matrix_complex_submatrix (w->T, 0, 0, GSL_MIN (w->T->size1, nc), nc);

  return gsl_linalg_complex_QR_UR_decomp (&S1.matrix, &blk.matrix, &T.matrix);
}

/*
regls_reduce()
  Reduce the rows sqrt(weights) [ X y ] to the triangular system (w->R,
w->z, w->rho)
*/

static int
regls_reduce (const gsl_matrix_complex * X, const gsl_vector_complex * y, const gsl_vector * weights,
              const double rho, gsl_regls_complex_workspace * w)
{
  const size_t N = w->N;
  const size_t m = X->size1;
  size_t i, j;

  w->fac_valid = 0;

  /* the rows are folded with gsl_tsqr, which keeps the factor of fewer
     rows than columns exactly zero below them */
  if (w->tq == NULL)
    {
      w->tq = gsl_tsqr_complex_alloc (N, 1);
      if (w->tq == NULL)
        {
          GSL_ERROR ("failed to allocate TSQR workspace", GSL_ENOMEM);
        }
    }

  gsl_tsqr_complex_reset (w->tq);

  for (i = 0; i < m; i += REGLS_BLOCK_ROWS)
    {
      const size_t mb = GSL_MIN (REGLS_BLOCK_ROWS, m - i);
      gsl_matrix_complex_view blk = gsl_matrix_complex_submatrix (w->AB, 0, 0, mb, N + 1);
      int status;

      for (j = 0; j < mb; ++j)
        {
          gsl_vector_complex_const_view xr = gsl_matrix_complex_const_row (X, i + j);
          gsl_vector_complex_view br = gsl_matrix_complex_subrow (w->AB, j, 0, N);
          const double sw = (weights != NULL) ? sqrt (gsl_vector_get (weights, i + j)) : 1.0;

          gsl_vector_complex_memcpy (&br.vector, &xr.vector);
          gsl_blas_zdscal (sw, &br.vector);
          gsl_matrix_complex_set (w->AB, j, N, gsl_complex_mul_real (gsl_vector_complex_get (y, i + j), sw));
        }

      status = gsl_tsqr_complex_accumulate (&blk.matrix, w->tq);
      if (status)
        return status;
    }

  {
    const gsl_matrix_complex * Rt = gsl_tsqr_complex_matrix_ptr (w->tq);
    gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (Rt, 0, 0, N, N);
    gsl_vector_complex_const_view z = gsl_matrix_complex_const_subcolumn (Rt, N, 0, N);

    gsl_matrix_complex_set_zero (w->R);
    gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, w->R, &R.matrix);
    gsl_vector_complex_memcpy (w->z, &z.vector);
    w->rho = gsl_hypot (rho, gsl_tsqr_complex_rnorm (0, w->tq));
  }

  return GSL_SUCCESS;
}

/*
regls_factor()
  Triangular factor of [ R zeff ; lambda L 0 ] in w->W (if not already valid
for this lambda): W(0:N,0:N) = Rf and W(0:N,N) = Qf^H [ zeff ; 0 ]. Sets
w->fac_singular if Rf is numerically singular.
*/

static int
regls_factor (const double lambda, gsl_regls_complex_workspace * w)
{
  const size_t N = w->N;

  if (w->fac_valid && w->fac_lambda == lambda)
    return GSL_SUCCESS;

  w->fac_valid = 0;

  /* zeff = z - R x0 */
  gsl_vector_complex_memcpy (w->zeff, w->z);
  if (w->prior)
    gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_NEGONE, w->R, w->x0, GSL_COMPLEX_ONE, w->zeff);

  {
    gsl_matrix_complex_view Rf = gsl_matrix_complex_submatrix (w->W, 0, 0, N, N);
    gsl_vector_complex_view c = gsl_matrix_complex_subcolumn (w->W, N, 0, N);
    size_t i, j;

    gsl_matrix_complex_set_zero (w->W);
    gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, &Rf.matrix, w->R);
    gsl_vector_complex_memcpy (&c.vector, w->zeff);

    /* fold the rows of lambda L (upper triangular), as in regls.c */
    if (lambda > 0.0)
      {
        size_t i0;

        for (i0 = 0; i0 < N; i0 += REGLS_BLOCK_ROWS)
          {
            const size_t m = GSL_MIN (REGLS_BLOCK_ROWS, N - i0);
            const size_t nc = N + 1 - i0;
            gsl_matrix_complex_view blk = gsl_matrix_complex_submatrix (w->AB, 0, 0, m, nc);
            int status;

            gsl_matrix_complex_set_zero (&blk.matrix);

            for (i = 0; i < m; ++i)
              {
                if (w->L_type == GSL_REGLS_L_IDENTITY)
                  {
                    gsl_matrix_complex_set (&blk.matrix, i, i, gsl_complex_rect (lambda, 0.0));
                  }
                else if (w->L_type == GSL_REGLS_L_DIAG)
                  {
                    gsl_matrix_complex_set (&blk.matrix, i, i,
                                            gsl_complex_rect (lambda * gsl_vector_get (w->Ldiag, i0 + i), 0.0));
                  }
                else
                  {
                    for (j = i; j < N - i0; ++j)
                      gsl_matrix_complex_set (&blk.matrix, i, j,
                                              gsl_complex_mul_real (gsl_matrix_complex_get (w->L, i0 + i, i0 + j), lambda));
                  }
              }

            status = regls_fold (N + 1, i0, w->W, m, w);
            if (status)
              return status;
          }
      }

    /* numerically singular? */
    {
      int singular;
      int status = regls_tri_singular (&Rf.matrix, &singular, w);

      if (status)
        return status;

      w->fac_singular = singular;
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
*/

static int
regls_solve_svd (const double lambda, const double tol, gsl_vector_complex * x, size_t * rank,
                 gsl_regls_complex_workspace * w)
{
  int status;

  if (!w->set)
    {
      GSL_ERROR ("no least squares system has been set", GSL_EINVAL);
    }

  if (w->V == NULL)
    {
      w->V = gsl_matrix_complex_alloc (w->N, w->N);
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
    gsl_vector_complex_view xs = gsl_vector_complex_subvector (w->work2, 0, ns);
    gsl_vector_complex_view c = gsl_vector_complex_subvector (w->work, 0, ns);
    gsl_matrix_complex_const_view V = gsl_matrix_complex_const_submatrix (w->V, 0, 0, ns, ns);
    const double smax = gsl_vector_get (w->S, 0);
    size_t i, k = 0;

    /* c_i = f_i beta_i / s_i, xs = V c */
    for (i = 0; i < ns; ++i)
      {
        const double si = gsl_vector_get (w->S, i);
        gsl_complex ci = GSL_COMPLEX_ZERO;

        if (si > 0.0 && si > tol * smax)
          {
            double f, g;

            regls_filter (si, lambda, &f, &g);
            ci = gsl_complex_mul_real (gsl_vector_complex_get (w->beta, i), f / si);
            ++k;
          }

        gsl_vector_complex_set (&c.vector, i, ci);
      }

    gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_ONE, &V.matrix, &c.vector, GSL_COMPLEX_ZERO, &xs.vector);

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
regls_backtransform (const gsl_vector_complex * xs, gsl_vector_complex * x, gsl_regls_complex_workspace * w)
{
  const size_t N = w->N;
  size_t i;

  if (w->L_type == GSL_REGLS_L_IDENTITY)
    {
      gsl_vector_complex_memcpy (x, xs);
    }
  else if (w->L_type == GSL_REGLS_L_DIAG)
    {
      for (i = 0; i < N; ++i)
        gsl_vector_complex_set (x, i, gsl_complex_div_real (gsl_vector_complex_get (xs, i), gsl_vector_get (w->Ldiag, i)));
    }
  else if (w->sf_full)
    {
      /* dx = L^{-1} xs */
      gsl_vector_complex_memcpy (x, xs);
      gsl_blas_ztrsv (CblasUpper, CblasNoTrans, CblasNonUnit, w->L, x);
    }
  else
    {
      const size_t r = w->ns;
      const size_t nnull = w->nnull;
      const size_t nK = w->nK;
      gsl_matrix_complex_const_view G = gsl_matrix_complex_const_submatrix (w->K, 0, 0, r, r);
      gsl_matrix_complex_const_view K1 = gsl_matrix_complex_const_submatrix (w->K, 0, 0, N, nK);
      gsl_matrix_complex_const_view T = gsl_matrix_complex_const_submatrix (w->KT, 0, 0, GSL_MIN (w->KT->size1, nK), nK);
      gsl_matrix_complex_const_view B1 = gsl_matrix_complex_const_submatrix (w->H, 0, 0, nnull, r);
      gsl_matrix_complex_const_view To = gsl_matrix_complex_const_submatrix (w->H, 0, r, nnull, nnull);
      gsl_vector_complex_const_view c1 = gsl_vector_complex_const_subvector (w->hz, 0, nnull);
      gsl_vector_complex_view u = gsl_vector_complex_subvector (x, 0, r);
      gsl_vector_complex_view wo = gsl_vector_complex_subvector (x, r, nnull);
      gsl_vector_complex_view work = gsl_vector_complex_subvector (w->work, 0, nK);
      int status;

      /* w_o = T_o^{-1} (c_1 - B_1 xs) */
      gsl_vector_complex_memcpy (&wo.vector, &c1.vector);
      gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_NEGONE, &B1.matrix, xs, GSL_COMPLEX_ONE, &wo.vector);
      gsl_blas_ztrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &To.matrix, &wo.vector);

      /* u = G^{-1} xs, dx = K [ u ; w_o ] */
      gsl_vector_complex_memcpy (&u.vector, xs);
      gsl_blas_ztrsv (CblasUpper, w->G_trans ? CblasConjTrans : CblasNoTrans, CblasNonUnit, &G.matrix, &u.vector);

      status = gsl_linalg_complex_QR_Qvec_r (&K1.matrix, &T.matrix, x, &work.vector);
      if (status)
        return status;
    }

  if (w->prior)
    gsl_vector_complex_add (x, w->x0);

  return GSL_SUCCESS;
}

/* rnorm = ||y - X x||, snorm = ||L (x - x0)|| of a solution x */
static int
regls_norms (const gsl_vector_complex * x, double * rnorm, double * snorm, gsl_regls_complex_workspace * w)
{
  const size_t N = w->N;
  size_t i;

  /* residual of the reduced system */
  gsl_vector_complex_memcpy (w->work, w->z);
  gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_NEGONE, w->R, x, GSL_COMPLEX_ONE, w->work);
  *rnorm = gsl_hypot (gsl_blas_dznrm2 (w->work), w->rho);

  /* x - x0 */
  gsl_vector_complex_memcpy (w->work, x);
  if (w->prior)
    gsl_vector_complex_sub (w->work, w->x0);

  if (w->L_type == GSL_REGLS_L_DIAG)
    {
      for (i = 0; i < N; ++i)
        gsl_vector_complex_set (w->work, i, gsl_complex_mul_real (gsl_vector_complex_get (w->work, i),
                                                                  gsl_vector_get (w->Ldiag, i)));
    }
  else if (w->L_type == GSL_REGLS_L_MATRIX)
    {
      gsl_blas_ztrmv (CblasUpper, CblasNoTrans, CblasNonUnit, w->L, w->work);
    }

  *snorm = gsl_blas_dznrm2 (w->work);

  return GSL_SUCCESS;
}
