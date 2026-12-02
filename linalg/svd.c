/* linalg/svd.c
 *
 * Copyright (C) 1996, 1997, 1998, 1999, 2000, 2004, 2007, 2010 Gerard Jungman, Brian Gough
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

#include <config.h>
#include <stdlib.h>
#include <string.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>

#include <gsl/gsl_linalg.h>

#include "svdstep.c"

/*
 * gsl_linalg_SV_values(): two-stage bidiagonalization for N >= SVD_TWO_STAGE_MIN
 * (at least 6), where it is faster than the one-stage bidiagonalization
 * (the crossover was near N = 780 on the machine where this was tuned,
 * with a band width of 32), and when B and C have at most N/10 columns in
 * all: the band stage applies O(N^2) rotations to the rows of B and C, the
 * one-stage path Level 3 BLAS block reflectors
 */
#define SVD_TWO_STAGE_MIN 800

/* algorithms of the SVD of a wide matrix (svd_wide()) */
#define SVD_GOLUB_REINSCH  0
#define SVD_MODIFIED       1
#define SVD_JACOBI         2
#define SVD_GOLUB_REINSCH2 3

/*
 * gsl_linalg_SV_decomp(), gsl_linalg_SV_decomp2(): U and V are formed with
 * block reflectors for N >= SVD_BLOCK_MIN (at least 2), in panels of SVD_NB
 * Householder transformations in gsl_linalg_SV_decomp()
 */
#define SVD_BLOCK_MIN 48
#define SVD_NB        32

/*
 * gsl_linalg_SV_decomp() and gsl_linalg_SV_values() compute a QR
 * decomposition first for M >= SVD_QR_RATIO * N: the SVD of R (N-by-N) is
 * then much cheaper than that of A
 */
#define SVD_QR_RATIO  1.3

static int svd_wide (gsl_matrix * A, gsl_matrix * X, gsl_matrix * R, gsl_matrix * V, gsl_vector * S,
                     gsl_vector * work, const int method);
static void svd_column (gsl_matrix * A, gsl_matrix * V, gsl_vector * S);
static int svd_decomp_jacobi_body (gsl_matrix * A, gsl_matrix * Q, gsl_vector * S);
static int svd_decomp_mod_body (gsl_matrix * A,
                          gsl_matrix * X,
                          gsl_matrix * V, gsl_vector * S, gsl_vector * work);
static int svd_values_body (gsl_matrix * A, gsl_matrix * B, gsl_matrix * C, gsl_vector * S, gsl_matrix * work);
static int svd_decomp2_body (gsl_matrix * A, gsl_matrix * X, gsl_matrix * V, gsl_vector * S, gsl_matrix * work);
static int svd_decomp_body (gsl_matrix * A, gsl_matrix * V, gsl_vector * S,
                      gsl_vector * work);
static int svd_decomp_tall (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, gsl_vector * f,
                            gsl_matrix * work, const int blocked);
static int svd_bidiag_blocked (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, gsl_vector * f,
                               gsl_matrix * work);
static int svd_values_onestage (gsl_matrix * A, gsl_matrix * B, gsl_matrix * C, gsl_vector * S,
                                gsl_vector * f, gsl_matrix * wb, gsl_matrix * work);
static int svd_form_Q (gsl_matrix * A, const size_t K, const gsl_vector * tau, gsl_matrix * work);
static int svd_decomp_qr (gsl_matrix * A, gsl_matrix * X, gsl_matrix * V, gsl_vector * S, gsl_matrix * work);

/* Factorise a general M x N matrix A into,
 *
 *   A = U D V^T
 *
 * where U is a column-orthogonal M x N matrix (U^T U = I), 
 * D is a diagonal N x N matrix, 
 * and V is an N x N orthogonal matrix (V^T V = V V^T = I)
 *
 * U is stored in the original matrix A, which has the same size
 *
 * V is stored as a separate matrix (not V^T). You must take the
 * transpose to form the product above.
 *
 * The diagonal matrix D is stored in the vector S,  D_ii = S_i
 *
 * For M < N (svd_wide()), only the first M singular values can be
 * nonzero: S_i = 0 and column i of U is zero for i >= M, and the last
 * N - M columns of V are an orthonormal basis of the null space of A
 */

int
gsl_linalg_SV_decomp (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, 
                      gsl_vector * work)
{
  gsl_matrix * Am = A;
  const double anrm = svd_max_abs (Am);
  const int e = svd_scale_exponent (anrm);
  int status;

  /* scale A by a power of 2 when its elements are huge or tiny */
  svd_scale_matrix (Am, -e);

  status = svd_decomp_body (A, V, S, work);

  if (e != 0)
    {
      /* singular values of the scaled matrix; restore A for invalid arguments */
      if (S->size == A->size2)
        svd_scale_vector (S, e);

      if (status == GSL_EBADLEN || status == GSL_ENOTSQR)
        svd_scale_matrix (Am, e);
    }

  return status;
}

/*
gsl_linalg_SV_decomp2()
  Singular value decomposition A = U S V^T, as gsl_linalg_SV_decomp(),
with a workspace which allows U and V to be formed with Level 3 BLAS

Inputs: A    - M-by-N matrix; on output, U
        X    - K-by-K workspace, K = MIN(M,N), or NULL; with X, a QR
               decomposition is computed first for M >= 1.3 N (or
               N >= 1.3 M), see note 3
        V    - (output) N-by-N matrix V
        S    - (output) singular values in decreasing order, length N
        work - workspace, nb-by-L with L >= 2*max(M,N) + 4*min(M,N); its
               number of rows nb >= 1 is the number of Householder
               transformations which are applied together (32 is a
               suitable value)

Return: success/error

Notes:
1) The matrix is reduced to bidiagonal form (gsl_linalg_bidiag_decomp2()),
U and V are formed from the Householder vectors in panels of nb, with the
block reflectors of gsl_linalg_QR_T() and gsl_linalg_LQ_T(), and the
implicit QR iteration is applied to the bidiagonal matrix, its rotations
being accumulated in U and V

2) For M < N, see gsl_linalg_SV_decomp()

3) For a tall matrix the SVD of the triangular factor of A = Q R, in X,
is much cheaper than that of A: R = U_R S V^T, U = Q U_R (svd_decomp_qr())
*/

int
gsl_linalg_SV_decomp2 (gsl_matrix * A, gsl_matrix * X, gsl_matrix * V, gsl_vector * S, gsl_matrix * work)
{
  gsl_matrix * Am = A;
  const double anrm = svd_max_abs (Am);
  const int e = svd_scale_exponent (anrm);
  int status;

  /* scale A by a power of 2 when its elements are huge or tiny */
  svd_scale_matrix (Am, -e);

  status = svd_decomp2_body (A, X, V, S, work);

  if (e != 0)
    {
      /* singular values of the scaled matrix; restore A for invalid arguments */
      if (S->size == A->size2)
        svd_scale_vector (S, e);

      if (status == GSL_EBADLEN || status == GSL_ENOTSQR)
        svd_scale_matrix (Am, e);
    }

  return status;
}


/*
gsl_linalg_SV_values()
  Singular values of an M-by-N matrix A, M >= N, without the singular
vectors; optionally U^T B and V^T C for matrices B and C, where
A = U S V^T. This is much faster than gsl_linalg_SV_decomp(), which
spends most of its time accumulating U and V.

Inputs: A    - M-by-N matrix, M >= N; destroyed on output
        B    - M-by-KB matrix, or NULL; on output, the first N rows are
               U^T B (in the order of the singular values), and rows N to
               M-1 are the components of B orthogonal to the range of A:
               the norm of column j of these rows is the residual norm of
               the least squares problem min || A x - B(:,j) ||
        C    - N-by-KC matrix, or NULL; on output, V^T C
        S    - (output) singular values in decreasing order, length N
        work - workspace, nb-by-L with L >= M + 4*N + 2 + max(KB, KC); its
               number of rows nb >= 1 is the band width of the two-stage
               bidiagonalization (16 to 32 are suitable values)

Return: success/error

Notes:
1) A is reduced to band form with Level 3 BLAS
(gsl_linalg_bidiag_band_reduce()) and then to bidiagonal form
(gsl_linalg_bidiag_band_decomp()); the transformations of both stages and
the rotations of the QR iteration on the bidiagonal matrix are applied to
B and C instead of being accumulated in U and V. For N less than
SVD_TWO_STAGE_MIN, where the two stages do not pay, A is reduced directly
to bidiagonal form (gsl_linalg_bidiag_decomp())

2) The singular vectors are determined up to the usual sign of each pair
(u_i, v_i), and so are the rows of U^T B and V^T C

3) For a matrix with M < N, pass its transpose: the singular values are
the same, and the roles of U and V are exchanged
*/

int
gsl_linalg_SV_values (gsl_matrix * A, gsl_matrix * B, gsl_matrix * C, gsl_vector * S, gsl_matrix * work)
{
  gsl_matrix * Am = A;
  const double anrm = svd_max_abs (Am);
  const int e = svd_scale_exponent (anrm);
  int status;

  /* scale A by a power of 2 when its elements are huge or tiny */
  svd_scale_matrix (Am, -e);

  status = svd_values_body (A, B, C, S, work);

  if (e != 0)
    {
      /* singular values of the scaled matrix; restore A for invalid arguments */
      if (S->size == A->size2)
        svd_scale_vector (S, e);

      if (status == GSL_EBADLEN || status == GSL_ENOTSQR)
        svd_scale_matrix (Am, e);
    }

  return status;
}

/* Modified algorithm which is better for M>>N */

int
gsl_linalg_SV_decomp_mod (gsl_matrix * A,
                          gsl_matrix * X,
                          gsl_matrix * V, gsl_vector * S, gsl_vector * work)
{
  gsl_matrix * Am = A;
  const double anrm = svd_max_abs (Am);
  const int e = svd_scale_exponent (anrm);
  int status;

  /* scale A by a power of 2 when its elements are huge or tiny */
  svd_scale_matrix (Am, -e);

  status = svd_decomp_mod_body (A, X, V, S, work);

  if (e != 0)
    {
      /* singular values of the scaled matrix; restore A for invalid arguments */
      if (S->size == A->size2)
        svd_scale_vector (S, e);

      if (status == GSL_EBADLEN || status == GSL_ENOTSQR)
        svd_scale_matrix (Am, e);
    }

  return status;
}


/*  Solves the system A x = b using the SVD factorization
 *
 *  A = U S V^T
 *
 *  to obtain x. For M x N systems it finds the solution in the least
 *  squares sense.
 */

int
gsl_linalg_SV_solve (const gsl_matrix * U,
                     const gsl_matrix * V,
                     const gsl_vector * S,
                     const gsl_vector * b, gsl_vector * x)
{
  if (U->size1 != b->size)
    {
      GSL_ERROR ("first dimension of matrix U must size of vector b",
                 GSL_EBADLEN);
    }
  else if (U->size2 != S->size)
    {
      GSL_ERROR ("length of vector S must match second dimension of matrix U",
                 GSL_EBADLEN);
    }
  else if (V->size1 != V->size2)
    {
      GSL_ERROR ("matrix V must be square", GSL_ENOTSQR);
    }
  else if (S->size != V->size1)
    {
      GSL_ERROR ("length of vector S must match size of matrix V",
                 GSL_EBADLEN);
    }
  else if (V->size2 != x->size)
    {
      GSL_ERROR ("size of matrix V must match size of vector x", GSL_EBADLEN);
    }
  else
    {
      const size_t N = U->size2;
      size_t i;

      gsl_vector *w = gsl_vector_calloc (N);

      gsl_blas_dgemv (CblasTrans, 1.0, U, b, 0.0, w);

      for (i = 0; i < N; i++)
        {
          double wi = gsl_vector_get (w, i);
          double alpha = gsl_vector_get (S, i);
          if (alpha != 0)
            alpha = 1.0 / alpha;
          gsl_vector_set (w, i, alpha * wi);
        }

      gsl_blas_dgemv (CblasNoTrans, 1.0, V, w, 0.0, x);

      gsl_vector_free (w);

      return GSL_SUCCESS;
    }
}

/*  Solves the system A x = b using the SVD factorization
 *
 *  A = U S V^T
 *
 *  to obtain x. For M x N systems it finds the solution in the least
 *  squares sense.
 *
 * Inputs: tol  - tolerance for singular values
 *         U    - M-by-N matrix U
 *         V    - N-by-N matrix V
 *         S    - singular values, length N
 *         b    - right hand side vector, length M
 *         x    - (output) solution vector, length N
 *         work - workspace, length N
 */

int
gsl_linalg_SV_solve2 (const double tol,
                      const gsl_matrix * U,
                      const gsl_matrix * V,
                      const gsl_vector * S,
                      const gsl_vector * b,
                      gsl_vector * x,
                      gsl_vector * work)
{
  const size_t M = U->size1;
  const size_t N = U->size2;

  if (tol < 0.0)
    {
      GSL_ERROR ("tolerance must be non-negative", GSL_EDOM);
    }
  else if (b->size != M)
    {
      GSL_ERROR ("first dimension of matrix U must size of vector b",
                 GSL_EBADLEN);
    }
  else if (S->size != N)
    {
      GSL_ERROR ("length of vector S must match second dimension of matrix U",
                 GSL_EBADLEN);
    }
  else if (V->size1 != V->size2)
    {
      GSL_ERROR ("matrix V must be square", GSL_ENOTSQR);
    }
  else if (S->size != V->size1)
    {
      GSL_ERROR ("length of vector S must match size of matrix V",
                 GSL_EBADLEN);
    }
  else if (V->size2 != x->size)
    {
      GSL_ERROR ("size of matrix V must match size of vector x", GSL_EBADLEN);
    }
  else if (work->size != N)
    {
      GSL_ERROR ("workspace must have length N", GSL_EBADLEN);
    }
  else
    {
      const double s0 = gsl_vector_get(S, 0);
      size_t i;

      /* work := U^T b */
      gsl_blas_dgemv (CblasTrans, 1.0, U, b, 0.0, work);

      /* work_i = (U^T b)_i / sigma_i */
      for (i = 0; i < N; i++)
        {
          double * wi = gsl_vector_ptr (work, i);
          double si = gsl_vector_get (S, i);

          if (si <= tol * s0)
            *wi = 0.0;
          else
            *wi /= si;
        }

      gsl_blas_dgemv (CblasNoTrans, 1.0, V, work, 0.0, x);

      return GSL_SUCCESS;
    }
}

/*
 * Solves the least squares problem in Tikhonov standard form,
 *
 * x = argmin_x || b - A x ||^2 + lambda^2 || x ||^2
 *
 * using the SVD factorization
 *
 * A = U S V^T
 *
 * Inputs: lambda - regularization parameter, >= 0
 *         U      - U matrix, M-by-N
 *         V      - V matrix, N-by-N
 *         S      - singular values, length N
 *         b      - right hand side vector, length M
 *         x      - (output) solution vector, length N
 *         rnorm  - (output) residual norm || b - A x ||
 *         work   - workspace, length M+N
 *
 * Notes:
 *
 * 1) References:
 *
 *     [1] P. C. Hansen & D. P. O'Leary, "The use of the L-curve in
 *     the regularization of discrete ill-posed problems",  SIAM J. Sci.
 *     Comput. 14 (1993), pp. 1487-1503.
 *
 *     [2] P. C. Hansen, "Discrete Inverse Problems: Insight and Algorithms,"
 *     SIAM Press, 2010.
 */

int
gsl_linalg_SV_lssolve (const double lambda,
                       const gsl_matrix * U,
                       const gsl_matrix * V,
                       const gsl_vector * S,
                       const gsl_vector * b,
                       gsl_vector * x,
                       double * rnorm,
                       gsl_vector * work)
{
  const size_t M = U->size1;
  const size_t N = U->size2;

  if (b->size != M)
    {
      GSL_ERROR ("first dimension of matrix U must size of vector b",
                 GSL_EBADLEN);
    }
  else if (S->size != N)
    {
      GSL_ERROR ("length of vector S must match second dimension of matrix U",
                 GSL_EBADLEN);
    }
  else if (V->size1 != V->size2)
    {
      GSL_ERROR ("matrix V must be square", GSL_ENOTSQR);
    }
  else if (V->size1 != N)
    {
      GSL_ERROR ("length of vector S must match size of matrix V",
                 GSL_EBADLEN);
    }
  else if (x->size != N)
    {
      GSL_ERROR ("size of matrix V must match size of vector x", GSL_EBADLEN);
    }
  else if (lambda < 0.0)
    {
      GSL_ERROR ("regularization parameter must be non-negative", GSL_EDOM);
    }
  else if (work->size != M+N)
    {
      GSL_ERROR ("workspace must have size M+N", GSL_EBADLEN);
    }
  else
    {
      const double s0 = gsl_vector_get(S, 0);
      const double tol = GSL_DBL_EPSILON;
      double rho = 0.0;
      gsl_vector_view workM = gsl_vector_subvector(work, 0, M);
      gsl_vector_view workN = gsl_vector_subvector(work, M, N);
      size_t i;

      /* workN := U^T b */
      gsl_blas_dgemv (CblasTrans, 1.0, U, b, 0.0, &workN.vector);

      if (M > N)
        {
          /*
           * compute OLS residual norm = || b - U U^T b ||;
           * for M = N, U U^T = I, so no need to calculate norm
           */
          gsl_vector_memcpy(&workM.vector, b);
          gsl_blas_dgemv(CblasNoTrans, -1.0, U, &workN.vector, 1.0, &workM.vector);
          rho = gsl_blas_dnrm2(&workM.vector);
        }

      *rnorm = rho;

      if (lambda > 0.0)
        {
          const double lambda_sq = lambda * lambda;

          /* workN <- [ s(i) / (s(i)^2 + lambda^2) ] .* U^T y */
          for (i = 0; i < N; ++i)
            {
              double si = gsl_vector_get(S, i);
              double f = (si * si) / (si * si + lambda_sq);
              double *wi = gsl_vector_ptr(&workN.vector, i);
              double ri = (1.0 - f) * (*wi);

              *rnorm = gsl_hypot(*rnorm, ri);
              *wi *= si / (si*si + lambda_sq);
            }

          /* compute regularized solution vector */
          gsl_blas_dgemv (CblasNoTrans, 1.0, V, &workN.vector, 0.0, x);
        }
      else
        {
          /* unregularized problem */

          /* workN_i = (U^T b)_i / sigma_i */
          for (i = 0; i < N; i++)
            {
              double * wi = gsl_vector_ptr (&workN.vector, i);
              double si = gsl_vector_get (S, i);

              if (si <= tol * s0)
                *wi = 0.0;
              else
                *wi /= si;
            }

          gsl_blas_dgemv (CblasNoTrans, 1.0, V, &workN.vector, 0.0, x);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_SV_leverage()
  Compute statistical leverage values of a matrix:

h = diag(A (A^T A)^{-1} A^T)

Inputs: U - U matrix in SVD decomposition
        h - (output) vector of leverages

Return: success or error
*/

int
gsl_linalg_SV_leverage(const gsl_matrix *U, gsl_vector *h)
{
  const size_t M = U->size1;

  if (M != h->size)
    {
      GSL_ERROR ("first dimension of matrix U must match size of vector h",
                 GSL_EBADLEN);
    }
  else
    {
      size_t i;

      for (i = 0; i < M; ++i)
        {
          gsl_vector_const_view v = gsl_matrix_const_row(U, i);
          double hi;

          gsl_blas_ddot(&v.vector, &v.vector, &hi);
          gsl_vector_set(h, i, hi);
        }

      return GSL_SUCCESS;
    }
} /* gsl_linalg_SV_leverage() */

/* This is a the jacobi version */
/* Author:  G. Jungman */

/*
 * Algorithm due to J.C. Nash, Compact Numerical Methods for
 * Computers (New York: Wiley and Sons, 1979), chapter 3.
 * See also Algorithm 4.1 in
 * James Demmel, Kresimir Veselic, "Jacobi's Method is more
 * accurate than QR", Lapack Working Note 15 (LAWN15), October 1989.
 * Available from netlib.
 *
 * Based on code by Arthur Kosowsky, Rutgers University
 *                  kosowsky@physics.rutgers.edu
 *
 * Another relevant paper is, P.P.M. De Rijk, "A One-Sided Jacobi
 * Algorithm for computing the singular value decomposition on a
 * vector computer", SIAM Journal of Scientific and Statistical
 * Computing, Vol 10, No 2, pp 359-371, March 1989.
 *
 */

int
gsl_linalg_SV_decomp_jacobi (gsl_matrix * A, gsl_matrix * Q, gsl_vector * S)
{
  gsl_matrix * Am = A;
  const double anrm = svd_max_abs (Am);
  const int e = svd_scale_exponent (anrm);
  int status;

  /* scale A by a power of 2 when its elements are huge or tiny */
  svd_scale_matrix (Am, -e);

  status = svd_decomp_jacobi_body (A, Q, S);

  if (e != 0)
    {
      /* singular values of the scaled matrix; restore A for invalid arguments */
      if (S->size == A->size2)
        svd_scale_vector (S, e);

      if (status == GSL_EBADLEN || status == GSL_ENOTSQR)
        svd_scale_matrix (Am, e);
    }

  return status;
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

static int
svd_decomp_body (gsl_matrix * A, gsl_matrix * V, gsl_vector * S,
                      gsl_vector * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (V->size1 != N)
    {
      GSL_ERROR ("square matrix V must match second dimension of matrix A",
                 GSL_EBADLEN);
    }
  else if (V->size1 != V->size2)
    {
      GSL_ERROR ("matrix V must be square", GSL_ENOTSQR);
    }
  else if (S->size != N)
    {
      GSL_ERROR ("length of vector S must match second dimension of matrix A",
                 GSL_EBADLEN);
    }
  else if (work->size != N)
    {
      GSL_ERROR ("length of workspace must match second dimension of matrix A",
                 GSL_EBADLEN);
    }

  if (M < N)
    {
      return svd_wide (A, NULL, NULL, V, S, work, SVD_GOLUB_REINSCH);
    }

  /* Handle the case of N = 1 (SVD of a column vector) */

  if (N == 1)
    {
      svd_column (A, V, S);
      return GSL_SUCCESS;
    }
  else if (N < SVD_BLOCK_MIN)
    {
      /* small matrices: U and V are formed one Householder transformation at a time */
      gsl_vector_view f = gsl_vector_subvector (work, 0, N - 1);

      return svd_decomp_tall (A, V, S, &f.vector, NULL, 0);
    }
  else if (M >= SVD_QR_RATIO * N)
    {
      /* tall matrix: QR decomposition first (svd_decomp_qr()), with an
         allocated N-by-N matrix for R */
      gsl_matrix * X = gsl_matrix_alloc (N, N);
      gsl_matrix * mwork = gsl_matrix_alloc (GSL_MIN (SVD_NB, N), 6 * N);
      int status;

      if (X == NULL || mwork == NULL)
        {
          if (X)
            gsl_matrix_free (X);
          if (mwork)
            gsl_matrix_free (mwork);
          GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
        }

      status = svd_decomp_qr (A, X, V, S, mwork);

      gsl_matrix_free (X);
      gsl_matrix_free (mwork);

      return status;
    }
  else
    {
      /* gsl_linalg_SV_decomp2() with an allocated workspace */
      gsl_matrix * mwork = gsl_matrix_alloc (GSL_MIN (SVD_NB, N), 2 * M + 4 * N);
      int status;

      if (mwork == NULL)
        {
          GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
        }

      status = gsl_linalg_SV_decomp2 (A, NULL, V, S, mwork);

      gsl_matrix_free (mwork);

      return status;
    }
}

static int
svd_decomp2_body (gsl_matrix * A, gsl_matrix * X, gsl_matrix * V, gsl_vector * S, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (V->size1 != N)
    {
      GSL_ERROR ("square matrix V must match second dimension of matrix A", GSL_EBADLEN);
    }
  else if (V->size1 != V->size2)
    {
      GSL_ERROR ("matrix V must be square", GSL_ENOTSQR);
    }
  else if (S->size != N)
    {
      GSL_ERROR ("length of vector S must match second dimension of matrix A", GSL_EBADLEN);
    }
  else if (work->size1 == 0 || work->size2 < 2 * GSL_MAX (M, N) + 4 * GSL_MIN (M, N))
    {
      GSL_ERROR ("workspace must be nb-by-L with L >= 2*max(M,N) + 4*min(M,N)", GSL_EBADLEN);
    }
  else if (X != NULL && (X->size1 != GSL_MIN (M, N) || X->size2 != GSL_MIN (M, N)))
    {
      GSL_ERROR ("matrix X must be K-by-K with K = MIN(M,N)", GSL_EBADLEN);
    }
  else if (M < N)
    {
      return svd_wide (A, work, X, V, S, NULL, SVD_GOLUB_REINSCH2);
    }
  else if (X != NULL && N >= SVD_BLOCK_MIN && M >= SVD_QR_RATIO * N)
    {
      /* tall matrix: QR decomposition first */
      return svd_decomp_qr (A, X, V, S, work);
    }
  else if (N == 1)
    {
      svd_column (A, V, S);
      return GSL_SUCCESS;
    }
  else
    {
      /* the superdiagonal: the last N elements of the first row of the
         workspace (the bidiagonalization uses the others); small matrices
         are reduced one Householder transformation at a time */
      gsl_vector_view f = gsl_matrix_subrow (work, 0, work->size2 - N, N - 1);

      return svd_decomp_tall (A, V, S, &f.vector, work, N >= SVD_BLOCK_MIN);
    }
}

static int
svd_values_body (gsl_matrix * A, gsl_matrix * B, gsl_matrix * C, gsl_vector * S, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t KB = (B != NULL) ? B->size2 : 0;
  const size_t KC = (C != NULL) ? C->size2 : 0;

  if (M < N)
    {
      GSL_ERROR ("matrix A must have M >= N", GSL_EBADLEN);
    }
  else if (N == 0)
    {
      GSL_ERROR ("matrix A must have N > 0", GSL_EBADLEN);
    }
  else if (B != NULL && B->size1 != M)
    {
      GSL_ERROR ("matrix B must have M rows", GSL_EBADLEN);
    }
  else if (C != NULL && C->size1 != N)
    {
      GSL_ERROR ("matrix C must have N rows", GSL_EBADLEN);
    }
  else if (S->size != N)
    {
      GSL_ERROR ("length of vector S must match second dimension of matrix A", GSL_EBADLEN);
    }
  else if (work->size1 == 0 || work->size2 < M + 4 * N + 2 + GSL_MAX (KB, KC))
    {
      GSL_ERROR ("workspace must be nb-by-L with L >= M + 4*N + 2 + max(KB, KC)", GSL_EBADLEN);
    }
  else if (N == 1)
    {
      /* a column vector: A = H (alpha e_1), S = |alpha|, U = +/- H e_1, V = 1 */
      gsl_vector_view c = gsl_matrix_column (A, 0);
      const double tau = gsl_linalg_householder_transform (&c.vector);
      const double alpha = gsl_matrix_get (A, 0, 0);

      if (B != NULL)
        {
          gsl_linalg_householder_hm (tau, &c.vector, B);

          if (alpha < 0.0)
            {
              gsl_vector_view b0 = gsl_matrix_row (B, 0);
              gsl_vector_scale (&b0.vector, -1.0);
            }
        }

      gsl_vector_set (S, 0, fabs (alpha));

      return GSL_SUCCESS;
    }
  else if (M >= SVD_QR_RATIO * N)
    {
      /*
       * tall matrix: A = Q R, U^T B = U_R^T (Q^T B), and the SVD of R is
       * computed in place in the first N rows of A, with the first N rows
       * of Q^T B; the other rows of Q^T B are the residual components
       */
      const size_t nb = GSL_MIN (work->size1, N);
      gsl_matrix_view T = gsl_matrix_submatrix (work, 0, 0, nb, N);
      gsl_matrix_view R = gsl_matrix_submatrix (A, 0, 0, N, N);
      gsl_matrix_view Bt;
      int status;
      size_t j;

      status = gsl_linalg_QR_decomp_r (A, &T.matrix);
      if (status)
        return status;

      /* B := Q^T B, one panel at a time */
      for (j = 0; j < N && KB > 0; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - j);
          gsl_matrix_const_view Y = gsl_matrix_const_submatrix (A, j, j, M - j, b);
          gsl_matrix_const_view Tj = gsl_matrix_const_submatrix (&T.matrix, 0, j, b, b);
          gsl_matrix_view Wj = gsl_matrix_submatrix (work, 0, N, b, KB);
          gsl_matrix_view Bj = gsl_matrix_submatrix (B, j, 0, M - j, KB);

          status = gsl_linalg_QR_QTmat_r (&Y.matrix, &Tj.matrix, &Bj.matrix, &Wj.matrix);
          if (status)
            return status;
        }

      /* R, with zeros below the diagonal */
      for (j = 0; j + 1 < N; ++j)
        {
          gsl_vector_view c = gsl_matrix_subcolumn (&R.matrix, j, j + 1, N - j - 1);
          gsl_vector_set_zero (&c.vector);
        }

      if (B != NULL)
        Bt = gsl_matrix_submatrix (B, 0, 0, N, KB);

      return svd_values_body (&R.matrix, (B != NULL) ? &Bt.matrix : NULL, C, S, work);
    }
  else if (N < SVD_TWO_STAGE_MIN || 10 * (KB + KC) > N)
    {
      /* small matrices: one-stage bidiagonalization (gsl_linalg_bidiag_decomp2()),
         with the superdiagonal in the last N elements of the first row of the workspace */
      gsl_vector_view f = gsl_matrix_subrow (work, 0, work->size2 - N, N - 1);
      gsl_matrix_view wb = gsl_matrix_submatrix (work, 0, 0, GSL_MIN (work->size1, SVD_BIDIAG_NB), M + N + 2);

      return svd_values_onestage (A, B, C, S, &f.vector, &wb.matrix, work);
    }
  else
    {
      /*
       * band width nbe <= nb, such that the band matrix (N-by-(nbe+1)) and
       * the workspace of its bidiagonalization (N-by-(nbe+3)) fit in the
       * first N rows of A, which is free once the band has been copied out
       */
      const size_t nbe = GSL_MIN (work->size1, (N - 4) / 2);
      gsl_matrix_view AB = gsl_matrix_submatrix (A, 0, 0, N, nbe + 1);
      gsl_matrix_view W2 = gsl_matrix_submatrix (A, 0, nbe + 1, N, nbe + 3);
      gsl_matrix_view TU = gsl_matrix_submatrix (work, 0, 0, nbe, N);
      gsl_matrix_view TV = gsl_matrix_submatrix (work, 0, N, nbe, N);
      gsl_matrix_view W = gsl_matrix_submatrix (work, 0, 2 * N, nbe, work->size2 - 2 * N);
      gsl_vector_view f = gsl_matrix_subrow (work, 0, 0, N - 1);
      gsl_matrix_view Bt;
      int status;
      size_t i, k;

      /* A = U1 S1 V1^T, S1 with nbe superdiagonals */
      {
        gsl_matrix_view W1 = gsl_matrix_submatrix (&W.matrix, 0, 0, nbe, M);

        status = gsl_linalg_bidiag_band_reduce (A, &TU.matrix, &TV.matrix, &W1.matrix);
        if (status)
          return status;
      }

      if (B != NULL)
        {
          gsl_matrix_view W1 = gsl_matrix_submatrix (&W.matrix, 0, 0, nbe, KB);

          status = gsl_linalg_bidiag_band_UTmat (A, &TU.matrix, B, &W1.matrix);
          if (status)
            return status;

          Bt = gsl_matrix_submatrix (B, 0, 0, N, KB);
        }

      if (C != NULL)
        {
          gsl_matrix_view W1 = gsl_matrix_submatrix (&W.matrix, 0, 0, nbe, KC);

          status = gsl_linalg_bidiag_band_VTmat (A, &TV.matrix, C, &W1.matrix);
          if (status)
            return status;
        }

      /* copy the band out of A (through W), and back in packed format */
      for (k = 0; k < N; ++k)
        {
          const size_t i0 = (k > nbe) ? k - nbe : 0;

          for (i = i0; i <= k; ++i)
            {
              const size_t e = k * (nbe + 1) + (nbe + i - k);
              gsl_matrix_set (&W.matrix, e % nbe, e / nbe, gsl_matrix_get (A, i, k));
            }
        }

      gsl_matrix_set_zero (&AB.matrix);

      for (k = 0; k < N; ++k)
        {
          const size_t i0 = (k > nbe) ? k - nbe : 0;

          for (i = i0; i <= k; ++i)
            {
              const size_t e = k * (nbe + 1) + (nbe + i - k);
              gsl_matrix_set (&AB.matrix, k, nbe + i - k, gsl_matrix_get (&W.matrix, e % nbe, e / nbe));
            }
        }

      /* S1 = Q2 B2 P2^T, B2 bidiagonal */
      status = gsl_linalg_bidiag_band_decomp (N, 0, nbe, &AB.matrix, S, &f.vector,
                                              (B != NULL) ? &Bt.matrix : NULL, C, &W2.matrix);
      if (status)
        return status;

      return svd_values_finish (S, &f.vector, (B != NULL) ? &Bt.matrix : NULL, C);
    }
}

static int
svd_decomp_mod_body (gsl_matrix * A,
                          gsl_matrix * X,
                          gsl_matrix * V, gsl_vector * S, gsl_vector * work)
{
  size_t i, j;

  const size_t M = A->size1;
  const size_t N = A->size2;

  if (V->size1 != N)
    {
      GSL_ERROR ("square matrix V must match second dimension of matrix A",
                 GSL_EBADLEN);
    }
  else if (V->size1 != V->size2)
    {
      GSL_ERROR ("matrix V must be square", GSL_ENOTSQR);
    }
  else if (X->size1 != N)
    {
      GSL_ERROR ("square matrix X must match second dimension of matrix A",
                 GSL_EBADLEN);
    }
  else if (X->size1 != X->size2)
    {
      GSL_ERROR ("matrix X must be square", GSL_ENOTSQR);
    }
  else if (S->size != N)
    {
      GSL_ERROR ("length of vector S must match second dimension of matrix A",
                 GSL_EBADLEN);
    }
  else if (work->size != N)
    {
      GSL_ERROR ("length of workspace must match second dimension of matrix A",
                 GSL_EBADLEN);
    }

  if (M < N)
    {
      return svd_wide (A, X, NULL, V, S, work, SVD_MODIFIED);
    }

  if (N == 1)
    {
      gsl_vector_view column = gsl_matrix_column (A, 0);
      double norm = gsl_blas_dnrm2 (&column.vector);

      gsl_vector_set (S, 0, norm);
      gsl_matrix_set (V, 0, 0, 1.0);

      if (norm != 0.0)
        {
          gsl_blas_dscal (1.0/norm, &column.vector);
        }

      return GSL_SUCCESS;
    }

  if (N >= SVD_BLOCK_MIN)
    {
      /* Level 3 BLAS: svd_decomp_qr() with an allocated workspace */
      gsl_matrix * mwork = gsl_matrix_alloc (GSL_MIN (SVD_NB, N), 6 * N);
      int status;

      if (mwork == NULL)
        {
          GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
        }

      status = svd_decomp_qr (A, X, V, S, mwork);

      gsl_matrix_free (mwork);

      return status;
    }

  /* Convert A into an upper triangular matrix R */

  for (i = 0; i < N; i++)
    {
      gsl_vector_view c = gsl_matrix_column (A, i);
      gsl_vector_view v = gsl_vector_subvector (&c.vector, i, M - i);
      double tau_i = gsl_linalg_householder_transform (&v.vector);

      /* Apply the transformation to the remaining columns */

      if (i + 1 < N)
        {
          gsl_matrix_view m =
            gsl_matrix_submatrix (A, i, i + 1, M - i, N - (i + 1));
          gsl_linalg_householder_hm (tau_i, &v.vector, &m.matrix);
        }

      gsl_vector_set (S, i, tau_i);
    }

  /* Copy the upper triangular part of A into X */

  for (i = 0; i < N; i++)
    {
      for (j = 0; j < i; j++)
        {
          gsl_matrix_set (X, i, j, 0.0);
        }

      {
        double Aii = gsl_matrix_get (A, i, i);
        gsl_matrix_set (X, i, i, Aii);
      }

      for (j = i + 1; j < N; j++)
        {
          double Aij = gsl_matrix_get (A, i, j);
          gsl_matrix_set (X, i, j, Aij);
        }
    }

  /* Convert A into an orthogonal matrix L */

  for (j = N; j-- > 0;)
    {
      /* Householder column transformation to accumulate L */
      double tj = gsl_vector_get (S, j);
      gsl_matrix_view m = gsl_matrix_submatrix (A, j, j, M - j, N - j);
      gsl_linalg_householder_hm1 (tj, &m.matrix);
    }

  /* unpack R into X V S */

  {
    int status = gsl_linalg_SV_decomp (X, V, S, work);

    if (status)
      return status;
  }

  /* Multiply L by X, to obtain U = L X, stored in U */

  {
    gsl_vector_view sum = gsl_vector_subvector (work, 0, N);

    for (i = 0; i < M; i++)
      {
        gsl_vector_view L_i = gsl_matrix_row (A, i);
        gsl_vector_set_zero (&sum.vector);

        for (j = 0; j < N; j++)
          {
            double Lij = gsl_vector_get (&L_i.vector, j);
            gsl_vector_view X_j = gsl_matrix_row (X, j);
            gsl_blas_daxpy (Lij, &X_j.vector, &sum.vector);
          }

        gsl_vector_memcpy (&L_i.vector, &sum.vector);
      }
  }

  return GSL_SUCCESS;
}

static int
svd_decomp_jacobi_body (gsl_matrix * A, gsl_matrix * Q, gsl_vector * S)
{
  if (Q->size1 != A->size2)
    {
      GSL_ERROR ("square matrix Q must match second dimension of matrix A",
                 GSL_EBADLEN);
    }
  else if (Q->size1 != Q->size2)
    {
      GSL_ERROR ("matrix Q must be square", GSL_ENOTSQR);
    }
  else if (S->size != A->size2)
    {
      GSL_ERROR ("length of vector S must match second dimension of matrix A",
                 GSL_EBADLEN);
    }
  else if (A->size1 < A->size2)
    {
      return svd_wide (A, NULL, NULL, Q, S, NULL, SVD_JACOBI);
    }
  else
    {
      const size_t M = A->size1;
      const size_t N = A->size2;
      size_t i, j, k;

      /* Initialize the rotation counter and the sweep counter. */
      int count = 1;
      int sweep = 0;
      int sweepmax = 5*N;

      double tolerance = 10 * M * GSL_DBL_EPSILON;

      /* Always do at least 12 sweeps. */
      sweepmax = GSL_MAX (sweepmax, 12);

      /* Set Q to the identity matrix. */
      gsl_matrix_set_identity (Q);

      /* Store the column error estimates in S, for use during the
         orthogonalization */

      for (j = 0; j < N; j++)
        {
          gsl_vector_view cj = gsl_matrix_column (A, j);
          double sj = gsl_blas_dnrm2 (&cj.vector);
          gsl_vector_set(S, j, GSL_DBL_EPSILON * sj);
        }
    
      /* Orthogonalize A by plane rotations. */

      while (count > 0 && sweep <= sweepmax)
        {
          /* Initialize rotation counter. */
          count = N * (N - 1) / 2;

          for (j = 0; j < N - 1; j++)
            {
              for (k = j + 1; k < N; k++)
                {
                  double a = 0.0;
                  double b = 0.0;
                  double p = 0.0;
                  double q = 0.0;
                  double cosine, sine;
                  double v;
                  double abserr_a, abserr_b;
                  int sorted, orthog, noisya, noisyb;

                  gsl_vector_view cj = gsl_matrix_column (A, j);
                  gsl_vector_view ck = gsl_matrix_column (A, k);

                  gsl_blas_ddot (&cj.vector, &ck.vector, &p);
                  p *= 2.0 ;  /* equation 9a:  p = 2 x.y */

                  a = gsl_blas_dnrm2 (&cj.vector);
                  b = gsl_blas_dnrm2 (&ck.vector);

                  q = a * a - b * b;
                  v = hypot(p, q);

                  /* test for columns j,k orthogonal, or dominant errors */

                  abserr_a = gsl_vector_get(S,j);
                  abserr_b = gsl_vector_get(S,k);

                  sorted = (GSL_COERCE_DBL(a) >= GSL_COERCE_DBL(b));
                  orthog = (fabs (p) <= tolerance * GSL_COERCE_DBL(a * b));
                  noisya = (a < abserr_a);
                  noisyb = (b < abserr_b);

                  if (sorted && (orthog || noisya || noisyb))
                    {
                      count--;
                      continue;
                    }

                  /* calculate rotation angles */
                  if (v == 0 || !sorted)
                    {
                      cosine = 0.0;
                      sine = 1.0;
                    }
                  else
                    {
                      cosine = sqrt((v + q) / (2.0 * v));
                      sine = p / (2.0 * v * cosine);
                    }

                  /* apply rotation to A */
                  for (i = 0; i < M; i++)
                    {
                      const double Aik = gsl_matrix_get (A, i, k);
                      const double Aij = gsl_matrix_get (A, i, j);
                      gsl_matrix_set (A, i, j, Aij * cosine + Aik * sine);
                      gsl_matrix_set (A, i, k, -Aij * sine + Aik * cosine);
                    }

                  /* the error estimates of the columns transform like the
                     columns: their sum of squares is invariant (the
                     bound |c| ea + |s| eb grows geometrically with the
                     number of rotations, until columns are wrongly
                     skipped as noise) */
                  gsl_vector_set(S, j, gsl_hypot(cosine * abserr_a, sine * abserr_b));
                  gsl_vector_set(S, k, gsl_hypot(sine * abserr_a, cosine * abserr_b));

                  /* apply rotation to Q */
                  for (i = 0; i < N; i++)
                    {
                      const double Qij = gsl_matrix_get (Q, i, j);
                      const double Qik = gsl_matrix_get (Q, i, k);
                      gsl_matrix_set (Q, i, j, Qij * cosine + Qik * sine);
                      gsl_matrix_set (Q, i, k, -Qij * sine + Qik * cosine);
                    }
                }
            }

          /* Sweep completed. */
          sweep++;
        }

      /* 
       * Orthogonalization complete. Compute singular values.
       */

      {
        double prev_norm = -1.0;

        for (j = 0; j < N; j++)
          {
            gsl_vector_view column = gsl_matrix_column (A, j);
            double norm = gsl_blas_dnrm2 (&column.vector);

            /* Determine if singular value is zero, according to the
               criteria used in the main loop above (i.e. comparison
               with norm of previous column). */

            if (norm == 0.0 || prev_norm == 0.0 
                || (j > 0 && norm <= tolerance * prev_norm))
              {
                gsl_vector_set (S, j, 0.0);     /* singular */
                gsl_vector_set_zero (&column.vector);   /* annihilate column */

                prev_norm = 0.0;
              }
            else
              {
                gsl_vector_set (S, j, norm);    /* non-singular */
                gsl_vector_scale (&column.vector, 1.0 / norm);  /* normalize column */

                prev_norm = norm;
              }
          }
      }

      if (count > 0)
        {
          /* reached sweep limit */
          GSL_ERROR ("Jacobi iterations did not reach desired tolerance",
                     GSL_ETOL);
        }

      return GSL_SUCCESS;
    }
}

/* SVD of a column vector (N = 1): S = || a ||, U = a / || a ||, V = 1 */
static void
svd_column (gsl_matrix * A, gsl_matrix * V, gsl_vector * S)
{
  gsl_vector_view column = gsl_matrix_column (A, 0);
  const double norm = gsl_blas_dnrm2 (&column.vector);

  gsl_vector_set (S, 0, norm);
  gsl_matrix_set (V, 0, 0, 1.0);

  if (norm != 0.0)
    gsl_blas_dscal (1.0 / norm, &column.vector);
}

/*
svd_decomp_tall()
  SVD of an M-by-N matrix, M >= N >= 2 (gsl_linalg_SV_decomp(),
gsl_linalg_SV_decomp2())

Inputs: A    - M-by-N matrix; on output, U
        V    - (output) N-by-N matrix V
        S    - (output) singular values in decreasing order
        f    - workspace, length N-1; if work is not NULL, it must not
               overlap the first M elements of the first row of work
        work - workspace of gsl_linalg_SV_decomp2(), or NULL: the
               bidiagonalization then allocates its workspace
               (gsl_linalg_bidiag_decomp())
        blocked - if work is not NULL: 1 to form U and V with Level 3 BLAS
                  (svd_bidiag_blocked()), 0 to form them one Householder
                  transformation at a time (gsl_linalg_bidiag_unpack2())
*/

static int
svd_decomp_tall (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, gsl_vector * f, gsl_matrix * work,
                 const int blocked)
{
  const size_t N = A->size2;
  int status;
  size_t i, j;

  /* bidiagonalize matrix A, unpack A into U S V */
  if (work == NULL)
    {
      status = gsl_linalg_bidiag_decomp (A, S, f);
      if (status)
        return status;

      status = gsl_linalg_bidiag_unpack2 (A, S, f, V);
    }
  else if (!blocked)
    {
      /* no allocation: for N <= 128, gsl_linalg_bidiag_decomp2() is unblocked
         and uses the first M elements of the first row of work */
      status = gsl_linalg_bidiag_decomp2 (A, S, f, work);
      if (status)
        return status;

      status = gsl_linalg_bidiag_unpack2 (A, S, f, V);
    }
  else
    {
      status = svd_bidiag_blocked (A, V, S, f, work);
    }

  if (status)
    return status;

  status = svd_bidiag_iterate (S, f, A, V, NULL, NULL, 1);
  if (status)
    return status;

  /* Make singular values positive by reflections if necessary */
  for (j = 0; j < N; j++)
    {
      const double Sj = gsl_vector_get (S, j);

      if (Sj < 0.0)
        {
          gsl_vector_view vj = gsl_matrix_column (V, j);

          gsl_vector_scale (&vj.vector, -1.0);
          gsl_vector_set (S, j, -Sj);
        }
    }

  /* Sort singular values into decreasing order */
  for (i = 0; i < N; i++)
    {
      double S_max = gsl_vector_get (S, i);
      size_t i_max = i;

      for (j = i + 1; j < N; j++)
        {
          const double Sj = gsl_vector_get (S, j);

          if (Sj > S_max)
            {
              S_max = Sj;
              i_max = j;
            }
        }

      if (i_max != i)
        {
          /* swap eigenvalues */
          gsl_vector_swap_elements (S, i, i_max);

          /* swap eigenvectors */
          gsl_matrix_swap_columns (A, i, i_max);
          gsl_matrix_swap_columns (V, i, i_max);
        }
    }

  return GSL_SUCCESS;
}

/*
svd_bidiag_blocked()
  Bidiagonalization A = U B V^T of an M-by-N matrix, M >= N >= 2, with U
and V formed from the Householder vectors with Level 3 BLAS

Inputs: A    - M-by-N matrix; on output, U (M-by-N)
        V    - (output) N-by-N matrix V
        S    - (output) diagonal of B, length N
        f    - (output) superdiagonal of B, length N-1 (may be the last N
               elements of the first row of work)
        work - workspace, nb-by-L with L >= 2*M + 4*N. The last 3*N elements
               of its first row hold the Householder scalars of U and V
               and f; the first M+N+2 columns are the workspace of
               gsl_linalg_bidiag_decomp2(). Then, with nb = min(work->size1, N),
               columns 0 to nb-1 hold the triangular factor T of a panel,
               nb to 2*nb-1 a second nb-by-nb matrix, and 2*nb to 2*nb+N-1
               the workspace of the block reflector

Notes:
1) V = diag(1, V'), where V' = H_0 H_1 ... is the Q^T of the LQ
decomposition of which the rows of A(0:N-1,1:N) hold the Householder
vectors: V' is accumulated from the last panel of nb rows,
V'(j:,j:) := Q_j^T V'(j:,j:) (gsl_linalg_LQ_T(), gsl_linalg_LQ_QTmat_r())

2) U is formed in place, as the Q of a QR decomposition, from the last
panel of nb columns: with the panel's block reflector Q_j = I - Y T Y^T,
Y = [ Y1 ; Y2 ] (Y1 unit lower triangular), the columns on the right are
[ 0 ; Q' ] := Q_j [ 0 ; Q' ], and the panel's own columns are

  Q_j [ I ; 0 ] = [ I - Y1 W ; -Y2 W ],   W = T Y1^T (upper triangular)
*/

static int
svd_bidiag_blocked (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, gsl_vector * f, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t Np = N - 1;                       /* number of Householder vectors of V */
  const size_t nb = GSL_MIN (work->size1, N);
  gsl_vector_view tU = gsl_matrix_subrow (work, 0, work->size2 - 3 * N, N);
  gsl_vector_view tV = gsl_matrix_subrow (work, 0, work->size2 - 2 * N, N - 1);
  gsl_matrix_view wb = gsl_matrix_submatrix (work, 0, 0, GSL_MIN (work->size1, SVD_BIDIAG_NB), M + N + 2);
  int status;
  size_t i, j;

  status = gsl_linalg_bidiag_decomp2 (A, &tU.vector, &tV.vector, &wb.matrix);
  if (status)
    return status;

  /* V */
  gsl_matrix_set_identity (V);

  j = ((Np - 1) / nb) * nb;   /* first row of the last panel */

  for (;;)
    {
      const size_t b = GSL_MIN (nb, Np - j);
      const size_t n = Np - j;
      gsl_matrix_const_view Y = gsl_matrix_const_submatrix (A, j, j + 1, b, n);
      gsl_vector_const_view tau = gsl_vector_const_subvector (&tV.vector, j, b);
      gsl_matrix_view T = gsl_matrix_submatrix (work, 0, 0, b, b);
      gsl_matrix_view W = gsl_matrix_submatrix (work, 0, 2 * nb, b, n);
      gsl_matrix_view Vj = gsl_matrix_submatrix (V, j + 1, j + 1, n, n);

      status = gsl_linalg_LQ_T (&Y.matrix, &tau.vector, &T.matrix);
      if (status)
        return status;

      status = gsl_linalg_LQ_QTmat_r (&Y.matrix, &T.matrix, &Vj.matrix, &W.matrix);
      if (status)
        return status;

      if (j == 0)
        break;

      j -= nb;
    }

  /* diagonal and superdiagonal of B */
  for (i = 0; i < N; i++)
    gsl_vector_set (S, i, gsl_matrix_get (A, i, i));

  for (i = 0; i + 1 < N; i++)
    gsl_vector_set (f, i, gsl_matrix_get (A, i, i + 1));

  /* U, in place */
  return svd_form_Q (A, N, &tU.vector, work);
}

/*
svd_form_Q()
  Form, in place, the first n columns of Q = H_0 H_1 ... H_{K-1} from the
Householder vectors of a QR decomposition, with Level 3 BLAS

Inputs: A    - m-by-n matrix, m >= n >= K; on input, the Householder
               vectors in its first K columns below the diagonal (the rest
               is not referenced); on output, the first n columns of Q
        K    - number of Householder vectors, 1 <= K <= n
        tau  - Householder scalars, length K
        work - workspace, nb-by-L with L >= 2*nb + n, nb = min(work->size1, K)

Notes:
1) The columns are formed from the last panel of nb columns: with the
panel's block reflector Q_j = I - Y T Y^T, Y = [ Y1 ; Y2 ] (Y1 unit lower
triangular), the columns on the right are [ 0 ; Q' ] := Q_j [ 0 ; Q' ],
and the panel's own columns are

  Q_j [ I ; 0 ] = [ I - Y1 W ; -Y2 W ],   W = T Y1^T (upper triangular)

2) Columns K to n-1 start as the columns of the identity
*/

static int
svd_form_Q (gsl_matrix * A, const size_t K, const gsl_vector * tau, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nb = GSL_MIN (work->size1, K);
  int status;
  size_t i, j;

  if (K < N)
    {
      gsl_matrix_view A2 = gsl_matrix_submatrix (A, 0, K, M, N - K);

      gsl_matrix_set_zero (&A2.matrix);
      for (i = K; i < N; ++i)
        gsl_matrix_set (A, i, i, 1.0);
    }

  j = ((K - 1) / nb) * nb;    /* first column of the last panel */

  for (;;)
    {
      const size_t b = GSL_MIN (nb, K - j);
      const size_t m = M - j;
      const size_t nc = N - j - b;
      gsl_matrix_view Y = gsl_matrix_submatrix (A, j, j, m, b);
      gsl_matrix_view Y1 = gsl_matrix_submatrix (A, j, j, b, b);
      gsl_vector_const_view t = gsl_vector_const_subvector (tau, j, b);
      gsl_matrix_view T = gsl_matrix_submatrix (work, 0, 0, b, b);
      gsl_matrix_view W = gsl_matrix_submatrix (work, 0, nb, b, b);
      size_t k;

      status = gsl_linalg_QR_T (&Y.matrix, &t.vector, &T.matrix);
      if (status)
        return status;

      /* columns on the right: [ 0 ; Q' ] := Q_j [ 0 ; Q' ] */
      if (nc > 0)
        {
          gsl_matrix_view C = gsl_matrix_submatrix (A, j, j + b, m, nc);
          gsl_matrix_view C1 = gsl_matrix_submatrix (A, j, j + b, b, nc);
          gsl_matrix_view Wc = gsl_matrix_submatrix (work, 0, 2 * nb, b, nc);

          gsl_matrix_set_zero (&C1.matrix);

          status = gsl_linalg_QR_Qmat_r (&Y.matrix, &T.matrix, &C.matrix, &Wc.matrix);
          if (status)
            return status;
        }

      /* W = T Y1^T */
      gsl_matrix_set_zero (&W.matrix);
      gsl_matrix_tricpy (CblasUpper, CblasNonUnit, &W.matrix, &T.matrix);
      gsl_blas_dtrmm (CblasRight, CblasLower, CblasTrans, CblasUnit, 1.0, &Y1.matrix, &W.matrix);

      /* Y2 := -Y2 W */
      if (m > b)
        {
          gsl_matrix_view Y2 = gsl_matrix_submatrix (A, j + b, j, m - b, b);
          gsl_blas_dtrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, -1.0, &W.matrix, &Y2.matrix);
        }

      /* Y1 := I - Y1 W */
      gsl_blas_dtrmm (CblasLeft, CblasLower, CblasNoTrans, CblasUnit, 1.0, &Y1.matrix, &W.matrix);

      for (i = 0; i < b; i++)
        {
          for (k = 0; k < b; k++)
            gsl_matrix_set (&Y1.matrix, i, k, ((i == k) ? 1.0 : 0.0) - gsl_matrix_get (&W.matrix, i, k));
        }

      if (j == 0)
        break;

      j -= nb;
    }

  return GSL_SUCCESS;
}

/*
svd_decomp_qr()
  SVD of a tall M-by-N matrix, M >= N >= 2, through its QR decomposition:
A = Q R, R = U_R S V^T, so that U = Q U_R

Inputs: A    - M-by-N matrix; on output, U
        X    - N-by-N workspace, for R and then U_R
        V    - (output) N-by-N matrix V
        S    - (output) singular values, length N
        work - workspace, nb-by-L with L >= 6*N: T of the QR decomposition
               (first N columns), then the workspace of
               gsl_linalg_SV_decomp2() and svd_form_Q()

Notes:
1) All steps use Level 3 BLAS: the blocked QR decomposition, the SVD of R,
the formation of Q in place, and U = Q U_R in panels of nb rows

2) Once R is copied to X, the Householder scalars are kept on the
diagonal of A, which svd_form_Q() overwrites only after it has read them
*/

static int
svd_decomp_qr (gsl_matrix * A, gsl_matrix * X, gsl_matrix * V, gsl_vector * S, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nb = GSL_MIN (work->size1, N);
  gsl_matrix_view T = gsl_matrix_submatrix (work, 0, 0, nb, N);
  gsl_matrix_view W = gsl_matrix_submatrix (work, 0, 0, nb, 6 * N);
  gsl_vector_view tau = gsl_matrix_diagonal (A);
  int status;
  size_t i;

  /* A = Q R */
  status = gsl_linalg_QR_decomp_r (A, &T.matrix);
  if (status)
    return status;

  /* X = R; tau on the diagonal of A */
  gsl_matrix_set_zero (X);
  {
    gsl_matrix_const_view R = gsl_matrix_const_submatrix (A, 0, 0, N, N);
    gsl_matrix_tricpy (CblasUpper, CblasNonUnit, X, &R.matrix);
  }

  for (i = 0; i < N; ++i)
    gsl_vector_set (&tau.vector, i, gsl_matrix_get (&T.matrix, i % nb, i));

  /* R = U_R S V^T, U_R in X */
  status = gsl_linalg_SV_decomp2 (X, NULL, V, S, &W.matrix);
  if (status)
    return status;

  /* A := Q (thin), in place */
  status = svd_form_Q (A, N, &tau.vector, &W.matrix);
  if (status)
    return status;

  /* U = Q U_R, nb rows at a time */
  for (i = 0; i < M; i += nb)
    {
      const size_t b = GSL_MIN (nb, M - i);
      gsl_matrix_view Ai = gsl_matrix_submatrix (A, i, 0, b, N);
      gsl_matrix_view Wi = gsl_matrix_submatrix (work, 0, 0, b, N);

      gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, 1.0, &Ai.matrix, X, 0.0, &Wi.matrix);
      gsl_matrix_memcpy (&Ai.matrix, &Wi.matrix);
    }

  return GSL_SUCCESS;
}

/*
svd_values_onestage()
  gsl_linalg_SV_values() with the one-stage bidiagonalization
A = U_B B_d V_B^T of gsl_linalg_bidiag_decomp2(), N >= 2

Inputs: A - M-by-N matrix; destroyed
        B - M-by-KB matrix replaced by U^T B, or NULL
        C - N-by-KC matrix replaced by V^T C, or NULL
        S - (output) singular values, length N
        f - workspace, length N-1
        wb - workspace of gsl_linalg_bidiag_decomp2()
        work - workspace of gsl_linalg_SV_values(), whose first nb rows and
               nb + max(KB, KC) columns hold the triangular factor and the
               workspace of a panel of Householder vectors
*/

static int
svd_values_onestage (gsl_matrix * A, gsl_matrix * B, gsl_matrix * C, gsl_vector * S, gsl_vector * f,
                     gsl_matrix * wb, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nb = GSL_MIN (work->size1, N);
  gsl_matrix_view Bt;
  int status;
  size_t j;

  /* Householder scalars of U_B in S, of V_B in f */
  status = gsl_linalg_bidiag_decomp2 (A, S, f, wb);
  if (status)
    return status;

  /* B <= U_B^T B, one panel of nb Householder vectors at a time */
  if (B != NULL)
    {
      const size_t KB = B->size2;

      for (j = 0; j < N && KB > 0; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - j);
          gsl_matrix_const_view Y = gsl_matrix_const_submatrix (A, j, j, M - j, b);
          gsl_vector_const_view tau = gsl_vector_const_subvector (S, j, b);
          gsl_matrix_view T = gsl_matrix_submatrix (work, 0, 0, b, b);
          gsl_matrix_view W = gsl_matrix_submatrix (work, 0, nb, b, KB);
          gsl_matrix_view Bj = gsl_matrix_submatrix (B, j, 0, M - j, KB);

          status = gsl_linalg_QR_T (&Y.matrix, &tau.vector, &T.matrix);
          if (status)
            return status;

          status = gsl_linalg_QR_QTmat_r (&Y.matrix, &T.matrix, &Bj.matrix, &W.matrix);
          if (status)
            return status;
        }

      Bt = gsl_matrix_submatrix (B, 0, 0, N, KB);
    }

  /* C <= V_B^T C: V_B = diag(1, Q^T) for the LQ decomposition whose
     Householder vectors are the rows of A(0:N-2,1:N-1), so V_B^T C = Q C */
  if (C != NULL)
    {
      const size_t KC = C->size2;

      for (j = 0; j + 1 < N && KC > 0; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - 1 - j);
          const size_t n = N - 1 - j;
          gsl_matrix_const_view Y = gsl_matrix_const_submatrix (A, j, j + 1, b, n);
          gsl_vector_const_view tau = gsl_vector_const_subvector (f, j, b);
          gsl_matrix_view T = gsl_matrix_submatrix (work, 0, 0, b, b);
          gsl_matrix_view W = gsl_matrix_submatrix (work, 0, nb, b, KC);
          gsl_matrix_view Cj = gsl_matrix_submatrix (C, j + 1, 0, n, KC);

          status = gsl_linalg_LQ_T (&Y.matrix, &tau.vector, &T.matrix);
          if (status)
            return status;

          status = gsl_linalg_LQ_Qmat_r (&Y.matrix, &T.matrix, &Cj.matrix, &W.matrix);
          if (status)
            return status;
        }
    }

  /* diagonal and superdiagonal of the bidiagonal matrix */
  status = gsl_linalg_bidiag_unpack_B (A, S, f);
  if (status)
    return status;

  return svd_values_finish (S, f, (B != NULL) ? &Bt.matrix : NULL, C);
}

/*
svd_wide()
  SVD of an M-by-N matrix A with M < N, from the SVD of the tall matrix
A^T = U' S' V'^T: A = V' S' U'^T, so U = V' and the first M columns of
V are U'. The remaining N - M columns of V are completed to an orthonormal
basis of the null space of A from the QR decomposition of U'.

Inputs: A      - on input, M-by-N matrix; on output, U in its first M
                 columns and zero in the others
        X      - workspace of SVD_MODIFIED, N-by-N; workspace of
                 gsl_linalg_SV_decomp2() for SVD_GOLUB_REINSCH2; otherwise NULL
        R      - M-by-M matrix X of gsl_linalg_SV_decomp2() for
                 SVD_GOLUB_REINSCH2, or NULL
        V      - (output) N-by-N orthogonal matrix
        S      - (output) singular values, length N; S_i = 0 for i >= M
        work   - workspace of SVD_GOLUB_REINSCH and SVD_MODIFIED, length N;
                 otherwise NULL
        method - SVD_GOLUB_REINSCH, SVD_GOLUB_REINSCH2, SVD_MODIFIED or SVD_JACOBI

Return: success/error

Notes:
1) No memory is allocated: A^T is factored in the first M columns of V,
V' is stored in the first M columns of A, and the Householder scalars of
the QR decomposition in column M of A (which exists, since M < N)

2) U' = Q R with R upper triangular and |R_ii| = 1 (to rounding), as U'
has orthonormal columns; column i of V is taken to be Q(:,i) = R_ii U'(:,i)
and column i of U is multiplied by R_ii accordingly

3) With SVD_JACOBI the columns of U' of singular values which should be
zero (rank deficient A) are not accurate, and A = U S V^T then holds to
about the error of those singular values (as for tall matrices)
*/

static int
svd_wide (gsl_matrix * A, gsl_matrix * X, gsl_matrix * R, gsl_matrix * V, gsl_vector * S,
          gsl_vector * work, const int method)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_view AT = gsl_matrix_submatrix (V, 0, 0, N, M);
  gsl_matrix_view U = gsl_matrix_submatrix (A, 0, 0, M, M);
  gsl_vector_view s = gsl_vector_subvector (S, 0, M);
  gsl_vector_view tau = gsl_matrix_column (A, M);
  int status;
  size_t i, k;

  gsl_matrix_transpose_memcpy (&AT.matrix, A);

  /* A^T = U' S' V'^T, U' in the first M columns of V, V' in U */
  if (method == SVD_GOLUB_REINSCH)
    {
      gsl_vector_view w = gsl_vector_subvector (work, 0, M);
      status = gsl_linalg_SV_decomp (&AT.matrix, &U.matrix, &s.vector, &w.vector);
    }
  else if (method == SVD_GOLUB_REINSCH2)
    {
      status = gsl_linalg_SV_decomp2 (&AT.matrix, R, &U.matrix, &s.vector, X);
    }
  else if (method == SVD_MODIFIED)
    {
      gsl_vector_view w = gsl_vector_subvector (work, 0, M);
      gsl_matrix_view Xm = gsl_matrix_submatrix (X, 0, 0, M, M);
      status = gsl_linalg_SV_decomp_mod (&AT.matrix, &Xm.matrix, &U.matrix, &s.vector, &w.vector);
    }
  else
    {
      status = gsl_linalg_SV_decomp_jacobi (&AT.matrix, &U.matrix, &s.vector);
    }

  if (status)
    return status;

  /* U' = Q R, R(i,i) = +/-1; column i of U := R(i,i) * column i of U */
  if (method == SVD_GOLUB_REINSCH2)
    {
      /* blocked QR, with T in the workspace X, and tau = diag(T) */
      const size_t nb = GSL_MIN (X->size1, M);
      gsl_matrix_view T = gsl_matrix_submatrix (X, 0, 0, nb, M);

      status = gsl_linalg_QR_decomp_r (&AT.matrix, &T.matrix);
      if (status)
        return status;

      for (i = 0; i < M; ++i)
        gsl_vector_set (&tau.vector, i, gsl_matrix_get (&T.matrix, i % nb, i));
    }
  else
    {
      gsl_linalg_QR_decomp (&AT.matrix, &tau.vector);
    }

  for (i = 0; i < M; ++i)
    {
      if (gsl_matrix_get (V, i, i) < 0.0)
        {
          gsl_vector_view ui = gsl_matrix_column (&U.matrix, i);
          gsl_vector_scale (&ui.vector, -1.0);
        }
    }

  /* V := Q, generated in place from the Householder vectors in V(:,0:M-1) */
  if (method == SVD_GOLUB_REINSCH2)
    {
      status = svd_form_Q (V, M, &tau.vector, X);
      if (status)
        return status;
    }
  else
    {
      gsl_matrix_view V2 = gsl_matrix_submatrix (V, 0, M, N, N - M);

      gsl_matrix_set_zero (&V2.matrix);
      for (k = 0; k < N - M; ++k)
        gsl_matrix_set (V, M + k, M + k, 1.0);

      for (i = M; i-- > 0; )
        {
          const double ti = gsl_vector_get (&tau.vector, i);
          gsl_vector_view vi = gsl_matrix_subcolumn (V, i, i, N - i);
          gsl_matrix_view m = gsl_matrix_submatrix (V, i, i + 1, N - i, N - i - 1);

          /* apply H_i to the columns i+1:N-1 generated so far */
          gsl_linalg_householder_hm (ti, &vi.vector, &m.matrix);

          /* column i of Q = H_i e_i */
          for (k = i + 1; k < N; ++k)
            gsl_matrix_set (V, k, i, -ti * gsl_matrix_get (V, k, i));

          gsl_matrix_set (V, i, i, 1.0 - ti);

          for (k = 0; k < i; ++k)
            gsl_matrix_set (V, k, i, 0.0);
        }
    }

  /* zero singular values and columns of U beyond M */
  {
    gsl_matrix_view A2 = gsl_matrix_submatrix (A, 0, M, M, N - M);
    gsl_vector_view s2 = gsl_vector_subvector (S, M, N - M);

    gsl_matrix_set_zero (&A2.matrix);
    gsl_vector_set_zero (&s2.vector);
  }

  return GSL_SUCCESS;
}
