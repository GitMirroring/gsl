/* linalg/qrptc.c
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
 * QR decomposition with column pivoting of a complex matrix, A P = Q R:
 * the complex version of gsl_linalg_QRPT_decomp_r() (qrpt.c), which
 * describes the algorithm. Q = I - V T V^H as for
 * gsl_linalg_complex_QR_decomp_r(), and the diagonal of R is real.
 */

#include <config.h>
#include <stdlib.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_permutation.h>
#include <gsl/gsl_permute_vector.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>

static size_t qrptc_panel (gsl_matrix_complex * A, const size_t j0, const size_t b, gsl_permutation * p,
                           int * signum, gsl_matrix_complex * work);

/*
gsl_linalg_complex_QRPT_decomp_r()
  QR decomposition with column pivoting, A P = Q R, using the blocked
algorithm of Quintana-Orti, Sun and Bischof

Inputs: A      - M-by-N matrix; on output, R in the upper triangle (upper
                 trapezoid if M < N), with real diagonal, and the
                 Householder vectors below the diagonal
        T      - (output) nb-by-K block reflector, K = MIN(M,N),
                 1 <= nb <= K, in the format of gsl_linalg_complex_QR_decomp_r():
                 Q = I - V T V^H for the first K columns of A
        p      - (output) permutation of length N
        signum - (output) sign of the permutation
        work   - workspace, (nb+3)-by-N

Return: success/error

Notes:
1) See gsl_linalg_QRPT_decomp_r(). The update of the rest of the matrix
within a panel is accumulated as A := A - V F^H, F = A^H V T~.

2) The workspace holds F^H (rows 0 to nb-1), the partial column norms
(real parts of row nb), the norms at their last computation (real parts
of row nb+1) and tau (row nb+2), as gsl_linalg_QRPT_decomp_r()
*/

int
gsl_linalg_complex_QRPT_decomp_r (gsl_matrix_complex * A, gsl_matrix_complex * T, gsl_permutation * p,
                                int * signum, gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = GSL_MIN (M, N);

  if (T->size1 == 0 || T->size1 > K || T->size2 != K)
    {
      GSL_ERROR ("T matrix must be nb-by-MIN(M,N) with 1 <= nb <= MIN(M,N)", GSL_EBADLEN);
    }
  else if (p->size != N)
    {
      GSL_ERROR ("permutation size must be N", GSL_EBADLEN);
    }
  else if (work->size1 != T->size1 + 3 || work->size2 != N)
    {
      GSL_ERROR ("workspace must be (nb+3)-by-N", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      gsl_vector_view vn1 = gsl_vector_view_array_with_stride ((double *) gsl_matrix_complex_ptr (work, nb, 0), 2, N);
      gsl_vector_view vn2 = gsl_vector_view_array_with_stride ((double *) gsl_matrix_complex_ptr (work, nb + 1, 0), 2, N);
      gsl_vector_complex_view tau = gsl_matrix_complex_subrow (work, nb + 2, 0, K);
      gsl_matrix_complex_view QR = gsl_matrix_complex_submatrix (A, 0, 0, M, K);
      size_t j;

      *signum = 1;
      gsl_permutation_init (p);

      for (j = 0; j < N; ++j)
        {
          gsl_vector_complex_view c = gsl_matrix_complex_column (A, j);
          double x = gsl_blas_dznrm2 (&c.vector);

          gsl_vector_set (&vn1.vector, j, x);
          gsl_vector_set (&vn2.vector, j, x);
        }

      j = 0;
      while (j < K)
        {
          const size_t b = GSL_MIN (nb, K - j);
          j += qrptc_panel (A, j, b, p, signum, work);
        }

      return gsl_linalg_complex_QR_T (&QR.matrix, &tau.vector, T);
    }
}

/*
gsl_linalg_complex_QRPT_solve_r()
  Solve the square system A x = b using the factorization A P = Q R from
gsl_linalg_complex_QRPT_decomp_r(): R z = Q^H b, x = P z

Inputs: QR - N-by-N QRPT factored matrix
        T  - nb-by-N block reflector
        p  - permutation
        b  - right hand side, length N
        x  - (output) solution, length N
*/

int
gsl_linalg_complex_QRPT_solve_r (const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                               const gsl_permutation * p, const gsl_vector_complex * b,
                               gsl_vector_complex * x)
{
  if (QR->size1 != QR->size2)
    {
      GSL_ERROR ("QR matrix must be square", GSL_ENOTSQR);
    }
  else if (QR->size1 != p->size)
    {
      GSL_ERROR ("matrix size must match permutation size", GSL_EBADLEN);
    }
  else
    {
      int status = gsl_linalg_complex_QR_solve_r (QR, T, b, x);

      if (status)
        return status;

      return gsl_permute_vector_complex_inverse (p, x);
    }
}

/*
gsl_linalg_complex_QRPT_lssolve_r()
  Least squares solution of the overdetermined system A x = b, M >= N,
A of full column rank; see gsl_linalg_complex_QRPT_lssolve2_r()
*/

int
gsl_linalg_complex_QRPT_lssolve_r (const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                                 const gsl_permutation * p, const gsl_vector_complex * b,
                                 gsl_vector_complex * x, gsl_vector_complex * residual,
                                 gsl_vector_complex * work)
{
  return gsl_linalg_complex_QRPT_lssolve2_r (QR, T, p, b, QR->size2, x, residual, work);
}

/*
gsl_linalg_complex_QRPT_lssolve2_r()
  Least squares solution of the overdetermined system A x = b, M >= N,
using the leading rank-by-rank block R11 of R: the basic solution
x = P [ R11^{-1} (Q^H b)(0:rank-1) ; 0 ]

Inputs: QR       - M-by-N QRPT factored matrix
        T        - nb-by-N block reflector
        p        - permutation
        b        - right hand side, length M
        rank     - rank to use, 0 < rank <= N (e.g. from gsl_linalg_complex_QRPT_rank())
        x        - (output) solution, length N
        residual - (output) residual b - A x, length M
        work     - workspace, length N
*/

int
gsl_linalg_complex_QRPT_lssolve2_r (const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                                  const gsl_permutation * p, const gsl_vector_complex * b,
                                  const size_t rank, gsl_vector_complex * x,
                                  gsl_vector_complex * residual, gsl_vector_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("QR matrix must have M >= N", GSL_EBADLEN);
    }
  else if (M != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (rank == 0 || rank > N)
    {
      GSL_ERROR ("rank must have 0 < rank <= N", GSL_EBADLEN);
    }
  else if (N != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (M != residual->size)
    {
      GSL_ERROR ("matrix size must match residual size", GSL_EBADLEN);
    }
  else if (N != p->size)
    {
      GSL_ERROR ("matrix size must match permutation size", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_complex_const_view R11 = gsl_matrix_complex_const_submatrix (QR, 0, 0, rank, rank);
      gsl_vector_complex_view QHb1 = gsl_vector_complex_subvector (residual, 0, rank);
      gsl_vector_complex_view x1 = gsl_vector_complex_subvector (x, 0, rank);
      int status;

      /* residual := Q^H b */
      gsl_vector_complex_memcpy (residual, b);
      status = gsl_linalg_complex_QR_QHvec_r (QR, T, residual, work);
      if (status)
        return status;

      /* x = P [ R11^{-1} (Q^H b)(0:rank-1) ; 0 ] */
      gsl_vector_complex_set_zero (x);
      gsl_vector_complex_memcpy (&x1.vector, &QHb1.vector);
      gsl_blas_ztrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &R11.matrix, &x1.vector);
      gsl_permute_vector_complex_inverse (p, x);

      /* residual = b - A x = Q [ 0 ; (Q^H b)(rank:M-1) ] */
      gsl_vector_complex_set_zero (&QHb1.vector);

      return gsl_linalg_complex_QR_Qvec_r (QR, T, residual, work);
    }
}

/*
gsl_linalg_complex_QRPT_rank()
  Estimate the rank of a matrix from its QRPT decomposition

Inputs: QR  - QRPT decomposed matrix
        tol - tolerance for rank determination; if < 0, the default
              20 * (M + N) * eps(max(|diag(R)|)) is used

Return: number of diagonal elements of R with magnitude > tol
*/

size_t
gsl_linalg_complex_QRPT_rank (const gsl_matrix_complex * QR, const double tol)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  const size_t K = GSL_MIN (M, N);
  double eps = tol;
  size_t i, r = 0;

  if (tol < 0.0)
    {
      double absmax = 0.0;
      int e;

      for (i = 0; i < K; ++i)
        absmax = GSL_MAX (absmax, gsl_complex_abs (gsl_matrix_complex_get (QR, i, i)));

      frexp (absmax, &e);
      eps = 20.0 * (M + N) * ldexp (GSL_DBL_EPSILON, e - 1);
    }

  for (i = 0; i < K; ++i)
    {
      if (gsl_complex_abs (gsl_matrix_complex_get (QR, i, i)) > eps)
        ++r;
    }

  return r;
}

/*
gsl_linalg_complex_QRPT_rcond()
  Estimate the reciprocal condition number of R in the 1-norm

Inputs: QR    - M-by-N QRPT decomposed matrix, M >= N
        rcond - (output) reciprocal condition number estimate
        work  - workspace, length 6*N (real)
*/

int
gsl_linalg_complex_QRPT_rcond (const gsl_matrix_complex * QR, double * rcond, gsl_vector * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (QR, 0, 0, N, N);
      return gsl_linalg_complex_tri_rcond (CblasUpper, &R.matrix, rcond, work);
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/*
qrptc_panel()
  Factor a panel of up to b columns of A(j0:M-1,j0:N-1) with column
pivoting, and update the remaining columns: the complex version of
qrpt_panel() (qrpt.c)

Return: number of columns factored, 1 <= kb <= b

Notes:
1) With Householder reflectors H_k = I - tau_k v_k v_k^H, step k applies
H_k^H. In local coordinates the true matrix after k steps is A - V F^H,
with

F(:,k) = tau_k [ A - V F^H ]^H v_k
       = tau_k A^H v_k + F(:,0:k-1) aux,   aux = -tau_k V^H v_k

and G = F^H is stored in the first rows of work, so that the updates
are A - V G with plain (non-conjugated) products.

2) Elements G(k,0:k) are not needed; G(k,0:k-1) holds aux.
*/

static size_t
qrptc_panel (gsl_matrix_complex * A, const size_t j0, const size_t b, gsl_permutation * p,
             int * signum, gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t m = M - j0;
  const size_t n = N - j0;
  const size_t nb = work->size1 - 3;
  const double tol3z = sqrt (GSL_DBL_EPSILON);
  gsl_matrix_complex_view Av = gsl_matrix_complex_submatrix (A, j0, j0, m, n);
  gsl_matrix_complex_view Gv = gsl_matrix_complex_submatrix (work, 0, 0, b, n);
  gsl_vector_view vn1v = gsl_vector_view_array_with_stride ((double *) gsl_matrix_complex_ptr (work, nb, j0), 2, n);
  gsl_vector_view vn2v = gsl_vector_view_array_with_stride ((double *) gsl_matrix_complex_ptr (work, nb + 1, j0), 2, n);
  gsl_matrix_complex * Al = &Av.matrix;
  gsl_matrix_complex * G = &Gv.matrix;
  gsl_vector * vn1 = &vn1v.vector;
  gsl_vector * vn2 = &vn2v.vector;
  size_t kb = 0;   /* columns factored */
  size_t nrecompute = 0;
  size_t k, j;

  for (k = 0; k < b && nrecompute == 0; ++k)
    {
      gsl_vector_view vn = gsl_vector_subvector (vn1, k, n - k);
      const size_t pvt = k + gsl_blas_idamax (&vn.vector);
      gsl_vector_complex_view v = gsl_matrix_complex_subcolumn (Al, k, k, m - k);
      gsl_complex tauk, akk;

      /* bring the column of largest norm into the pivot position */
      if (pvt != k)
        {
          gsl_matrix_complex_swap_columns (A, j0 + pvt, j0 + k);
          gsl_permutation_swap (p, j0 + pvt, j0 + k);
          *signum = -(*signum);

          for (j = 0; j < k; ++j)
            {
              gsl_complex * g1 = gsl_matrix_complex_ptr (G, j, pvt);
              gsl_complex * g2 = gsl_matrix_complex_ptr (G, j, k);
              gsl_complex tmp = *g1;
              *g1 = *g2;
              *g2 = tmp;
            }

          gsl_vector_set (vn1, pvt, gsl_vector_get (vn1, k));
          gsl_vector_set (vn2, pvt, gsl_vector_get (vn2, k));
        }

      /* bring the pivot column up to date: A(k:m-1,k) -= V(k:m-1,0:k-1) G(0:k-1,k) */
      if (k > 0)
        {
          gsl_matrix_complex_view V = gsl_matrix_complex_submatrix (Al, k, 0, m - k, k);
          gsl_vector_complex_view g = gsl_matrix_complex_subcolumn (G, k, 0, k);

          gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_NEGONE, &V.matrix, &g.vector, GSL_COMPLEX_ONE, &v.vector);
        }

      /* Householder reflector of the pivot column: H^H x = beta e_1, beta real */
      tauk = gsl_linalg_complex_householder_transform (&v.vector);
      gsl_matrix_complex_set (work, nb + 2, j0 + k, tauk);
      akk = gsl_vector_complex_get (&v.vector, 0);
      gsl_vector_complex_set (&v.vector, 0, GSL_COMPLEX_ONE);

      if (k + 1 < n)
        {
          gsl_matrix_complex_view A2 = gsl_matrix_complex_submatrix (Al, k, k + 1, m - k, n - k - 1);
          gsl_vector_complex_view gk = gsl_matrix_complex_subrow (G, k, k + 1, n - k - 1);
          gsl_matrix_complex_view G2 = gsl_matrix_complex_submatrix (G, 0, k + 1, k + 1, n - k - 1);
          gsl_vector_complex_view ak = gsl_matrix_complex_subrow (Al, k, 0, k + 1);
          gsl_vector_complex_view rk = gsl_matrix_complex_subrow (Al, k, k + 1, n - k - 1);

          /* F(k+1:n-1,k) = tau_k A(k:m-1,k+1:n-1)^H v_k, stored in row k of G */
          gsl_blas_zgemv (CblasConjTrans, tauk, &A2.matrix, &v.vector, GSL_COMPLEX_ZERO, &gk.vector);

          if (k > 0)
            {
              gsl_matrix_complex_view V = gsl_matrix_complex_submatrix (Al, k, 0, m - k, k);
              gsl_vector_complex_view aux = gsl_matrix_complex_subrow (G, k, 0, k);
              gsl_matrix_complex_view G1 = gsl_matrix_complex_submatrix (G, 0, k + 1, k, n - k - 1);

              /* aux = -tau_k V(k:m-1,0:k-1)^H v_k; F(k+1:n-1,k) += F(k+1:n-1,0:k-1) aux = G1^H aux */
              gsl_blas_zgemv (CblasConjTrans, gsl_complex_negative (tauk), &V.matrix, &v.vector,
                              GSL_COMPLEX_ZERO, &aux.vector);
              gsl_blas_zgemv (CblasConjTrans, GSL_COMPLEX_ONE, &G1.matrix, &aux.vector, GSL_COMPLEX_ONE, &gk.vector);
            }

          /* G(k,k+1:n-1) = conj(F(k+1:n-1,k)) */
          for (j = 0; j < n - k - 1; ++j)
            {
              gsl_complex * gj = gsl_vector_complex_ptr (&gk.vector, j);
              GSL_IMAG (*gj) = -GSL_IMAG (*gj);
            }

          /* pivot row: A(k,k+1:n-1) -= A(k,0:k) G(0:k,k+1:n-1), with A(k,k) = 1 */
          gsl_blas_zgemv (CblasTrans, GSL_COMPLEX_NEGONE, &G2.matrix, &ak.vector, GSL_COMPLEX_ONE, &rk.vector);

          /* downdate the norms of the remaining columns */
          for (j = k + 1; j < n; ++j)
            {
              double * nj = gsl_vector_ptr (vn1, j);

              if (*nj != 0.0)
                {
                  double t = gsl_complex_abs (gsl_matrix_complex_get (Al, k, j)) / (*nj);
                  double r;

                  t = GSL_MAX ((1.0 + t) * (1.0 - t), 0.0);
                  r = (*nj) / gsl_vector_get (vn2, j);

                  if (t * r * r <= tol3z)
                    {
                      *nj = -1.0; /* recompute after the panel */
                      ++nrecompute;
                    }
                  else
                    {
                      *nj *= sqrt (t);
                    }
                }
            }
        }

      gsl_vector_complex_set (&v.vector, 0, akk);
      ++kb;
    }

  /* update the rest of the matrix: A(kb:m-1,kb:n-1) -= V(kb:m-1,0:kb-1) G(0:kb-1,kb:n-1) */
  if (kb < GSL_MIN (m, n))
    {
      gsl_matrix_complex_view V = gsl_matrix_complex_submatrix (Al, kb, 0, m - kb, kb);
      gsl_matrix_complex_view G2 = gsl_matrix_complex_submatrix (G, 0, kb, kb, n - kb);
      gsl_matrix_complex_view A22 = gsl_matrix_complex_submatrix (Al, kb, kb, m - kb, n - kb);

      gsl_blas_zgemm (CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &V.matrix, &G2.matrix,
                      GSL_COMPLEX_ONE, &A22.matrix);

      /* recompute the norms which lost accuracy */
      for (j = kb; j < n && nrecompute > 0; ++j)
        {
          if (gsl_vector_get (vn1, j) < 0.0)
            {
              gsl_vector_complex_view c = gsl_matrix_complex_subcolumn (Al, j, kb, m - kb);
              double x = gsl_blas_dznrm2 (&c.vector);

              gsl_vector_set (vn1, j, x);
              gsl_vector_set (vn2, j, x);
              --nrecompute;
            }
        }
    }

  return kb;
}
