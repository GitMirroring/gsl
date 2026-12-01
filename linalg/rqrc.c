/* linalg/rqrc.c
 * 
 * Copyright (C) 2020 Patrick Alken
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
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>

/*
 * this module contains routines for the QR factorization of a matrix
 * using the recursive Level 3 BLAS algorithm of Elmroth and Gustavson with
 * additional modifications courtesy of Julien Langou.
 */

static int unpack_Q1(gsl_matrix_complex * Q);
static int unpack_Q2(const gsl_matrix_complex * QR, const gsl_matrix_complex * T, gsl_matrix_complex * Q);
static int aux_ULH(const gsl_matrix_complex * L, gsl_matrix_complex * U);
static int aux_mLU(gsl_matrix_complex * A);
static int aux_ApUBH(const gsl_matrix_complex * U, const gsl_matrix_complex * B, gsl_matrix_complex * A);
static int qr_decomp_r_blocked (gsl_matrix_complex * A, gsl_matrix_complex * T);
static void qr_full_T (const gsl_matrix_complex * QR, const gsl_matrix_complex * T, gsl_matrix_complex * Tf);
static void qr_Qvec_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * V,
                           const gsl_matrix_complex * T, gsl_vector_complex * b, gsl_vector_complex * work);
static void qr_Qmat_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * V,
                           const gsl_matrix_complex * T, gsl_matrix_complex * B, gsl_matrix_complex * work);
static void qr_matQ_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * V,
                           const gsl_matrix_complex * T, gsl_matrix_complex * B, gsl_matrix_complex * work);
static int qr_apply_check (const gsl_matrix_complex * QR, const gsl_matrix_complex * T);

/*
gsl_linalg_complex_QR_decomp_r()
  QR decomposition using Level 3 BLAS recursive algorithm of:
  
Elmroth, E. and Gustavson, F.G., 2000. Applying recursion to serial and parallel
  QR factorization leads to better performance. IBM Journal of Research and Development,
  44(4), pp.605-624.

Inputs: A - matrix to be factored, M-by-N with M >= N
        T - nb-by-N, 1 <= nb <= N: with nb = N, the N-by-N upper
            triangular factor of the block reflector; with nb < N, the
            triangular factors of the panels (see note 2)

Return: success/error

Notes:
1) on output, upper triangle of A contains R; elements below the diagonal
are columns of V. The matrix Q is

Q = I - V T V^H

where T is upper triangular. Note that diag(T) = tau

2) With nb < N the columns are factored in panels of nb (the last one
may be smaller), each by the recursive algorithm, and the panel's block
reflector is applied to the remaining columns with Level 3 BLAS, as in
LAPACK ZGEQRT: T(0:b-1,j:j+b-1) is the b-by-b triangular factor T_j of
the panel of columns j:j+b-1 (j a multiple of nb, b = min(nb, N-j)), and
Q = Q_1 Q_2 ... with Q_j = I - V_j T_j V_j^H. The flops for the
off-diagonal blocks of the full T are not spent.
*/

int
gsl_linalg_complex_QR_decomp_r (gsl_matrix_complex * A, gsl_matrix_complex * T)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (T->size1 < N)
    {
      return qr_decomp_r_blocked (A, T);
    }
  else if (N == 1)
    {
      /* base case, compute householder transform for single column matrix */

      gsl_complex * T00 = gsl_matrix_complex_ptr(T, 0, 0);
      gsl_vector_complex_view v = gsl_matrix_complex_column(A, 0);

      *T00 = gsl_linalg_complex_householder_transform(&v.vector);
      return GSL_SUCCESS;
    }
  else
    {
      /*
       * partition matrices:
       *
       *       N1  N2              N1  N2
       * N1 [ A11 A12 ] and  N1 [ T11 T12 ]
       * M2 [ A21 A22 ]      N2 [  0  T22 ]
       */
      int status;
      const size_t N1 = N / 2;
      const size_t N2 = N - N1;
      const size_t M2 = M - N1;

      gsl_matrix_complex_view A11 = gsl_matrix_complex_submatrix(A, 0, 0, N1, N1);
      gsl_matrix_complex_view A12 = gsl_matrix_complex_submatrix(A, 0, N1, N1, N2);
      gsl_matrix_complex_view A21 = gsl_matrix_complex_submatrix(A, N1, 0, M2, N1);
      gsl_matrix_complex_view A22 = gsl_matrix_complex_submatrix(A, N1, N1, M2, N2);

      gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(T, 0, 0, N1, N1);
      gsl_matrix_complex_view T12 = gsl_matrix_complex_submatrix(T, 0, N1, N1, N2);
      gsl_matrix_complex_view T22 = gsl_matrix_complex_submatrix(T, N1, N1, N2, N2);

      gsl_matrix_complex_view m;

      /*
       * Eq. 2: recursively factor
       *
       * [ A11 ] = Q1 [ R11 ]
       * [ A21 ]      [  0  ]
       *                                          N1
       * Note: Q1 = I - V1 T11 V1^H, where V1 = [ V11 ] N1
       *                                        [ V21 ] M2
       */
      m = gsl_matrix_complex_submatrix(A, 0, 0, M, N1);
      status = gsl_linalg_complex_QR_decomp_r(&m.matrix, &T11.matrix);
      if (status)
        return status;

      /*
       * Eq. 3:
       *
       * [ R12 ] := Q1^H [ A12 ] = [ A12 ] - [ V11 W ]
       * [ A22 ]         [ A22 ]   [ A22 ]   [ V21 W ]
       *
       * where W = T11^H (V11^H A12 + V21^H A22), and using T12 as temporary storage
       */
      gsl_matrix_complex_memcpy(&T12.matrix, &A12.matrix);                                            /* W := A12 */
      gsl_blas_ztrmm(CblasLeft, CblasLower, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE,
                     &A11.matrix, &T12.matrix);                                                       /* W := V11^H * A12 */
      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &A21.matrix, &A22.matrix,
                     GSL_COMPLEX_ONE, &T12.matrix);                                                   /* W := W + V21^H * A22 */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE,
                     &T11.matrix, &T12.matrix);                                                       /* W := T11^H * W */
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &A21.matrix, &T12.matrix,
                     GSL_COMPLEX_ONE, &A22.matrix);                                                   /* A22 = A22 - V21 * W */
      gsl_blas_ztrmm(CblasLeft, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE, &A11.matrix,
                     &T12.matrix);                                                                    /* tmp = V11 * W */
      gsl_matrix_complex_sub(&A12.matrix, &T12.matrix);                                               /* R12 := A12 - V11 * W */

      /*
       * Eq. 4: recursively factor
       *
       * A22 = Q2~ R22
       *
       *              N1 M2
       * Note: Q2 = [ I   0  ] N1
       *            [ 0  Q2~ ] M2
       */
      status = gsl_linalg_complex_QR_decomp_r(&A22.matrix, &T22.matrix);
      if (status)
        return status;

      /*
       * Eq. 13: update T12 := -T11 * V1^H * V2 * T22
       *
       * where:
       *
       *        N1                N2
       * V1 = [ V11 ] N1   V2 = [  0  ] N1
       *      [ V21 ] N2        [ V22 ] N2
       *      [ V31 ] M-N       [ V32 ] M-N
       *
       * Note: V1^H V2 = V21^H V22 + V31^H V32
       * Also, V11, V22 are unit lower triangular
       */

      m = gsl_matrix_complex_submatrix(&A21.matrix, 0, 0, N2, N1);                                 /* V21 */
      gsl_matrix_complex_conjtrans_memcpy(&T12.matrix, &m.matrix);                                 /* T12 := V21^H */

      m = gsl_matrix_complex_submatrix(A, N1, N1, N2, N2);                                         /* V22 */
      gsl_blas_ztrmm(CblasRight, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE,
                     &m.matrix, &T12.matrix);                                                      /* T12 := V21^H * V22 */

      if (M > N)
        {
          gsl_matrix_complex_view V31 = gsl_matrix_complex_submatrix(A, N, 0, M - N, N1);
          gsl_matrix_complex_view V32 = gsl_matrix_complex_submatrix(A, N, N1, M - N, N2);

          gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &V31.matrix, &V32.matrix,
                         GSL_COMPLEX_ONE, &T12.matrix);                                            /* T12 := T12 + V31^H * V32 */
        }

      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE,
                     &T11.matrix, &T12.matrix);                                                    /* T12 := -T11 * T12 */
      gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE,
                     &T22.matrix, &T12.matrix);                                                    /* T12 := T12 * T22 */

      return GSL_SUCCESS;
    }
}

/* Solves the square system A x = b for x using the QR factorisation,
 *
 *  R x = Q^H b
 *
 * where Q = I - V T V^H
 */

int
gsl_linalg_complex_QR_solve_r (const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                               const gsl_vector_complex * b, gsl_vector_complex * x)
{
  const size_t N = QR->size2;

  if (QR->size1 != N)
    {
      GSL_ERROR ("QR matrix must be square", GSL_ENOTSQR);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (N != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (N != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (T->size1 < N)
    {
      /* blocked T and no workspace: apply the reflectors H_i^H = I - conj(tau_i) v_i v_i^H
       * one at a time, tau_i being on the diagonal of the panel's T_j */
      const size_t nb = T->size1;
      size_t i;

      gsl_vector_complex_memcpy(x, b);

      for (i = 0; i < N; ++i)
        {
          gsl_vector_complex_const_view vi = gsl_matrix_complex_const_subcolumn(QR, i, i, N - i);
          gsl_vector_complex_view xi = gsl_vector_complex_subvector(x, i, N - i);
          gsl_complex ti = gsl_complex_conjugate(gsl_matrix_complex_get(T, i % nb, i));
          gsl_linalg_complex_householder_hv(ti, &vi.vector, &xi.vector);
        }

      gsl_blas_ztrsv (CblasUpper, CblasNoTrans, CblasNonUnit, QR, x);

      return GSL_SUCCESS;
    }
  else
    {
      size_t i;

      /* compute Q^H b = [I - V T^H V^H] b */

      /* x := V^H b */
      gsl_vector_complex_memcpy(x, b);
      gsl_blas_ztrmv(CblasLower, CblasConjTrans, CblasUnit, QR, x);

      /* x = T^H * x */
      gsl_blas_ztrmv(CblasUpper, CblasConjTrans, CblasNonUnit, T, x);

      /* x = V * x */
      gsl_blas_ztrmv(CblasLower, CblasNoTrans, CblasUnit, QR, x);

      /* x = b - V * x */
      for (i = 0; i < N; ++i)
        {
          gsl_complex * xi = gsl_vector_complex_ptr(x, i);
          gsl_complex bi = gsl_vector_complex_get(b, i);
          GSL_REAL(*xi) = GSL_REAL(bi) - GSL_REAL(*xi);
          GSL_IMAG(*xi) = GSL_IMAG(bi) - GSL_IMAG(*xi);
        }

      /* Solve R x = Q^H b, storing x in-place */
      gsl_blas_ztrsv (CblasUpper, CblasNoTrans, CblasNonUnit, QR, x);

      return GSL_SUCCESS;
    }
}

/* Find the least squares solution to the overdetermined system 
 *
 *   A x = b 
 *  
 * for M >= N using the QR factorization A = Q R. 
 *
 * Inputs: QR   - [R; V] matrix, M-by-N
 *         T    - block reflector, nb-by-N, from gsl_linalg_complex_QR_decomp_r
 *         b    - right hand side, size M
 *         x    - (output) solution, size M
 *                x(1:N) = least squares solution vector
 *                x(N+1:M) = vector whose norm equals ||b - Ax||
 *         work - workspace, size N
 */

int
gsl_linalg_complex_QR_lssolve_r (const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                                 const gsl_vector_complex * b, gsl_vector_complex * x, gsl_vector_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("QR matrix must have M >= N", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (M != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (M != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (N != work->size)
    {
      GSL_ERROR ("matrix size must match work size", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (QR, 0, 0, N, N);
      gsl_vector_complex_view x1 = gsl_vector_complex_subvector(x, 0, N);

      /* compute x = Q^H b */
      gsl_vector_complex_memcpy(x, b);
      gsl_linalg_complex_QR_QHvec_r (QR, T, x, work);

      /* Solve R x = Q^H b */
      gsl_blas_ztrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &R.matrix, &x1.vector);

      return GSL_SUCCESS;
    }
}

/* Find the least squares solution to the overdetermined system 
 *
 *   A x = B
 *  
 * for M >= N using the QR factorization A = Q R. 
 *
 * Inputs: QR   - [R; V] matrix, M-by-N
 *         T    - block reflector, nb-by-N, from gsl_linalg_complex_QR_decomp_r
 *         B    - right hand sides, size M-by-nrhs
 *         X    - (output) solution, size M-by-nrhs
 *                x(1:N,k)   = least squares solution vector for B(:,k)
 *                x(N+1:M,k) = vector whose norm equals || B(:,k) - A X(1:N,k) ||
 *         work - workspace, size N-by-nrhs
 */

int
gsl_linalg_complex_QR_lssolvem_r (const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                                  const gsl_matrix_complex * B, gsl_matrix_complex * X, gsl_matrix_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  const size_t nrhs = B->size2;

  if (M < N)
    {
      GSL_ERROR ("QR matrix must have M >= N", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (B->size1 != M)
    {
      GSL_ERROR ("matrix size must match B size", GSL_EBADLEN);
    }
  else if (X->size1 != M || X->size2 != nrhs)
    {
      GSL_ERROR ("solution matrix has wrong dimensions", GSL_EBADLEN);
    }
  else if (work->size1 != N || work->size2 != nrhs)
    {
      GSL_ERROR ("work matrix has wrong dimensions", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (QR, 0, 0, N, N);
      gsl_matrix_complex_view X1 = gsl_matrix_complex_submatrix(X, 0, 0, N, nrhs);

      /* compute X = Q^H B */
      gsl_matrix_complex_memcpy(X, B);
      gsl_linalg_complex_QR_QHmat_r (QR, T, X, work);

      /* Solve R X = Q^H B */
      gsl_blas_ztrsm (CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                      GSL_COMPLEX_ONE, &R.matrix, &X1.matrix);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_unpack_r()
  Unpack matrices Q and R

Inputs: QR - packed QR format, M-by-N
        T  - block reflector matrix, nb-by-N
        Q  - (output) Q matrix, M-by-M
        R  - (output) R matrix, N-by-N

Return: success/error

Notes:
1) Implementation provided by Julien Langou

2) For nb < N the full N-by-N T is first assembled in Q from the panels'
T_j (qr_full_T()), so no workspace is needed
*/

int
gsl_linalg_complex_QR_unpack_r(const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                               gsl_matrix_complex * Q, gsl_matrix_complex * R)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (Q->size1 != M || Q->size2 != M)
    {
      GSL_ERROR ("Q matrix must be M-by-M", GSL_EBADLEN);
    }
  else if (R->size1 != N || R->size2 != N)
    {
      GSL_ERROR ("R matrix must be N-by-N", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_complex_const_view RV = gsl_matrix_complex_const_submatrix(QR, 0, 0, N, N);
      gsl_matrix_complex_view Q1 = gsl_matrix_complex_submatrix(Q, 0, 0, M, N);
      gsl_matrix_complex_view Tf = gsl_matrix_complex_submatrix(Q, 0, 0, N, N);
      gsl_matrix_complex_view m;

      /* upper triangle of Q(1:N,1:N) := T */
      if (T->size1 == N)
        gsl_matrix_complex_tricpy(CblasUpper, CblasNonUnit, &Tf.matrix, T);
      else
        qr_full_T(QR, T, &Tf.matrix);

      /* Q2 first: it reads T from Q(1:N,1:N), which unpack_Q1 overwrites */
      if (M > N)
        {
          gsl_matrix_complex_view Q2 = gsl_matrix_complex_submatrix(Q, 0, N, M, M - N);
          unpack_Q2(QR, &Tf.matrix, &Q2.matrix);
        }

      /*
       * set Q1 = [ T ]
       *          [ V ]
       */
      gsl_matrix_complex_tricpy(CblasLower, CblasUnit, &Tf.matrix, &RV.matrix);

      if (M > N)
        {
          gsl_matrix_complex_const_view tmp = gsl_matrix_complex_const_submatrix(QR, N, 0, M - N, N);
          m = gsl_matrix_complex_submatrix(Q, N, 0, M - N, N);
          gsl_matrix_complex_memcpy(&m.matrix, &tmp.matrix);
        }

      unpack_Q1(&Q1.matrix);

      /* copy R, with zeros below the diagonal */
      gsl_matrix_complex_set_zero(R);
      gsl_matrix_complex_tricpy(CblasUpper, CblasNonUnit, R, &RV.matrix);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_QHvec_r()
  Apply M-by-M Q^H to the M-by-1 vector b

Inputs: QR   - [R; V] matrix encoded by gsl_linalg_complex_QR_decomp_r
        T    - block reflector matrix, nb-by-N
        b    - M-by-1 vector replaced by Q^H b on output
        work - workspace, length N

Notes:
1) Q^H b = (I - V T^H V^H) b
         = b - V T^H [ V1^H V2^H ] [ b1 ]
                                   [ b2 ]
         = b - V T^H [ V1^H b1 + V2^H b2 ]
         = [ b1 ] - [ V1 w ]
           [ b2 ]   [ V2 w ]

where w = T^H ( V1^H b1 + V2^H b2 )

2) With nb < N, Q^H = Q_k^H ... Q_1^H is applied one panel at a time
*/

int
gsl_linalg_complex_QR_QHvec_r(const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                              gsl_vector_complex * b, gsl_vector_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (b->size != M)
    {
      GSL_ERROR ("b vector must have length M", GSL_EBADLEN);
    }
  else if (work->size != N)
    {
      GSL_ERROR ("workspace must be length N", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j;

      for (j = 0; j < N; j += nb)
        {
          const size_t p = GSL_MIN (nb, N - j);
          gsl_matrix_complex_const_view Vj = gsl_matrix_complex_const_submatrix(QR, j, j, M - j, p);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_vector_complex_view bj = gsl_vector_complex_subvector(b, j, M - j);
          gsl_vector_complex_view w = gsl_vector_complex_subvector(work, 0, p);

          qr_Qvec_panel(CblasConjTrans, &Vj.matrix, &Tj.matrix, &bj.vector, &w.vector);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_QHmat_r()
  Apply M-by-M Q^H to the M-by-K matrix B

Inputs: QR   - [R; V] matrix encoded by gsl_linalg_complex_QR_decomp_r
        T    - block reflector matrix, nb-by-N
        B    - M-by-K matrix replaced by Q^H B on output
        work - N-by-K workspace

Notes:
1) Provided by Julien Langou

2) With nb < N, Q^H = Q_k^H ... Q_1^H is applied one panel at a time
*/

int
gsl_linalg_complex_QR_QHmat_r(const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                              gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  const size_t K = B->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (B->size1 != M)
    {
      GSL_ERROR ("B matrix must have M rows", GSL_EBADLEN);
    }
  else if (work->size1 != N || work->size2 != K)
    {
      GSL_ERROR ("workspace must be N-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j;

      for (j = 0; j < N; j += nb)
        {
          const size_t p = GSL_MIN (nb, N - j);
          gsl_matrix_complex_const_view Vj = gsl_matrix_complex_const_submatrix(QR, j, j, M - j, p);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, j, 0, M - j, K);
          gsl_matrix_complex_view w = gsl_matrix_complex_submatrix(work, 0, 0, p, K);

          qr_Qmat_panel(CblasConjTrans, &Vj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_Qvec_r()
  Apply M-by-M Q to the M-by-1 vector b

Inputs: QR   - [R; V] matrix encoded by gsl_linalg_complex_QR_decomp_r
        T    - block reflector matrix, nb-by-N
        b    - M-by-1 vector replaced by Q b on output
        work - workspace, length N

Notes:
1) Q b = (I - V T V^H) b = b - V w, w = T V^H b

2) With nb < N, Q = Q_1 ... Q_k is applied one panel at a time, the last
panel first
*/

int
gsl_linalg_complex_QR_Qvec_r(const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                             gsl_vector_complex * b, gsl_vector_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  int status = qr_apply_check(QR, T);

  if (status)
    {
      return status;
    }
  else if (b->size != M)
    {
      GSL_ERROR ("b vector must have length M", GSL_EBADLEN);
    }
  else if (work->size != N)
    {
      GSL_ERROR ("workspace must be length N", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j = ((N - 1) / nb) * nb; /* first column of the last panel */

      for (;;)
        {
          const size_t p = GSL_MIN (nb, N - j);
          gsl_matrix_complex_const_view Vj = gsl_matrix_complex_const_submatrix(QR, j, j, M - j, p);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_vector_complex_view bj = gsl_vector_complex_subvector(b, j, M - j);
          gsl_vector_complex_view w = gsl_vector_complex_subvector(work, 0, p);

          qr_Qvec_panel(CblasNoTrans, &Vj.matrix, &Tj.matrix, &bj.vector, &w.vector);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_Qmat_r()
  Apply M-by-M Q to the M-by-K matrix B

Inputs: QR   - [R; V] matrix encoded by gsl_linalg_complex_QR_decomp_r
        T    - block reflector matrix, nb-by-N
        B    - M-by-K matrix replaced by Q B on output
        work - N-by-K workspace

Notes:
1) Q B = (I - V T V^H) B = B - V W, W = T V^H B, with Level 3 BLAS

2) With nb < N, Q = Q_1 ... Q_k is applied one panel at a time, the last
panel first
*/

int
gsl_linalg_complex_QR_Qmat_r(const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                             gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  const size_t K = B->size2;
  int status = qr_apply_check(QR, T);

  if (status)
    {
      return status;
    }
  else if (B->size1 != M)
    {
      GSL_ERROR ("B matrix must have M rows", GSL_EBADLEN);
    }
  else if (work->size1 != N || work->size2 != K)
    {
      GSL_ERROR ("workspace must be N-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j = ((N - 1) / nb) * nb; /* first column of the last panel */

      for (;;)
        {
          const size_t p = GSL_MIN (nb, N - j);
          gsl_matrix_complex_const_view Vj = gsl_matrix_complex_const_submatrix(QR, j, j, M - j, p);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, j, 0, M - j, K);
          gsl_matrix_complex_view w = gsl_matrix_complex_submatrix(work, 0, 0, p, K);

          qr_Qmat_panel(CblasNoTrans, &Vj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_matQ_r()
  Apply M-by-M Q to the K-by-M matrix B from the right

Inputs: QR   - [R; V] matrix encoded by gsl_linalg_complex_QR_decomp_r
        T    - block reflector matrix, nb-by-N
        B    - K-by-M matrix replaced by B Q on output
        work - K-by-N workspace

Notes:
1) B Q = B (I - V T V^H) = B - W V^H, W = B V T, with Level 3 BLAS

2) With nb < N, Q = Q_1 ... Q_k is applied one panel at a time, the first
panel first
*/

int
gsl_linalg_complex_QR_matQ_r(const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                             gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  const size_t K = B->size1;
  int status = qr_apply_check(QR, T);

  if (status)
    {
      return status;
    }
  else if (B->size2 != M)
    {
      GSL_ERROR ("B matrix must have M columns", GSL_EBADLEN);
    }
  else if (work->size1 != K || work->size2 != N)
    {
      GSL_ERROR ("workspace must be K-by-N", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j;

      for (j = 0; j < N; j += nb)
        {
          const size_t p = GSL_MIN (nb, N - j);
          gsl_matrix_complex_const_view Vj = gsl_matrix_complex_const_submatrix(QR, j, j, M - j, p);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, 0, j, K, M - j);
          gsl_matrix_complex_view w = gsl_matrix_complex_submatrix(work, 0, 0, K, p);

          qr_matQ_panel(CblasNoTrans, &Vj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_matQH_r()
  Apply M-by-M Q^H to the K-by-M matrix B from the right

Inputs: QR   - [R; V] matrix encoded by gsl_linalg_complex_QR_decomp_r
        T    - block reflector matrix, nb-by-N
        B    - K-by-M matrix replaced by B Q^H on output
        work - K-by-N workspace

Notes:
1) B Q^H = B (I - V T^H V^H) = B - W V^H, W = B V T^H, with Level 3 BLAS

2) With nb < N, Q^H = Q_k^H ... Q_1^H is applied one panel at a time, the
last panel first
*/

int
gsl_linalg_complex_QR_matQH_r(const gsl_matrix_complex * QR, const gsl_matrix_complex * T,
                              gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  const size_t K = B->size1;
  int status = qr_apply_check(QR, T);

  if (status)
    {
      return status;
    }
  else if (B->size2 != M)
    {
      GSL_ERROR ("B matrix must have M columns", GSL_EBADLEN);
    }
  else if (work->size1 != K || work->size2 != N)
    {
      GSL_ERROR ("workspace must be K-by-N", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j = ((N - 1) / nb) * nb; /* first column of the last panel */

      for (;;)
        {
          const size_t p = GSL_MIN (nb, N - j);
          gsl_matrix_complex_const_view Vj = gsl_matrix_complex_const_submatrix(QR, j, j, M - j, p);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, 0, j, K, M - j);
          gsl_matrix_complex_view w = gsl_matrix_complex_submatrix(work, 0, 0, K, p);

          qr_matQ_panel(CblasConjTrans, &Vj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_T()
  Compute the block reflector matrix T of a QR decomposition computed by
gsl_linalg_complex_QR_decomp(), so that the decomposition can be used with the
functions which take (QR, T): gsl_linalg_complex_QR_QHmat_r() etc.

Inputs: QR  - QR decomposition from gsl_linalg_complex_QR_decomp(), M-by-N, M >= N
        tau - Householder scalars, length N
        T   - (output) block reflector matrix, nb-by-N with 1 <= nb <= N:
              the triangular factors T_j of the panels of nb columns, in
              T(0:b-1,j:j+b-1) (with nb = N, the N-by-N upper triangular T
              of Q = I - V T V^H)

Return: success/error

Notes:
1) For a panel with Householder vectors v_0, ..., v_{b-1} and
Q = H_0 ... H_{b-1}, H_i = I - tau_i v_i v_i^H,

  T(i,i) = tau_i,   T(0:i-1,i) = -tau_i T(0:i-1,0:i-1) V(:,0:i-1)^H v_i

(LAPACK ZLARFT)
*/

int
gsl_linalg_complex_QR_T (const gsl_matrix_complex * QR, const gsl_vector_complex * tau,
                         gsl_matrix_complex * T)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (tau->size != N)
    {
      GSL_ERROR ("size of tau must be N", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j, i;

      for (j = 0; j < N; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - j);
          const size_t m = M - j;                  /* rows of the panel */
          gsl_matrix_complex_const_view V = gsl_matrix_complex_const_submatrix(QR, j, j, m, b);
          gsl_matrix_complex_view Tj = gsl_matrix_complex_submatrix(T, 0, j, b, b);

          for (i = 0; i < b; ++i)
            {
              const gsl_complex ti = gsl_vector_complex_get(tau, j + i);

              if (i > 0)
                {
                  gsl_vector_complex_view t = gsl_matrix_complex_subcolumn(&Tj.matrix, i, 0, i);

                  if (GSL_REAL(ti) == 0.0 && GSL_IMAG(ti) == 0.0)
                    {
                      gsl_vector_complex_set_zero(&t.vector);
                    }
                  else
                    {
                      gsl_vector_complex_const_view r = gsl_matrix_complex_const_subrow(&V.matrix, i, 0, i);
                      gsl_matrix_complex_const_view T0 = gsl_matrix_complex_const_submatrix(&Tj.matrix, 0, 0, i, i);

                      size_t k;

                      /* t := V(i:m,0:i)^H v_i, with v_i = [ 1 ; V(i+1:m,i) ] */
                      for (k = 0; k < i; ++k)
                        gsl_vector_complex_set(&t.vector, k,
                                               gsl_complex_conjugate(gsl_vector_complex_get(&r.vector, k)));

                      if (i + 1 < m)
                        {
                          gsl_matrix_complex_const_view V2 =
                            gsl_matrix_complex_const_submatrix(&V.matrix, i + 1, 0, m - i - 1, i);
                          gsl_vector_complex_const_view v2 =
                            gsl_matrix_complex_const_subcolumn(&V.matrix, i, i + 1, m - i - 1);

                          gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_ONE, &V2.matrix, &v2.vector,
                                         GSL_COMPLEX_ONE, &t.vector);
                        }

                      /* t := -tau_i T(0:i,0:i) t */
                      gsl_vector_complex_scale(&t.vector, gsl_complex_negative(ti));
                      gsl_blas_ztrmv(CblasUpper, CblasNoTrans, CblasNonUnit, &T0.matrix, &t.vector);
                    }
                }

              gsl_matrix_complex_set(&Tj.matrix, i, i, ti);
            }
        }

      return GSL_SUCCESS;
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/* check the dimensions of a decomposition (QR, T) */
static int
qr_apply_check (const gsl_matrix_complex * QR, const gsl_matrix_complex * T)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (N == 0)
    {
      GSL_ERROR ("N must be positive", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }

  return GSL_SUCCESS;
}

/*
qr_decomp_r_blocked()
  gsl_linalg_complex_QR_decomp_r() in panels of nb = T->size1 < N columns

Each panel A(j:M-1,j:j+b-1) is factored by the recursive algorithm, giving
T_j in T(0:b-1,j:j+b-1), and Q_j^H is applied to the remaining columns,

  [ C1 ] := Q_j^H [ C1 ] = [ C1 - V1 W ]
  [ C2 ]          [ C2 ]   [ C2 - V2 W ]

with W = T_j^H (V1^H C1 + V2^H C2) stored in the columns of T not yet used
by later panels (V1 unit lower triangular, as in Eq. 3 above)
*/

static int
qr_decomp_r_blocked (gsl_matrix_complex * A, gsl_matrix_complex * T)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nb = T->size1;
  size_t j;

  for (j = 0; j < N; j += nb)
    {
      const size_t b = GSL_MIN (nb, N - j);
      gsl_matrix_complex_view Aj = gsl_matrix_complex_submatrix(A, j, j, M - j, b);
      gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(T, 0, j, b, b);
      int status;

      status = gsl_linalg_complex_QR_decomp_r(&Aj.matrix, &T11.matrix);
      if (status)
        return status;

      if (j + b < N)
        {
          /* M >= N, so M - j - b > 0 */
          const size_t nc = N - j - b;
          gsl_matrix_complex_view V1 = gsl_matrix_complex_submatrix(A, j, j, b, b);
          gsl_matrix_complex_view V2 = gsl_matrix_complex_submatrix(A, j + b, j, M - j - b, b);
          gsl_matrix_complex_view C1 = gsl_matrix_complex_submatrix(A, j, j + b, b, nc);
          gsl_matrix_complex_view C2 = gsl_matrix_complex_submatrix(A, j + b, j + b, M - j - b, nc);
          gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(T, 0, j + b, b, nc);

          gsl_matrix_complex_memcpy(&W.matrix, &C1.matrix);                                           /* W := C1 */
          gsl_blas_ztrmm(CblasLeft, CblasLower, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE,
                         &V1.matrix, &W.matrix);                                                      /* W := V1^H C1 */
          gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &V2.matrix, &C2.matrix,
                         GSL_COMPLEX_ONE, &W.matrix);                                                 /* W := W + V2^H C2 */
          gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE,
                         &T11.matrix, &W.matrix);                                                     /* W := T_j^H W */
          gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &V2.matrix, &W.matrix,
                         GSL_COMPLEX_ONE, &C2.matrix);                                                /* C2 := C2 - V2 W */
          gsl_blas_ztrmm(CblasLeft, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE,
                         &V1.matrix, &W.matrix);                                                      /* W := V1 W */
          gsl_matrix_complex_sub(&C1.matrix, &W.matrix);                                              /* C1 := C1 - V1 W */
        }
    }

  return GSL_SUCCESS;
}

/*
qr_Qvec_panel()
  b := (I - V op(T) V^H) b for one block reflector, V = [ V1 ; V2 ] M-by-N
with V1 unit lower triangular: Q b for op(T) = T (TransT = CblasNoTrans),
Q^H b for op(T) = T^H (CblasConjTrans); work has length N
*/

static void
qr_Qvec_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * V, const gsl_matrix_complex * T,
               gsl_vector_complex * b, gsl_vector_complex * work)
{
  const size_t M = V->size1;
  const size_t N = V->size2;
  gsl_matrix_complex_const_view V1 = gsl_matrix_complex_const_submatrix(V, 0, 0, N, N);
  gsl_vector_complex_view b1 = gsl_vector_complex_subvector(b, 0, N);
  gsl_vector_complex_view b2;

  /* work := V1^H b1 */
  gsl_vector_complex_memcpy(work, &b1.vector);
  gsl_blas_ztrmv(CblasLower, CblasConjTrans, CblasUnit, &V1.matrix, work);

  if (M > N)
    {
      gsl_matrix_complex_const_view V2 = gsl_matrix_complex_const_submatrix(V, N, 0, M - N, N);

      /* work = work + V2^H b2 */
      b2 = gsl_vector_complex_subvector(b, N, M - N);
      gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_ONE, &V2.matrix, &b2.vector, GSL_COMPLEX_ONE, work);
    }

  /* work = op(T) * work */
  gsl_blas_ztrmv(CblasUpper, TransT, CblasNonUnit, T, work);

  if (M > N)
    {
      /* b2 = b2 - V2 * work */
      gsl_matrix_complex_const_view V2 = gsl_matrix_complex_const_submatrix(V, N, 0, M - N, N);
      gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_NEGONE, &V2.matrix, work, GSL_COMPLEX_ONE, &b2.vector);
    }

  /* b1 = b1 - V1 * work */
  gsl_blas_ztrmv(CblasLower, CblasNoTrans, CblasUnit, &V1.matrix, work);
  gsl_vector_complex_sub(&b1.vector, work);
}

/*
qr_Qmat_panel()
  B := (I - V op(T) V^H) B for one block reflector (see qr_Qvec_panel());
B is M-by-K, work is N-by-K
*/

static void
qr_Qmat_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * V, const gsl_matrix_complex * T,
               gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = V->size1;
  const size_t N = V->size2;
  const size_t K = B->size2;
  gsl_matrix_complex_const_view V1 = gsl_matrix_complex_const_submatrix(V, 0, 0, N, N);
  gsl_matrix_complex_view B1 = gsl_matrix_complex_submatrix(B, 0, 0, N, K);
  gsl_matrix_complex_view B2;

  /* work := V1^H B1 */
  gsl_matrix_complex_memcpy(work, &B1.matrix);
  gsl_blas_ztrmm(CblasLeft, CblasLower, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE, &V1.matrix, work);

  if (M > N)
    {
      gsl_matrix_complex_const_view V2 = gsl_matrix_complex_const_submatrix(V, N, 0, M - N, N);

      /* work = work + V2^H B2 */
      B2 = gsl_matrix_complex_submatrix(B, N, 0, M - N, K);
      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &V2.matrix, &B2.matrix, GSL_COMPLEX_ONE, work);
    }

  /* work = op(T) * work */
  gsl_blas_ztrmm(CblasLeft, CblasUpper, TransT, CblasNonUnit, GSL_COMPLEX_ONE, T, work);

  if (M > N)
    {
      /* B2 = B2 - V2 * work */
      gsl_matrix_complex_const_view V2 = gsl_matrix_complex_const_submatrix(V, N, 0, M - N, N);
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &V2.matrix, work, GSL_COMPLEX_ONE, &B2.matrix);
    }

  /* B1 = B1 - V1 * work */
  gsl_blas_ztrmm(CblasLeft, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE, &V1.matrix, work);
  gsl_matrix_complex_sub(&B1.matrix, work);
}

/*
qr_matQ_panel()
  B := B (I - V op(T) V^H) for one block reflector (see qr_Qvec_panel()):
B Q for op(T) = T, B Q^H for op(T) = T^H; B = [ B1 B2 ] is K-by-M, work is
K-by-N
*/

static void
qr_matQ_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * V, const gsl_matrix_complex * T,
               gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = V->size1;
  const size_t N = V->size2;
  const size_t K = B->size1;
  gsl_matrix_complex_const_view V1 = gsl_matrix_complex_const_submatrix(V, 0, 0, N, N);
  gsl_matrix_complex_view B1 = gsl_matrix_complex_submatrix(B, 0, 0, K, N);
  gsl_matrix_complex_view B2;

  /* work := B1 V1 */
  gsl_matrix_complex_memcpy(work, &B1.matrix);
  gsl_blas_ztrmm(CblasRight, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE, &V1.matrix, work);

  if (M > N)
    {
      gsl_matrix_complex_const_view V2 = gsl_matrix_complex_const_submatrix(V, N, 0, M - N, N);

      /* work = work + B2 V2 */
      B2 = gsl_matrix_complex_submatrix(B, 0, N, K, M - N);
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, &B2.matrix, &V2.matrix, GSL_COMPLEX_ONE, work);
    }

  /* work = work * op(T) */
  gsl_blas_ztrmm(CblasRight, CblasUpper, TransT, CblasNonUnit, GSL_COMPLEX_ONE, T, work);

  if (M > N)
    {
      /* B2 = B2 - work * V2^H */
      gsl_matrix_complex_const_view V2 = gsl_matrix_complex_const_submatrix(V, N, 0, M - N, N);
      gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_NEGONE, work, &V2.matrix, GSL_COMPLEX_ONE, &B2.matrix);
    }

  /* B1 = B1 - work * V1^H */
  gsl_blas_ztrmm(CblasRight, CblasLower, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE, &V1.matrix, work);
  gsl_matrix_complex_sub(&B1.matrix, work);
}

/*
qr_full_T()
  Assemble the N-by-N upper triangular T of Q = I - V T V^H from the
panels' T_j of a blocked factorization (nb = T->size1 < N), in the upper
triangle of Tf; the strict lower triangle of Tf is not touched

Notes:
1) Merging the reflector of columns 0:j-1 (T11) with that of the panel
j:j+b-1 (T22) gives T12 = -T11 V1^H V2 T22 (Eq. 13 of the recursive
algorithm), where V2 is zero above row j, so
V1^H V2 = V1(j:j+b-1,:)^H V22 + V1(j+b:M-1,:)^H V32 with V22 unit lower
triangular
*/

static void
qr_full_T (const gsl_matrix_complex * QR, const gsl_matrix_complex * T, gsl_matrix_complex * Tf)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  const size_t nb = T->size1;
  size_t j;

  for (j = 0; j < N; j += nb)
    {
      const size_t b = GSL_MIN (nb, N - j);
      gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, b, b);
      gsl_matrix_complex_view T22 = gsl_matrix_complex_submatrix(Tf, j, j, b, b);

      gsl_matrix_complex_tricpy(CblasUpper, CblasNonUnit, &T22.matrix, &Tj.matrix);

      if (j > 0)
        {
          gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(Tf, 0, 0, j, j);
          gsl_matrix_complex_view T12 = gsl_matrix_complex_submatrix(Tf, 0, j, j, b);
          gsl_matrix_complex_const_view V21 = gsl_matrix_complex_const_submatrix(QR, j, 0, b, j);
          gsl_matrix_complex_const_view V22 = gsl_matrix_complex_const_submatrix(QR, j, j, b, b);

          gsl_matrix_complex_conjtrans_memcpy(&T12.matrix, &V21.matrix);                             /* T12 := V21^H */
          gsl_blas_ztrmm(CblasRight, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE,
                         &V22.matrix, &T12.matrix);                                                  /* T12 := V21^H V22 */

          if (M > j + b)
            {
              gsl_matrix_complex_const_view V31 = gsl_matrix_complex_const_submatrix(QR, j + b, 0, M - j - b, j);
              gsl_matrix_complex_const_view V32 = gsl_matrix_complex_const_submatrix(QR, j + b, j, M - j - b, b);
              gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &V31.matrix, &V32.matrix,
                             GSL_COMPLEX_ONE, &T12.matrix);                                          /* T12 := T12 + V31^H V32 */
            }

          gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE,
                         &T11.matrix, &T12.matrix);                                                  /* T12 := -T11 T12 */
          gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE,
                         &T22.matrix, &T12.matrix);                                                  /* T12 := T12 T22 */
        }
    }
}

/*
unpack_Q1()
  Compute Q_1

Inputs: Q  - on input, contains T in upper triangle and V in lower trapezoid
             on output, contains Q_1
             M-by-N

Return: success/error

Notes:
1)                                                         N
Q1 = [ Q1 Q2 ] [ I_n ] = (I - V T V^H) [ I; 0 ] = [ I - V1 T V1^H ] N
               [  0  ]                            [   - V2 T V1^H ] M - N
*/

static int
unpack_Q1(gsl_matrix_complex * Q)
{
  int status;
  const size_t M = Q->size1;
  const size_t N = Q->size2;
  gsl_matrix_complex_view Q1 = gsl_matrix_complex_submatrix(Q, 0, 0, N, N);
  gsl_vector_complex_view diag = gsl_matrix_complex_diagonal(&Q1.matrix);

  /* Q1 := T V1^H */
  status = aux_ULH(&Q1.matrix, &Q1.matrix);
  if (status)
    return status;

  if (M > N)
    {
      /* compute Q2 := - V2 T V1^H */
      gsl_matrix_complex_view V2 = gsl_matrix_complex_submatrix(Q, N, 0, M - N, N);
      gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE, &Q1.matrix, &V2.matrix);
    }

  /* Q1 := - V1 T V1^H */
  status = aux_mLU(&Q1.matrix);
  if (status)
    return status;

  /* Q1 := I - V1 T V1^H */
  gsl_vector_complex_add_constant(&diag.vector, GSL_COMPLEX_ONE);

  return GSL_SUCCESS;
}

/*
unpack_Q2()
  Compute Q_2

Inputs: QR - [R; V] from QR_decomp_r, M-by-N
        T  - upper triangular T factor, N-by-N
        Q  - (output) Q_2 factor, M-by-(M-N)

Return: success/error

Notes:                         N   M-N
1) Since Q = I - V T V^H = M [ Q1  Q2  ], we have

           M-N
Q2 = Q [    0    ] N
       [ I_{M-N} ] M-N

So, Q2 = Q [ 0; I ] = (I - V T V^H) [ 0; I ] = [   - V1 T V2^H ]
                                               [ I - V2 T V2^H ]
*/

static int
unpack_Q2(const gsl_matrix_complex * QR, const gsl_matrix_complex * T, gsl_matrix_complex * Q)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M <= N)
    {
      GSL_ERROR ("M must be > N", GSL_EBADLEN);
    }
  else if (T->size1 != N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be N-by-N", GSL_EBADLEN);
    }
  else if (Q->size1 != M || Q->size2 != (M - N))
    {
      GSL_ERROR ("Q matrix must be M-by-(M-N)", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_complex_const_view V1 = gsl_matrix_complex_const_submatrix(QR, 0, 0, N, N);
      gsl_matrix_complex_const_view V2 = gsl_matrix_complex_const_submatrix(QR, N, 0, M - N, N);
      gsl_matrix_complex_view Q1 = gsl_matrix_complex_submatrix(Q, 0, 0, N, M - N);
      gsl_matrix_complex_view Q2 = gsl_matrix_complex_submatrix(Q, N, 0, M - N, M - N);
      gsl_vector_complex_view diag = gsl_matrix_complex_diagonal(&Q2.matrix);

      /* Q1 := V2^H */
      gsl_matrix_complex_conjtrans_memcpy(&Q1.matrix, &V2.matrix);

      /* Q1 := - T V2^H */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE, T, &Q1.matrix);

      /* Q2 := - V2 T V2^H */
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, &V2.matrix, &Q1.matrix, GSL_COMPLEX_ZERO, &Q2.matrix);

      /* Q2 := I - V2 T V2^H */
      gsl_vector_complex_add_constant(&diag.vector, GSL_COMPLEX_ONE);

      /* Q1 := - V1 T V2^H */
      gsl_blas_ztrmm(CblasLeft, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE, &V1.matrix, &Q1.matrix);

      return GSL_SUCCESS;
    }
}

/* U := U L^H for triangular matrices L and U; L is unit lower triangular */
static int
aux_ULH(const gsl_matrix_complex * L, gsl_matrix_complex * U)
{
  const size_t N = L->size1;

  if (N != L->size2)
    {
      GSL_ERROR ("L matrix must be square", GSL_ENOTSQR);
    }
  else if (U->size1 != N || U->size2 != N)
    {
      GSL_ERROR ("U matrix must be same size as L", GSL_EBADLEN);
    }
  else if (N == 1)
    {
      /* nothing to do */
      return GSL_SUCCESS;
    }
  else
    {
      int status;
      const size_t N1 = N / 2;
      const size_t N2 = N - N1;

      gsl_matrix_complex_const_view L11 = gsl_matrix_complex_const_submatrix(L, 0, 0, N1, N1);
      gsl_matrix_complex_const_view L21 = gsl_matrix_complex_const_submatrix(L, N1, 0, N2, N1);
      gsl_matrix_complex_const_view L22 = gsl_matrix_complex_const_submatrix(L, N1, N1, N2, N2);

      gsl_matrix_complex_view U11 = gsl_matrix_complex_submatrix(U, 0, 0, N1, N1);
      gsl_matrix_complex_view U12 = gsl_matrix_complex_submatrix(U, 0, N1, N1, N2);
      gsl_matrix_complex_view U22 = gsl_matrix_complex_submatrix(U, N1, N1, N2, N2);

      /* U12 = U12 * L22^H */
      gsl_blas_ztrmm(CblasRight, CblasLower, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE, &L22.matrix, &U12.matrix);

      /* U12 = U12 + U11 * L21^H */
      status = aux_ApUBH(&U11.matrix, &L21.matrix, &U12.matrix);
      if (status)
        return status;

      status = aux_ULH(&L11.matrix, &U11.matrix);
      if (status)
        return status;

      status = aux_ULH(&L22.matrix, &U22.matrix);
      if (status)
        return status;

      return GSL_SUCCESS;
    }
}

/* store -L*U in A */
static int
aux_mLU(gsl_matrix_complex * A)
{
  const size_t N = A->size1;

  if (N != A->size2)
    {
      GSL_ERROR ("matrix must be square", GSL_ENOTSQR);
    }
  else if (N == 1)
    {
      gsl_complex *A00 = gsl_matrix_complex_ptr(A, 0, 0);
      GSL_REAL(*A00) = -GSL_REAL(*A00);
      GSL_IMAG(*A00) = -GSL_IMAG(*A00);
      return GSL_SUCCESS;
    }
  else
    {
      int status;
      const size_t N1 = N / 2;
      const size_t N2 = N - N1;

      gsl_matrix_complex_view A11 = gsl_matrix_complex_submatrix(A, 0, 0, N1, N1);
      gsl_matrix_complex_view A12 = gsl_matrix_complex_submatrix(A, 0, N1, N1, N2);
      gsl_matrix_complex_view A21 = gsl_matrix_complex_submatrix(A, N1, 0, N2, N1);
      gsl_matrix_complex_view A22 = gsl_matrix_complex_submatrix(A, N1, N1, N2, N2);

      /* A22 = - L22 U22 */
      status = aux_mLU(&A22.matrix);
      if (status)
        return status;

      /* A22 = A22 - L21 U12 */
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &A21.matrix, &A12.matrix, GSL_COMPLEX_ONE, &A22.matrix);

      /* A12 - -L11 U12 */
      gsl_blas_ztrmm(CblasLeft, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_NEGONE, &A11.matrix, &A12.matrix);

      /* A21 = -L21 U11 */
      gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE, &A11.matrix, &A21.matrix);

      /* A11 = - L11 U11 */
      status = aux_mLU(&A11.matrix);
      if (status)
        return status;

      return GSL_SUCCESS;
    }
}

/* A := A + U B^H where U is upper triangular */
static int
aux_ApUBH(const gsl_matrix_complex * U, const gsl_matrix_complex * B, gsl_matrix_complex * A)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (U->size1 != M || U->size2 != M)
    {
      GSL_ERROR ("U matrix has wrong dimensions", GSL_EBADLEN);
    }
  else if (B->size1 != N || B->size2 != M)
    {
      GSL_ERROR ("B matrix has wrong dimensions", GSL_EBADLEN);
    }
  else if (M == 1 && N == 1)
    {
      gsl_complex *aptr = gsl_matrix_complex_ptr(A, 0, 0);
      const gsl_complex U00 = gsl_matrix_complex_get(U, 0, 0);
      const gsl_complex B00_conj = gsl_complex_conjugate(gsl_matrix_complex_get(B, 0, 0));
      const gsl_complex prod = gsl_complex_mul(U00, B00_conj);
      GSL_REAL(*aptr) += GSL_REAL(prod);
      GSL_IMAG(*aptr) += GSL_IMAG(prod);
      return GSL_SUCCESS;
    }
  else if (M == 1)
    {
      gsl_complex U00 = gsl_matrix_complex_get(U, 0, 0);
      size_t i;

      for (i = 0; i < N; ++i)
        {
          gsl_complex * ai = gsl_matrix_complex_ptr(A, 0, i);
          gsl_complex bi = gsl_matrix_complex_get(B, i, 0);
          gsl_complex prod = gsl_complex_mul(U00, gsl_complex_conjugate(bi));
          GSL_REAL(*ai) += GSL_REAL(prod);
          GSL_IMAG(*ai) += GSL_IMAG(prod);
        }

      return GSL_SUCCESS;
    }
  else if (N == 1)
    {
      /*
       * partition:
       *
       *         M1  M2
       * B = 1 [ B11 B12 ]
       *
       *       1        M1  M2       1
       * M1 [ A11 ] + [ U11 U12 ] [ B11^H ] M1
       * M2 [ A21 ]   [  0  U22 ] [ B12^H ] M2
       */
      int status;
      const size_t M1 = M / 2;
      const size_t M2 = M - M1;

      gsl_matrix_complex_view A11 = gsl_matrix_complex_submatrix(A, 0, 0, M1, 1);
      gsl_matrix_complex_view A21 = gsl_matrix_complex_submatrix(A, M1, 0, M2, 1);

      gsl_matrix_complex_const_view U11 = gsl_matrix_complex_const_submatrix(U, 0, 0, M1, M1);
      gsl_matrix_complex_const_view U12 = gsl_matrix_complex_const_submatrix(U, 0, M1, M1, M2);
      gsl_matrix_complex_const_view U22 = gsl_matrix_complex_const_submatrix(U, M1, M1, M2, M2);

      gsl_matrix_complex_const_view B11 = gsl_matrix_complex_const_submatrix(B, 0, 0, 1, M1);
      gsl_matrix_complex_const_view B12 = gsl_matrix_complex_const_submatrix(B, 0, M1, 1, M2);

      /* A11 += U12 * B12^H */
      gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, &U12.matrix, &B12.matrix, GSL_COMPLEX_ONE, &A11.matrix);

      /* A11 := A11 + U11 B11^H */
      status = aux_ApUBH(&U11.matrix, &B11.matrix, &A11.matrix);
      if (status)
        return status;

      /* A21 := A21 + U22 B12^H */
      status = aux_ApUBH(&U22.matrix, &B12.matrix, &A21.matrix);
      if (status)
        return status;

      return GSL_SUCCESS;
    }
  else
    {
      int status;
      const size_t M1 = M / 2;
      const size_t M2 = M - M1;
      const size_t N1 = N / 2;
      const size_t N2 = N - N1;

      gsl_matrix_complex_view A11 = gsl_matrix_complex_submatrix(A, 0, 0, M1, N1);
      gsl_matrix_complex_view A12 = gsl_matrix_complex_submatrix(A, 0, N1, M1, N2);
      gsl_matrix_complex_view A21 = gsl_matrix_complex_submatrix(A, M1, 0, M2, N1);
      gsl_matrix_complex_view A22 = gsl_matrix_complex_submatrix(A, M1, N1, M2, N2);

      gsl_matrix_complex_const_view U11 = gsl_matrix_complex_const_submatrix(U, 0, 0, M1, M1);
      gsl_matrix_complex_const_view U12 = gsl_matrix_complex_const_submatrix(U, 0, M1, M1, M2);
      gsl_matrix_complex_const_view U22 = gsl_matrix_complex_const_submatrix(U, M1, M1, M2, M2);

      gsl_matrix_complex_const_view B11 = gsl_matrix_complex_const_submatrix(B, 0, 0, N1, M1);
      gsl_matrix_complex_const_view B12 = gsl_matrix_complex_const_submatrix(B, 0, M1, N1, M2);
      gsl_matrix_complex_const_view B21 = gsl_matrix_complex_const_submatrix(B, N1, 0, N2, M1);
      gsl_matrix_complex_const_view B22 = gsl_matrix_complex_const_submatrix(B, N1, M1, N2, M2);

      /* A11 := A11 + U11 B11^H */
      status = aux_ApUBH(&U11.matrix, &B11.matrix, &A11.matrix);
      if (status)
        return status;

      /* A11 := A11 + U12 B12^H */
      gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, &U12.matrix, &B12.matrix, GSL_COMPLEX_ONE, &A11.matrix);

      /* A12 := A12 + U11 B21^H */
      status = aux_ApUBH(&U11.matrix, &B21.matrix, &A12.matrix);
      if (status)
        return status;

      /* A12 := A12 + U12 B22^H */
      gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, &U12.matrix, &B22.matrix, GSL_COMPLEX_ONE, &A12.matrix);

      /* A21 := A21 + U22 B12^H */
      status = aux_ApUBH(&U22.matrix, &B12.matrix, &A21.matrix);
      if (status)
        return status;

      /* A22 := A22 + U22 B22^H */
      status = aux_ApUBH(&U22.matrix, &B22.matrix, &A22.matrix);
      if (status)
        return status;

      return GSL_SUCCESS;
    }
}
