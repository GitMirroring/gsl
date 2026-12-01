/* linalg/rlqc.c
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

#include <config.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>

/*
 * Recursive and blocked LQ decomposition with Level 3 BLAS: the algorithm of
 *
 * Elmroth, E. and Gustavson, F.G., 2000. Applying recursion to serial and parallel
 *   QR factorization leads to better performance. IBM Journal of Research and Development,
 *   44(4), pp.605-624.
 *
 * (see rqrc.c) applied to the rows of an M-by-N matrix A, M <= N:
 *
 *   A = [ L 0 ] Q
 *
 * with L M-by-M lower triangular and Q N-by-N unitary. On output the lower
 * triangle of A contains L, and the rows of A above the diagonal are the
 * Householder vectors: with the M-by-N unit upper trapezoidal matrix
 *
 *   Y = [ Y1 Y2 ],   Y1 M-by-M unit upper triangular
 *
 * and the M-by-M upper triangular matrix T of the block reflector,
 *
 *   Q^H = I - Y^H T Y,   Q = I - Y^H T^H Y
 *
 * (Q^H is the unitary factor of the QR decomposition of A^H, and
 * diag(T) = tau). As for gsl_linalg_complex_QR_decomp_r(), T may also be nb-by-M
 * with nb < M: the rows are then factored in panels of nb, T(0:b-1,j:j+b-1)
 * is the triangular factor T_j of the panel of rows j:j+b-1, and
 * Q^H = Q_1^H Q_2^H ... with Q_j^H = I - Y_j^H T_j Y_j.
 */

static int lq_check (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T);
static int lq_decomp_r_blocked (gsl_matrix_complex * A, gsl_matrix_complex * T);
static void lq_vec_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * Y, const gsl_matrix_complex * T,
                          gsl_vector_complex * b, gsl_vector_complex * work);
static void lq_left_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * Y, const gsl_matrix_complex * T,
                           gsl_matrix_complex * B, gsl_matrix_complex * work);
static void lq_right_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * Y, const gsl_matrix_complex * T,
                            gsl_matrix_complex * B, gsl_matrix_complex * work);

/*
gsl_linalg_complex_LQ_decomp_r()
  LQ decomposition using the Level 3 BLAS recursive algorithm

Inputs: A - matrix to be factored, M-by-N with M <= N
        T - nb-by-M, 1 <= nb <= M: with nb = M, the M-by-M upper
            triangular factor of the block reflector; with nb < M, the
            triangular factors of the panels of nb rows

Return: success/error

Notes:
1) on output, the lower triangle of A contains L; the elements above the
diagonal are the rows of Y. Q^H = I - Y^H T Y, and diag(T) = tau
*/

int
gsl_linalg_complex_LQ_decomp_r (gsl_matrix_complex * A, gsl_matrix_complex * T)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  int status = lq_check(A, T);

  if (status)
    {
      return status;
    }
  else if (T->size1 < M)
    {
      return lq_decomp_r_blocked (A, T);
    }
  else if (M == 1)
    {
      /* base case, compute Householder transform for single row matrix */
      gsl_complex * T00 = gsl_matrix_complex_ptr(T, 0, 0);
      gsl_vector_complex_view v = gsl_matrix_complex_row(A, 0);
      size_t i;

      /* the reflector of the QR decomposition of the column vector A^H; Y = V^H */
      for (i = 0; i < N; ++i)
        gsl_vector_complex_set(&v.vector, i, gsl_complex_conjugate(gsl_vector_complex_get(&v.vector, i)));

      *T00 = gsl_linalg_complex_householder_transform(&v.vector);

      for (i = 0; i < N; ++i)
        gsl_vector_complex_set(&v.vector, i, gsl_complex_conjugate(gsl_vector_complex_get(&v.vector, i)));

      return GSL_SUCCESS;
    }
  else
    {
      /*
       * partition matrices:
       *
       *       M1  N-M1            M1  M2
       * M1 [ A11 A12 ] and  M1 [ T11 T12 ]
       * M2 [ A21 A22 ]      M2 [  0  T22 ]
       */
      const size_t M1 = M / 2;
      const size_t M2 = M - M1;
      const size_t N2 = N - M1;

      gsl_matrix_complex_view A1 = gsl_matrix_complex_submatrix(A, 0, 0, M1, N);
      gsl_matrix_complex_view A2 = gsl_matrix_complex_submatrix(A, M1, 0, M2, N);
      gsl_matrix_complex_view A22 = gsl_matrix_complex_submatrix(A, M1, M1, M2, N2);

      gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(T, 0, 0, M1, M1);
      gsl_matrix_complex_view T12 = gsl_matrix_complex_submatrix(T, 0, M1, M1, M2);
      gsl_matrix_complex_view T22 = gsl_matrix_complex_submatrix(T, M1, M1, M2, M2);

      /* recursively factor [ A11 A12 ] = [ L11 0 ] Q1, Q1^H = I - Y1^H T11 Y1, Y1 = [ Y11 Y12 ] */
      status = gsl_linalg_complex_LQ_decomp_r(&A1.matrix, &T11.matrix);
      if (status)
        return status;

      /* [ A21 A22 ] := [ A21 A22 ] Q1^H, using T12 as temporary storage */
      lq_right_panel(CblasNoTrans, &A1.matrix, &T11.matrix, &A2.matrix, &T12.matrix);

      /* recursively factor A22 = [ L22 0 ] Q2, Q2^H = I - Y2^H T22 Y2 */
      status = gsl_linalg_complex_LQ_decomp_r(&A22.matrix, &T22.matrix);
      if (status)
        return status;

      /* T12 := -T11 * (Y12 Y2^H) * T22, with Y2 = [ Y2a Y2b ], Y2a unit upper triangular */
      {
        gsl_matrix_complex_const_view Y12a = gsl_matrix_complex_const_submatrix(A, 0, M1, M1, M2);
        gsl_matrix_complex_const_view Y2a = gsl_matrix_complex_const_submatrix(A, M1, M1, M2, M2);

        /* T12 := Y12a * Y2a^H */
        gsl_matrix_complex_memcpy(&T12.matrix, &Y12a.matrix);
        gsl_blas_ztrmm(CblasRight, CblasUpper, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE,
                       &Y2a.matrix, &T12.matrix);

        if (N2 > M2)
          {
            gsl_matrix_complex_const_view Y12b = gsl_matrix_complex_const_submatrix(A, 0, M1 + M2, M1, N2 - M2);
            gsl_matrix_complex_const_view Y2b = gsl_matrix_complex_const_submatrix(A, M1, M1 + M2, M2, N2 - M2);

            /* T12 := T12 + Y12b * Y2b^H */
            gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, &Y12b.matrix, &Y2b.matrix,
                           GSL_COMPLEX_ONE, &T12.matrix);
          }

        /* T12 := -T11 * T12 * T22 */
        gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE,
                       &T11.matrix, &T12.matrix);
        gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE,
                       &T22.matrix, &T12.matrix);
      }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_LQ_lssolve_r()
  Find the minimum norm solution of the underdetermined system

  A x = b

for M <= N, using the LQ decomposition A = [ L 0 ] Q

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_complex_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        b    - right hand side, length M
        x    - (output) solution, length N
        work - workspace, length M

Notes:
1) x = Q^H [ L^{-1} b ; 0 ]; L must be nonsingular (A of full row rank)
*/

int
gsl_linalg_complex_LQ_lssolve_r (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T,
                                 const gsl_vector_complex * b, gsl_vector_complex * x,
                                 gsl_vector_complex * work)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;
  int status = lq_check(LQ, T);

  if (status)
    {
      return status;
    }
  else if (b->size != M)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (x->size != N)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (work->size != M)
    {
      GSL_ERROR ("workspace must be length M", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_complex_const_view L = gsl_matrix_complex_const_submatrix(LQ, 0, 0, M, M);
      gsl_vector_complex_view x1 = gsl_vector_complex_subvector(x, 0, M);

      /* x = [ L^{-1} b ; 0 ] */
      gsl_vector_complex_set_zero(x);
      gsl_vector_complex_memcpy(&x1.vector, b);
      gsl_blas_ztrsv(CblasLower, CblasNoTrans, CblasNonUnit, &L.matrix, &x1.vector);

      /* x := Q^H x */
      return gsl_linalg_complex_LQ_QHvec_r(LQ, T, x, work);
    }
}

/*
gsl_linalg_complex_LQ_unpack_r()
  Unpack matrices Q and L

Inputs: LQ - packed LQ format, M-by-N
        T  - block reflector matrix, nb-by-M
        Q  - (output) Q matrix, N-by-N
        L  - (output) L matrix, M-by-M lower triangular

Return: success/error

Notes:
1) Q^H = H_1 H_2 ... H_M with H_i = I - tau_i v_i v_i^H, where the i-th
row of Y is v_i^H and tau_i is the i-th diagonal element of its panel's T.
The complex conjugate of Q^H, the product of the I - conj(tau_i) y_i y_i^H
with y_i = conj(v_i), is accumulated in Q, which is then transposed
*/

int
gsl_linalg_complex_LQ_unpack_r (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T,
                                gsl_matrix_complex * Q, gsl_matrix_complex * L)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;
  int status = lq_check(LQ, T);

  if (status)
    {
      return status;
    }
  else if (Q->size1 != N || Q->size2 != N)
    {
      GSL_ERROR ("Q matrix must be N-by-N", GSL_EBADLEN);
    }
  else if (L->size1 != M || L->size2 != M)
    {
      GSL_ERROR ("L matrix must be M-by-M", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      gsl_matrix_complex_const_view L1 = gsl_matrix_complex_const_submatrix(LQ, 0, 0, M, M);
      size_t i;

      gsl_matrix_complex_set_identity(Q);

      /*
       * Q(i:N-1,i:N-1) := (I - ct y y^H) Q(i:N-1,i:N-1), ct = conj(tau_i),
       * y = [ 1 ; y1 ]: column i and row i of Q(i:,i:) are still those of
       * the identity, so with w = Q(i+1:,i+1:)^H y1, computed in the zero
       * part Q(i+1:N-1,i) of column i,
       *
       *   Q(i,i+1:)   = -ct w^H
       *   Q(i+1:,i+1:) -= ct y1 w^H
       *   Q(i:,i)     = [ 1 - ct ; -ct y1 ]
       */
      for (i = M; i-- > 0; )
        {
          const gsl_complex ti = gsl_complex_conjugate(gsl_matrix_complex_get(T, i % nb, i));
          const gsl_complex mti = gsl_complex_negative(ti);
          const size_t n = N - i - 1;

          if (n > 0)
            {
              gsl_vector_complex_const_view y1 = gsl_matrix_complex_const_subrow(LQ, i, i + 1, n);
              gsl_vector_complex_view w = gsl_matrix_complex_subcolumn(Q, i, i + 1, n);
              gsl_vector_complex_view qi = gsl_matrix_complex_subrow(Q, i, i + 1, n);
              gsl_matrix_complex_view Q22 = gsl_matrix_complex_submatrix(Q, i + 1, i + 1, n, n);
              size_t j;

              gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_ONE, &Q22.matrix, &y1.vector, GSL_COMPLEX_ZERO, &w.vector);
              gsl_blas_zgerc(mti, &y1.vector, &w.vector, &Q22.matrix);

              for (j = 0; j < n; ++j)
                {
                  const gsl_complex wj = gsl_vector_complex_get(&w.vector, j);
                  gsl_vector_complex_set(&qi.vector, j, gsl_complex_mul(mti, gsl_complex_conjugate(wj)));
                  gsl_vector_complex_set(&w.vector, j, gsl_complex_mul(mti, gsl_vector_complex_get(&y1.vector, j)));
                }
            }

          gsl_matrix_complex_set(Q, i, i, gsl_complex_sub(GSL_COMPLEX_ONE, ti));
        }

      gsl_matrix_complex_transpose(Q);

      gsl_matrix_complex_set_zero(L);
      gsl_matrix_complex_tricpy(CblasLower, CblasNonUnit, L, &L1.matrix);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_LQ_QHvec_r()
  Apply N-by-N Q^H to the vector b of length N

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_complex_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        b    - vector replaced by Q^H b on output, length N
        work - workspace, length M

Notes:
1) Q^H b = (I - Y^H T Y) b = b - Y^H w, w = T Y b

2) With nb < M, Q^H = Q_1^H ... Q_k^H is applied one panel at a time, the
last panel first
*/

int
gsl_linalg_complex_LQ_QHvec_r (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T,
                               gsl_vector_complex * b, gsl_vector_complex * work)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;
  int status = lq_check(LQ, T);

  if (status)
    {
      return status;
    }
  else if (b->size != N)
    {
      GSL_ERROR ("b vector must have length N", GSL_EBADLEN);
    }
  else if (work->size != M)
    {
      GSL_ERROR ("workspace must be length M", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j = ((M - 1) / nb) * nb; /* first row of the last panel */

      for (;;)
        {
          const size_t p = GSL_MIN (nb, M - j);
          gsl_matrix_complex_const_view Yj = gsl_matrix_complex_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_vector_complex_view bj = gsl_vector_complex_subvector(b, j, N - j);
          gsl_vector_complex_view w = gsl_vector_complex_subvector(work, 0, p);

          lq_vec_panel(CblasNoTrans, &Yj.matrix, &Tj.matrix, &bj.vector, &w.vector);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_LQ_Qvec_r()
  Apply N-by-N Q to the vector b of length N

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_complex_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        b    - vector replaced by Q b on output, length N
        work - workspace, length M

Notes:
1) Q b = (I - Y^H T^H Y) b = b - Y^H w, w = T^H Y b

2) With nb < M, Q = Q_k ... Q_1 is applied one panel at a time, the first
panel first
*/

int
gsl_linalg_complex_LQ_Qvec_r (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T,
                              gsl_vector_complex * b, gsl_vector_complex * work)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;
  int status = lq_check(LQ, T);

  if (status)
    {
      return status;
    }
  else if (b->size != N)
    {
      GSL_ERROR ("b vector must have length N", GSL_EBADLEN);
    }
  else if (work->size != M)
    {
      GSL_ERROR ("workspace must be length M", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j;

      for (j = 0; j < M; j += nb)
        {
          const size_t p = GSL_MIN (nb, M - j);
          gsl_matrix_complex_const_view Yj = gsl_matrix_complex_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_vector_complex_view bj = gsl_vector_complex_subvector(b, j, N - j);
          gsl_vector_complex_view w = gsl_vector_complex_subvector(work, 0, p);

          lq_vec_panel(CblasConjTrans, &Yj.matrix, &Tj.matrix, &bj.vector, &w.vector);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_LQ_QHmat_r()
  Apply N-by-N Q^H to the N-by-K matrix B

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_complex_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        B    - N-by-K matrix replaced by Q^H B on output
        work - M-by-K workspace

Notes:
1) Q^H B = (I - Y^H T Y) B = B - Y^H W, W = T Y B, with Level 3 BLAS

2) With nb < M, Q^H = Q_1^H ... Q_k^H is applied one panel at a time, the
last panel first
*/

int
gsl_linalg_complex_LQ_QHmat_r (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T,
                               gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;
  const size_t K = B->size2;
  int status = lq_check(LQ, T);

  if (status)
    {
      return status;
    }
  else if (B->size1 != N)
    {
      GSL_ERROR ("B matrix must have N rows", GSL_EBADLEN);
    }
  else if (work->size1 != M || work->size2 != K)
    {
      GSL_ERROR ("workspace must be M-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j = ((M - 1) / nb) * nb; /* first row of the last panel */

      for (;;)
        {
          const size_t p = GSL_MIN (nb, M - j);
          gsl_matrix_complex_const_view Yj = gsl_matrix_complex_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, j, 0, N - j, K);
          gsl_matrix_complex_view w = gsl_matrix_complex_submatrix(work, 0, 0, p, K);

          lq_left_panel(CblasNoTrans, &Yj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_LQ_Qmat_r()
  Apply N-by-N Q to the N-by-K matrix B

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_complex_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        B    - N-by-K matrix replaced by Q B on output
        work - M-by-K workspace

Notes:
1) Q B = (I - Y^H T^H Y) B = B - Y^H W, W = T^H Y B, with Level 3 BLAS

2) With nb < M, Q = Q_k ... Q_1 is applied one panel at a time, the first
panel first
*/

int
gsl_linalg_complex_LQ_Qmat_r (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T,
                              gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;
  const size_t K = B->size2;
  int status = lq_check(LQ, T);

  if (status)
    {
      return status;
    }
  else if (B->size1 != N)
    {
      GSL_ERROR ("B matrix must have N rows", GSL_EBADLEN);
    }
  else if (work->size1 != M || work->size2 != K)
    {
      GSL_ERROR ("workspace must be M-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j;

      for (j = 0; j < M; j += nb)
        {
          const size_t p = GSL_MIN (nb, M - j);
          gsl_matrix_complex_const_view Yj = gsl_matrix_complex_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, j, 0, N - j, K);
          gsl_matrix_complex_view w = gsl_matrix_complex_submatrix(work, 0, 0, p, K);

          lq_left_panel(CblasConjTrans, &Yj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_LQ_matQ_r()
  Apply N-by-N Q to the K-by-N matrix B from the right

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_complex_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        B    - K-by-N matrix replaced by B Q on output
        work - M-by-K workspace

Notes:
1) B Q = B (I - Y^H T^H Y) = B - W Y, W = B Y^H T^H, with Level 3 BLAS

2) With nb < M, Q = Q_k ... Q_1 is applied one panel at a time, the last
panel first
*/

int
gsl_linalg_complex_LQ_matQ_r (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T,
                              gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;
  const size_t K = B->size1;
  int status = lq_check(LQ, T);

  if (status)
    {
      return status;
    }
  else if (B->size2 != N)
    {
      GSL_ERROR ("B matrix must have N columns", GSL_EBADLEN);
    }
  else if (work->size1 != M || work->size2 != K)
    {
      GSL_ERROR ("workspace must be M-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j = ((M - 1) / nb) * nb; /* first row of the last panel */

      for (;;)
        {
          const size_t p = GSL_MIN (nb, M - j);
          gsl_matrix_complex_const_view Yj = gsl_matrix_complex_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, 0, j, K, N - j);
          gsl_matrix_complex_view w = gsl_matrix_complex_submatrix(work, 0, 0, p, K);

          lq_right_panel(CblasConjTrans, &Yj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_LQ_matQH_r()
  Apply N-by-N Q^H to the K-by-N matrix B from the right

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_complex_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        B    - K-by-N matrix replaced by B Q^H on output
        work - M-by-K workspace

Notes:
1) B Q^H = B (I - Y^H T Y) = B - W Y, W = B Y^H T, with Level 3 BLAS

2) With nb < M, Q^H = Q_1^H ... Q_k^H is applied one panel at a time, the
first panel first
*/

int
gsl_linalg_complex_LQ_matQH_r (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T,
                               gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;
  const size_t K = B->size1;
  int status = lq_check(LQ, T);

  if (status)
    {
      return status;
    }
  else if (B->size2 != N)
    {
      GSL_ERROR ("B matrix must have N columns", GSL_EBADLEN);
    }
  else if (work->size1 != M || work->size2 != K)
    {
      GSL_ERROR ("workspace must be M-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j;

      for (j = 0; j < M; j += nb)
        {
          const size_t p = GSL_MIN (nb, M - j);
          gsl_matrix_complex_const_view Yj = gsl_matrix_complex_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_complex_const_view Tj = gsl_matrix_complex_const_submatrix(T, 0, j, p, p);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, 0, j, K, N - j);
          gsl_matrix_complex_view w = gsl_matrix_complex_submatrix(work, 0, 0, p, K);

          lq_right_panel(CblasNoTrans, &Yj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_LQ_T()
  Compute the block reflector matrix T of an LQ decomposition given by its
Householder vectors and scalars, in the convention of
gsl_linalg_complex_LQ_decomp_r(): Q^H = H_0 H_1 ... H_{M-1} with
H_i = I - tau_i y_i^H y_i, where y_i is the i-th row of Y

Inputs: LQ  - M-by-N matrix, M <= N, with the rows of Y above the diagonal
        tau - Householder scalars, length M
        T   - (output) block reflector matrix, nb-by-M with 1 <= nb <= M:
              the triangular factors T_j of the panels of nb rows, in
              T(0:b-1,j:j+b-1) (with nb = M, the M-by-M upper triangular T
              of Q^H = I - Y^H T Y)

Return: success/error

Notes:
1) For a panel of b rows,

  T(i,i) = tau_i,   T(0:i-1,i) = -tau_i T(0:i-1,0:i-1) Y(0:i-1,:) y_i^H
*/

int
gsl_linalg_complex_LQ_T (const gsl_matrix_complex * LQ, const gsl_vector_complex * tau,
                         gsl_matrix_complex * T)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;

  if (M > N)
    {
      GSL_ERROR ("M must be <= N", GSL_EBADLEN);
    }
  else if (tau->size != M)
    {
      GSL_ERROR ("size of tau must be M", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > M || T->size2 != M)
    {
      GSL_ERROR ("T matrix must be nb-by-M with 1 <= nb <= M", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      size_t j, i, k;

      for (j = 0; j < M; j += nb)
        {
          const size_t b = GSL_MIN (nb, M - j);
          const size_t n = N - j;                  /* columns of the panel */
          gsl_matrix_complex_const_view Y = gsl_matrix_complex_const_submatrix(LQ, j, j, b, n);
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
                      gsl_matrix_complex_const_view T0 = gsl_matrix_complex_const_submatrix(&Tj.matrix, 0, 0, i, i);

                      /* t(k) := Y(k,i:n) y_i^H, with y_i = [ 1 , Y(i,i+1:n) ] */
                      for (k = 0; k < i; ++k)
                        {
                          gsl_complex tk = gsl_matrix_complex_get(&Y.matrix, k, i);

                          if (i + 1 < n)
                            {
                              gsl_vector_complex_const_view yk = gsl_matrix_complex_const_subrow(&Y.matrix, k, i + 1, n - i - 1);
                              gsl_vector_complex_const_view yi = gsl_matrix_complex_const_subrow(&Y.matrix, i, i + 1, n - i - 1);
                              gsl_complex dot;

                              /* sum_c conj(y_i(c)) y_k(c) */
                              gsl_blas_zdotc(&yi.vector, &yk.vector, &dot);
                              tk = gsl_complex_add(tk, dot);
                            }

                          gsl_vector_complex_set(&t.vector, k, tk);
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

/* check the dimensions of a decomposition (LQ, T) */
static int
lq_check (const gsl_matrix_complex * LQ, const gsl_matrix_complex * T)
{
  const size_t M = LQ->size1;
  const size_t N = LQ->size2;

  if (M > N)
    {
      GSL_ERROR ("M must be <= N", GSL_EBADLEN);
    }
  else if (M == 0)
    {
      GSL_ERROR ("M must be positive", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > M || T->size2 != M)
    {
      GSL_ERROR ("T matrix must be nb-by-M with 1 <= nb <= M", GSL_EBADLEN);
    }

  return GSL_SUCCESS;
}

/*
lq_decomp_r_blocked()
  gsl_linalg_complex_LQ_decomp_r() in panels of nb = T->size1 < M rows

Each panel A(j:j+b-1,j:N-1) is factored by the recursive algorithm, giving
T_j in T(0:b-1,j:j+b-1), and Q_j^H is applied from the right to the
remaining rows, C := C Q_j^H, with the workspace in the columns of T not
yet used by later panels
*/

static int
lq_decomp_r_blocked (gsl_matrix_complex * A, gsl_matrix_complex * T)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nb = T->size1;
  size_t j;

  for (j = 0; j < M; j += nb)
    {
      const size_t b = GSL_MIN (nb, M - j);
      gsl_matrix_complex_view Aj = gsl_matrix_complex_submatrix(A, j, j, b, N - j);
      gsl_matrix_complex_view Tj = gsl_matrix_complex_submatrix(T, 0, j, b, b);
      int status;

      status = gsl_linalg_complex_LQ_decomp_r(&Aj.matrix, &Tj.matrix);
      if (status)
        return status;

      if (j + b < M)
        {
          const size_t nr = M - j - b;
          gsl_matrix_complex_view C = gsl_matrix_complex_submatrix(A, j + b, j, nr, N - j);
          gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(T, 0, j + b, b, nr);

          lq_right_panel(CblasNoTrans, &Aj.matrix, &Tj.matrix, &C.matrix, &W.matrix);
        }
    }

  return GSL_SUCCESS;
}

/*
lq_vec_panel()
  b := (I - Y^H op(T) Y) b for one block reflector, Y = [ Y1 Y2 ] M-by-N
with Y1 unit upper triangular (the elements of Y on and below the diagonal
are not referenced): Q^H b for op(T) = T (TransT = CblasNoTrans), Q b for
op(T) = T^H (CblasConjTrans); work has length M
*/

static void
lq_vec_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * Y, const gsl_matrix_complex * T,
              gsl_vector_complex * b, gsl_vector_complex * work)
{
  const size_t M = Y->size1;
  const size_t N = Y->size2;
  gsl_matrix_complex_const_view Y1 = gsl_matrix_complex_const_submatrix(Y, 0, 0, M, M);
  gsl_vector_complex_view b1 = gsl_vector_complex_subvector(b, 0, M);
  gsl_vector_complex_view b2;

  /* work := Y1 b1 */
  gsl_vector_complex_memcpy(work, &b1.vector);
  gsl_blas_ztrmv(CblasUpper, CblasNoTrans, CblasUnit, &Y1.matrix, work);

  if (N > M)
    {
      gsl_matrix_complex_const_view Y2 = gsl_matrix_complex_const_submatrix(Y, 0, M, M, N - M);

      /* work = work + Y2 b2 */
      b2 = gsl_vector_complex_subvector(b, M, N - M);
      gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, &Y2.matrix, &b2.vector, GSL_COMPLEX_ONE, work);
    }

  /* work = op(T) * work */
  gsl_blas_ztrmv(CblasUpper, TransT, CblasNonUnit, T, work);

  if (N > M)
    {
      /* b2 = b2 - Y2^H * work */
      gsl_matrix_complex_const_view Y2 = gsl_matrix_complex_const_submatrix(Y, 0, M, M, N - M);
      gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_NEGONE, &Y2.matrix, work, GSL_COMPLEX_ONE, &b2.vector);
    }

  /* b1 = b1 - Y1^H * work */
  gsl_blas_ztrmv(CblasUpper, CblasConjTrans, CblasUnit, &Y1.matrix, work);
  gsl_vector_complex_sub(&b1.vector, work);
}

/*
lq_left_panel()
  B := (I - Y^H op(T) Y) B for one block reflector (see lq_vec_panel());
B is N-by-K, work is M-by-K
*/

static void
lq_left_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * Y, const gsl_matrix_complex * T,
               gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = Y->size1;
  const size_t N = Y->size2;
  const size_t K = B->size2;
  gsl_matrix_complex_const_view Y1 = gsl_matrix_complex_const_submatrix(Y, 0, 0, M, M);
  gsl_matrix_complex_view B1 = gsl_matrix_complex_submatrix(B, 0, 0, M, K);
  gsl_matrix_complex_view B2;

  /* work := Y1 B1 */
  gsl_matrix_complex_memcpy(work, &B1.matrix);
  gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE, &Y1.matrix, work);

  if (N > M)
    {
      gsl_matrix_complex_const_view Y2 = gsl_matrix_complex_const_submatrix(Y, 0, M, M, N - M);

      /* work = work + Y2 B2 */
      B2 = gsl_matrix_complex_submatrix(B, M, 0, N - M, K);
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, &Y2.matrix, &B2.matrix, GSL_COMPLEX_ONE, work);
    }

  /* work = op(T) * work */
  gsl_blas_ztrmm(CblasLeft, CblasUpper, TransT, CblasNonUnit, GSL_COMPLEX_ONE, T, work);

  if (N > M)
    {
      /* B2 = B2 - Y2^H * work */
      gsl_matrix_complex_const_view Y2 = gsl_matrix_complex_const_submatrix(Y, 0, M, M, N - M);
      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &Y2.matrix, work, GSL_COMPLEX_ONE, &B2.matrix);
    }

  /* B1 = B1 - Y1^H * work */
  gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE, &Y1.matrix, work);
  gsl_matrix_complex_sub(&B1.matrix, work);
}

/*
lq_right_panel()
  B := B (I - Y^H op(T) Y) for one block reflector (see lq_vec_panel()):
B Q^H for op(T) = T, B Q for op(T) = T^H; B = [ B1 B2 ] is K-by-N. The
workspace is M-by-K and holds W^H, where W = B Y^H op(T) (so that the
unused part of T can serve as workspace in the decomposition)
*/

static void
lq_right_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix_complex * Y, const gsl_matrix_complex * T,
                gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = Y->size1;
  const size_t N = Y->size2;
  const size_t K = B->size1;
  gsl_matrix_complex_const_view Y1 = gsl_matrix_complex_const_submatrix(Y, 0, 0, M, M);
  gsl_matrix_complex_view B1 = gsl_matrix_complex_submatrix(B, 0, 0, K, M);
  gsl_matrix_complex_view B2;
  size_t i, j;

  /* work := (B1 Y1^H)^H = Y1 B1^H */
  gsl_matrix_complex_conjtrans_memcpy(work, &B1.matrix);
  gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE, &Y1.matrix, work);

  if (N > M)
    {
      gsl_matrix_complex_const_view Y2 = gsl_matrix_complex_const_submatrix(Y, 0, M, M, N - M);

      /* work = work + Y2 B2^H */
      B2 = gsl_matrix_complex_submatrix(B, 0, M, K, N - M);
      gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, &Y2.matrix, &B2.matrix, GSL_COMPLEX_ONE, work);
    }

  /* work = op(T)^H * work */
  gsl_blas_ztrmm(CblasLeft, CblasUpper, (TransT == CblasNoTrans) ? CblasConjTrans : CblasNoTrans,
                 CblasNonUnit, GSL_COMPLEX_ONE, T, work);

  if (N > M)
    {
      /* B2 = B2 - work^H * Y2 */
      gsl_matrix_complex_const_view Y2 = gsl_matrix_complex_const_submatrix(Y, 0, M, M, N - M);
      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, work, &Y2.matrix, GSL_COMPLEX_ONE, &B2.matrix);
    }

  /* B1 = B1 - (Y1^H * work)^H */
  gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE, &Y1.matrix, work);

  for (i = 0; i < K; ++i)
    {
      for (j = 0; j < M; ++j)
        {
          gsl_complex * Bij = gsl_matrix_complex_ptr(&B1.matrix, i, j);
          *Bij = gsl_complex_sub(*Bij, gsl_complex_conjugate(gsl_matrix_complex_get(work, j, i)));
        }
    }
}
