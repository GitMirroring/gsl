/* linalg/rlq.c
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
 * (see rqr.c) applied to the rows of an M-by-N matrix A, M <= N:
 *
 *   A = [ L 0 ] Q
 *
 * with L M-by-M lower triangular and Q N-by-N orthogonal. On output the lower
 * triangle of A contains L, and the rows of A above the diagonal are the
 * Householder vectors: with the M-by-N unit upper trapezoidal matrix
 *
 *   Y = [ Y1 Y2 ],   Y1 M-by-M unit upper triangular
 *
 * and the M-by-M upper triangular matrix T of the block reflector,
 *
 *   Q^T = I - Y^T T Y,   Q = I - Y^T T^T Y
 *
 * (Q^T is the orthogonal factor of the QR decomposition of A^T, and
 * diag(T) = tau). As for gsl_linalg_QR_decomp_r(), T may also be nb-by-M
 * with nb < M: the rows are then factored in panels of nb, T(0:b-1,j:j+b-1)
 * is the triangular factor T_j of the panel of rows j:j+b-1, and
 * Q^T = Q_1^T Q_2^T ... with Q_j^T = I - Y_j^T T_j Y_j.
 */

static int lq_check (const gsl_matrix * LQ, const gsl_matrix * T);
static int lq_decomp_r_blocked (gsl_matrix * A, gsl_matrix * T);
static void lq_vec_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix * Y, const gsl_matrix * T,
                          gsl_vector * b, gsl_vector * work);
static void lq_left_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix * Y, const gsl_matrix * T,
                           gsl_matrix * B, gsl_matrix * work);
static void lq_right_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix * Y, const gsl_matrix * T,
                            gsl_matrix * B, gsl_matrix * work);

/*
gsl_linalg_LQ_decomp_r()
  LQ decomposition using the Level 3 BLAS recursive algorithm

Inputs: A - matrix to be factored, M-by-N with M <= N
        T - nb-by-M, 1 <= nb <= M: with nb = M, the M-by-M upper
            triangular factor of the block reflector; with nb < M, the
            triangular factors of the panels of nb rows

Return: success/error

Notes:
1) on output, the lower triangle of A contains L; the elements above the
diagonal are the rows of Y. Q^T = I - Y^T T Y, and diag(T) = tau
*/

int
gsl_linalg_LQ_decomp_r (gsl_matrix * A, gsl_matrix * T)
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
      double * T00 = gsl_matrix_ptr(T, 0, 0);
      gsl_vector_view v = gsl_matrix_row(A, 0);
      *T00 = gsl_linalg_householder_transform(&v.vector);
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

      gsl_matrix_view A1 = gsl_matrix_submatrix(A, 0, 0, M1, N);
      gsl_matrix_view A2 = gsl_matrix_submatrix(A, M1, 0, M2, N);
      gsl_matrix_view A22 = gsl_matrix_submatrix(A, M1, M1, M2, N2);

      gsl_matrix_view T11 = gsl_matrix_submatrix(T, 0, 0, M1, M1);
      gsl_matrix_view T12 = gsl_matrix_submatrix(T, 0, M1, M1, M2);
      gsl_matrix_view T22 = gsl_matrix_submatrix(T, M1, M1, M2, M2);

      /* recursively factor [ A11 A12 ] = [ L11 0 ] Q1, Q1^T = I - Y1^T T11 Y1, Y1 = [ Y11 Y12 ] */
      status = gsl_linalg_LQ_decomp_r(&A1.matrix, &T11.matrix);
      if (status)
        return status;

      /* [ A21 A22 ] := [ A21 A22 ] Q1^T, using T12 as temporary storage */
      lq_right_panel(CblasNoTrans, &A1.matrix, &T11.matrix, &A2.matrix, &T12.matrix);

      /* recursively factor A22 = [ L22 0 ] Q2, Q2^T = I - Y2^T T22 Y2 */
      status = gsl_linalg_LQ_decomp_r(&A22.matrix, &T22.matrix);
      if (status)
        return status;

      /* T12 := -T11 * (Y12 Y2^T) * T22, with Y2 = [ Y2a Y2b ], Y2a unit upper triangular */
      {
        gsl_matrix_const_view Y12a = gsl_matrix_const_submatrix(A, 0, M1, M1, M2);
        gsl_matrix_const_view Y2a = gsl_matrix_const_submatrix(A, M1, M1, M2, M2);

        /* T12 := Y12a * Y2a^T */
        gsl_matrix_memcpy(&T12.matrix, &Y12a.matrix);
        gsl_blas_dtrmm(CblasRight, CblasUpper, CblasTrans, CblasUnit, 1.0, &Y2a.matrix, &T12.matrix);

        if (N2 > M2)
          {
            gsl_matrix_const_view Y12b = gsl_matrix_const_submatrix(A, 0, M1 + M2, M1, N2 - M2);
            gsl_matrix_const_view Y2b = gsl_matrix_const_submatrix(A, M1, M1 + M2, M2, N2 - M2);

            /* T12 := T12 + Y12b * Y2b^T */
            gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, &Y12b.matrix, &Y2b.matrix, 1.0, &T12.matrix);
          }

        /* T12 := -T11 * T12 * T22 */
        gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, -1.0, &T11.matrix, &T12.matrix);
        gsl_blas_dtrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, &T22.matrix, &T12.matrix);
      }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_LQ_lssolve_r()
  Find the minimum norm solution of the underdetermined system

  A x = b

for M <= N, using the LQ decomposition A = [ L 0 ] Q

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        b    - right hand side, length M
        x    - (output) solution, length N
        work - workspace, length M

Notes:
1) x = Q^T [ L^{-1} b ; 0 ]; L must be nonsingular (A of full row rank)
*/

int
gsl_linalg_LQ_lssolve_r (const gsl_matrix * LQ, const gsl_matrix * T, const gsl_vector * b,
                         gsl_vector * x, gsl_vector * work)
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
      gsl_matrix_const_view L = gsl_matrix_const_submatrix(LQ, 0, 0, M, M);
      gsl_vector_view x1 = gsl_vector_subvector(x, 0, M);

      /* x = [ L^{-1} b ; 0 ] */
      gsl_vector_set_zero(x);
      gsl_vector_memcpy(&x1.vector, b);
      gsl_blas_dtrsv(CblasLower, CblasNoTrans, CblasNonUnit, &L.matrix, &x1.vector);

      /* x := Q^T x */
      return gsl_linalg_LQ_QTvec_r(LQ, T, x, work);
    }
}

/*
gsl_linalg_LQ_unpack_r()
  Unpack matrices Q and L

Inputs: LQ - packed LQ format, M-by-N
        T  - block reflector matrix, nb-by-M
        Q  - (output) Q matrix, N-by-N
        L  - (output) L matrix, M-by-M lower triangular

Return: success/error

Notes:
1) Q^T = H_1 H_2 ... H_M with H_i = I - tau_i y_i y_i^T, y_i the i-th row
of Y and tau_i the i-th diagonal element of its panel's T, is accumulated
in Q, which is then transposed
*/

int
gsl_linalg_LQ_unpack_r (const gsl_matrix * LQ, const gsl_matrix * T, gsl_matrix * Q, gsl_matrix * L)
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
      gsl_matrix_const_view L1 = gsl_matrix_const_submatrix(LQ, 0, 0, M, M);
      size_t i;

      gsl_matrix_set_identity(Q);

      /*
       * Q(i:N-1,i:N-1) := (I - t y y^T) Q(i:N-1,i:N-1), y = [ 1 ; y1 ]:
       * column i and row i of Q(i:,i:) are still those of the identity, so
       * with w = Q(i+1:,i+1:)^T y1, computed in the zero part Q(i+1:N-1,i)
       * of column i,
       *
       *   Q(i,i+1:)   = -t w^T
       *   Q(i+1:,i+1:) -= t y1 w^T
       *   Q(i:,i)     = [ 1 - t ; -t y1 ]
       */
      for (i = M; i-- > 0; )
        {
          const double ti = gsl_matrix_get(T, i % nb, i);
          const size_t n = N - i - 1;

          if (n > 0)
            {
              gsl_vector_const_view y1 = gsl_matrix_const_subrow(LQ, i, i + 1, n);
              gsl_vector_view w = gsl_matrix_subcolumn(Q, i, i + 1, n);
              gsl_vector_view qi = gsl_matrix_subrow(Q, i, i + 1, n);
              gsl_matrix_view Q22 = gsl_matrix_submatrix(Q, i + 1, i + 1, n, n);

              gsl_blas_dgemv(CblasTrans, 1.0, &Q22.matrix, &y1.vector, 0.0, &w.vector);
              gsl_blas_dger(-ti, &y1.vector, &w.vector, &Q22.matrix);

              gsl_vector_memcpy(&qi.vector, &w.vector);
              gsl_vector_scale(&qi.vector, -ti);
              gsl_vector_memcpy(&w.vector, &y1.vector);
              gsl_vector_scale(&w.vector, -ti);
            }

          gsl_matrix_set(Q, i, i, 1.0 - ti);
        }

      gsl_matrix_transpose(Q);

      gsl_matrix_set_zero(L);
      gsl_matrix_tricpy(CblasLower, CblasNonUnit, L, &L1.matrix);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_LQ_QTvec_r()
  Apply N-by-N Q^T to the vector b of length N

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        b    - vector replaced by Q^T b on output, length N
        work - workspace, length M

Notes:
1) Q^T b = (I - Y^T T Y) b = b - Y^T w, w = T Y b

2) With nb < M, Q^T = Q_1^T ... Q_k^T is applied one panel at a time, the
last panel first
*/

int
gsl_linalg_LQ_QTvec_r (const gsl_matrix * LQ, const gsl_matrix * T, gsl_vector * b, gsl_vector * work)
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
          gsl_matrix_const_view Yj = gsl_matrix_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_const_view Tj = gsl_matrix_const_submatrix(T, 0, j, p, p);
          gsl_vector_view bj = gsl_vector_subvector(b, j, N - j);
          gsl_vector_view w = gsl_vector_subvector(work, 0, p);

          lq_vec_panel(CblasNoTrans, &Yj.matrix, &Tj.matrix, &bj.vector, &w.vector);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_LQ_Qvec_r()
  Apply N-by-N Q to the vector b of length N

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        b    - vector replaced by Q b on output, length N
        work - workspace, length M

Notes:
1) Q b = (I - Y^T T^T Y) b = b - Y^T w, w = T^T Y b

2) With nb < M, Q = Q_k ... Q_1 is applied one panel at a time, the first
panel first
*/

int
gsl_linalg_LQ_Qvec_r (const gsl_matrix * LQ, const gsl_matrix * T, gsl_vector * b, gsl_vector * work)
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
          gsl_matrix_const_view Yj = gsl_matrix_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_const_view Tj = gsl_matrix_const_submatrix(T, 0, j, p, p);
          gsl_vector_view bj = gsl_vector_subvector(b, j, N - j);
          gsl_vector_view w = gsl_vector_subvector(work, 0, p);

          lq_vec_panel(CblasTrans, &Yj.matrix, &Tj.matrix, &bj.vector, &w.vector);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_LQ_QTmat_r()
  Apply N-by-N Q^T to the N-by-K matrix B

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        B    - N-by-K matrix replaced by Q^T B on output
        work - M-by-K workspace

Notes:
1) Q^T B = (I - Y^T T Y) B = B - Y^T W, W = T Y B, with Level 3 BLAS

2) With nb < M, Q^T = Q_1^T ... Q_k^T is applied one panel at a time, the
last panel first
*/

int
gsl_linalg_LQ_QTmat_r (const gsl_matrix * LQ, const gsl_matrix * T, gsl_matrix * B, gsl_matrix * work)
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
          gsl_matrix_const_view Yj = gsl_matrix_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_const_view Tj = gsl_matrix_const_submatrix(T, 0, j, p, p);
          gsl_matrix_view Bj = gsl_matrix_submatrix(B, j, 0, N - j, K);
          gsl_matrix_view w = gsl_matrix_submatrix(work, 0, 0, p, K);

          lq_left_panel(CblasNoTrans, &Yj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_LQ_Qmat_r()
  Apply N-by-N Q to the N-by-K matrix B

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        B    - N-by-K matrix replaced by Q B on output
        work - M-by-K workspace

Notes:
1) Q B = (I - Y^T T^T Y) B = B - Y^T W, W = T^T Y B, with Level 3 BLAS

2) With nb < M, Q = Q_k ... Q_1 is applied one panel at a time, the first
panel first
*/

int
gsl_linalg_LQ_Qmat_r (const gsl_matrix * LQ, const gsl_matrix * T, gsl_matrix * B, gsl_matrix * work)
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
          gsl_matrix_const_view Yj = gsl_matrix_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_const_view Tj = gsl_matrix_const_submatrix(T, 0, j, p, p);
          gsl_matrix_view Bj = gsl_matrix_submatrix(B, j, 0, N - j, K);
          gsl_matrix_view w = gsl_matrix_submatrix(work, 0, 0, p, K);

          lq_left_panel(CblasTrans, &Yj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_LQ_matQ_r()
  Apply N-by-N Q to the K-by-N matrix B from the right

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        B    - K-by-N matrix replaced by B Q on output
        work - M-by-K workspace

Notes:
1) B Q = B (I - Y^T T^T Y) = B - W Y, W = B Y^T T^T, with Level 3 BLAS

2) With nb < M, Q = Q_k ... Q_1 is applied one panel at a time, the last
panel first
*/

int
gsl_linalg_LQ_matQ_r (const gsl_matrix * LQ, const gsl_matrix * T, gsl_matrix * B, gsl_matrix * work)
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
          gsl_matrix_const_view Yj = gsl_matrix_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_const_view Tj = gsl_matrix_const_submatrix(T, 0, j, p, p);
          gsl_matrix_view Bj = gsl_matrix_submatrix(B, 0, j, K, N - j);
          gsl_matrix_view w = gsl_matrix_submatrix(work, 0, 0, p, K);

          lq_right_panel(CblasTrans, &Yj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);

          if (j == 0)
            break;

          j -= nb;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_LQ_matQT_r()
  Apply N-by-N Q^T to the K-by-N matrix B from the right

Inputs: LQ   - [L; Y] matrix encoded by gsl_linalg_LQ_decomp_r, M-by-N
        T    - block reflector matrix, nb-by-M
        B    - K-by-N matrix replaced by B Q^T on output
        work - M-by-K workspace

Notes:
1) B Q^T = B (I - Y^T T Y) = B - W Y, W = B Y^T T, with Level 3 BLAS

2) With nb < M, Q^T = Q_1^T ... Q_k^T is applied one panel at a time, the
first panel first
*/

int
gsl_linalg_LQ_matQT_r (const gsl_matrix * LQ, const gsl_matrix * T, gsl_matrix * B, gsl_matrix * work)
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
          gsl_matrix_const_view Yj = gsl_matrix_const_submatrix(LQ, j, j, p, N - j);
          gsl_matrix_const_view Tj = gsl_matrix_const_submatrix(T, 0, j, p, p);
          gsl_matrix_view Bj = gsl_matrix_submatrix(B, 0, j, K, N - j);
          gsl_matrix_view w = gsl_matrix_submatrix(work, 0, 0, p, K);

          lq_right_panel(CblasNoTrans, &Yj.matrix, &Tj.matrix, &Bj.matrix, &w.matrix);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_LQ_T()
  Compute the block reflector matrix T of an LQ decomposition computed by
gsl_linalg_LQ_decomp(), so that the decomposition can be used with the
functions which take (LQ, T): gsl_linalg_LQ_QTmat_r() etc.

Inputs: LQ  - LQ decomposition from gsl_linalg_LQ_decomp(), M-by-N, M <= N
        tau - Householder scalars, length M
        T   - (output) block reflector matrix, nb-by-M with 1 <= nb <= M:
              the triangular factors T_j of the panels of nb rows, in
              T(0:b-1,j:j+b-1) (with nb = M, the M-by-M upper triangular T
              of Q^T = I - Y^T T Y)

Return: success/error

Notes:
1) For a panel with Householder vectors y_0, ..., y_{b-1} (the rows of Y)
and Q^T = H_0 ... H_{b-1}, H_i = I - tau_i y_i y_i^T,

  T(i,i) = tau_i,   T(0:i-1,i) = -tau_i T(0:i-1,0:i-1) Y(0:i-1,:) y_i
*/

int
gsl_linalg_LQ_T (const gsl_matrix * LQ, const gsl_vector * tau, gsl_matrix * T)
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
      size_t j, i;

      for (j = 0; j < M; j += nb)
        {
          const size_t b = GSL_MIN (nb, M - j);
          const size_t n = N - j;                  /* columns of the panel */
          gsl_matrix_const_view Y = gsl_matrix_const_submatrix(LQ, j, j, b, n);
          gsl_matrix_view Tj = gsl_matrix_submatrix(T, 0, j, b, b);

          for (i = 0; i < b; ++i)
            {
              const double ti = gsl_vector_get(tau, j + i);

              if (i > 0)
                {
                  gsl_vector_view t = gsl_matrix_subcolumn(&Tj.matrix, i, 0, i);

                  if (ti == 0.0)
                    {
                      gsl_vector_set_zero(&t.vector);
                    }
                  else
                    {
                      gsl_vector_const_view c = gsl_matrix_const_subcolumn(&Y.matrix, i, 0, i);
                      gsl_matrix_const_view T0 = gsl_matrix_const_submatrix(&Tj.matrix, 0, 0, i, i);

                      /* t := Y(0:i,i:n) y_i, with y_i = [ 1 , Y(i,i+1:n) ] */
                      gsl_vector_memcpy(&t.vector, &c.vector);

                      if (i + 1 < n)
                        {
                          gsl_matrix_const_view Y2 = gsl_matrix_const_submatrix(&Y.matrix, 0, i + 1, i, n - i - 1);
                          gsl_vector_const_view y2 = gsl_matrix_const_subrow(&Y.matrix, i, i + 1, n - i - 1);

                          gsl_blas_dgemv(CblasNoTrans, 1.0, &Y2.matrix, &y2.vector, 1.0, &t.vector);
                        }

                      /* t := -tau_i T(0:i,0:i) t */
                      gsl_vector_scale(&t.vector, -ti);
                      gsl_blas_dtrmv(CblasUpper, CblasNoTrans, CblasNonUnit, &T0.matrix, &t.vector);
                    }
                }

              gsl_matrix_set(&Tj.matrix, i, i, ti);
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
lq_check (const gsl_matrix * LQ, const gsl_matrix * T)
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
  gsl_linalg_LQ_decomp_r() in panels of nb = T->size1 < M rows

Each panel A(j:j+b-1,j:N-1) is factored by the recursive algorithm, giving
T_j in T(0:b-1,j:j+b-1), and Q_j^T is applied from the right to the
remaining rows, C := C Q_j^T, with the workspace in the columns of T not
yet used by later panels
*/

static int
lq_decomp_r_blocked (gsl_matrix * A, gsl_matrix * T)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nb = T->size1;
  size_t j;

  for (j = 0; j < M; j += nb)
    {
      const size_t b = GSL_MIN (nb, M - j);
      gsl_matrix_view Aj = gsl_matrix_submatrix(A, j, j, b, N - j);
      gsl_matrix_view Tj = gsl_matrix_submatrix(T, 0, j, b, b);
      int status;

      status = gsl_linalg_LQ_decomp_r(&Aj.matrix, &Tj.matrix);
      if (status)
        return status;

      if (j + b < M)
        {
          const size_t nr = M - j - b;
          gsl_matrix_view C = gsl_matrix_submatrix(A, j + b, j, nr, N - j);
          gsl_matrix_view W = gsl_matrix_submatrix(T, 0, j + b, b, nr);

          lq_right_panel(CblasNoTrans, &Aj.matrix, &Tj.matrix, &C.matrix, &W.matrix);
        }
    }

  return GSL_SUCCESS;
}

/*
lq_vec_panel()
  b := (I - Y^T op(T) Y) b for one block reflector, Y = [ Y1 Y2 ] M-by-N
with Y1 unit upper triangular (the elements of Y on and below the diagonal
are not referenced): Q^T b for op(T) = T (TransT = CblasNoTrans), Q b for
op(T) = T^T (CblasTrans); work has length M
*/

static void
lq_vec_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix * Y, const gsl_matrix * T,
              gsl_vector * b, gsl_vector * work)
{
  const size_t M = Y->size1;
  const size_t N = Y->size2;
  gsl_matrix_const_view Y1 = gsl_matrix_const_submatrix(Y, 0, 0, M, M);
  gsl_vector_view b1 = gsl_vector_subvector(b, 0, M);
  gsl_vector_view b2;

  /* work := Y1 b1 */
  gsl_vector_memcpy(work, &b1.vector);
  gsl_blas_dtrmv(CblasUpper, CblasNoTrans, CblasUnit, &Y1.matrix, work);

  if (N > M)
    {
      gsl_matrix_const_view Y2 = gsl_matrix_const_submatrix(Y, 0, M, M, N - M);

      /* work = work + Y2 b2 */
      b2 = gsl_vector_subvector(b, M, N - M);
      gsl_blas_dgemv(CblasNoTrans, 1.0, &Y2.matrix, &b2.vector, 1.0, work);
    }

  /* work = op(T) * work */
  gsl_blas_dtrmv(CblasUpper, TransT, CblasNonUnit, T, work);

  if (N > M)
    {
      /* b2 = b2 - Y2^T * work */
      gsl_matrix_const_view Y2 = gsl_matrix_const_submatrix(Y, 0, M, M, N - M);
      gsl_blas_dgemv(CblasTrans, -1.0, &Y2.matrix, work, 1.0, &b2.vector);
    }

  /* b1 = b1 - Y1^T * work */
  gsl_blas_dtrmv(CblasUpper, CblasTrans, CblasUnit, &Y1.matrix, work);
  gsl_vector_sub(&b1.vector, work);
}

/*
lq_left_panel()
  B := (I - Y^T op(T) Y) B for one block reflector (see lq_vec_panel());
B is N-by-K, work is M-by-K
*/

static void
lq_left_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix * Y, const gsl_matrix * T,
               gsl_matrix * B, gsl_matrix * work)
{
  const size_t M = Y->size1;
  const size_t N = Y->size2;
  const size_t K = B->size2;
  gsl_matrix_const_view Y1 = gsl_matrix_const_submatrix(Y, 0, 0, M, M);
  gsl_matrix_view B1 = gsl_matrix_submatrix(B, 0, 0, M, K);
  gsl_matrix_view B2;

  /* work := Y1 B1 */
  gsl_matrix_memcpy(work, &B1.matrix);
  gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasUnit, 1.0, &Y1.matrix, work);

  if (N > M)
    {
      gsl_matrix_const_view Y2 = gsl_matrix_const_submatrix(Y, 0, M, M, N - M);

      /* work = work + Y2 B2 */
      B2 = gsl_matrix_submatrix(B, M, 0, N - M, K);
      gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, 1.0, &Y2.matrix, &B2.matrix, 1.0, work);
    }

  /* work = op(T) * work */
  gsl_blas_dtrmm(CblasLeft, CblasUpper, TransT, CblasNonUnit, 1.0, T, work);

  if (N > M)
    {
      /* B2 = B2 - Y2^T * work */
      gsl_matrix_const_view Y2 = gsl_matrix_const_submatrix(Y, 0, M, M, N - M);
      gsl_blas_dgemm(CblasTrans, CblasNoTrans, -1.0, &Y2.matrix, work, 1.0, &B2.matrix);
    }

  /* B1 = B1 - Y1^T * work */
  gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasTrans, CblasUnit, 1.0, &Y1.matrix, work);
  gsl_matrix_sub(&B1.matrix, work);
}

/*
lq_right_panel()
  B := B (I - Y^T op(T) Y) for one block reflector (see lq_vec_panel()):
B Q^T for op(T) = T, B Q for op(T) = T^T; B = [ B1 B2 ] is K-by-N. The
workspace is M-by-K and holds W^T, where W = B Y^T op(T) (so that the
unused part of T can serve as workspace in the decomposition)
*/

static void
lq_right_panel (const CBLAS_TRANSPOSE_t TransT, const gsl_matrix * Y, const gsl_matrix * T,
                gsl_matrix * B, gsl_matrix * work)
{
  const size_t M = Y->size1;
  const size_t N = Y->size2;
  const size_t K = B->size1;
  gsl_matrix_const_view Y1 = gsl_matrix_const_submatrix(Y, 0, 0, M, M);
  gsl_matrix_view B1 = gsl_matrix_submatrix(B, 0, 0, K, M);
  gsl_matrix_view B2;
  size_t i, j;

  /* work := (B1 Y1^T)^T = Y1 B1^T */
  gsl_matrix_transpose_memcpy(work, &B1.matrix);
  gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasUnit, 1.0, &Y1.matrix, work);

  if (N > M)
    {
      gsl_matrix_const_view Y2 = gsl_matrix_const_submatrix(Y, 0, M, M, N - M);

      /* work = work + Y2 B2^T */
      B2 = gsl_matrix_submatrix(B, 0, M, K, N - M);
      gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, &Y2.matrix, &B2.matrix, 1.0, work);
    }

  /* work = op(T)^T * work */
  gsl_blas_dtrmm(CblasLeft, CblasUpper, (TransT == CblasNoTrans) ? CblasTrans : CblasNoTrans,
                 CblasNonUnit, 1.0, T, work);

  if (N > M)
    {
      /* B2 = B2 - work^T * Y2 */
      gsl_matrix_const_view Y2 = gsl_matrix_const_submatrix(Y, 0, M, M, N - M);
      gsl_blas_dgemm(CblasTrans, CblasNoTrans, -1.0, work, &Y2.matrix, 1.0, &B2.matrix);
    }

  /* B1 = B1 - (Y1^T * work)^T */
  gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasTrans, CblasUnit, 1.0, &Y1.matrix, work);

  for (i = 0; i < K; ++i)
    {
      for (j = 0; j < M; ++j)
        {
          double * Bij = gsl_matrix_ptr(&B1.matrix, i, j);
          *Bij -= gsl_matrix_get(work, j, i);
        }
    }
}
