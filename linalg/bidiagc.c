/* linalg/bidiagc.c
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

/* the matrix is reduced in panels while more than BIDIAG_NX columns remain */
#define BIDIAG_NX 128

static void bidiag_unblocked (gsl_matrix_complex * A, gsl_vector_complex * tau_U,
                              gsl_vector_complex * tau_V, gsl_vector_complex * tmp);
static void bidiag_panel (gsl_matrix_complex * A, gsl_vector_complex * tau_U, gsl_vector_complex * tau_V,
                          gsl_matrix_complex * P, gsl_matrix_complex * X, gsl_vector * d, gsl_vector * e);

/*
 * Bidiagonalization of a complex M-by-N matrix A, M >= N, by Householder
 * transformations (Golub and Kahan),
 *
 *   A = U B V^H
 *
 * with U M-by-M and V N-by-N unitary, and B M-by-N upper bidiagonal and
 * real.
 *
 *   U = H_0 H_1 ... H_{N-1},   H_j = I - tauU_j u_j u_j^H
 *
 * where u_j is zero in its first j elements, u_j(j) = 1, and its other
 * elements are stored in A(j+1:M-1,j) (the Q of a QR decomposition, as
 * computed by gsl_linalg_complex_QR_decomp()), and
 *
 *   V = G_0 G_1 ... G_{N-2},   G_j = I - tauV_j y_j^H y_j
 *
 * where the row vector y_j is zero in its first j+1 elements,
 * y_j(j+1) = 1, and its other elements are stored in A(j,j+2:N-1): the
 * rows of A(0:N-2,1:N-1) hold the Householder vectors of an LQ
 * decomposition in the form of gsl_linalg_complex_LQ_decomp_r(), of which
 * V(1:N-1,1:N-1) is the Q^H.
 */

/*
gsl_linalg_complex_bidiag_decomp()
  Bidiagonalize a complex matrix

Inputs: A     - M-by-N matrix, M >= N; on output, the diagonal and
                superdiagonal of B (real), and the Householder vectors of
                U below the diagonal and of V above the superdiagonal
        tau_U - (output) Householder scalars of U, length N
        tau_V - (output) Householder scalars of V, length N-1
        work  - workspace, nb-by-L with L >= M + N + 2; its number of rows
                nb >= 1 is the number of columns and rows which are
                reduced together (8 to 16 are suitable values)

Return: success/error

Notes:
1) The matrix is reduced in panels while more than max(nb, BIDIAG_NX)
columns remain, as by gsl_linalg_bidiag_decomp2(); the last columns, and
small matrices, are reduced one transformation at a time
*/

int
gsl_linalg_complex_bidiag_decomp (gsl_matrix_complex * A, gsl_vector_complex * tau_U,
                                  gsl_vector_complex * tau_V, gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("bidiagonal decomposition requires M>=N", GSL_EBADLEN);
    }
  else if (N == 0)
    {
      GSL_ERROR ("matrix must have N > 0", GSL_EBADLEN);
    }
  else if (tau_U->size != N)
    {
      GSL_ERROR ("size of tau_U must be N", GSL_EBADLEN);
    }
  else if (tau_V->size + 1 != N)
    {
      GSL_ERROR ("size of tau_V must be (N - 1)", GSL_EBADLEN);
    }
  else if (work->size1 == 0 || work->size2 < M + N + 2)
    {
      GSL_ERROR ("workspace must be nb-by-L with L >= M + N + 2", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = work->size1;
      const size_t nx = GSL_MAX (nb, BIDIAG_NX);
      gsl_matrix_complex_view X = gsl_matrix_complex_submatrix (work, 0, 0, nb, M);
      gsl_matrix_complex_view P = gsl_matrix_complex_submatrix (work, 0, M, nb, N);
      gsl_vector_view d, e;
      size_t i0 = 0, i;

      /* the diagonal and superdiagonal of a panel: the real parts of two columns of the workspace */
      d = gsl_vector_view_array_with_stride (work->data + 2 * (M + N), 2 * work->tda, nb);
      e = gsl_vector_view_array_with_stride (work->data + 2 * (M + N + 1), 2 * work->tda, nb);

      for (; i0 + nx < N; i0 += nb)
        {
          const size_t m = M - i0;
          const size_t n = N - i0;
          gsl_matrix_complex_view Ai = gsl_matrix_complex_submatrix (A, i0, i0, m, n);
          gsl_vector_complex_view tU = gsl_vector_complex_subvector (tau_U, i0, nb);
          gsl_vector_complex_view tV = gsl_vector_complex_subvector (tau_V, i0, nb);
          gsl_matrix_complex_view Xi = gsl_matrix_complex_submatrix (&X.matrix, 0, 0, nb, m);
          gsl_matrix_complex_view Pi = gsl_matrix_complex_submatrix (&P.matrix, 0, 0, nb, n);

          /* reduce the first nb columns and rows of A(i0:M,i0:N) */
          bidiag_panel (&Ai.matrix, &tU.vector, &tV.vector, &Pi.matrix, &Xi.matrix, &d.vector, &e.vector);

          /* A22 := A22 - V2 P2 - X2 R2 */
          {
            gsl_matrix_complex_view A22 = gsl_matrix_complex_submatrix (&Ai.matrix, nb, nb, m - nb, n - nb);
            gsl_matrix_complex_const_view V2 = gsl_matrix_complex_const_submatrix (&Ai.matrix, nb, 0, m - nb, nb);
            gsl_matrix_complex_const_view P2 = gsl_matrix_complex_const_submatrix (&Pi.matrix, 0, nb, nb, n - nb);
            gsl_matrix_complex_const_view X2 = gsl_matrix_complex_const_submatrix (&Xi.matrix, 0, nb, nb, m - nb);
            gsl_matrix_complex_const_view R2 = gsl_matrix_complex_const_submatrix (&Ai.matrix, 0, nb, nb, n - nb);

            gsl_blas_zgemm (CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &V2.matrix, &P2.matrix,
                            GSL_COMPLEX_ONE, &A22.matrix);
            gsl_blas_zgemm (CblasTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &X2.matrix, &R2.matrix,
                            GSL_COMPLEX_ONE, &A22.matrix);
          }

          /* the diagonal and superdiagonal of B, in place of the unit elements of the vectors */
          for (i = 0; i < nb; i++)
            {
              gsl_matrix_complex_set (&Ai.matrix, i, i, gsl_complex_rect (gsl_vector_get (&d.vector, i), 0.0));
              gsl_matrix_complex_set (&Ai.matrix, i, i + 1, gsl_complex_rect (gsl_vector_get (&e.vector, i), 0.0));
            }
        }

      /* the remaining columns */
      {
        gsl_matrix_complex_view Ai = gsl_matrix_complex_submatrix (A, i0, i0, M - i0, N - i0);
        gsl_vector_complex_view tU = gsl_vector_complex_subvector (tau_U, i0, N - i0);
        gsl_vector_complex_view tmp = gsl_matrix_complex_subrow (work, 0, 0, M - i0);

        if (N - i0 > 1)
          {
            gsl_vector_complex_view tV = gsl_vector_complex_subvector (tau_V, i0, N - i0 - 1);
            bidiag_unblocked (&Ai.matrix, &tU.vector, &tV.vector, &tmp.vector);
          }
        else
          {
            bidiag_unblocked (&Ai.matrix, &tU.vector, NULL, &tmp.vector);
          }
      }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_bidiag_unpack_B()
  Copy the diagonal and superdiagonal of the (real) bidiagonal matrix B of
a decomposition computed by gsl_linalg_complex_bidiag_decomp()

Inputs: A         - matrix from gsl_linalg_complex_bidiag_decomp(), M-by-N
        diag      - (output) diagonal of B, length N
        superdiag - (output) superdiagonal of B, length N-1

Return: success/error
*/

int
gsl_linalg_complex_bidiag_unpack_B (const gsl_matrix_complex * A, gsl_vector * diag, gsl_vector * superdiag)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("matrix A must have M >= N", GSL_EBADLEN);
    }
  else if (diag->size != N)
    {
      GSL_ERROR ("size of diagonal must match size of A", GSL_EBADLEN);
    }
  else if (superdiag->size + 1 != N)
    {
      GSL_ERROR ("size of subdiagonal must be (matrix size - 1)", GSL_EBADLEN);
    }
  else
    {
      size_t i;

      for (i = 0; i < N; i++)
        gsl_vector_set (diag, i, GSL_REAL (gsl_matrix_complex_get (A, i, i)));

      for (i = 0; i + 1 < N; i++)
        gsl_vector_set (superdiag, i, GSL_REAL (gsl_matrix_complex_get (A, i, i + 1)));

      return GSL_SUCCESS;
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/*
bidiag_unblocked()
  Bidiagonalization of a complex M-by-N matrix, M >= N, one Householder
transformation at a time

Inputs: A     - M-by-N matrix
        tau_U - (output) Householder scalars of U, length N
        tau_V - (output) Householder scalars of V, length N-1 (not
                referenced for N = 1)
        tmp   - workspace, length M
*/

static void
bidiag_unblocked (gsl_matrix_complex * A, gsl_vector_complex * tau_U, gsl_vector_complex * tau_V,
                  gsl_vector_complex * tmp)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  size_t j, k;

  for (j = 0; j < N; j++)
    {
      /* Householder transformation of the current column: H_j^H a = beta e_1, beta real */
      gsl_vector_complex_view c = gsl_matrix_complex_subcolumn (A, j, j, M - j);
      gsl_complex tau_j = gsl_linalg_complex_householder_transform (&c.vector);

      if (j + 1 < N)
        {
          const size_t n = N - j - 1;
          gsl_matrix_complex_view m = gsl_matrix_complex_submatrix (A, j, j + 1, M - j, n);
          gsl_vector_complex_view r = gsl_matrix_complex_subrow (A, j, j + 1, n);

          /*
           * apply H_j^H = I - conj(tau_j) u u^H to the remaining columns:
           * m := m - conj(tau_j) u w^H, w = m^H u, with the tail of
           * tau_U as workspace for w
           */
          if (GSL_REAL (tau_j) != 0.0 || GSL_IMAG (tau_j) != 0.0)
            {
              gsl_vector_complex_view w = gsl_vector_complex_subvector (tau_U, j + 1, n);
              const gsl_complex beta = gsl_vector_complex_get (&c.vector, 0);

              gsl_vector_complex_set (&c.vector, 0, GSL_COMPLEX_ONE);
              gsl_blas_zgemv (CblasConjTrans, GSL_COMPLEX_ONE, &m.matrix, &c.vector, GSL_COMPLEX_ZERO, &w.vector);
              gsl_blas_zgerc (gsl_complex_negative (gsl_complex_conjugate (tau_j)), &c.vector, &w.vector, &m.matrix);
              gsl_vector_complex_set (&c.vector, 0, beta);
            }

          gsl_vector_complex_set (tau_U, j, tau_j);

          /*
           * Householder transformation of the current row r: with
           * G = I - tau v v^H from the column vector r^H,
           * G^H r^H = gamma e_1 with gamma real, so that r G = gamma e_1^T
           */
          for (k = 0; k < n; k++)
            gsl_vector_complex_set (&r.vector, k, gsl_complex_conjugate (gsl_vector_complex_get (&r.vector, k)));

          tau_j = gsl_linalg_complex_householder_transform (&r.vector);
          gsl_vector_complex_set (tau_V, j, tau_j);

          /* apply G to the remaining rows from the right: m2 := m2 - tau w v^H, w = m2 v */
          if (j + 1 < M && (GSL_REAL (tau_j) != 0.0 || GSL_IMAG (tau_j) != 0.0))
            {
              gsl_matrix_complex_view m2 = gsl_matrix_complex_submatrix (A, j + 1, j + 1, M - j - 1, n);
              gsl_vector_complex_view w = gsl_vector_complex_subvector (tmp, 0, M - j - 1);
              const gsl_complex gamma = gsl_vector_complex_get (&r.vector, 0);

              gsl_vector_complex_set (&r.vector, 0, GSL_COMPLEX_ONE);
              gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_ONE, &m2.matrix, &r.vector, GSL_COMPLEX_ZERO, &w.vector);
              gsl_blas_zgerc (gsl_complex_negative (tau_j), &w.vector, &r.vector, &m2.matrix);
              gsl_vector_complex_set (&r.vector, 0, gamma);
            }

          /* store y = v^H */
          for (k = 1; k < n; k++)
            gsl_vector_complex_set (&r.vector, k, gsl_complex_conjugate (gsl_vector_complex_get (&r.vector, k)));
        }
      else
        {
          gsl_vector_complex_set (tau_U, j, tau_j);
        }
    }
}

/*
bidiag_panel()
  Reduce the first nb columns and rows of an m-by-n matrix A, nb < n <= m,
to bidiagonal form, without applying the transformations to the rest of
the matrix (see gsl_linalg_complex_bidiag_decomp())

Inputs: A     - m-by-n matrix. On output the first nb columns hold the
                Householder vectors of U (V, with unit diagonal), the
                first nb rows those of V (R, with unit superdiagonal), and
                A(nb:m,nb:n) is unchanged: the reduced matrix is
                A(nb:m,nb:n) - V(nb:m,:) P(:,nb:n) - X^T(nb:m,:) R(:,nb:n)
        tau_U - (output) Householder scalars of U, length nb
        tau_V - (output) Householder scalars of V, length nb
        P     - (output) nb-by-n matrix P
        X     - (output) nb-by-m matrix X^T (the transpose, not conjugated)
        d     - (output) diagonal of B, length nb
        e     - (output) superdiagonal of B, length nb

Notes:
1) For column c: the transformation H of the column gives
A := H^H A = A - u p, p = conj(tau) u^H A (row c of P), and that of the
row, A := A G = A - x r with r = v^H the Householder vector of G (row c of
R) and x = tau A v (row c of X^T)
*/

static void
bidiag_panel (gsl_matrix_complex * A, gsl_vector_complex * tau_U, gsl_vector_complex * tau_V,
              gsl_matrix_complex * P, gsl_matrix_complex * X,
              gsl_vector * d, gsl_vector * e)
{
  const size_t m = A->size1;
  const size_t n = A->size2;
  const size_t nb = tau_U->size;
  size_t c, j;

  for (c = 0; c < nb; c++)
    {
      gsl_vector_complex_view col = gsl_matrix_complex_subcolumn (A, c, c, m - c);
      gsl_vector_complex_view row = gsl_matrix_complex_subrow (A, c, c + 1, n - c - 1);
      gsl_vector_complex_view p = gsl_matrix_complex_subrow (P, c, c + 1, n - c - 1);
      gsl_vector_complex_view x = gsl_matrix_complex_subrow (X, c, c + 1, m - c - 1);
      gsl_matrix_complex_const_view A1 = gsl_matrix_complex_const_submatrix (A, c, c + 1, m - c, n - c - 1);
      gsl_matrix_complex_const_view A2 = gsl_matrix_complex_const_submatrix (A, c + 1, c + 1, m - c - 1, n - c - 1);
      gsl_complex tau, s;
      size_t k;

      /* column c of the true matrix: a := a - V(c:m,0:c) P(0:c,c) - X^T(c:m,0:c) R(0:c,c) */
      for (j = 0; j < c; j++)
        {
          gsl_vector_complex_const_view vj = gsl_matrix_complex_const_subcolumn (A, j, c, m - c);
          gsl_vector_complex_const_view xj = gsl_matrix_complex_const_subrow (X, j, c, m - c);

          gsl_blas_zaxpy (gsl_complex_negative (gsl_matrix_complex_get (P, j, c)), &vj.vector, &col.vector);
          gsl_blas_zaxpy (gsl_complex_negative (gsl_matrix_complex_get (A, j, c)), &xj.vector, &col.vector);
        }

      /* Householder transformation of the column */
      tau = gsl_linalg_complex_householder_transform (&col.vector);
      gsl_vector_complex_set (tau_U, c, tau);
      gsl_vector_set (d, c, GSL_REAL (gsl_matrix_complex_get (A, c, c)));
      gsl_matrix_complex_set (A, c, c, GSL_COMPLEX_ONE);

      /* p = conj(tau) u^H A(true)(c:m,c+1:n): first p^H = A^H u, then its conjugate */
      gsl_blas_zgemv (CblasConjTrans, GSL_COMPLEX_ONE, &A1.matrix, &col.vector, GSL_COMPLEX_ZERO, &p.vector);

      for (k = 0; k < n - c - 1; k++)
        gsl_vector_complex_set (&p.vector, k, gsl_complex_conjugate (gsl_vector_complex_get (&p.vector, k)));

      for (j = 0; j < c; j++)
        {
          gsl_vector_complex_const_view vj = gsl_matrix_complex_const_subcolumn (A, j, c, m - c);
          gsl_vector_complex_const_view xj = gsl_matrix_complex_const_subrow (X, j, c, m - c);
          gsl_vector_complex_const_view pj = gsl_matrix_complex_const_subrow (P, j, c + 1, n - c - 1);
          gsl_vector_complex_const_view rj = gsl_matrix_complex_const_subrow (A, j, c + 1, n - c - 1);

          /* u^H v_j */
          gsl_blas_zdotc (&col.vector, &vj.vector, &s);
          gsl_blas_zaxpy (gsl_complex_negative (s), &pj.vector, &p.vector);

          /* u^H x_j */
          gsl_blas_zdotc (&col.vector, &xj.vector, &s);
          gsl_blas_zaxpy (gsl_complex_negative (s), &rj.vector, &p.vector);
        }

      gsl_blas_zscal (gsl_complex_conjugate (tau), &p.vector);

      /* row c of the true matrix: r := r - V(c,0:c+1) P(0:c+1,c+1:n) - X^T(c,0:c) R(0:c,c+1:n) */
      for (j = 0; j <= c; j++)
        {
          gsl_vector_complex_const_view pj = gsl_matrix_complex_const_subrow (P, j, c + 1, n - c - 1);

          gsl_blas_zaxpy (gsl_complex_negative (gsl_matrix_complex_get (A, c, j)), &pj.vector, &row.vector);
        }

      for (j = 0; j < c; j++)
        {
          gsl_vector_complex_const_view rj = gsl_matrix_complex_const_subrow (A, j, c + 1, n - c - 1);

          gsl_blas_zaxpy (gsl_complex_negative (gsl_matrix_complex_get (X, j, c)), &rj.vector, &row.vector);
        }

      /*
       * Householder transformation of the row: G = I - tau v v^H from the
       * column vector r^H (see gsl_linalg_complex_bidiag_decomp()); the row
       * holds v until x has been computed, and then r = v^H
       */
      for (k = 0; k < n - c - 1; k++)
        gsl_vector_complex_set (&row.vector, k, gsl_complex_conjugate (gsl_vector_complex_get (&row.vector, k)));

      tau = gsl_linalg_complex_householder_transform (&row.vector);
      gsl_vector_complex_set (tau_V, c, tau);
      gsl_vector_set (e, c, GSL_REAL (gsl_matrix_complex_get (A, c, c + 1)));
      gsl_matrix_complex_set (A, c, c + 1, GSL_COMPLEX_ONE);

      /* x = tau A(true)(c+1:m,c+1:n) v */
      gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_ONE, &A2.matrix, &row.vector, GSL_COMPLEX_ZERO, &x.vector);

      for (j = 0; j <= c; j++)
        {
          gsl_vector_complex_const_view pj = gsl_matrix_complex_const_subrow (P, j, c + 1, n - c - 1);
          gsl_vector_complex_const_view vj = gsl_matrix_complex_const_subcolumn (A, j, c + 1, m - c - 1);

          /* p_j v */
          gsl_blas_zdotu (&pj.vector, &row.vector, &s);
          gsl_blas_zaxpy (gsl_complex_negative (s), &vj.vector, &x.vector);
        }

      for (j = 0; j < c; j++)
        {
          gsl_vector_complex_const_view rj = gsl_matrix_complex_const_subrow (A, j, c + 1, n - c - 1);
          gsl_vector_complex_const_view xj = gsl_matrix_complex_const_subrow (X, j, c + 1, m - c - 1);

          /* r_j v */
          gsl_blas_zdotu (&rj.vector, &row.vector, &s);
          gsl_blas_zaxpy (gsl_complex_negative (s), &xj.vector, &x.vector);
        }

      gsl_blas_zscal (tau, &x.vector);

      /* r = v^H */
      for (k = 1; k < n - c - 1; k++)
        gsl_vector_complex_set (&row.vector, k, gsl_complex_conjugate (gsl_vector_complex_get (&row.vector, k)));
    }
}
