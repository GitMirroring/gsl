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

Return: success/error
*/

int
gsl_linalg_complex_bidiag_decomp (gsl_matrix_complex * A, gsl_vector_complex * tau_U,
                                  gsl_vector_complex * tau_V)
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
  else
    {
      gsl_vector_complex * tmp = gsl_vector_complex_alloc (M);
      size_t j, k;

      if (tmp == NULL)
        {
          GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
        }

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

      gsl_vector_complex_free (tmp);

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
