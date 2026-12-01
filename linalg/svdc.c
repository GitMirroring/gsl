/* linalg/svdc.c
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
 * Singular value decomposition of complex matrices, A = U S V^H. The
 * matrix is reduced by unitary transformations to a real bidiagonal
 * matrix, to which the implicit QR iteration of the real decomposition is
 * applied (svdstep.c, shared with svd.c): its rotations are real, and are
 * applied to the real and imaginary parts of the columns of U and V, or
 * of the rows of the matrices B and C of gsl_linalg_complex_SV_values().
 */

#include <config.h>
#include <stdlib.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>

#include "svdstep.c"

/*
 * gsl_linalg_complex_SV_values(): two-stage bidiagonalization for
 * N >= SVDC_TWO_STAGE_MIN (at least 6), where it is faster than the
 * one-stage bidiagonalization
 */
#define SVDC_TWO_STAGE_MIN 640

static void svdc_column (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S);
static int svdc_decomp_tall (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S,
                             gsl_vector * f, gsl_matrix_complex * work);
static int svdc_bidiag_blocked (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S,
                                gsl_vector * f, gsl_matrix_complex * work);
static int svdc_wide (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S,
                      gsl_matrix_complex * work);
static int svdc_values_onestage (gsl_matrix_complex * A, gsl_matrix_complex * B, gsl_matrix_complex * C,
                                 gsl_vector * S, gsl_vector * f, gsl_vector_complex * tU,
                                 gsl_vector_complex * tV, gsl_matrix_complex * work);

/*
gsl_linalg_complex_SV_decomp()
  Singular value decomposition of a complex M-by-N matrix, A = U S V^H

Inputs: A    - M-by-N matrix; on output, U (M-by-N)
        V    - (output) N-by-N unitary matrix V (not V^H)
        S    - (output) singular values in decreasing order, length N
        work - workspace, nb-by-L with L >= 2*max(M,N) + 4*min(M,N); its
               number of rows nb >= 1 is the number of Householder
               transformations which are applied together (32 is a
               suitable value)

Return: success/error

Notes:
1) The matrix is reduced to real bidiagonal form
(gsl_linalg_complex_bidiag_decomp()), U and V are formed from the
Householder vectors in panels of nb, and the implicit QR iteration is
applied to the bidiagonal matrix; its rotations are real, and are applied
to the real and imaginary parts of the columns of U and V

2) For M < N, see gsl_linalg_SV_decomp(): S_i = 0 and column i of U is
zero for i >= M, and the last N - M columns of V are an orthonormal basis
of the null space of A

3) The workspace is that of gsl_linalg_SV_decomp2(); there is no complex
counterpart of gsl_linalg_SV_decomp() with a vector workspace
*/

int
gsl_linalg_complex_SV_decomp (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S,
                              gsl_matrix_complex * work)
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
  else if (M < N)
    {
      return svdc_wide (A, V, S, work);
    }
  else if (N == 1)
    {
      svdc_column (A, V, S);
      return GSL_SUCCESS;
    }
  else
    {
      /* the superdiagonal: the real parts of the last N elements of the first
         row of the workspace (svdc_bidiag_blocked() uses the others) */
      gsl_vector_view f = gsl_vector_view_array_with_stride (work->data + 2 * (work->size2 - N), 2, N - 1);

      return svdc_decomp_tall (A, V, S, &f.vector, work);
    }
}

/*
gsl_linalg_complex_SV_values()
  Singular values of a complex M-by-N matrix A, M >= N, without the
singular vectors; optionally U^H B and V^H C for matrices B and C, where
A = U S V^H

Inputs: A    - M-by-N matrix, M >= N; destroyed on output
        B    - M-by-KB matrix, or NULL; on output, the first N rows are
               U^H B, and rows N to M-1 are the components of B orthogonal
               to the range of A
        C    - N-by-KC matrix, or NULL; on output, V^H C
        S    - (output) singular values in decreasing order, length N
        work - workspace, nb-by-L with L >= 2*N + max(M + 2*N + 2, KB, KC); nb
               is the band width of the two-stage bidiagonalization

Return: success/error

Notes:
1) See gsl_linalg_SV_values(). The bidiagonal matrix of the second stage
is real, and the real rotations of its QR iteration are applied to the
rows of B and C

2) The singular vectors are determined up to a common phase factor of each
pair (u_i, v_i), and so are the rows of U^H B and V^H C
*/

int
gsl_linalg_complex_SV_values (gsl_matrix_complex * A, gsl_matrix_complex * B, gsl_matrix_complex * C,
                              gsl_vector * S, gsl_matrix_complex * work)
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
  else if (work->size1 == 0 || work->size2 < 2 * N + GSL_MAX (M + 2 * N + 2, GSL_MAX (KB, KC)))
    {
      GSL_ERROR ("workspace must be nb-by-L with L >= 2*N + max(M + 2*N + 2, KB, KC)", GSL_EBADLEN);
    }
  else if (N == 1)
    {
      /*
       * a column vector a = H (beta e_1): S = |beta|, U = (beta / |beta|) H e_1,
       * V = 1, and U^H B = conj(beta / |beta|) (H^H B)
       */
      gsl_vector_complex_view c = gsl_matrix_complex_column (A, 0);
      const gsl_complex tau = gsl_linalg_complex_householder_transform (&c.vector);
      const gsl_complex beta = gsl_matrix_complex_get (A, 0, 0);
      const double abeta = gsl_complex_abs (beta);

      if (B != NULL)
        {
          gsl_linalg_complex_householder_hm (gsl_complex_conjugate (tau), &c.vector, B);

          if (abeta > 0.0)
            {
              gsl_vector_complex_view b0 = gsl_matrix_complex_row (B, 0);
              gsl_vector_complex_scale (&b0.vector, gsl_complex_conjugate (gsl_complex_div_real (beta, abeta)));
            }
        }

      gsl_vector_set (S, 0, abeta);

      return GSL_SUCCESS;
    }
  else if (N < SVDC_TWO_STAGE_MIN)
    {
      /* small matrices: one-stage bidiagonalization (gsl_linalg_complex_bidiag_decomp()) */
      /* the Householder scalars and the superdiagonal (real parts) in the
         last 3*N elements of the first row of the workspace */
      const size_t L = work->size2;
      gsl_vector_complex_view tU = gsl_matrix_complex_subrow (work, 0, L - 3 * N, N);
      gsl_vector_complex_view tV = gsl_matrix_complex_subrow (work, 0, L - 2 * N, N - 1);
      gsl_vector_view f = gsl_vector_view_array_with_stride (work->data + 2 * (L - N), 2, N - 1);
      gsl_matrix_complex_view wb = gsl_matrix_complex_submatrix (work, 0, 0, work->size1, M + N + 2);

      return svdc_values_onestage (A, B, C, S, &f.vector, &tU.vector, &tV.vector, &wb.matrix);
    }
  else
    {
      /*
       * see gsl_linalg_SV_values(); for N < 6 the band matrix and the
       * workspace of its bidiagonalization are small local arrays
       */
      const size_t nbe = (N >= 6) ? GSL_MIN (work->size1, (N - 4) / 2) : 1;
      double buf[2 * 5 * 6];
      gsl_matrix_complex_view AB = (N >= 6) ? gsl_matrix_complex_submatrix (A, 0, 0, N, nbe + 1)
                                            : gsl_matrix_complex_view_array (buf, N, 2);
      gsl_matrix_complex_view W2 = (N >= 6) ? gsl_matrix_complex_submatrix (A, 0, nbe + 1, N, nbe + 3)
                                            : gsl_matrix_complex_view_array (buf + 4 * N, N, 4);
      gsl_matrix_complex_view TU = gsl_matrix_complex_submatrix (work, 0, 0, nbe, N);
      gsl_matrix_complex_view TV = gsl_matrix_complex_submatrix (work, 0, N, nbe, N);
      gsl_matrix_complex_view W = gsl_matrix_complex_submatrix (work, 0, 2 * N, nbe, work->size2 - 2 * N);
      gsl_matrix_complex_view Bt;
      gsl_matrix_view Br, Cr;
      gsl_vector_view f;
      int status;
      size_t i, k;

      /* A = U1 S1 V1^H, S1 with nbe superdiagonals */
      {
        gsl_matrix_complex_view W1 = gsl_matrix_complex_submatrix (&W.matrix, 0, 0, nbe, M);

        status = gsl_linalg_complex_bidiag_band_reduce (A, &TU.matrix, &TV.matrix, &W1.matrix);
        if (status)
          return status;
      }

      if (B != NULL)
        {
          gsl_matrix_complex_view W1 = gsl_matrix_complex_submatrix (&W.matrix, 0, 0, nbe, KB);

          status = gsl_linalg_complex_bidiag_band_UHmat (A, &TU.matrix, B, &W1.matrix);
          if (status)
            return status;

          Bt = gsl_matrix_complex_submatrix (B, 0, 0, N, KB);
        }

      if (C != NULL)
        {
          gsl_matrix_complex_view W1 = gsl_matrix_complex_submatrix (&W.matrix, 0, 0, nbe, KC);

          status = gsl_linalg_complex_bidiag_band_VHmat (A, &TV.matrix, C, &W1.matrix);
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
              gsl_matrix_complex_set (&W.matrix, e % nbe, e / nbe, gsl_matrix_complex_get (A, i, k));
            }
        }

      gsl_matrix_complex_set_zero (&AB.matrix);

      for (k = 0; k < N; ++k)
        {
          const size_t i0 = (k > nbe) ? k - nbe : 0;

          for (i = i0; i <= k; ++i)
            {
              const size_t e = k * (nbe + 1) + (nbe + i - k);
              gsl_matrix_complex_set (&AB.matrix, k, nbe + i - k,
                                      gsl_matrix_complex_get (&W.matrix, e % nbe, e / nbe));
            }
        }

      /* the superdiagonal, in the real parts of the first row of the workspace (now free) */
      f = gsl_vector_view_array_with_stride (work->data, 2, N - 1);

      /* S1 = Q2 B2 P2^H, B2 real bidiagonal */
      status = gsl_linalg_complex_bidiag_band_decomp (N, 0, nbe, &AB.matrix, S, &f.vector,
                                                      (B != NULL) ? &Bt.matrix : NULL, C, &W2.matrix);
      if (status)
        return status;

      /* B and C as real matrices of twice the number of columns: the
         rotations of the QR iteration are real */
      if (B != NULL)
        Br = gsl_matrix_view_array_with_tda (B->data, N, 2 * KB, 2 * B->tda);

      if (C != NULL)
        Cr = gsl_matrix_view_array_with_tda (C->data, N, 2 * KC, 2 * C->tda);

      return svd_values_finish (S, &f.vector, (B != NULL && KB > 0) ? &Br.matrix : NULL,
                                (C != NULL && KC > 0) ? &Cr.matrix : NULL);
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/* SVD of a complex column vector (N = 1): S = || a ||, U = a / || a ||, V = 1 */
static void
svdc_column (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S)
{
  gsl_vector_complex_view column = gsl_matrix_complex_column (A, 0);
  const double norm = gsl_blas_dznrm2 (&column.vector);

  gsl_vector_set (S, 0, norm);
  gsl_matrix_complex_set (V, 0, 0, GSL_COMPLEX_ONE);

  if (norm != 0.0)
    gsl_blas_zdscal (1.0 / norm, &column.vector);
}

/*
svdc_decomp_tall()
  SVD of a complex M-by-N matrix, M >= N >= 2

Inputs: A    - M-by-N matrix; on output, U
        V    - (output) N-by-N matrix V
        S    - (output) singular values in decreasing order
        f    - workspace, length N-1 (real)
        work - workspace of svdc_bidiag_blocked()
*/

static int
svdc_decomp_tall (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S, gsl_vector * f,
                  gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_view Ar, Vr;
  int status;
  size_t i, j;

  status = svdc_bidiag_blocked (A, V, S, f, work);
  if (status)
    return status;

  /* U and V as real matrices with 2*N columns, for the real rotations */
  Ar = gsl_matrix_view_array_with_tda (A->data, M, 2 * N, 2 * A->tda);
  Vr = gsl_matrix_view_array_with_tda (V->data, N, 2 * N, 2 * V->tda);

  status = svd_bidiag_iterate (S, f, &Ar.matrix, &Vr.matrix, NULL, NULL, 2);
  if (status)
    return status;

  /* Make singular values positive by reflections if necessary */
  for (j = 0; j < N; j++)
    {
      const double Sj = gsl_vector_get (S, j);

      if (Sj < 0.0)
        {
          gsl_vector_complex_view vj = gsl_matrix_complex_column (V, j);

          gsl_blas_zdscal (-1.0, &vj.vector);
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
          gsl_vector_swap_elements (S, i, i_max);
          gsl_matrix_complex_swap_columns (A, i, i_max);
          gsl_matrix_complex_swap_columns (V, i, i_max);
        }
    }

  return GSL_SUCCESS;
}

/*
svdc_bidiag_blocked()
  Bidiagonalization A = U B V^H of a complex M-by-N matrix, M >= N >= 2,
with U and V formed from the Householder vectors with Level 3 BLAS; see
svd_bidiag_blocked()

Inputs: A    - M-by-N matrix; on output, U (M-by-N)
        V    - (output) N-by-N matrix V
        S    - (output) diagonal of B (real), length N
        f    - (output) superdiagonal of B (real), length N-1
        work - workspace, nb-by-L with L >= 2*M + 4*N, used as by
               svd_bidiag_blocked()
*/

static int
svdc_bidiag_blocked (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S, gsl_vector * f,
                     gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t Np = N - 1;                       /* number of Householder vectors of V */
  const size_t nb = GSL_MIN (work->size1, N);
  gsl_vector_complex_view tU = gsl_matrix_complex_subrow (work, 0, work->size2 - 3 * N, N);
  gsl_vector_complex_view tV = gsl_matrix_complex_subrow (work, 0, work->size2 - 2 * N, N - 1);
  gsl_matrix_complex_view wb = gsl_matrix_complex_submatrix (work, 0, 0, work->size1, M + N + 2);
  int status;
  size_t i, j;

  status = gsl_linalg_complex_bidiag_decomp (A, &tU.vector, &tV.vector, &wb.matrix);
  if (status)
    return status;

  /* V = diag(1, V'), V'(j:,j:) := Q_j^H V'(j:,j:) from the last panel */
  gsl_matrix_complex_set_identity (V);

  j = ((Np - 1) / nb) * nb;

  for (;;)
    {
      const size_t b = GSL_MIN (nb, Np - j);
      const size_t n = Np - j;
      gsl_matrix_complex_const_view Y = gsl_matrix_complex_const_submatrix (A, j, j + 1, b, n);
      gsl_vector_complex_const_view tau = gsl_vector_complex_const_subvector (&tV.vector, j, b);
      gsl_matrix_complex_view T = gsl_matrix_complex_submatrix (work, 0, 0, b, b);
      gsl_matrix_complex_view W = gsl_matrix_complex_submatrix (work, 0, 2 * nb, b, n);
      gsl_matrix_complex_view Vj = gsl_matrix_complex_submatrix (V, j + 1, j + 1, n, n);

      status = gsl_linalg_complex_LQ_T (&Y.matrix, &tau.vector, &T.matrix);
      if (status)
        return status;

      status = gsl_linalg_complex_LQ_QHmat_r (&Y.matrix, &T.matrix, &Vj.matrix, &W.matrix);
      if (status)
        return status;

      if (j == 0)
        break;

      j -= nb;
    }

  /* diagonal and superdiagonal of B */
  status = gsl_linalg_complex_bidiag_unpack_B (A, S, f);
  if (status)
    return status;

  /* U, in place, from the last panel */
  j = ((N - 1) / nb) * nb;

  for (;;)
    {
      const size_t b = GSL_MIN (nb, N - j);
      const size_t m = M - j;
      const size_t nc = N - j - b;
      gsl_matrix_complex_view Y = gsl_matrix_complex_submatrix (A, j, j, m, b);
      gsl_matrix_complex_view Y1 = gsl_matrix_complex_submatrix (A, j, j, b, b);
      gsl_vector_complex_const_view tau = gsl_vector_complex_const_subvector (&tU.vector, j, b);
      gsl_matrix_complex_view T = gsl_matrix_complex_submatrix (work, 0, 0, b, b);
      gsl_matrix_complex_view W = gsl_matrix_complex_submatrix (work, 0, nb, b, b);
      size_t k;

      status = gsl_linalg_complex_QR_T (&Y.matrix, &tau.vector, &T.matrix);
      if (status)
        return status;

      /* columns on the right: [ 0 ; Q' ] := Q_j [ 0 ; Q' ] */
      if (nc > 0)
        {
          gsl_matrix_complex_view C = gsl_matrix_complex_submatrix (A, j, j + b, m, nc);
          gsl_matrix_complex_view C1 = gsl_matrix_complex_submatrix (A, j, j + b, b, nc);
          gsl_matrix_complex_view Wc = gsl_matrix_complex_submatrix (work, 0, 2 * nb, b, nc);

          gsl_matrix_complex_set_zero (&C1.matrix);

          status = gsl_linalg_complex_QR_Qmat_r (&Y.matrix, &T.matrix, &C.matrix, &Wc.matrix);
          if (status)
            return status;
        }

      /* W = T Y1^H */
      gsl_matrix_complex_set_zero (&W.matrix);
      gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, &W.matrix, &T.matrix);
      gsl_blas_ztrmm (CblasRight, CblasLower, CblasConjTrans, CblasUnit, GSL_COMPLEX_ONE, &Y1.matrix, &W.matrix);

      /* Y2 := -Y2 W */
      if (m > b)
        {
          gsl_matrix_complex_view Y2 = gsl_matrix_complex_submatrix (A, j + b, j, m - b, b);
          gsl_blas_ztrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE,
                          &W.matrix, &Y2.matrix);
        }

      /* Y1 := I - Y1 W */
      gsl_blas_ztrmm (CblasLeft, CblasLower, CblasNoTrans, CblasUnit, GSL_COMPLEX_ONE, &Y1.matrix, &W.matrix);

      for (i = 0; i < b; i++)
        {
          for (k = 0; k < b; k++)
            {
              const gsl_complex w = gsl_matrix_complex_get (&W.matrix, i, k);
              gsl_matrix_complex_set (&Y1.matrix, i, k, gsl_complex_rect (((i == k) ? 1.0 : 0.0) - GSL_REAL (w), -GSL_IMAG (w)));
            }
        }

      if (j == 0)
        break;

      j -= nb;
    }

  return GSL_SUCCESS;
}

/*
svdc_wide()
  SVD of a complex M-by-N matrix with M < N, from that of A^H; see
svd_wide()

Inputs: A    - M-by-N matrix, M < N; on output, U in the first M columns,
               the others zero
        V    - (output) N-by-N unitary matrix
        S    - (output) singular values, length N; S(M:N-1) = 0
        work - workspace of gsl_linalg_complex_SV_decomp()

Notes:
1) A^H = U' S' V'^H gives A = V' S' U'^H: U = V' (M-by-M) and the first M
columns of V are U'. The QR decomposition U' = Q R, where R is diagonal
with elements +/-1 up to rounding (the Householder transformations give a
real diagonal), completes them to the unitary matrix V = Q; column i of U
is multiplied by R(i,i)
*/

static int
svdc_wide (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S, gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_complex_view AT = gsl_matrix_complex_submatrix (V, 0, 0, N, M);
  gsl_matrix_complex_view U = gsl_matrix_complex_submatrix (A, 0, 0, M, M);
  gsl_vector_view s = gsl_vector_subvector (S, 0, M);
  gsl_vector_complex_view tau = gsl_matrix_complex_column (A, M);
  int status;
  size_t i, k;

  gsl_matrix_complex_conjtrans_memcpy (&AT.matrix, A);

  status = gsl_linalg_complex_SV_decomp (&AT.matrix, &U.matrix, &s.vector, work);
  if (status)
    return status;

  gsl_linalg_complex_QR_decomp (&AT.matrix, &tau.vector);

  for (i = 0; i < M; ++i)
    {
      if (GSL_REAL (gsl_matrix_complex_get (V, i, i)) < 0.0)
        {
          gsl_vector_complex_view ui = gsl_matrix_complex_column (&U.matrix, i);
          gsl_blas_zdscal (-1.0, &ui.vector);
        }
    }

  /* V := Q, generated in place from the Householder vectors in V(:,0:M-1) */
  {
    gsl_matrix_complex_view V2 = gsl_matrix_complex_submatrix (V, 0, M, N, N - M);

    gsl_matrix_complex_set_zero (&V2.matrix);
    for (k = 0; k < N - M; ++k)
      gsl_matrix_complex_set (V, M + k, M + k, GSL_COMPLEX_ONE);
  }

  for (i = M; i-- > 0; )
    {
      const gsl_complex ti = gsl_vector_complex_get (&tau.vector, i);
      gsl_vector_complex_view vi = gsl_matrix_complex_subcolumn (V, i, i, N - i);
      gsl_matrix_complex_view m = gsl_matrix_complex_submatrix (V, i, i + 1, N - i, N - i - 1);

      /* apply H_i to the columns i+1:N-1 generated so far */
      gsl_linalg_complex_householder_hm (ti, &vi.vector, &m.matrix);

      /* column i of Q = H_i e_i = e_i - tau_i v_i */
      for (k = i + 1; k < N; ++k)
        gsl_matrix_complex_set (V, k, i, gsl_complex_negative (gsl_complex_mul (ti, gsl_matrix_complex_get (V, k, i))));

      gsl_matrix_complex_set (V, i, i, gsl_complex_sub (GSL_COMPLEX_ONE, ti));

      for (k = 0; k < i; ++k)
        gsl_matrix_complex_set (V, k, i, GSL_COMPLEX_ZERO);
    }

  /* zero singular values and columns of U beyond M */
  {
    gsl_matrix_complex_view A2 = gsl_matrix_complex_submatrix (A, 0, M, M, N - M);
    gsl_vector_view s2 = gsl_vector_subvector (S, M, N - M);

    gsl_matrix_complex_set_zero (&A2.matrix);
    gsl_vector_set_zero (&s2.vector);
  }

  return GSL_SUCCESS;
}

/*
svdc_values_onestage()
  gsl_linalg_complex_SV_values() with the one-stage bidiagonalization
A = U_B B_d V_B^H of gsl_linalg_complex_bidiag_decomp(), N >= 2

Inputs: A  - M-by-N matrix; destroyed
        B  - M-by-KB matrix replaced by U^H B, or NULL
        C  - N-by-KC matrix replaced by V^H C, or NULL
        S  - (output) singular values, length N
        f  - workspace, length N-1 (real)
        tU - workspace, length N
        tV - workspace, length N-1
        work - workspace of gsl_linalg_complex_bidiag_decomp()
*/

static int
svdc_values_onestage (gsl_matrix_complex * A, gsl_matrix_complex * B, gsl_matrix_complex * C, gsl_vector * S,
                      gsl_vector * f, gsl_vector_complex * tU, gsl_vector_complex * tV,
                      gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_view Br, Cr;
  int status;
  size_t j, k;

  status = gsl_linalg_complex_bidiag_decomp (A, tU, tV, work);
  if (status)
    return status;

  /* B <= U_B^H B = ... H_1^H H_0^H B */
  if (B != NULL)
    {
      for (j = 0; j < N; j++)
        {
          gsl_vector_complex_const_view v = gsl_matrix_complex_const_subcolumn (A, j, j, M - j);
          gsl_matrix_complex_view m = gsl_matrix_complex_submatrix (B, j, 0, M - j, B->size2);

          gsl_linalg_complex_householder_hm (gsl_complex_conjugate (gsl_vector_complex_get (tU, j)), &v.vector, &m.matrix);
        }
    }

  /* C <= V_B^H C = ... G_1^H G_0^H C, G_j = I - tau_j v v^H with v = y_j^H */
  if (C != NULL)
    {
      for (j = 0; j + 1 < N; j++)
        {
          gsl_vector_complex_view y = gsl_matrix_complex_subrow (A, j, j + 1, N - j - 1);
          gsl_matrix_complex_view m = gsl_matrix_complex_submatrix (C, j + 1, 0, N - j - 1, C->size2);

          /* v = y^H, in place: the element y(0) (real) is the superdiagonal of B */
          for (k = 1; k < N - j - 1; k++)
            gsl_vector_complex_set (&y.vector, k, gsl_complex_conjugate (gsl_vector_complex_get (&y.vector, k)));

          gsl_linalg_complex_householder_hm (gsl_complex_conjugate (gsl_vector_complex_get (tV, j)), &y.vector, &m.matrix);
        }
    }

  status = gsl_linalg_complex_bidiag_unpack_B (A, S, f);
  if (status)
    return status;

  if (B != NULL && B->size2 > 0)
    Br = gsl_matrix_view_array_with_tda (B->data, N, 2 * B->size2, 2 * B->tda);

  if (C != NULL && C->size2 > 0)
    Cr = gsl_matrix_view_array_with_tda (C->data, N, 2 * C->size2, 2 * C->tda);

  return svd_values_finish (S, f, (B != NULL && B->size2 > 0) ? &Br.matrix : NULL,
                            (C != NULL && C->size2 > 0) ? &Cr.matrix : NULL);
}
