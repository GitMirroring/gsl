/* linalg/bbandc.c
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
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>

/*
 * Reduction of a dense M-by-N matrix A, M >= N, to upper band form with
 * Level 3 BLAS, the first stage of a two-stage bidiagonalization (Grosser
 * and Lang, Efficient parallel reduction to bidiagonal form, Parallel
 * Computing 25, 969-986, 1999):
 *
 *   A = U S V^H
 *
 * with U M-by-M and V N-by-N unitary, and S M-by-N upper banded with nb
 * superdiagonals. For each panel of nb columns j:j+b-1,
 *
 * 1) the QR decomposition of A(j:M-1,j:j+b-1) leaves an upper triangle in
 *    the diagonal block, and its Q^H is applied to the columns on the right;
 *
 * 2) the LQ decomposition of A(j:j+b-1,j+b:N-1) leaves a lower triangle in
 *    the block to the right of the diagonal block, and its Q^H is applied
 *    from the right to the rows below.
 *
 * Both are computed with the recursive algorithm of Elmroth and Gustavson
 * (gsl_linalg_complex_QR_decomp_r(), gsl_linalg_complex_LQ_decomp_r()). The two triangles
 * of each panel are the band: S(i,k) is nonzero only for i <= k <= i + nb.
 *
 * Storage: on output the band of A holds S; the Householder vectors of the
 * QR panels are stored below the diagonal (as by gsl_linalg_complex_QR_decomp_r())
 * and those of the LQ panels to the right of the band (as by
 * gsl_linalg_complex_LQ_decomp_r()). The triangular factors of the block reflectors
 * of the panel starting at column j are stored in TU(0:b-1,j:j+b-1) and
 * TV(0:b-1,j:j+b-1), and
 *
 *   U = Q_1 Q_2 ...,   V^H = ... P_2 P_1
 *
 * with Q_k the Q of the QR decomposition of panel k and P_k the Q of its LQ
 * decomposition.
 */

static int bband_check (const gsl_matrix_complex * A, const gsl_matrix_complex * TU, const gsl_matrix_complex * TV);

/*
gsl_linalg_complex_bidiag_band_reduce()
  Reduce a dense matrix to upper band form, A = U S V^H

Inputs: A    - M-by-N matrix, M >= N; on output, the band S and the
               Householder vectors of U (below the diagonal) and of V
               (to the right of the band)
        TU   - (output) block reflector factors of U, nb-by-N, 1 <= nb <= N;
               nb is the number of superdiagonals of S
        TV   - (output) block reflector factors of V, nb-by-N
        work - workspace, nb-by-M

Return: success/error
*/

int
gsl_linalg_complex_bidiag_band_reduce (gsl_matrix_complex * A, gsl_matrix_complex * TU,
                                       gsl_matrix_complex * TV, gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  int status = bband_check(A, TU, TV);

  if (status)
    {
      return status;
    }
  else if (work->size1 != TU->size1 || work->size2 != M)
    {
      GSL_ERROR ("workspace must be nb-by-M", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = TU->size1;
      size_t j;

      for (j = 0; j < N; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - j);
          const size_t nc = N - j - b;        /* columns on the right of the panel */
          gsl_matrix_complex_view Aj = gsl_matrix_complex_submatrix(A, j, j, M - j, b);
          gsl_matrix_complex_view TUj = gsl_matrix_complex_submatrix(TU, 0, j, b, b);

          /* A(j:M,j:j+b) = Q [ R ; 0 ] */
          status = gsl_linalg_complex_QR_decomp_r(&Aj.matrix, &TUj.matrix);
          if (status)
            return status;

          if (nc > 0)
            {
              /* LQ decomposition of the first bl rows of the block on the
                 right: with fewer than b columns left, the remaining rows of
                 the block are already inside the band */
              const size_t bl = GSL_MIN (b, nc);
              const size_t nr = M - j - bl;   /* rows below the LQ panel */
              gsl_matrix_complex_view C = gsl_matrix_complex_submatrix(A, j, j + b, M - j, nc);
              gsl_matrix_complex_view Lj = gsl_matrix_complex_submatrix(A, j, j + b, bl, nc);
              gsl_matrix_complex_view TVj = gsl_matrix_complex_submatrix(TV, 0, j, bl, bl);
              gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(work, 0, 0, b, nc);

              /* A(j:M,j+b:N) := Q^H A(j:M,j+b:N) */
              status = gsl_linalg_complex_QR_QHmat_r(&Aj.matrix, &TUj.matrix, &C.matrix, &W.matrix);
              if (status)
                return status;

              /* A(j:j+bl,j+b:N) = [ L 0 ] P */
              status = gsl_linalg_complex_LQ_decomp_r(&Lj.matrix, &TVj.matrix);
              if (status)
                return status;

              if (nr > 0)
                {
                  gsl_matrix_complex_view D = gsl_matrix_complex_submatrix(A, j + bl, j + b, nr, nc);
                  gsl_matrix_complex_view W2 = gsl_matrix_complex_submatrix(work, 0, 0, bl, nr);

                  /* A(j+bl:M,j+b:N) := A(j+bl:M,j+b:N) P^H */
                  status = gsl_linalg_complex_LQ_matQH_r(&Lj.matrix, &TVj.matrix, &D.matrix, &W2.matrix);
                  if (status)
                    return status;
                }
            }
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_bidiag_band_unpack_B()
  Copy the band matrix S of a decomposition computed by
gsl_linalg_complex_bidiag_band_reduce() into packed band storage

Inputs: A  - matrix from gsl_linalg_complex_bidiag_band_reduce(), M-by-N
        nb - number of superdiagonals of S (rows of TU)
        AB - (output) the leading N-by-N part of S (its other rows are zero)
             in packed band format, N-by-(nb+1): a (0,nb) banded matrix,
             AB(k, nb + i - k) = S(i,k) for max(0,k-nb) <= i <= k; the
             unused elements are set to zero

Return: success/error
*/

int
gsl_linalg_complex_bidiag_band_unpack_B (const gsl_matrix_complex * A, const size_t nb,
                                         gsl_matrix_complex * AB)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (nb == 0 || nb > N)
    {
      GSL_ERROR ("nb must be between 1 and N", GSL_EDOM);
    }
  else if (AB->size1 != N || AB->size2 != nb + 1)
    {
      GSL_ERROR ("AB must be N-by-(nb+1)", GSL_EBADLEN);
    }
  else
    {
      size_t i, k;

      gsl_matrix_complex_set_zero(AB);

      for (k = 0; k < N; ++k)
        {
          const size_t i0 = (k > nb) ? k - nb : 0;

          for (i = i0; i <= k; ++i)
            gsl_matrix_complex_set(AB, k, nb + i - k, gsl_matrix_complex_get(A, i, k));
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_bidiag_band_UHmat()
  Apply U^H of a decomposition computed by gsl_linalg_complex_bidiag_band_reduce()
to the M-by-K matrix B

Inputs: A    - matrix from gsl_linalg_complex_bidiag_band_reduce(), M-by-N
        TU   - block reflector factors of U, nb-by-N
        B    - M-by-K matrix replaced by U^H B on output
        work - workspace, nb-by-K

Return: success/error

Notes:
1) U^H = ... Q_2^H Q_1^H is applied one panel at a time with Level 3 BLAS
*/

int
gsl_linalg_complex_bidiag_band_UHmat (const gsl_matrix_complex * A, const gsl_matrix_complex * TU,
                                      gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = B->size2;
  int status = bband_check(A, TU, TU);

  if (status)
    {
      return status;
    }
  else if (B->size1 != M)
    {
      GSL_ERROR ("B matrix must have M rows", GSL_EBADLEN);
    }
  else if (work->size1 != TU->size1 || work->size2 != K)
    {
      GSL_ERROR ("workspace must be nb-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = TU->size1;
      size_t j;

      for (j = 0; j < N; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - j);
          gsl_matrix_complex_const_view Aj = gsl_matrix_complex_const_submatrix(A, j, j, M - j, b);
          gsl_matrix_complex_const_view TUj = gsl_matrix_complex_const_submatrix(TU, 0, j, b, b);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, j, 0, M - j, K);
          gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(work, 0, 0, b, K);

          status = gsl_linalg_complex_QR_QHmat_r(&Aj.matrix, &TUj.matrix, &Bj.matrix, &W.matrix);
          if (status)
            return status;
        }

      return GSL_SUCCESS;
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/* check the dimensions of a decomposition (A, TU, TV) */
static int
bband_check (const gsl_matrix_complex * A, const gsl_matrix_complex * TU, const gsl_matrix_complex * TV)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (N == 0)
    {
      GSL_ERROR ("N must be positive", GSL_EBADLEN);
    }
  else if (TU->size1 == 0 || TU->size1 > N || TU->size2 != N)
    {
      GSL_ERROR ("TU matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (TV->size1 != TU->size1 || TV->size2 != N)
    {
      GSL_ERROR ("TV matrix must be nb-by-N", GSL_EBADLEN);
    }

  return GSL_SUCCESS;
}
