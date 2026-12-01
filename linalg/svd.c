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
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>

#include <gsl/gsl_linalg.h>

#include "svdstep.c"

/*
 * gsl_linalg_SV_values(): two-stage bidiagonalization for N >= SVD_TWO_STAGE_MIN
 * (at least 6), where it is faster than the one-stage bidiagonalization
 */
#define SVD_TWO_STAGE_MIN 500

/* the same for gsl_linalg_complex_SV_values() */
#define SVDC_TWO_STAGE_MIN 640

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

static int svd_wide (gsl_matrix * A, gsl_matrix * X, gsl_matrix * V, gsl_vector * S,
                     gsl_vector * work, const int method);
static int svd_bidiag_iterate (gsl_vector * S, gsl_vector * f, gsl_matrix * U, gsl_matrix * V,
                               gsl_matrix * C, gsl_matrix * D, const size_t es);
static int svd_values_finish (gsl_vector * S, gsl_vector * f, gsl_matrix * C, gsl_matrix * D);
static void svd_column (gsl_matrix * A, gsl_matrix * V, gsl_vector * S);
static int svd_decomp_tall (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, gsl_vector * f,
                            gsl_matrix * work);
static int svd_bidiag_blocked (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, gsl_vector * f,
                               gsl_matrix * work);
static void svdc_column (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S);
static int svdc_decomp_tall (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S,
                             gsl_vector * f, gsl_matrix_complex * work);
static int svdc_bidiag_blocked (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S,
                                gsl_vector * f, gsl_matrix_complex * work);
static int svdc_wide (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S,
                      gsl_matrix_complex * work);
static int svdc_values_onestage (gsl_matrix_complex * A, gsl_matrix_complex * B, gsl_matrix_complex * C,
                                 gsl_vector * S, gsl_vector * f, gsl_vector_complex * tU,
                                 gsl_vector_complex * tV);
static int svd_values_onestage (gsl_matrix * A, gsl_matrix * B, gsl_matrix * C, gsl_vector * S,
                                gsl_vector * f);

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
      return svd_wide (A, NULL, V, S, work, SVD_GOLUB_REINSCH);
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

      return svd_decomp_tall (A, V, S, &f.vector, NULL);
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

      status = gsl_linalg_SV_decomp2 (A, V, S, mwork);

      gsl_matrix_free (mwork);

      return status;
    }
}

/*
gsl_linalg_SV_decomp2()
  Singular value decomposition A = U S V^T, as gsl_linalg_SV_decomp(),
with a workspace which allows U and V to be formed with Level 3 BLAS

Inputs: A    - M-by-N matrix; on output, U
        V    - (output) N-by-N matrix V
        S    - (output) singular values in decreasing order, length N
        work - workspace, nb-by-L with L >= 2*max(M,N) + 4*min(M,N); its
               number of rows nb >= 1 is the number of Householder
               transformations which are applied together (32 is a
               suitable value)

Return: success/error

Notes:
1) The matrix is reduced to bidiagonal form (gsl_linalg_bidiag_decomp()),
U and V are formed from the Householder vectors in panels of nb, with the
block reflectors of gsl_linalg_QR_T() and gsl_linalg_LQ_T(), and the
implicit QR iteration is applied to the bidiagonal matrix, its rotations
being accumulated in U and V

2) For M < N, see gsl_linalg_SV_decomp()
*/

int
gsl_linalg_SV_decomp2 (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, gsl_matrix * work)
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
      return svd_wide (A, work, V, S, NULL, SVD_GOLUB_REINSCH2);
    }
  else if (N == 1)
    {
      svd_column (A, V, S);
      return GSL_SUCCESS;
    }
  else if (N < SVD_BLOCK_MIN)
    {
      gsl_vector_view f = gsl_matrix_subrow (work, 0, 0, N - 1);

      return svd_decomp_tall (A, V, S, &f.vector, NULL);
    }
  else
    {
      /* the superdiagonal, after the workspace of svd_bidiag_blocked() */
      const size_t nbe = GSL_MIN (work->size1, N);
      gsl_vector_view f = gsl_matrix_subrow (work, 0, 2 * nbe + 3 * N, N - 1);

      return svd_decomp_tall (A, V, S, &f.vector, work);
    }
}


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
      /* the superdiagonal: the real parts of the elements of the first row
         of the workspace after those used by svdc_bidiag_blocked() */
      const size_t nbe = GSL_MIN (work->size1, N);
      gsl_vector_view f = gsl_vector_view_array_with_stride (work->data + 2 * (2 * nbe + 3 * N), 2, N - 1);

      return svdc_decomp_tall (A, V, S, &f.vector, work);
    }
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
        work - workspace, nb-by-L with L >= 2*N + max(2*N, M, KB, KC); its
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
  else if (work->size1 == 0 || work->size2 < 2 * N + GSL_MAX (GSL_MAX (2 * N, M), GSL_MAX (KB, KC)))
    {
      GSL_ERROR ("workspace must be nb-by-L with L >= 2*N + max(2*N, M, KB, KC)", GSL_EBADLEN);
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
  else if (N < SVD_TWO_STAGE_MIN)
    {
      /* small matrices: one-stage bidiagonalization (gsl_linalg_bidiag_decomp()) */
      gsl_vector_view f = gsl_matrix_subrow (work, 0, 0, N - 1);

      return svd_values_onestage (A, B, C, S, &f.vector);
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
        work - workspace, nb-by-L with L >= 2*N + max(2*N, M, KB, KC); nb is
               the band width of the two-stage bidiagonalization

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
  else if (work->size1 == 0 || work->size2 < 2 * N + GSL_MAX (GSL_MAX (2 * N, M), GSL_MAX (KB, KC)))
    {
      GSL_ERROR ("workspace must be nb-by-L with L >= 2*N + max(2*N, M, KB, KC)", GSL_EBADLEN);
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
      gsl_vector_complex_view tU = gsl_matrix_complex_subrow (work, 0, 0, N);
      gsl_vector_complex_view tV = gsl_matrix_complex_subrow (work, 0, N, N - 1);
      gsl_vector_view f = gsl_vector_view_array_with_stride (work->data + 4 * N, 2, N - 1);

      return svdc_values_onestage (A, B, C, S, &f.vector, &tU.vector, &tV.vector);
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

/* Modified algorithm which is better for M>>N */

int
gsl_linalg_SV_decomp_mod (gsl_matrix * A,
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
      return svd_wide (A, X, V, S, work, SVD_MODIFIED);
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
      return svd_wide (A, NULL, Q, S, NULL, SVD_JACOBI);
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

                  gsl_vector_set(S, j, fabs(cosine) * abserr_a + fabs(sine) * abserr_b);
                  gsl_vector_set(S, k, fabs(sine) * abserr_a + fabs(cosine) * abserr_b);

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

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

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
        f    - workspace, length N-1
        work - workspace of svd_bidiag_blocked(), or NULL: U and V are then
               formed one Householder transformation at a time
               (gsl_linalg_bidiag_unpack2())
*/

static int
svd_decomp_tall (gsl_matrix * A, gsl_matrix * V, gsl_vector * S, gsl_vector * f, gsl_matrix * work)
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
        f    - (output) superdiagonal of B, length N-1 (may be part of the
               first row of work, from column 2*nb + 3*N)
        work - workspace, nb-by-L with L >= 2*nb + 3*N, where nb is
               min(work->size1, N): columns 0 to nb-1 hold the triangular
               factor T of a panel, nb to 2*nb-1 a second nb-by-nb matrix,
               2*nb to 2*nb+N-1 the workspace of the block reflector, and
               the first row from column 2*nb+N the Householder scalars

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
  gsl_vector_view tU = gsl_matrix_subrow (work, 0, 2 * nb + N, N);
  gsl_vector_view tV = gsl_matrix_subrow (work, 0, 2 * nb + 2 * N, N - 1);
  int status;
  size_t i, j;

  status = gsl_linalg_bidiag_decomp (A, &tU.vector, &tV.vector);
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
  j = ((N - 1) / nb) * nb;    /* first column of the last panel */

  for (;;)
    {
      const size_t b = GSL_MIN (nb, N - j);
      const size_t m = M - j;
      const size_t nc = N - j - b;
      gsl_matrix_view Y = gsl_matrix_submatrix (A, j, j, m, b);
      gsl_matrix_view Y1 = gsl_matrix_submatrix (A, j, j, b, b);
      gsl_vector_const_view tau = gsl_vector_const_subvector (&tU.vector, j, b);
      gsl_matrix_view T = gsl_matrix_submatrix (work, 0, 0, b, b);
      gsl_matrix_view W = gsl_matrix_submatrix (work, 0, nb, b, b);
      size_t k;

      status = gsl_linalg_QR_T (&Y.matrix, &tau.vector, &T.matrix);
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
        work - workspace, nb-by-L with L >= 2*nb + 3*N, where nb is
               min(work->size1, N)
*/

static int
svdc_bidiag_blocked (gsl_matrix_complex * A, gsl_matrix_complex * V, gsl_vector * S, gsl_vector * f,
                     gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t Np = N - 1;                       /* number of Householder vectors of V */
  const size_t nb = GSL_MIN (work->size1, N);
  gsl_vector_complex_view tU = gsl_matrix_complex_subrow (work, 0, 2 * nb + N, N);
  gsl_vector_complex_view tV = gsl_matrix_complex_subrow (work, 0, 2 * nb + 2 * N, N - 1);
  int status;
  size_t i, j;

  status = gsl_linalg_complex_bidiag_decomp (A, &tU.vector, &tV.vector);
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
*/

static int
svdc_values_onestage (gsl_matrix_complex * A, gsl_matrix_complex * B, gsl_matrix_complex * C, gsl_vector * S,
                      gsl_vector * f, gsl_vector_complex * tU, gsl_vector_complex * tV)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_view Br, Cr;
  int status;
  size_t j, k;

  status = gsl_linalg_complex_bidiag_decomp (A, tU, tV);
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

/*
svd_values_onestage()
  gsl_linalg_SV_values() with the one-stage bidiagonalization
A = U_B B_d V_B^T of gsl_linalg_bidiag_decomp(), N >= 2

Inputs: A - M-by-N matrix; destroyed
        B - M-by-KB matrix replaced by U^T B, or NULL
        C - N-by-KC matrix replaced by V^T C, or NULL
        S - (output) singular values, length N
        f - workspace, length N-1
*/

static int
svd_values_onestage (gsl_matrix * A, gsl_matrix * B, gsl_matrix * C, gsl_vector * S, gsl_vector * f)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_view Bt;
  int status;
  size_t j;

  /* Householder scalars of U_B in S, of V_B in f */
  status = gsl_linalg_bidiag_decomp (A, S, f);
  if (status)
    return status;

  /* B <= U_B^T B */
  if (B != NULL)
    {
      for (j = 0; j < N; j++)
        {
          gsl_vector_const_view v = gsl_matrix_const_subcolumn (A, j, j, M - j);
          gsl_matrix_view m = gsl_matrix_submatrix (B, j, 0, M - j, B->size2);

          gsl_linalg_householder_hm (gsl_vector_get (S, j), &v.vector, &m.matrix);
        }

      Bt = gsl_matrix_submatrix (B, 0, 0, N, B->size2);
    }

  /* C <= V_B^T C */
  if (C != NULL)
    {
      for (j = 0; j + 1 < N; j++)
        {
          gsl_vector_const_view v = gsl_matrix_const_subrow (A, j, j + 1, N - j - 1);
          gsl_matrix_view m = gsl_matrix_submatrix (C, j + 1, 0, N - j - 1, C->size2);

          gsl_linalg_householder_hm (gsl_vector_get (f, j), &v.vector, &m.matrix);
        }
    }

  /* diagonal and superdiagonal of the bidiagonal matrix */
  status = gsl_linalg_bidiag_unpack_B (A, S, f);
  if (status)
    return status;

  return svd_values_finish (S, f, (B != NULL) ? &Bt.matrix : NULL, C);
}

/*
svd_values_finish()
  Singular values of a real upper bidiagonal matrix B2 = (S, f), and the
products with matrices of its singular vectors: B2 = U2 S V2^T

Inputs: S - diagonal of B2, length N >= 2; on output, the singular values
            in decreasing order
        f - superdiagonal of B2, length N-1; destroyed
        C - matrix with N rows replaced by U2^T C, or NULL
        D - matrix with N rows replaced by V2^T D, or NULL

Return: success/error
*/

static int
svd_values_finish (gsl_vector * S, gsl_vector * f, gsl_matrix * C, gsl_matrix * D)
{
  const size_t N = S->size;
  int status = svd_bidiag_iterate (S, f, NULL, NULL, C, D, 1);
  size_t i, j;

  if (status)
    return status;

  /* singular values are made positive by reflections of the columns of V2 */
  for (j = 0; j < N; j++)
    {
      const double Sj = gsl_vector_get (S, j);

      if (Sj < 0.0)
        {
          gsl_vector_set (S, j, -Sj);

          if (D != NULL)
            {
              gsl_vector_view row = gsl_matrix_row (D, j);
              gsl_vector_scale (&row.vector, -1.0);
            }
        }
    }

  /* sort into decreasing order */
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

          if (C != NULL)
            gsl_matrix_swap_rows (C, i, i_max);

          if (D != NULL)
            gsl_matrix_swap_rows (D, i, i_max);
        }
    }

  return GSL_SUCCESS;
}

/*
svd_bidiag_iterate()
  Implicit QR iteration on an upper bidiagonal matrix B = (S, f)

Inputs: S - diagonal of B, length N >= 2; on output, the singular values
            (not sorted, and of either sign)
        f - superdiagonal of B, length N-1; destroyed
        U - matrix with N columns, updated by the left rotations
            (U <= U G), or NULL
        V - matrix with N columns, updated by the right rotations, or NULL
        C - matrix with N rows, updated by the left rotations
            (C <= G^T C), or NULL
        D - matrix with N rows, updated by the right rotations
            (D <= G^T D for V <= V G), or NULL
        es - 1, or 2 if U and V are complex matrices passed as real
             matrices with 2*N columns (see svdstep.c)

Return: success/error
*/

static int
svd_bidiag_iterate (gsl_vector * S, gsl_vector * f, gsl_matrix * U, gsl_matrix * V, gsl_matrix * C,
                    gsl_matrix * D, const size_t es)
{
  const size_t N = S->size;
  size_t a, b, i, iter;

  /* apply reduction steps to B=(S,Sd) */

  chop_small_elements (S, f);

  /* Progressively reduce the matrix until it is diagonal */

  b = N - 1;
  iter = 0;

  while (b > 0)
    {
      double fbm1 = gsl_vector_get (f, b - 1);

      if (fbm1 == 0.0 || gsl_isnan (fbm1))
        {
          b--;
          continue;
        }

      /* Find the largest unreduced block (a,b) starting from b
         and working backwards */

      a = b - 1;

      while (a > 0)
        {
          double fam1 = gsl_vector_get (f, a - 1);

          if (fam1 == 0.0 || gsl_isnan (fam1))
            {
              break;
            }

          a--;
        }

      iter++;

      if (iter > 100 * N) 
        {
          GSL_ERROR("SVD decomposition failed to converge", GSL_EMAXITER);
        }

      {
        const size_t n_block = b - a + 1;
        gsl_vector_view S_block = gsl_vector_subvector (S, a, n_block);
        gsl_vector_view f_block = gsl_vector_subvector (f, a, n_block - 1);

        gsl_matrix_view U_block, V_block, C_block, D_block;
        gsl_matrix * Ub = NULL, * Vb = NULL, * Cb = NULL, * Db = NULL;

        int rescale = 0;
        double scale = 1; 
        double norm = 0;

        /* Find the maximum absolute values of the diagonal and subdiagonal */

        for (i = 0; i < n_block; i++) 
          {
            double s_i = gsl_vector_get (&S_block.vector, i);
            double a = fabs(s_i);
            if (a > norm) norm = a;
          }

        for (i = 0; i < n_block - 1; i++) 
          {
            double f_i = gsl_vector_get (&f_block.vector, i);
            double a = fabs(f_i);
            if (a > norm) norm = a;
          }

        /*
         * Temporarily scale the submatrix if necessary. The shift of the
         * QR step (trailing_eigenvalue()) is computed from products of
         * four elements, which overflow for elements above
         * DBL_MAX^(1/4) ~ 1e77 and lose their accuracy to underflow for
         * small elements, so the block is scaled to a norm of order 1,
         * by a power of 2 (no rounding errors)
         */

        if ((norm > GSL_ROOT4_DBL_MAX / 16.0 ||
             norm < GSL_ROOT4_DBL_MIN / GSL_DBL_EPSILON) && norm > 0 && gsl_finite (norm))
          {
            int e;

            frexp (norm, &e);

            /* 1 / scale must not overflow for subnormal elements */
            if (e < -1000)
              e = -1000;

            scale = ldexp (1.0, e);
            rescale = 1;
          }

        if (rescale) 
          {
            gsl_blas_dscal(1.0 / scale, &S_block.vector);
            gsl_blas_dscal(1.0 / scale, &f_block.vector);
          }

        /* Perform the implicit QR step */

        if (U != NULL)
          {
            U_block = gsl_matrix_submatrix (U, 0, es * a, U->size1, es * n_block);
            Ub = &U_block.matrix;
          }

        if (V != NULL)
          {
            V_block = gsl_matrix_submatrix (V, 0, es * a, V->size1, es * n_block);
            Vb = &V_block.matrix;
          }

        if (C != NULL)
          {
            C_block = gsl_matrix_submatrix (C, a, 0, n_block, C->size2);
            Cb = &C_block.matrix;
          }

        if (D != NULL)
          {
            D_block = gsl_matrix_submatrix (D, a, 0, n_block, D->size2);
            Db = &D_block.matrix;
          }

        qrstep (&S_block.vector, &f_block.vector, Ub, Vb, Cb, Db, es);
        /* remove any small off-diagonal elements */

        chop_small_elements (&S_block.vector, &f_block.vector);

        /* Undo the scaling if needed */

        if (rescale)
          {
            gsl_blas_dscal(scale, &S_block.vector);
            gsl_blas_dscal(scale, &f_block.vector);
          }
      }

    }

  return GSL_SUCCESS;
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
svd_wide (gsl_matrix * A, gsl_matrix * X, gsl_matrix * V, gsl_vector * S,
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
      status = gsl_linalg_SV_decomp2 (&AT.matrix, &U.matrix, &s.vector, X);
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
  gsl_linalg_QR_decomp (&AT.matrix, &tau.vector);

  for (i = 0; i < M; ++i)
    {
      if (gsl_matrix_get (V, i, i) < 0.0)
        {
          gsl_vector_view ui = gsl_matrix_column (&U.matrix, i);
          gsl_vector_scale (&ui.vector, -1.0);
        }
    }

  /* V := Q, generated in place from the Householder vectors in V(:,0:M-1) */
  {
    gsl_matrix_view V2 = gsl_matrix_submatrix (V, 0, M, N, N - M);

    gsl_matrix_set_zero (&V2.matrix);
    for (k = 0; k < N - M; ++k)
      gsl_matrix_set (V, M + k, M + k, 1.0);
  }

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

  /* zero singular values and columns of U beyond M */
  {
    gsl_matrix_view A2 = gsl_matrix_submatrix (A, 0, M, M, N - M);
    gsl_vector_view s2 = gsl_vector_subvector (S, M, N - M);

    gsl_matrix_set_zero (&A2.matrix);
    gsl_vector_set_zero (&s2.vector);
  }

  return GSL_SUCCESS;
}
