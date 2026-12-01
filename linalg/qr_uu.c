/* linalg/qr_uu.c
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

#include "householder_common.c"
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>

/*
 * this module contains routines for the QR factorization of a matrix
 * using the recursive Level 3 BLAS algorithm of Elmroth and Gustavson with
 * additional modifications courtesy of Julien Langou.
 */

static void qr_uu_QTvec_panel (const gsl_matrix * Yd, const gsl_matrix * Yt, const gsl_matrix * T,
                               gsl_vector * b1, gsl_vector * b2d, gsl_vector * b2t, gsl_vector * work);

/*
gsl_linalg_QR_UU_decomp()
  Compute the QR decomposition of the "triangle on top of triangle" matrix

  [ U1 ] = Q [ R ]
  [ U2 ]     [ 0 ]

where U1,U2 are N-by-N upper triangular

Inputs: U1  - on input, upper triangular N-by-N matrix
              on output, R factor in upper triangle
        U2  - on input, upper triangular N-by-N matrix
              on output, upper triangular Householder matrix V
        T   - (output) block reflector matrix, nb-by-N with 1 <= nb <= N

Notes:
1) Based on the Elmroth/Gustavson algorithm, taking into account the
sparse structure of the U1,U2 matrices

2) With nb = N, T is the N-by-N upper triangular factor of the block
reflector of all N columns; with nb < N the factorization is blocked, as
described for gsl_linalg_QR_UR_decomp() (see gsl_linalg_QR_UZ_decomp())

3) The Householder matrix V has the special form:

      N
V = [ I  ] N
    [ V~ ] M

with V~ upper triangular: The matrix V~ is stored in U2 on output;
the identity is not stored

4) The orthogonal matrix is

Q = I - V T V^T
*/

int
gsl_linalg_QR_UU_decomp (gsl_matrix * U1, gsl_matrix * U2, gsl_matrix * T)
{
  const size_t N = U1->size1;

  if (N != U1->size2)
    {
      GSL_ERROR ("U1 matrix must be square", GSL_ENOTSQR);
    }
  else if (U2->size1 != U2->size2)
    {
      GSL_ERROR ("U2 matrix must be square", GSL_ENOTSQR);
    }
  else if (N != U2->size1)
    {
      GSL_ERROR ("U2 and U1 must have same dimensions", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (T->size1 < N)
    {
      /* blocked: the triangle on top of trapezoidal code with M = N */
      return gsl_linalg_QR_UZ_decomp(U1, U2, T);
    }
  else if (N == 1)
    {
      /* base case, compute Householder transform for single column matrix */
      double * T00 = gsl_matrix_ptr(T, 0, 0);
      double * U00 = gsl_matrix_ptr(U1, 0, 0);
      double * S00 = gsl_matrix_ptr(U2, 0, 0);
      gsl_vector_view v = gsl_vector_view_array(S00, 1);
      *T00 = householder_transform(U00, &v.vector);
      return GSL_SUCCESS;
    }
  else
    {
      /*
       * partition matrices:
       *
       *       N1  N2              N1  N2
       * N1 [ U11 U12 ] and  N1 [ T11 T12 ]
       * N2 [  0  U22 ]      N2 [  0  T22 ]
       * N1 [ S11 S12 ]
       * N2 [  0  S22 ]
       */
      int status;
      const size_t N1 = N / 2;
      const size_t N2 = N - N1;

      gsl_matrix_view U11 = gsl_matrix_submatrix(U1, 0, 0, N1, N1);
      gsl_matrix_view U12 = gsl_matrix_submatrix(U1, 0, N1, N1, N2);
      gsl_matrix_view U22 = gsl_matrix_submatrix(U1, N1, N1, N2, N2);

      gsl_matrix_view S11 = gsl_matrix_submatrix(U2, 0, 0, N1, N1);
      gsl_matrix_view S12 = gsl_matrix_submatrix(U2, 0, N1, N1, N2);

      gsl_matrix_view T11 = gsl_matrix_submatrix(T, 0, 0, N1, N1);
      gsl_matrix_view T12 = gsl_matrix_submatrix(T, 0, N1, N1, N2);
      gsl_matrix_view T22 = gsl_matrix_submatrix(T, N1, N1, N2, N2);

      gsl_matrix_view m;

      /*
       * Eq. 2: recursively factor
       *
       *       N1           N1
       * N1 [ U11 ] = Q1 [ R11 ] N1
       * N2 [  0  ]      [  0  ] N2
       * N1 [ S11 ]      [  0  ] N1
       * N2 [  0  ]      [  0  ] N2
       */
      status = gsl_linalg_QR_UU_decomp(&U11.matrix, &S11.matrix, &T11.matrix);
      if (status)
        return status;

      /*
       * Eq. 3:
       *
       *      N2              N2            N2
       * N1 [ R12  ] = Q1^T [ U12 ] = [   U12 - W   ] N1
       * N2 [ U22~ ]        [ U22 ]   [     U22     ] N2
       * N1 [ S12~ ]        [ S12 ]   [ S12 - V31 W ] N1
       * N2 [ S22~ ]        [ S22 ]   [     S22     ] N2
       *
       * where W = T11^T ( U12 + V31^T S12 ), using T12 as temporary storage, and
       *
       *        N1
       * V1 = [  I  ] N1
       *      [  0  ] N2
       *      [ V31 ] N1
       *      [  0  ] N2
       */
      gsl_matrix_memcpy(&T12.matrix, &S12.matrix);                                                    /* W := S12 */
      gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasTrans, CblasNonUnit, 1.0, &S11.matrix, &T12.matrix); /* W := V31^T S12 */
      gsl_matrix_add(&T12.matrix, &U12.matrix);                                                       /* W := U12 + V31^T S12 */
      gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasTrans, CblasNonUnit, 1.0, &T11.matrix, &T12.matrix); /* W := T11^T W */
      gsl_matrix_sub(&U12.matrix, &T12.matrix);                                                       /* R12 := U12 - W */
      gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, &S11.matrix, &T12.matrix); /* W := V31 W */
      gsl_matrix_sub(&S12.matrix, &T12.matrix);                                                       /* S12 := S12 - V31 W */

      /*
       * Eq. 4: factor the "triangle on top of trapezoidal" matrix
       *
       * N2 [ U22  ] = Q2~ [ R22 ] N2
       * N1 [ S12~ ]       [  0  ] N1
       * N2 [ S22  ]       [  0  ] N2
       */
      m = gsl_matrix_submatrix(U2, 0, N1, N, N2);
      status = gsl_linalg_QR_UZ_decomp(&U22.matrix, &m.matrix, &T22.matrix);
      if (status)
        return status;

      /*
       * Eq. 13: update T12 := -T11 * V1^T * V2 * T22
       *
       * where:
       *
       *        N1                N2
       * V1 = [  I   ] N1   V2 = [  0   ] N1
       *      [  0   ] N2        [  I   ] N2
       *      [ V31~ ] N1        [ V32~ ] N1
       *      [  0   ] N2        [ V42~ ] N2
       *
       * Note: V1^T V2 = V31~^T V32~
       */

      gsl_matrix_memcpy(&T12.matrix, &S12.matrix);                                                    /* T12 := V32~ */
      gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasTrans, CblasNonUnit, 1.0, &S11.matrix, &T12.matrix); /* T12 := V31~^T V32~ */
      gsl_blas_dtrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, -1.0, &T11.matrix, &T12.matrix); /* T12 := -T11 * T12 */
      gsl_blas_dtrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, &T22.matrix, &T12.matrix); /* T12 := T12 * T22 */

      return GSL_SUCCESS;
    }
}

/* Find the least squares solution to the overdetermined system 
 *
 *   [ U ] x = b
 *   [ S ]
 *  
 * using the QR factorization [ U; S ] = Q R. 
 *
 * Inputs: R    - upper triangular R matrix, N-by-N
 *         Y    - upper triangular Y matrix, N-by-N
 *         T    - block reflector, nb-by-N, from gsl_linalg_QR_UU_decomp
 *         b    - right hand side, size 2*N
 *         x    - (output) solution, size 2*N
 *                x(1:N) = least squares solution vector
 *                x(N+1:2*N) = vector whose norm equals ||b - Ax||
 *         work - workspace, size N
 */

int
gsl_linalg_QR_UU_lssolve (const gsl_matrix * R, const gsl_matrix * Y, const gsl_matrix * T,
                          const gsl_vector * b, gsl_vector * x, gsl_vector * work)
{
  const size_t N = R->size1;
  const size_t M = 2 * N;

  if (R->size2 != N)
    {
      GSL_ERROR ("R matrix must be square", GSL_ENOTSQR);
    }
  else if (Y->size1 != Y->size2)
    {
      GSL_ERROR ("Y matrix must be square", GSL_ENOTSQR);
    }
  else if (Y->size1 != N)
    {
      GSL_ERROR ("Y and R must have same dimensions", GSL_EBADLEN);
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
      GSL_ERROR ("workspace must be length N", GSL_EBADLEN);
    }
  else
    {
      int status;

      gsl_vector_memcpy(x, b);
      status = gsl_linalg_QR_UU_lssvx(R, Y, T, x, work);

      return status;
    }
}

/* Find the least squares solution to the overdetermined system 
 *
 *   [ U ] x = b
 *   [ S ]
 *  
 * using the QR factorization [ U; S ] = Q R. 
 *
 * Inputs: R    - upper triangular R matrix, N-by-N
 *         Y    - upper triangular Y matrix, N-by-N
 *         T    - block reflector, nb-by-N, from gsl_linalg_QR_UU_decomp
 *         x    - (input/output) solution, size 2*N
 *                on input, the right hand side vector;
 *                on output,
 *                  x(1:N) = least squares solution vector
 *                  x(N+1:2*N) = vector whose norm equals ||b - Ax||
 *         work - workspace, size N
 */

int
gsl_linalg_QR_UU_lssvx (const gsl_matrix * R, const gsl_matrix * Y, const gsl_matrix * T,
                        gsl_vector * x, gsl_vector * work)
{
  const size_t N = R->size1;
  const size_t M = 2 * N;

  if (R->size2 != N)
    {
      GSL_ERROR ("R matrix must be square", GSL_ENOTSQR);
    }
  else if (Y->size1 != Y->size2)
    {
      GSL_ERROR ("Y matrix must be square", GSL_ENOTSQR);
    }
  else if (Y->size1 != N)
    {
      GSL_ERROR ("Y and R must have same dimensions", GSL_EBADLEN);
    }
  else if (T->size1 == 0 || T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (M != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (N != work->size)
    {
      GSL_ERROR ("workspace must be length N", GSL_EBADLEN);
    }
  else
    {
      gsl_vector_view x1 = gsl_vector_subvector(x, 0, N);

      /* compute x = Q^T b */
      gsl_linalg_QR_UU_QTvec (Y, T, x, work);

      /* Solve R x = Q^T b */
      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, R, &x1.vector);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_QR_UU_QTvec()
  Apply 2N-by-2N Q^T to the 2N-by-1 vector b

Inputs: Y    - upper triangular Y matrix encoded by gsl_linalg_QR_UU_decomp, N-by-N
        T    - block reflector matrix, nb-by-N
        b    - 2N-by-1 vector replaced by Q^T b on output
        work - workspace, length N

Notes:
1) Q^T b = (I - V T^T V^T) b
         = b - V T^T [ I Y^T ] [ b1 ]
                                   [ b2 ]
         = b - V T^T [ b1 + Y^T b2 ]
         = [ b1 ] - [  w  ]
           [ b2 ]   [ Y w ]

where w = T^T ( b1 + Y^T b2 )

2) With nb < N, Q^T = Q_k^T ... Q_1^T is applied one panel at a time; the
panel of columns j:j+b-1 involves rows 0:j+b-1 of Y and of b2
*/

int
gsl_linalg_QR_UU_QTvec(const gsl_matrix * Y, const gsl_matrix * T, gsl_vector * b, gsl_vector * work)
{
  const size_t N = Y->size1;
  const size_t M = 2 * N;

  if (Y->size2 != N)
    {
      GSL_ERROR ("Y matrix must be square", GSL_ENOTSQR);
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
          gsl_matrix_const_view Yt = gsl_matrix_const_submatrix(Y, j, j, p, p);
          gsl_matrix_const_view Tj = gsl_matrix_const_submatrix(T, 0, j, p, p);
          gsl_vector_view b1 = gsl_vector_subvector(b, j, p);
          gsl_vector_view b2t = gsl_vector_subvector(b, N + j, p);
          gsl_vector_view w = gsl_vector_subvector(work, 0, p);

          if (j > 0)
            {
              gsl_matrix_const_view Yd = gsl_matrix_const_submatrix(Y, 0, j, j, p);
              gsl_vector_view b2d = gsl_vector_subvector(b, N, j);
              qr_uu_QTvec_panel(&Yd.matrix, &Yt.matrix, &Tj.matrix, &b1.vector, &b2d.vector, &b2t.vector, &w.vector);
            }
          else
            {
              qr_uu_QTvec_panel(NULL, &Yt.matrix, &Tj.matrix, &b1.vector, NULL, &b2t.vector, &w.vector);
            }
        }

      return GSL_SUCCESS;
    }
}

/*
[ b1 ; b2d ; b2t ] := Q^T [ b1 ; b2d ; b2t ] for one block reflector
Q = I - V T V^T, V = [ I ; Yd ; Yt ], Yt upper triangular; Yd, b2d may be
NULL (no dense rows)
*/
static void
qr_uu_QTvec_panel (const gsl_matrix * Yd, const gsl_matrix * Yt, const gsl_matrix * T,
                   gsl_vector * b1, gsl_vector * b2d, gsl_vector * b2t, gsl_vector * work)
{
  /* work := YT b2 */
  gsl_vector_memcpy(work, b2t);
  gsl_blas_dtrmv(CblasUpper, CblasTrans, CblasNonUnit, Yt, work);
  if (Yd != NULL)
    gsl_blas_dgemv(CblasTrans, 1.0, Yd, b2d, 1.0, work);

  /* work = b1 + YT b2 */
  gsl_vector_add(work, b1);

  /* work = T^T * work */
  gsl_blas_dtrmv(CblasUpper, CblasTrans, CblasNonUnit, T, work);

  /* b1 := b1 - work */
  gsl_vector_sub(b1, work);

  /* b2 := b2 - Y w */
  if (Yd != NULL)
    gsl_blas_dgemv(CblasNoTrans, -1.0, Yd, work, 1.0, b2d);
  gsl_blas_dtrmv(CblasUpper, CblasNoTrans, CblasNonUnit, Yt, work);
  gsl_vector_sub(b2t, work);
}

