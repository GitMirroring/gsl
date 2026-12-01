/* linalg/qr_uc.c
 *
 * Copyright (C) 2019, 2020, 2026 Patrick Alken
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
 * QR decompositions of complex matrices with a triangle on top, the
 * counterparts of gsl_linalg_QR_UR_decomp() (triangle on top of
 * rectangle, qr_ur.c), gsl_linalg_QR_UZ_decomp() (triangle on top of
 * trapezoid, qr_uz.c) and gsl_linalg_QR_UU_decomp() (triangle on top of
 * triangle, qr_uu.c): the recursive Level 3 BLAS algorithm of Elmroth and
 * Gustavson with modifications courtesy of Julien Langou. Q = I - V T V^H,
 * with the conventions of gsl_linalg_complex_QR_decomp_r(): the diagonal
 * of R is real, and diag(T) = tau.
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

static int qr_ur_blocked (gsl_matrix_complex * S, gsl_matrix_complex * A, gsl_matrix_complex * T);
static int qr_uz_blocked (gsl_matrix_complex * S, gsl_matrix_complex * A, gsl_matrix_complex * T);
static gsl_complex qru_householder_transform (gsl_complex * v0, gsl_vector_complex * v);
static gsl_complex qruu_householder_transform (gsl_complex * v0, gsl_complex * v1);

/*
gsl_linalg_complex_QR_UR_decomp()
  Compute the QR decomposition of the "triangle on top of rectangle" matrix

  [ S ] = Q [ R ]
  [ A ]     [ 0 ]

where S is N-by-N upper triangular and A is M-by-N dense.

Inputs: S   - on input, upper triangular N-by-N matrix
              on output, R factor in upper triangle
        A   - on input, dense M-by-N matrix
              on output, Householder matrix V
        T   - (output) block reflector matrix, nb-by-N with 1 <= nb <= N

Notes:
1) Based on the Elmroth/Gustavson algorithm, taking into account the
sparse structure of the S matrix

2) With nb = N, T is the N-by-N upper triangular factor of the block
reflector of all N columns. With nb < N the columns are factored in panels
of nb (the last one may be smaller), each by the recursive algorithm, and
the panel's block reflector is applied to the remaining columns with
Level 3 BLAS: T(0:b-1,j:j+b-1) is then the b-by-b triangular factor of the
panel of columns j:j+b-1 (j a multiple of nb, b = min(nb, N-j)), Q is the
product of the panels' Q_j = I - V_j T_j V_j^H, and the flops for the
off-diagonal blocks of the full T are not spent (the structure of LAPACK
ZTPQRT)

3) The Householder matrix V has the special form:

      N
V = [ I  ] N
    [ V~ ] M

The matrix V~ is stored in A on output; the identity is not stored

4) The unitary matrix is

Q = I - V T V^H
*/

int
gsl_linalg_complex_QR_UR_decomp (gsl_matrix_complex * S, gsl_matrix_complex * A, gsl_matrix_complex * T)
{
  const size_t M = A->size1;
  const size_t N = S->size1;

  if (N != S->size2)
    {
      GSL_ERROR ("S matrix must be square", GSL_ENOTSQR);
    }
  else if (N != A->size2)
    {
      GSL_ERROR ("S and A have different number of columns", GSL_EBADLEN);
    }
  else if (T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with nb <= N", GSL_EBADLEN);
    }
  else if (T->size1 < N)
    {
      return qr_ur_blocked (S, A, T);
    }
  else if (N == 1)
    {
      /* base case, compute Householder transform for single column matrix */
      gsl_complex * T00 = gsl_matrix_complex_ptr(T, 0, 0);
      gsl_complex * S00 = gsl_matrix_complex_ptr(S, 0, 0);
      gsl_vector_complex_view v = gsl_matrix_complex_column(A, 0);
      *T00 = qru_householder_transform(S00, &v.vector);
      return GSL_SUCCESS;
    }
  else
    {
      /*
       * partition matrices:
       *
       *       N1  N2              N1  N2
       * N1 [ S11 S12 ] and  N1 [ T11 T12 ]
       * N2 [  0  S22 ]      N2 [  0  T22 ]
       * M  [  A1  A2 ]
       */
      int status;
      const size_t N1 = N / 2;
      const size_t N2 = N - N1;

      gsl_matrix_complex_view S11 = gsl_matrix_complex_submatrix(S, 0, 0, N1, N1);
      gsl_matrix_complex_view S12 = gsl_matrix_complex_submatrix(S, 0, N1, N1, N2);
      gsl_matrix_complex_view S22 = gsl_matrix_complex_submatrix(S, N1, N1, N2, N2);

      gsl_matrix_complex_view A1 = gsl_matrix_complex_submatrix(A, 0, 0, M, N1);
      gsl_matrix_complex_view A2 = gsl_matrix_complex_submatrix(A, 0, N1, M, N2);

      gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(T, 0, 0, N1, N1);
      gsl_matrix_complex_view T12 = gsl_matrix_complex_submatrix(T, 0, N1, N1, N2);
      gsl_matrix_complex_view T22 = gsl_matrix_complex_submatrix(T, N1, N1, N2, N2);

      /*
       * Eq. 2: recursively factor
       *
       *       N1           N1
       * N1 [ S11 ] = Q1 [ R11 ] N1
       * N2 [  0  ]      [  0  ] N2
       * M  [  A1 ]      [  0  ] M
       */
      status = gsl_linalg_complex_QR_UR_decomp(&S11.matrix, &A1.matrix, &T11.matrix);
      if (status)
        return status;

      /*
       * Eq. 3:
       *
       *      N2              N2            N2
       * N1 [ R12  ] = Q1^H [ S12 ] = [   S12 - W  ] N1
       * N2 [ S22~ ]        [ S22 ]   [     S22    ] N2
       * M  [  A2~ ]        [  A2 ]   [ A2 - V1~ W ] M
       *
       * where W = T11^H ( S12 + V1~^H A2 ), using T12 as temporary storage, and
       *
       *        N1
       * V1 = [  I  ] N1
       *      [  0  ] N2
       *      [ V1~ ] M
       */
      gsl_matrix_complex_memcpy(&T12.matrix, &S12.matrix);  /* W := S12 */
      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &A1.matrix, &A2.matrix, GSL_COMPLEX_ONE, &T12.matrix);  /* W := S12 + V1~^H A2 */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &T11.matrix, &T12.matrix); /* W := T11^H W */
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &A1.matrix, &T12.matrix, GSL_COMPLEX_ONE, &A2.matrix);  /* A2 := A2 - V1~ W */
      gsl_matrix_complex_sub(&S12.matrix, &T12.matrix);  /* R12 := S12 - W */

      /*
       * Eq. 4: recursively factor
       *
       * [ S22~ ] = Q2~ [ R22 ]
       * [  A2~ ]       [  0  ]
       */
      status = gsl_linalg_complex_QR_UR_decomp(&S22.matrix, &A2.matrix, &T22.matrix);
      if (status)
        return status;

      /*
       * Eq. 13: update T12 := -T11 * V1^H * V2 * T22
       *
       * where:
       *
       *        N1                N2
       * V1 = [  I  ] N1   V2 = [  0  ] N1
       *      [  0  ] N2        [  I  ] N2
       *      [ V1~ ] M         [ V2~ ] M
       *
       * Note: V1^H V2 = V1~^H V2~
       */

      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &A1.matrix, &A2.matrix, GSL_COMPLEX_ZERO, &T12.matrix);  /* T12 := V1~^H * V2~ */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE, &T11.matrix, &T12.matrix); /* T12 := -T11 * T12 */
      gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, &T22.matrix, &T12.matrix); /* T12 := T12 * T22 */

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_UZ_decomp()
  Compute the QR decomposition of the "triangle on top of trapezoidal" matrix

  [ S ] = Q [ R ]
  [ A ]     [ 0 ]

where S is N-by-N upper triangular and A is M-by-N upper trapezoidal

Inputs: S   - on input, upper triangular N-by-N matrix
              on output, R factor in upper triangle
        A   - on input, M-by-N upper trapezoidal matrix
              on output, upper trapezoidal of Householder matrix V
        T   - (output) block reflector matrix, nb-by-N with 1 <= nb <= N

Notes:
1) Based on the Elmroth/Gustavson algorithm, taking into account the
sparse structure of the S,A matrices

2) With nb = N, T is the N-by-N upper triangular factor of the block
reflector of all N columns; with nb < N the factorization is blocked, as
described for gsl_linalg_complex_QR_UR_decomp()

3) The Householder matrix V has the special form:

      N
V = [ I  ] N
    [ V~ ] M

with V~ upper trapezoidal: The matrix V~ is stored in A on output;
the identity is not stored

4) The unitary matrix is

Q = I - V T V^H
*/

int
gsl_linalg_complex_QR_UZ_decomp (gsl_matrix_complex * S, gsl_matrix_complex * A, gsl_matrix_complex * T)
{
  const size_t M = A->size1;
  const size_t N = S->size1;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (N != S->size2)
    {
      GSL_ERROR ("S matrix must be square", GSL_ENOTSQR);
    }
  else if (N != A->size2)
    {
      GSL_ERROR ("S and A must have same number of columns", GSL_EBADLEN);
    }
  else if (T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with nb <= N", GSL_EBADLEN);
    }
  else if (T->size1 < N)
    {
      return qr_uz_blocked (S, A, T);
    }
  else if (M == N)
    {
      /* triangle on top of triangle */
      return gsl_linalg_complex_QR_UU_decomp(S, A, T);
    }
  else if (N == 1)
    {
      /* base case, compute Householder transform for single column matrix */
      gsl_complex * T00 = gsl_matrix_complex_ptr(T, 0, 0);
      gsl_complex * S00 = gsl_matrix_complex_ptr(S, 0, 0);
      gsl_vector_complex_view v = gsl_matrix_complex_column(A, 0);
      *T00 = qru_householder_transform(S00, &v.vector);
      return GSL_SUCCESS;
    }
  else
    {
      /*
       * partition matrices:
       *
       *       N1  N2              N1  N2
       * N1 [ S11 S12 ] and  N1 [ T11 T12 ]
       * N2 [  0  S22 ]      N2 [  0  T22 ]
       *  M [  A1  A2 ]
       * N1 [ U11 U12 ]
       * N2 [  0  U22 ]
       */
      int status;
      const size_t N1 = N / 2;
      const size_t N2 = N - N1;

      gsl_matrix_complex_view S11 = gsl_matrix_complex_submatrix(S, 0, 0, N1, N1);
      gsl_matrix_complex_view S12 = gsl_matrix_complex_submatrix(S, 0, N1, N1, N2);
      gsl_matrix_complex_view S22 = gsl_matrix_complex_submatrix(S, N1, N1, N2, N2);

      gsl_matrix_complex_view A1 = gsl_matrix_complex_submatrix(A, 0, 0, M - N, N1);
      gsl_matrix_complex_view A2 = gsl_matrix_complex_submatrix(A, 0, N1, M - N, N2);

      gsl_matrix_complex_view U11 = gsl_matrix_complex_submatrix(A, M - N, 0, N1, N1);
      gsl_matrix_complex_view U12 = gsl_matrix_complex_submatrix(A, M - N, N1, N1, N2);

      gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(T, 0, 0, N1, N1);
      gsl_matrix_complex_view T12 = gsl_matrix_complex_submatrix(T, 0, N1, N1, N2);
      gsl_matrix_complex_view T22 = gsl_matrix_complex_submatrix(T, N1, N1, N2, N2);

      gsl_matrix_complex_view m;

      /*
       * Eq. 2: recursively factor
       *
       *       N1           N1
       * N1  [ S11 ] = Q1 [ R11 ] N1
       * N2  [  0  ]      [  0  ] N2
       * M-N [  A1 ]      [  0  ] M-N
       * N1  [ U11 ]      [  0  ] N1
       * N2  [  0  ]      [  0  ] N2
       */
      m = gsl_matrix_complex_submatrix(A, 0, 0, M - N2, N1);
      status = gsl_linalg_complex_QR_UZ_decomp(&S11.matrix, &m.matrix, &T11.matrix);
      if (status)
        return status;

      /*
       * Eq. 3:
       *
       *       N2              N2            N2
       * N1  [ R12  ] = Q1^H [ S12 ] = [   S12 - W   ] N1
       * N2  [ S22~ ]        [ S22 ]   [     S22     ] N2
       * M-N [  A2~ ]        [  A2 ]   [  A2 - V11 W ] M-N
       * N1  [ U12~ ]        [ U12 ]   [ U12 - V21 W ] N1
       * N2  [ U22~ ]        [ U22 ]   [     U22     ] N2
       *
       * where W = T11^H ( S12 + V11^H A2 + V21^H U12 ), using T12 as temporary storage, and
       *
       *        N1
       * V1 = [  I  ] N1
       *      [  0  ] N2
       *      [ V11 ] M-N
       *      [ V21 ] N1
       *      [  0  ] N2
       */
      gsl_matrix_complex_memcpy(&T12.matrix, &U12.matrix);  /* W := U12 */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &U11.matrix, &T12.matrix); /* W := V21^H U12 */
      gsl_matrix_complex_add(&T12.matrix, &S12.matrix); /* W := S12 + V21^H U12 */
      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &A1.matrix, &A2.matrix, GSL_COMPLEX_ONE, &T12.matrix);  /* W := S12 + V21^H U12 + V11^H A2 */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &T11.matrix, &T12.matrix); /* W := T11^H W */
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &A1.matrix, &T12.matrix, GSL_COMPLEX_ONE, &A2.matrix);  /* A2 := A2 - V11 W */
      gsl_matrix_complex_sub(&S12.matrix, &T12.matrix);  /* R12 := S12 - W */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, &U11.matrix, &T12.matrix); /* W := V21 W (V21 = U11 is triangular) */
      gsl_matrix_complex_sub(&U12.matrix, &T12.matrix);  /* U12 := U12 - V21 W */

      /*
       * Eq. 4: recursively factor
       *
       * [ S22~ ] = Q2~ [ R22 ]
       * [  A2~ ]       [  0  ]
       * [ U12~ ]       [  0  ]
       * [ U22~ ]       [  0  ]
       */
      m = gsl_matrix_complex_submatrix(A, 0, N1, M, N2);
      status = gsl_linalg_complex_QR_UZ_decomp(&S22.matrix, &m.matrix, &T22.matrix);
      if (status)
        return status;

      /*
       * Eq. 13: update T12 := -T11 * V1^H * V2 * T22
       *
       * where:
       *
       *        N1                N2
       * V1 = [  I  ] N1   V2 = [  0  ] N1
       *      [  0  ] N2        [  I  ] N2
       *      [ V11 ] M-N       [ V12 ] M-N
       *      [ V21 ] N1        [ V22 ] N1
       *      [  0  ] N2        [ V32 ] N2
       *
       * Note: V1^H V2 = V11^H V12 + V21^H V22
       */

      gsl_matrix_complex_memcpy(&T12.matrix, &U12.matrix); /* T12 := V22 */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &U11.matrix, &T12.matrix);  /* T12 := V21^H V22 */
      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &A1.matrix, &A2.matrix, GSL_COMPLEX_ONE, &T12.matrix);  /* T12 := T12 + V11^H * V12 */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE, &T11.matrix, &T12.matrix); /* T12 := -T11 * T12 */
      gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, &T22.matrix, &T12.matrix); /* T12 := T12 * T22 */

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_QR_UU_decomp()
  Compute the QR decomposition of the "triangle on top of triangle" matrix

  [ U ] = Q [ R ]
  [ S ]     [ 0 ]

where U,S are N-by-N upper triangular

Inputs: U   - on input, upper triangular N-by-N matrix
              on output, R factor in upper triangle
        S   - on input, upper triangular N-by-N matrix
              on output, upper triangular Householder matrix V
        T   - (output) block reflector matrix, nb-by-N with 1 <= nb <= N

Notes:
1) Based on the Elmroth/Gustavson algorithm, taking into account the
sparse structure of the U,S matrices

2) With nb = N, T is the N-by-N upper triangular factor of the block
reflector of all N columns; with nb < N the factorization is blocked, as
described for gsl_linalg_complex_QR_UR_decomp() (see gsl_linalg_complex_QR_UZ_decomp())

3) The Householder matrix V has the special form:

      N
V = [ I  ] N
    [ V~ ] M

with V~ upper triangular: The matrix V~ is stored in S on output;
the identity is not stored

4) The unitary matrix is

Q = I - V T V^H
*/

int
gsl_linalg_complex_QR_UU_decomp (gsl_matrix_complex * U, gsl_matrix_complex * S, gsl_matrix_complex * T)
{
  const size_t N = U->size1;

  if (N != U->size2)
    {
      GSL_ERROR ("U matrix must be square", GSL_ENOTSQR);
    }
  else if (S->size1 != S->size2)
    {
      GSL_ERROR ("S matrix must be square", GSL_ENOTSQR);
    }
  else if (N != S->size1)
    {
      GSL_ERROR ("S and U must have same dimensions", GSL_EBADLEN);
    }
  else if (T->size1 > N || T->size2 != N)
    {
      GSL_ERROR ("T matrix must be nb-by-N with nb <= N", GSL_EBADLEN);
    }
  else if (T->size1 < N)
    {
      /* blocked: the triangle on top of trapezoidal code with M = N */
      return gsl_linalg_complex_QR_UZ_decomp(U, S, T);
    }
  else if (N == 1)
    {
      /* base case, compute Householder transform for single column matrix */
      gsl_complex * T00 = gsl_matrix_complex_ptr(T, 0, 0);
      gsl_complex * U00 = gsl_matrix_complex_ptr(U, 0, 0);
      gsl_complex * S00 = gsl_matrix_complex_ptr(S, 0, 0);
      *T00 = qruu_householder_transform(U00, S00);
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

      gsl_matrix_complex_view U11 = gsl_matrix_complex_submatrix(U, 0, 0, N1, N1);
      gsl_matrix_complex_view U12 = gsl_matrix_complex_submatrix(U, 0, N1, N1, N2);
      gsl_matrix_complex_view U22 = gsl_matrix_complex_submatrix(U, N1, N1, N2, N2);

      gsl_matrix_complex_view S11 = gsl_matrix_complex_submatrix(S, 0, 0, N1, N1);
      gsl_matrix_complex_view S12 = gsl_matrix_complex_submatrix(S, 0, N1, N1, N2);

      gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(T, 0, 0, N1, N1);
      gsl_matrix_complex_view T12 = gsl_matrix_complex_submatrix(T, 0, N1, N1, N2);
      gsl_matrix_complex_view T22 = gsl_matrix_complex_submatrix(T, N1, N1, N2, N2);

      gsl_matrix_complex_view m;

      /*
       * Eq. 2: recursively factor
       *
       *       N1           N1
       * N1 [ U11 ] = Q1 [ R11 ] N1
       * N2 [  0  ]      [  0  ] N2
       * N1 [ S11 ]      [  0  ] N1
       * N2 [  0  ]      [  0  ] N2
       */
      status = gsl_linalg_complex_QR_UU_decomp(&U11.matrix, &S11.matrix, &T11.matrix);
      if (status)
        return status;

      /*
       * Eq. 3:
       *
       *      N2              N2            N2
       * N1 [ R12  ] = Q1^H [ U12 ] = [   U12 - W   ] N1
       * N2 [ U22~ ]        [ U22 ]   [     U22     ] N2
       * N1 [ S12~ ]        [ S12 ]   [ S12 - V31 W ] N1
       * N2 [ S22~ ]        [ S22 ]   [     S22     ] N2
       *
       * where W = T11^H ( U12 + V31^H S12 ), using T12 as temporary storage, and
       *
       *        N1
       * V1 = [  I  ] N1
       *      [  0  ] N2
       *      [ V31 ] N1
       *      [  0  ] N2
       */
      gsl_matrix_complex_memcpy(&T12.matrix, &S12.matrix);  /* W := S12 */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &S11.matrix, &T12.matrix); /* W := V31^H S12 */
      gsl_matrix_complex_add(&T12.matrix, &U12.matrix);  /* W := U12 + V31^H S12 */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &T11.matrix, &T12.matrix); /* W := T11^H W */
      gsl_matrix_complex_sub(&U12.matrix, &T12.matrix);  /* R12 := U12 - W */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, &S11.matrix, &T12.matrix); /* W := V31 W */
      gsl_matrix_complex_sub(&S12.matrix, &T12.matrix);  /* S12 := S12 - V31 W */

      /*
       * Eq. 4: factor the "triangle on top of trapezoidal" matrix
       *
       * N2 [ U22  ] = Q2~ [ R22 ] N2
       * N1 [ S12~ ]       [  0  ] N1
       * N2 [ S22  ]       [  0  ] N2
       */
      m = gsl_matrix_complex_submatrix(S, 0, N1, N, N2);
      status = gsl_linalg_complex_QR_UZ_decomp(&U22.matrix, &m.matrix, &T22.matrix);
      if (status)
        return status;

      /*
       * Eq. 13: update T12 := -T11 * V1^H * V2 * T22
       *
       * where:
       *
       *        N1                N2
       * V1 = [  I   ] N1   V2 = [  0   ] N1
       *      [  0   ] N2        [  I   ] N2
       *      [ V31~ ] N1        [ V32~ ] N1
       *      [  0   ] N2        [ V42~ ] N2
       *
       * Note: V1^H V2 = V31~^H V32~
       */

      gsl_matrix_complex_memcpy(&T12.matrix, &S12.matrix);  /* T12 := V32~ */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &S11.matrix, &T12.matrix); /* T12 := V31~^H V32~ */
      gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_NEGONE, &T11.matrix, &T12.matrix); /* T12 := -T11 * T12 */
      gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, &T22.matrix, &T12.matrix); /* T12 := T12 * T22 */

      return GSL_SUCCESS;
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/*
qr_ur_blocked()
  gsl_linalg_complex_QR_UR_decomp() in panels of nb = T->size1 < N columns

Each panel is factored by the recursive algorithm, giving its b-by-b
triangular factor T_j in T(0:b-1,j:j+b-1), and Q_j^H is applied to the
remaining columns,

  [ S12 ] := Q_j^H [ S12 ] = [   S12 - W  ]
  [  A2 ]          [  A2 ]   [ A2 - Y1 W ]

with W = T_j^H (S12 + Y1^H A2) stored in the columns of T not yet used by
later panels, so no workspace is needed
*/

static int
qr_ur_blocked (gsl_matrix_complex * S, gsl_matrix_complex * A, gsl_matrix_complex * T)
{
  const size_t M = A->size1;
  const size_t N = S->size1;
  const size_t nb = T->size1;
  size_t j;

  for (j = 0; j < N; j += nb)
    {
      const size_t b = GSL_MIN (nb, N - j);
      gsl_matrix_complex_view S11 = gsl_matrix_complex_submatrix(S, j, j, b, b);
      gsl_matrix_complex_view Y1 = gsl_matrix_complex_submatrix(A, 0, j, M, b);
      gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(T, 0, j, b, b);
      int status;

      status = gsl_linalg_complex_QR_UR_decomp(&S11.matrix, &Y1.matrix, &T11.matrix);
      if (status)
        return status;

      if (j + b < N)
        {
          const size_t nc = N - j - b;
          gsl_matrix_complex_view S12 = gsl_matrix_complex_submatrix(S, j, j + b, b, nc);
          gsl_matrix_complex_view A2 = gsl_matrix_complex_submatrix(A, 0, j + b, M, nc);
          gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(T, 0, j + b, b, nc);

          gsl_matrix_complex_memcpy(&W.matrix, &S12.matrix);  /* W := S12 */
          gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &Y1.matrix, &A2.matrix, GSL_COMPLEX_ONE, &W.matrix);  /* W := S12 + Y1^H A2 */
          gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &T11.matrix, &W.matrix);  /* W := T_j^H W */
          gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &Y1.matrix, &W.matrix, GSL_COMPLEX_ONE, &A2.matrix);  /* A2 := A2 - Y1 W */
          gsl_matrix_complex_sub(&S12.matrix, &W.matrix);  /* S12 := S12 - W */
        }
    }

  return GSL_SUCCESS;
}

/*
qr_uz_blocked()
  gsl_linalg_complex_QR_UZ_decomp() (and gsl_linalg_complex_QR_UU_decomp(), M = N) in
panels of nb = T->size1 < N columns

The panel of columns j:j+b-1 involves only the first m = M-N+j+b rows of
A: Y1 = A(0:m-1,j:j+b-1) is again upper trapezoidal, its last b rows a
triangle Y1t below m-b dense rows Y1d, and it is factored by the recursive
algorithm. Q_j^H is then applied to the remaining columns,

  W = T_j^H (S12 + Y1d^H A2d + Y1t^H A2t),
  S12 := S12 - W, A2d := A2d - Y1d W, A2t := A2t - Y1t W,

where A2d, A2t are the rows of A(0:m-1,j+b:N-1) next to Y1d, Y1t (A2t lies
above the diagonal of the triangle of A, so it is dense). W is stored in
the columns of T not yet used by later panels. The zero part of A below
its diagonal is never referenced.
*/

static int
qr_uz_blocked (gsl_matrix_complex * S, gsl_matrix_complex * A, gsl_matrix_complex * T)
{
  const size_t M = A->size1;
  const size_t N = S->size1;
  const size_t nb = T->size1;
  size_t j;

  for (j = 0; j < N; j += nb)
    {
      const size_t b = GSL_MIN (nb, N - j);
      const size_t m = M - N + j + b;  /* rows of A in this panel */
      const size_t md = m - b;  /* dense rows above its triangle */
      gsl_matrix_complex_view S11 = gsl_matrix_complex_submatrix(S, j, j, b, b);
      gsl_matrix_complex_view Y1 = gsl_matrix_complex_submatrix(A, 0, j, m, b);
      gsl_matrix_complex_view T11 = gsl_matrix_complex_submatrix(T, 0, j, b, b);
      int status;

      status = gsl_linalg_complex_QR_UZ_decomp(&S11.matrix, &Y1.matrix, &T11.matrix);
      if (status)
        return status;

      if (j + b < N)
        {
          const size_t nc = N - j - b;
          gsl_matrix_complex_view S12 = gsl_matrix_complex_submatrix(S, j, j + b, b, nc);
          gsl_matrix_complex_view Y1t = gsl_matrix_complex_submatrix(A, md, j, b, b);
          gsl_matrix_complex_view A2t = gsl_matrix_complex_submatrix(A, md, j + b, b, nc);
          gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(T, 0, j + b, b, nc);

          gsl_matrix_complex_memcpy(&W.matrix, &A2t.matrix);  /* W := A2t */
          gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &Y1t.matrix, &W.matrix);  /* W := Y1t^H A2t */

          if (md > 0)
            {
              gsl_matrix_complex_view Y1d = gsl_matrix_complex_submatrix(A, 0, j, md, b);
              gsl_matrix_complex_view A2d = gsl_matrix_complex_submatrix(A, 0, j + b, md, nc);
              gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &Y1d.matrix, &A2d.matrix, GSL_COMPLEX_ONE, &W.matrix);  /* W := W + Y1d^H A2d */
            }

          gsl_matrix_complex_add(&W.matrix, &S12.matrix);  /* W := W + S12 */
          gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, GSL_COMPLEX_ONE, &T11.matrix, &W.matrix);  /* W := T_j^H W */
          gsl_matrix_complex_sub(&S12.matrix, &W.matrix);  /* S12 := S12 - W */

          if (md > 0)
            {
              gsl_matrix_complex_view Y1d = gsl_matrix_complex_submatrix(A, 0, j, md, b);
              gsl_matrix_complex_view A2d = gsl_matrix_complex_submatrix(A, 0, j + b, md, nc);
              gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, &Y1d.matrix, &W.matrix, GSL_COMPLEX_ONE, &A2d.matrix); /* A2d := A2d - Y1d W */
            }

          gsl_blas_ztrmm(CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, &Y1t.matrix, &W.matrix); /* W := Y1t W */
          gsl_matrix_complex_sub(&A2t.matrix, &W.matrix);  /* A2t := A2t - Y1t W */
        }
    }

  return GSL_SUCCESS;
}

/*
qru_householder_transform()
  Householder transformation (tau, v) of a column

  x = [ x0 ; 0 ; x ]

of a matrix with a triangle on top: x0 is the diagonal element of the
triangle, and x the part of the column in the matrix below it. With
H = I - tau v v^H, v = [ 1 ; 0 ; v~ ], H^H x = beta e_1 with beta real

Inputs: v0 - pointer to x0; on output, beta
        v  - on input, x; on output, v~

Return: tau
*/

static gsl_complex
qru_householder_transform (gsl_complex * v0, gsl_vector_complex * v)
{
  const gsl_complex alpha = *v0;
  const double xnorm = gsl_blas_dznrm2 (v);
  gsl_complex tau;
  double beta;

  if (xnorm == 0.0 && GSL_IMAG (alpha) == 0.0)
    {
      return GSL_COMPLEX_ZERO; /* tau = 0 */
    }

  beta = - (GSL_REAL (alpha) >= 0.0 ? +1.0 : -1.0) * gsl_hypot (gsl_complex_abs (alpha), xnorm);

  GSL_SET_COMPLEX (&tau, (beta - GSL_REAL (alpha)) / beta, - GSL_IMAG (alpha) / beta);

  /* v~ = x / (alpha - beta) */
  gsl_blas_zscal (gsl_complex_inverse (gsl_complex_sub_real (alpha, beta)), v);

  GSL_SET_COMPLEX (v0, beta, 0.0);

  return tau;
}

/*
qruu_householder_transform()
  qru_householder_transform() for the column x = [ x0 ; 0 ; y0 ] of a
triangle on top of a triangle

Inputs: v0 - pointer to x0; on output, beta
        v1 - pointer to y0; on output, the element of the Householder vector

Return: tau
*/

static gsl_complex
qruu_householder_transform (gsl_complex * v0, gsl_complex * v1)
{
  const gsl_complex alpha = *v0;
  const double xnorm = gsl_complex_abs (*v1);
  gsl_complex tau;
  double beta;

  if (xnorm == 0.0 && GSL_IMAG (alpha) == 0.0)
    {
      return GSL_COMPLEX_ZERO; /* tau = 0 */
    }

  beta = - (GSL_REAL (alpha) >= 0.0 ? +1.0 : -1.0) * gsl_hypot (gsl_complex_abs (alpha), xnorm);

  GSL_SET_COMPLEX (&tau, (beta - GSL_REAL (alpha)) / beta, - GSL_IMAG (alpha) / beta);

  *v1 = gsl_complex_div (*v1, gsl_complex_sub_real (alpha, beta));

  GSL_SET_COMPLEX (v0, beta, 0.0);

  return tau;
}
