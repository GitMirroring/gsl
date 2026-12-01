/* linalg/bidiag.c
 * 
 * Copyright (C) 2001, 2007 Brian Gough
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

/* Factorise a matrix A into
 *
 * A = U B V^T
 *
 * where U and V are orthogonal and B is upper bidiagonal. 
 *
 * On exit, B is stored in the diagonal and first superdiagonal of A.
 *
 * U is stored as a packed set of Householder transformations in the
 * lower triangular part of the input matrix below the diagonal.
 *
 * V is stored as a packed set of Householder transformations in the
 * upper triangular part of the input matrix above the first
 * superdiagonal.
 *
 * The full matrix for U can be obtained as the product
 *
 *       U = U_1 U_2 .. U_N
 *
 * where 
 *
 *       U_i = (I - tau_i * u_i * u_i')
 *
 * and where u_i is a Householder vector
 *
 *       u_i = [0, .. , 0, 1, A(i+1,i), A(i+3,i), .. , A(M,i)]
 *
 * The full matrix for V can be obtained as the product
 *
 *       V = V_1 V_2 .. V_(N-2)
 *
 * where 
 *
 *       V_i = (I - tau_i * v_i * v_i')
 *
 * and where v_i is a Householder vector
 *
 *       v_i = [0, .. , 0, 1, A(i,i+2), A(i,i+3), .. , A(i,N)]
 *
 * See Golub & Van Loan, "Matrix Computations" (3rd ed), Algorithm 5.4.2 
 *
 * Note: this description uses 1-based indices. The code below uses
 * 0-based indices 
 */

#include <config.h>
#include <stdlib.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>

#include <gsl/gsl_linalg.h>

/*
 * gsl_linalg_bidiag_decomp2(): the matrix is reduced in panels while more
 * than BIDIAG_NX columns remain; gsl_linalg_bidiag_decomp() uses panels of
 * BIDIAG_NB columns for N > BIDIAG_NX
 */
#define BIDIAG_NX 128
#define BIDIAG_NB 16

static void bidiag_unblocked (gsl_matrix * A, gsl_vector * tau_U, gsl_vector * tau_V, gsl_vector * tmp);
static void bidiag_panel (gsl_matrix * A, gsl_vector * tau_U, gsl_vector * tau_V, gsl_matrix * P,
                          gsl_matrix * X, gsl_vector * d, gsl_vector * e);

int 
gsl_linalg_bidiag_decomp (gsl_matrix * A, gsl_vector * tau_U, gsl_vector * tau_V)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("bidiagonal decomposition requires M>=N", GSL_EBADLEN);
    }
  else if (tau_U->size != N)
    {
      GSL_ERROR ("size of tau_U must be N", GSL_EBADLEN);
    }
  else if (tau_V->size + 1 != N)
    {
      GSL_ERROR ("size of tau_V must be (N - 1)", GSL_EBADLEN);
    }
  else if (N <= BIDIAG_NX)
    {
      /* small matrices: one Householder transformation at a time */
      gsl_vector * tmp = gsl_vector_alloc (M);

      if (tmp == NULL)
        {
          GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
        }

      bidiag_unblocked (A, tau_U, tau_V, tmp);

      gsl_vector_free (tmp);

      return GSL_SUCCESS;
    }
  else
    {
      /* gsl_linalg_bidiag_decomp2() with an allocated workspace */
      gsl_matrix * work = gsl_matrix_alloc (BIDIAG_NB, M + N + 2);
      int status;

      if (work == NULL)
        {
          GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
        }

      status = gsl_linalg_bidiag_decomp2 (A, tau_U, tau_V, work);

      gsl_matrix_free (work);

      return status;
    }
}

/*
gsl_linalg_bidiag_decomp2()
  Bidiagonalization A = U B V^T, as gsl_linalg_bidiag_decomp(), with a
workspace which allows the matrix to be reduced in panels, with about half
of the work in Level 3 BLAS

Inputs: A     - M-by-N matrix, M >= N; on output, B and the Householder
                vectors of U and V, as for gsl_linalg_bidiag_decomp()
        tau_U - (output) Householder scalars of U, length N
        tau_V - (output) Householder scalars of V, length N-1
        work  - workspace, nb-by-L with L >= M + N + 2; its number of rows
                nb >= 1 is the number of columns and rows which are
                reduced together (8 to 16 are suitable values)

Return: success/error

Notes:
1) The algorithm of Dongarra, Sorensen and Hammarling (Block reduction of
matrices to condensed forms for eigenvalue computations, J. Comput. Appl.
Math. 27, 215-227, 1989; LAPACK DGEBRD and DLABRD). Within a panel the
transformations are not applied to the matrix, but accumulated:

  A(true) = A - V P - X R

where the columns of V are the Householder vectors of U of the panel, the
rows of R those of V, and P (nb-by-N) and X^T (nb-by-M) are stored in the
workspace. Each transformation needs one product of the trailing matrix
with a vector (Level 2 BLAS), and after the panel the trailing matrix is
updated with two matrix products.

2) The panels are used while more than max(nb, BIDIAG_NX) columns remain;
the last columns, and small matrices, are reduced one transformation at a
time. The result is that of gsl_linalg_bidiag_decomp() up to rounding
errors
*/

int
gsl_linalg_bidiag_decomp2 (gsl_matrix * A, gsl_vector * tau_U, gsl_vector * tau_V, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("bidiagonal decomposition requires M>=N", GSL_EBADLEN);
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
      gsl_matrix_view X = gsl_matrix_submatrix (work, 0, 0, nb, M);
      gsl_matrix_view P = gsl_matrix_submatrix (work, 0, M, nb, N);
      gsl_vector_view d = gsl_matrix_column (work, M + N);
      gsl_vector_view e = gsl_matrix_column (work, M + N + 1);
      size_t i0 = 0, i;

      for (; i0 + nx < N; i0 += nb)
        {
          const size_t m = M - i0;
          const size_t n = N - i0;
          gsl_matrix_view Ai = gsl_matrix_submatrix (A, i0, i0, m, n);
          gsl_vector_view tU = gsl_vector_subvector (tau_U, i0, nb);
          gsl_vector_view tV = gsl_vector_subvector (tau_V, i0, nb);
          gsl_matrix_view Xi = gsl_matrix_submatrix (&X.matrix, 0, 0, nb, m);
          gsl_matrix_view Pi = gsl_matrix_submatrix (&P.matrix, 0, 0, nb, n);

          /* reduce the first nb columns and rows of A(i0:M,i0:N) */
          bidiag_panel (&Ai.matrix, &tU.vector, &tV.vector, &Pi.matrix, &Xi.matrix, &d.vector, &e.vector);

          /* A22 := A22 - V2 P2 - X2 R2 */
          {
            gsl_matrix_view A22 = gsl_matrix_submatrix (&Ai.matrix, nb, nb, m - nb, n - nb);
            gsl_matrix_const_view V2 = gsl_matrix_const_submatrix (&Ai.matrix, nb, 0, m - nb, nb);
            gsl_matrix_const_view P2 = gsl_matrix_const_submatrix (&Pi.matrix, 0, nb, nb, n - nb);
            gsl_matrix_const_view X2 = gsl_matrix_const_submatrix (&Xi.matrix, 0, nb, nb, m - nb);
            gsl_matrix_const_view R2 = gsl_matrix_const_submatrix (&Ai.matrix, 0, nb, nb, n - nb);

            gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, -1.0, &V2.matrix, &P2.matrix, 1.0, &A22.matrix);
            gsl_blas_dgemm (CblasTrans, CblasNoTrans, -1.0, &X2.matrix, &R2.matrix, 1.0, &A22.matrix);
          }

          /* the diagonal and superdiagonal of B, in place of the unit elements of the vectors */
          for (i = 0; i < nb; i++)
            {
              gsl_matrix_set (&Ai.matrix, i, i, gsl_vector_get (&d.vector, i));
              gsl_matrix_set (&Ai.matrix, i, i + 1, gsl_vector_get (&e.vector, i));
            }
        }

      /* the remaining columns */
      {
        gsl_matrix_view Ai = gsl_matrix_submatrix (A, i0, i0, M - i0, N - i0);
        gsl_vector_view tU = gsl_vector_subvector (tau_U, i0, N - i0);
        gsl_vector_view tmp = gsl_matrix_subrow (work, 0, 0, M - i0);

        if (N - i0 > 1)
          {
            gsl_vector_view tV = gsl_vector_subvector (tau_V, i0, N - i0 - 1);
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

/* Form the orthogonal matrices U, V, diagonal d and superdiagonal sd
   from the packed bidiagonal matrix A */

int
gsl_linalg_bidiag_unpack (const gsl_matrix * A, 
                          const gsl_vector * tau_U, 
                          gsl_matrix * U, 
                          const gsl_vector * tau_V,
                          gsl_matrix * V,
                          gsl_vector * diag, 
                          gsl_vector * superdiag)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  const size_t K = GSL_MIN(M, N);

  if (M < N)
    {
      GSL_ERROR ("matrix A must have M >= N", GSL_EBADLEN);
    }
  else if (tau_U->size != K)
    {
      GSL_ERROR ("size of tau must be MIN(M,N)", GSL_EBADLEN);
    }
  else if (tau_V->size + 1 != K)
    {
      GSL_ERROR ("size of tau must be MIN(M,N) - 1", GSL_EBADLEN);
    }
  else if (U->size1 != M || U->size2 != N)
    {
      GSL_ERROR ("size of U must be M x N", GSL_EBADLEN);
    }
  else if (V->size1 != N || V->size2 != N)
    {
      GSL_ERROR ("size of V must be N x N", GSL_EBADLEN);
    }
  else if (diag->size != K)
    {
      GSL_ERROR ("size of diagonal must match size of A", GSL_EBADLEN);
    }
  else if (superdiag->size + 1 != K)
    {
      GSL_ERROR ("size of subdiagonal must be (diagonal size - 1)", GSL_EBADLEN);
    }
  else
    {
      size_t i, j;

      /* Copy diagonal into diag */

      for (i = 0; i < N; i++)
        {
          double Aii = gsl_matrix_get (A, i, i);
          gsl_vector_set (diag, i, Aii);
        }

      /* Copy superdiagonal into superdiag */

      for (i = 0; i < N - 1; i++)
        {
          double Aij = gsl_matrix_get (A, i, i+1);
          gsl_vector_set (superdiag, i, Aij);
        }

      /* Initialize V to the identity */

      gsl_matrix_set_identity (V);

      for (i = N - 1; i-- > 0;)
        {
          /* Householder row transformation to accumulate V */
          gsl_vector_const_view h = gsl_matrix_const_subrow (A, i, i + 1, N - i - 1);
          double ti = gsl_vector_get (tau_V, i);
          gsl_matrix_view m = gsl_matrix_submatrix (V, i + 1, i + 1, N- i - 1, N - i - 1);
          gsl_vector_view work = gsl_matrix_subrow(U, 0, 0, N - i - 1);
          double * ptr = gsl_vector_ptr((gsl_vector *) &h.vector, 0);
          double tmp = *ptr;

          *ptr = 1.0;
          gsl_linalg_householder_left (ti, &h.vector, &m.matrix, &work.vector);
          *ptr = tmp;
        }

      /* Initialize U to the identity */

      gsl_matrix_set_identity (U);

      for (j = N; j-- > 0;)
        {
          /* Householder column transformation to accumulate U */
          gsl_vector_const_view h = gsl_matrix_const_subcolumn (A, j, j, M - j);
          double tj = gsl_vector_get (tau_U, j);
          gsl_matrix_view m = gsl_matrix_submatrix (U, j, j, M - j, N - j);
          
          gsl_linalg_householder_hm (tj, &h.vector, &m.matrix);
        }

      return GSL_SUCCESS;
    }
}

int
gsl_linalg_bidiag_unpack2 (gsl_matrix * A, 
                           gsl_vector * tau_U, 
                           gsl_vector * tau_V,
                           gsl_matrix * V)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  const size_t K = GSL_MIN(M, N);

  if (M < N)
    {
      GSL_ERROR ("matrix A must have M >= N", GSL_EBADLEN);
    }
  else if (tau_U->size != K)
    {
      GSL_ERROR ("size of tau must be MIN(M,N)", GSL_EBADLEN);
    }
  else if (tau_V->size + 1 != K)
    {
      GSL_ERROR ("size of tau must be MIN(M,N) - 1", GSL_EBADLEN);
    }
  else if (V->size1 != N || V->size2 != N)
    {
      GSL_ERROR ("size of V must be N x N", GSL_EBADLEN);
    }
  else
    {
      size_t i, j;

      /* Initialize V to the identity */

      gsl_matrix_set_identity (V);

      for (i = N - 1; i-- > 0;)
        {
          /* Householder row transformation to accumulate V */
          gsl_vector_const_view r = gsl_matrix_const_row (A, i);
          gsl_vector_const_view h = 
            gsl_vector_const_subvector (&r.vector, i + 1, N - (i+1));
          
          double ti = gsl_vector_get (tau_V, i);
          
          gsl_matrix_view m = 
            gsl_matrix_submatrix (V, i + 1, i + 1, N-(i+1), N-(i+1));
          
          gsl_linalg_householder_hm (ti, &h.vector, &m.matrix);
        }

      /* Copy superdiagonal into tau_v */

      for (i = 0; i < N - 1; i++)
        {
          double Aij = gsl_matrix_get (A, i, i+1);
          gsl_vector_set (tau_V, i, Aij);
        }

      /* Allow U to be unpacked into the same memory as A, copy
         diagonal into tau_U */

      for (j = N; j-- > 0;)
        {
          /* Householder column transformation to accumulate U */
          double tj = gsl_vector_get (tau_U, j);
          double Ajj = gsl_matrix_get (A, j, j);
          gsl_matrix_view m = gsl_matrix_submatrix (A, j, j, M-j, N-j);

          gsl_vector_set (tau_U, j, Ajj);
          gsl_linalg_householder_hm1 (tj, &m.matrix);
        }

      return GSL_SUCCESS;
    }
}


int
gsl_linalg_bidiag_unpack_B (const gsl_matrix * A, 
                            gsl_vector * diag, 
                            gsl_vector * superdiag)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  const size_t K = GSL_MIN(M, N);

  if (diag->size != K)
    {
      GSL_ERROR ("size of diagonal must match size of A", GSL_EBADLEN);
    }
  else if (superdiag->size + 1 != K)
    {
      GSL_ERROR ("size of subdiagonal must be (matrix size - 1)", GSL_EBADLEN);
    }
  else
    {
      size_t i;

      /* Copy diagonal into diag */

      for (i = 0; i < K; i++)
        {
          double Aii = gsl_matrix_get (A, i, i);
          gsl_vector_set (diag, i, Aii);
        }

      /* Copy superdiagonal into superdiag */

      for (i = 0; i < K - 1; i++)
        {
          double Aij = gsl_matrix_get (A, i, i+1);
          gsl_vector_set (superdiag, i, Aij);
        }

      return GSL_SUCCESS;
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/*
bidiag_unblocked()
  Bidiagonalization of an M-by-N matrix, M >= N, one Householder
transformation at a time

Inputs: A     - M-by-N matrix
        tau_U - (output) Householder scalars of U, length N
        tau_V - (output) Householder scalars of V, length N-1 (not
                referenced for N = 1)
        tmp   - workspace, length M
*/

static void
bidiag_unblocked (gsl_matrix * A, gsl_vector * tau_U, gsl_vector * tau_V, gsl_vector * tmp)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  size_t j;

  for (j = 0 ; j < N; j++)
    {
      /* apply Householder transformation to current column */
      gsl_vector_view v = gsl_matrix_subcolumn(A, j, j, M - j);
      double tau_j = gsl_linalg_householder_transform (&v.vector);

      /* apply the transformation to the remaining columns */
      if (j + 1 < N)
        {
          gsl_matrix_view m = gsl_matrix_submatrix (A, j, j + 1, M - j, N - j - 1);
          gsl_vector_view work = gsl_vector_subvector(tau_U, j, N - j - 1);
          double * ptr = gsl_vector_ptr(&v.vector, 0);
          double tmp0 = *ptr;

          *ptr = 1.0;
          gsl_linalg_householder_left (tau_j, &v.vector, &m.matrix, &work.vector);
          *ptr = tmp0;
        }

      gsl_vector_set (tau_U, j, tau_j);

      /* apply Householder transformation to current row */
      if (j + 1 < N)
        {
          v = gsl_matrix_subrow (A, j, j + 1, N - j - 1);
          tau_j = gsl_linalg_householder_transform (&v.vector);

          /* apply the transformation to the remaining rows */
          if (j + 1 < M)
            {
              gsl_matrix_view m = gsl_matrix_submatrix (A, j + 1, j + 1, M - j - 1, N - j - 1);
              gsl_vector_view work = gsl_vector_subvector(tmp, 0, M - j - 1);
              gsl_linalg_householder_right (tau_j, &v.vector, &m.matrix, &work.vector);
            }

          gsl_vector_set (tau_V, j, tau_j);
        }
    }
}

/*
bidiag_panel()
  Reduce the first nb columns and rows of an m-by-n matrix A, nb < n <= m,
to bidiagonal form, without applying the transformations to the rest of
the matrix (see gsl_linalg_bidiag_decomp2())

Inputs: A     - m-by-n matrix. On output the first nb columns hold the
                Householder vectors of U (V, with unit diagonal), the
                first nb rows those of V (R, with unit superdiagonal), and
                A(nb:m,nb:n) is unchanged: the reduced matrix is
                A(nb:m,nb:n) - V(nb:m,:) P(:,nb:n) - X^T(nb:m,:) R(:,nb:n)
        tau_U - (output) Householder scalars of U, length nb
        tau_V - (output) Householder scalars of V, length nb
        P     - (output) nb-by-n matrix P
        X     - (output) nb-by-m matrix X^T
        d     - (output) diagonal of B, length nb
        e     - (output) superdiagonal of B, length nb

Notes:
1) For column c: the transformation H of the column gives
A := H A = A - u p, p = tau u^T A (row c of P), and that of the row,
A := A G = A - x r with r the Householder vector of G (row c of R) and
x = tau A r^T (row c of X^T)
*/

static void
bidiag_panel (gsl_matrix * A, gsl_vector * tau_U, gsl_vector * tau_V, gsl_matrix * P, gsl_matrix * X,
              gsl_vector * d, gsl_vector * e)
{
  const size_t m = A->size1;
  const size_t n = A->size2;
  const size_t nb = tau_U->size;
  size_t c;

  for (c = 0; c < nb; c++)
    {
      gsl_vector_view col = gsl_matrix_subcolumn (A, c, c, m - c);
      gsl_vector_view row = gsl_matrix_subrow (A, c, c + 1, n - c - 1);
      gsl_vector_view p = gsl_matrix_subrow (P, c, c + 1, n - c - 1);
      gsl_vector_view x = gsl_matrix_subrow (X, c, c + 1, m - c - 1);
      gsl_matrix_const_view A1 = gsl_matrix_const_submatrix (A, c, c + 1, m - c, n - c - 1);
      gsl_matrix_const_view A2 = gsl_matrix_const_submatrix (A, c + 1, c + 1, m - c - 1, n - c - 1);
      gsl_matrix_const_view Pc1 = gsl_matrix_const_submatrix (P, 0, c + 1, c + 1, n - c - 1);   /* P(0:c,c+1:n) */
      gsl_matrix_const_view Vc1 = gsl_matrix_const_submatrix (A, c + 1, 0, m - c - 1, c + 1);   /* V(c+1:m,0:c) */

      /* elements P(c,0:c) and X(c,0:c) are not used: they hold the
         short vectors of the updates below */
      gsl_vector_view t1 = gsl_matrix_subrow (P, c, 0, c + 1);
      gsl_vector_view t2 = gsl_matrix_subrow (X, c, 0, c + 1);
      double tau;

      if (c > 0)
        {
          gsl_matrix_const_view V = gsl_matrix_const_submatrix (A, c, 0, m - c, c);        /* V(c:m,0:c-1) */
          gsl_matrix_const_view Xc = gsl_matrix_const_submatrix (X, 0, c, c, m - c);       /* X^T(c:m,0:c-1)^T */
          gsl_vector_const_view pc = gsl_matrix_const_subcolumn (P, c, 0, c);              /* P(0:c-1,c) */
          gsl_vector_const_view rc = gsl_matrix_const_subcolumn (A, c, 0, c);              /* R(0:c-1,c) */

          /* column c of the true matrix: a := a - V(c:m,0:c) P(0:c,c) - X^T(c:m,0:c) R(0:c,c) */
          gsl_blas_dgemv (CblasNoTrans, -1.0, &V.matrix, &pc.vector, 1.0, &col.vector);
          gsl_blas_dgemv (CblasTrans, -1.0, &Xc.matrix, &rc.vector, 1.0, &col.vector);
        }

      /* Householder transformation of the column */
      tau = gsl_linalg_householder_transform (&col.vector);
      gsl_vector_set (tau_U, c, tau);
      gsl_vector_set (d, c, gsl_matrix_get (A, c, c));
      gsl_matrix_set (A, c, c, 1.0);

      /* p = tau u^T A(true)(c:m,c+1:n) */
      gsl_blas_dgemv (CblasTrans, 1.0, &A1.matrix, &col.vector, 0.0, &p.vector);

      if (c > 0)
        {
          gsl_matrix_const_view V = gsl_matrix_const_submatrix (A, c, 0, m - c, c);
          gsl_matrix_const_view Xc = gsl_matrix_const_submatrix (X, 0, c, c, m - c);
          gsl_matrix_const_view P0 = gsl_matrix_const_submatrix (P, 0, c + 1, c, n - c - 1);  /* P(0:c-1,c+1:n) */
          gsl_matrix_const_view R0 = gsl_matrix_const_submatrix (A, 0, c + 1, c, n - c - 1);  /* R(0:c-1,c+1:n) */
          gsl_vector_view s1 = gsl_vector_subvector (&t1.vector, 0, c);
          gsl_vector_view s2 = gsl_vector_subvector (&t2.vector, 0, c);

          /* p := p - P0^T (V^T u) - R0^T (X u) */
          gsl_blas_dgemv (CblasTrans, 1.0, &V.matrix, &col.vector, 0.0, &s1.vector);
          gsl_blas_dgemv (CblasNoTrans, 1.0, &Xc.matrix, &col.vector, 0.0, &s2.vector);
          gsl_blas_dgemv (CblasTrans, -1.0, &P0.matrix, &s1.vector, 1.0, &p.vector);
          gsl_blas_dgemv (CblasTrans, -1.0, &R0.matrix, &s2.vector, 1.0, &p.vector);
        }

      gsl_blas_dscal (tau, &p.vector);

      /* row c of the true matrix: r := r - V(c,0:c+1) P(0:c+1,c+1:n) - X^T(c,0:c) R(0:c,c+1:n) */
      {
        gsl_vector_const_view vc = gsl_matrix_const_subrow (A, c, 0, c + 1);

        gsl_blas_dgemv (CblasTrans, -1.0, &Pc1.matrix, &vc.vector, 1.0, &row.vector);
      }

      if (c > 0)
        {
          gsl_matrix_const_view R0 = gsl_matrix_const_submatrix (A, 0, c + 1, c, n - c - 1);
          gsl_vector_const_view xc = gsl_matrix_const_subcolumn (X, c, 0, c);              /* X^T(c,0:c-1) */

          gsl_blas_dgemv (CblasTrans, -1.0, &R0.matrix, &xc.vector, 1.0, &row.vector);
        }

      /* Householder transformation of the row */
      tau = gsl_linalg_householder_transform (&row.vector);
      gsl_vector_set (tau_V, c, tau);
      gsl_vector_set (e, c, gsl_matrix_get (A, c, c + 1));
      gsl_matrix_set (A, c, c + 1, 1.0);

      /* x = tau A(true)(c+1:m,c+1:n) r^T */
      gsl_blas_dgemv (CblasNoTrans, 1.0, &A2.matrix, &row.vector, 0.0, &x.vector);

      /* x := x - V(c+1:m,0:c+1) (P(0:c+1,c+1:n) r^T) */
      gsl_blas_dgemv (CblasNoTrans, 1.0, &Pc1.matrix, &row.vector, 0.0, &t1.vector);
      gsl_blas_dgemv (CblasNoTrans, -1.0, &Vc1.matrix, &t1.vector, 1.0, &x.vector);

      if (c > 0)
        {
          gsl_matrix_const_view R0 = gsl_matrix_const_submatrix (A, 0, c + 1, c, n - c - 1);
          gsl_matrix_const_view X1 = gsl_matrix_const_submatrix (X, 0, c + 1, c, m - c - 1);  /* X^T(c+1:m,0:c-1)^T */
          gsl_vector_view s2 = gsl_vector_subvector (&t2.vector, 0, c);

          /* x := x - X^T(c+1:m,0:c) (R(0:c,c+1:n) r^T) */
          gsl_blas_dgemv (CblasNoTrans, 1.0, &R0.matrix, &row.vector, 0.0, &s2.vector);
          gsl_blas_dgemv (CblasTrans, -1.0, &X1.matrix, &s2.vector, 1.0, &x.vector);
        }

      gsl_blas_dscal (tau, &x.vector);
    }
}
