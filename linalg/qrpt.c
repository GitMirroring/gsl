/* linalg/qrpt.c
 * 
 * Copyright (C) 1996, 1997, 1998, 1999, 2000, 2007 Gerard Jungman, Brian Gough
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
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_permute_vector.h>
#include <gsl/gsl_blas.h>

#include <gsl/gsl_linalg.h>

#include "apply_givens.c"

/* columns per panel of gsl_linalg_QRPT_decomp() */
#define QRPT_NB 32

static size_t qrpt_panel (gsl_matrix * A, const size_t j0, const size_t b, gsl_permutation * p,
                          int * signum, gsl_matrix * work);

/* Factorise a general M x N matrix A into
 *
 *   A P = Q R
 *
 * where Q is orthogonal (M x M) and R is upper triangular (M x N).
 * When A is rank deficient, r = rank(A) < n, then the permutation is
 * used to ensure that the lower n - r rows of R are zero and the first
 * r columns of Q form an orthonormal basis for A.
 *
 * Q is stored as a packed set of Householder transformations in the
 * strict lower triangular part of the input matrix.
 *
 * R is stored in the diagonal and upper triangle of the input matrix.
 *
 * P: column j of P is column k of the identity matrix, where k =
 * permutation->data[j]
 *
 * The full matrix for Q can be obtained as the product
 *
 *       Q = Q_k .. Q_2 Q_1
 *
 * where k = MIN(M,N) and
 *
 *       Q_i = (I - tau_i * v_i * v_i')
 *
 * and where v_i is a Householder vector
 *
 *       v_i = [1, m(i+1,i), m(i+2,i), ... , m(M,i)]
 *
 * This storage scheme is the same as in LAPACK.  See LAPACK's
 * dgeqpf.f for details.
 * 
 */

int
gsl_linalg_QRPT_decomp (gsl_matrix * A, gsl_vector * tau, gsl_permutation * p, int *signum, gsl_vector * norm)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = GSL_MIN (M, N);

  if (tau->size != K)
    {
      GSL_ERROR ("size of tau must be MIN(M,N)", GSL_EBADLEN);
    }
  else if (p->size != N)
    {
      GSL_ERROR ("permutation size must be N", GSL_EBADLEN);
    }
  else if (norm->size != N)
    {
      GSL_ERROR ("norm size must be N", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = GSL_MIN (QRPT_NB, K);
      gsl_matrix * T = gsl_matrix_alloc (nb, K);
      gsl_matrix * work = gsl_matrix_alloc (nb + 3, N);
      int status;
      size_t j;

      if (T == NULL || work == NULL)
        {
          if (T)
            gsl_matrix_free (T);
          if (work)
            gsl_matrix_free (work);
          GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
        }

      status = gsl_linalg_QRPT_decomp_r (A, T, p, signum, work);

      /* tau = diag(T) */
      for (j = 0; j < K; ++j)
        gsl_vector_set (tau, j, gsl_matrix_get (T, j % nb, j));

      gsl_matrix_free (T);
      gsl_matrix_free (work);

      return status;
    }
}

/*
gsl_linalg_QRPT_decomp_r()
  QR decomposition with column pivoting, A P = Q R, using the blocked
algorithm of Quintana-Orti, Sun and Bischof [1]

Inputs: A      - M-by-N matrix; on output, R in the upper triangle (upper
                 trapezoid if M < N) and the Householder vectors below
                 the diagonal
        T      - (output) nb-by-K block reflector, K = MIN(M,N),
                 1 <= nb <= K, in the format of gsl_linalg_QR_decomp_r():
                 Q = I - V T V^T for the first K columns of A
        p      - (output) permutation of length N
        signum - (output) sign of the permutation
        work   - workspace, (nb+3)-by-N

Return: success/error

Notes:
1) At each step the remaining column of largest norm is moved to the
pivot position (the first one in case of ties), so that

|R(k,k)| >= || R(k:K-1,j) ||   for j > k

and the magnitudes of the diagonal elements of R are non-increasing.
The pivots are those of the unblocked Businger-Golub algorithm (up to
rounding).

2) The columns are factored in panels of up to nb columns. Within a panel
only the pivot column and the pivot row are brought up to date; the
update of the rest of the matrix is accumulated in an N-by-nb matrix F,

A := A - V F^T

and applied with Level 3 BLAS at the end of the panel.

3) The column norms are downdated after each step, and recomputed when
the downdate has lost too much accuracy, using the criterion of Drmac and
Bujanovic [2]: relative to the norm at its last computation, not to its
previous value. A recomputation needs the up-to-date column, so the
panel then ends early.

4) The workspace holds F^T (rows 0 to nb-1), the partial column norms
(row nb), the norms at their last computation (row nb+1) and tau
(row nb+2).

References:

[1] G. Quintana-Orti, X. Sun and C. H. Bischof, "A BLAS-3 version of the
    QR factorization with column pivoting", SIAM J. Sci. Comput. 19(5),
    pp. 1486-1494, 1998.

[2] Z. Drmac and Z. Bujanovic, "On the failure of rank-revealing QR
    factorization software - a case study", ACM Trans. Math. Softw. 35(2),
    article 12, 2008.
*/

int
gsl_linalg_QRPT_decomp_r (gsl_matrix * A, gsl_matrix * T, gsl_permutation * p, int *signum, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = GSL_MIN (M, N);

  if (T->size1 == 0 || T->size1 > K || T->size2 != K)
    {
      GSL_ERROR ("T matrix must be nb-by-MIN(M,N) with 1 <= nb <= MIN(M,N)", GSL_EBADLEN);
    }
  else if (p->size != N)
    {
      GSL_ERROR ("permutation size must be N", GSL_EBADLEN);
    }
  else if (work->size1 != T->size1 + 3 || work->size2 != N)
    {
      GSL_ERROR ("workspace must be (nb+3)-by-N", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = T->size1;
      gsl_vector_view vn1 = gsl_matrix_row (work, nb);
      gsl_vector_view vn2 = gsl_matrix_row (work, nb + 1);
      gsl_vector_view tau = gsl_matrix_subrow (work, nb + 2, 0, K);
      gsl_matrix_view QR = gsl_matrix_submatrix (A, 0, 0, M, K);
      size_t j;

      *signum = 1;
      gsl_permutation_init (p);

      for (j = 0; j < N; ++j)
        {
          gsl_vector_view c = gsl_matrix_column (A, j);
          double x = gsl_blas_dnrm2 (&c.vector);

          gsl_vector_set (&vn1.vector, j, x);
          gsl_vector_set (&vn2.vector, j, x);
        }

      j = 0;
      while (j < K)
        {
          const size_t b = GSL_MIN (nb, K - j);
          j += qrpt_panel (A, j, b, p, signum, work);
        }

      /* block reflector of the panels of nb columns */
      return gsl_linalg_QR_T (&QR.matrix, &tau.vector, T);
    }
}

int
gsl_linalg_QRPT_decomp2 (const gsl_matrix * A, gsl_matrix * q, gsl_matrix * r, gsl_vector * tau, gsl_permutation * p, int *signum, gsl_vector * norm)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (q->size1 != M || q->size2 !=M) 
    {
      GSL_ERROR ("q must be M x M", GSL_EBADLEN);
    }
  else if (r->size1 != M || r->size2 !=N)
    {
      GSL_ERROR ("r must be M x N", GSL_EBADLEN);
    }
  else if (tau->size != GSL_MIN (M, N))
    {
      GSL_ERROR ("size of tau must be MIN(M,N)", GSL_EBADLEN);
    }
  else if (p->size != N)
    {
      GSL_ERROR ("permutation size must be N", GSL_EBADLEN);
    }
  else if (norm->size != N)
    {
      GSL_ERROR ("norm size must be N", GSL_EBADLEN);
    }

  gsl_matrix_memcpy (r, A);

  gsl_linalg_QRPT_decomp (r, tau, p, signum, norm);

  /* FIXME:  aliased arguments depends on behavior of unpack routine! */

  gsl_linalg_QR_unpack (r, tau, q, r);

  return GSL_SUCCESS;
}


/* Solves the system A x = b using the Q R P^T factorisation,

   R z = Q^T b

   x = P z;

   to obtain x. Based on SLATEC code. */

int
gsl_linalg_QRPT_solve (const gsl_matrix * QR,
                       const gsl_vector * tau,
                       const gsl_permutation * p,
                       const gsl_vector * b,
                       gsl_vector * x)
{
  if (QR->size1 != QR->size2)
    {
      GSL_ERROR ("QR matrix must be square", GSL_ENOTSQR);
    }
  else if (QR->size1 != p->size)
    {
      GSL_ERROR ("matrix size must match permutation size", GSL_EBADLEN);
    }
  else if (QR->size1 != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (QR->size2 != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else
    {
      gsl_vector_memcpy (x, b);

      gsl_linalg_QRPT_svx (QR, tau, p, x);
      
      return GSL_SUCCESS;
    }
}

int
gsl_linalg_QRPT_svx (const gsl_matrix * QR,
                     const gsl_vector * tau,
                     const gsl_permutation * p,
                     gsl_vector * x)
{
  if (QR->size1 != QR->size2)
    {
      GSL_ERROR ("QR matrix must be square", GSL_ENOTSQR);
    }
  else if (QR->size1 != p->size)
    {
      GSL_ERROR ("matrix size must match permutation size", GSL_EBADLEN);
    }
  else if (QR->size2 != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else
    {
      /* compute sol = Q^T b */

      gsl_linalg_QR_QTvec (QR, tau, x);

      /* Solve R x = sol, storing x inplace in sol */

      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, QR, x);

      gsl_permute_vector_inverse (p, x);

      return GSL_SUCCESS;
    }
}

/* Find the least squares solution to the overdetermined system 
 *
 *   A x = b 
 *  
 * for M >= N using the QRPT factorization A P = Q R. Assumes
 * A has full column rank.
 */

int
gsl_linalg_QRPT_lssolve (const gsl_matrix * QR, const gsl_vector * tau, const gsl_permutation * p,
                         const gsl_vector * b, gsl_vector * x, gsl_vector * residual)
{
  const size_t N = QR->size2;
  int status = gsl_linalg_QRPT_lssolve2(QR, tau, p, b, N, x, residual);
  return status;
}

/* Find the least squares solution to the overdetermined system 
 *
 *   A x = b 
 *  
 * for M >= N using the QRPT factorization A P = Q R, where A
 * is assumed rank deficient with a given rank.
 */

int
gsl_linalg_QRPT_lssolve2 (const gsl_matrix * QR, const gsl_vector * tau, const gsl_permutation * p,
                          const gsl_vector * b, const size_t rank, gsl_vector * x, gsl_vector * residual)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("QR matrix must have M>=N", GSL_EBADLEN);
    }
  else if (M != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (rank == 0 || rank > N)
    {
      GSL_ERROR ("rank must have 0 < rank <= N", GSL_EBADLEN);
    }
  else if (N != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (M != residual->size)
    {
      GSL_ERROR ("matrix size must match residual size", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_const_view R11 = gsl_matrix_const_submatrix (QR, 0, 0, rank, rank);
      gsl_vector_view QTb1 = gsl_vector_subvector(residual, 0, rank);
      gsl_vector_view x1 = gsl_vector_subvector(x, 0, rank);
      size_t i;

      /* compute work = Q^T b */
      gsl_vector_memcpy(residual, b);
      gsl_linalg_QR_QTvec (QR, tau, residual);

      /* solve R_{11} x(1:r) = [Q^T b](1:r) */
      gsl_vector_memcpy(&(x1.vector), &(QTb1.vector));
      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &(R11.matrix), &(x1.vector));

      /* x(r+1:N) = 0 */
      for (i = rank; i < N; ++i)
        gsl_vector_set(x, i, 0.0);

      /* compute x = P y */
      gsl_permute_vector_inverse (p, x);

      /* compute residual = b - A x = Q (Q^T b - R x) */
      gsl_vector_set_zero(&(QTb1.vector));
      gsl_linalg_QR_Qvec(QR, tau, residual);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_QRPT_solve_r()
  Solve the square system A x = b using the factorization A P = Q R
from gsl_linalg_QRPT_decomp_r(): R z = Q^T b, x = P z

Inputs: QR - N-by-N QRPT factored matrix
        T  - nb-by-N block reflector
        p  - permutation
        b  - right hand side, length N
        x  - (output) solution, length N
*/

int
gsl_linalg_QRPT_solve_r (const gsl_matrix * QR, const gsl_matrix * T, const gsl_permutation * p,
                         const gsl_vector * b, gsl_vector * x)
{
  if (QR->size1 != QR->size2)
    {
      GSL_ERROR ("QR matrix must be square", GSL_ENOTSQR);
    }
  else if (QR->size1 != p->size)
    {
      GSL_ERROR ("matrix size must match permutation size", GSL_EBADLEN);
    }
  else
    {
      int status = gsl_linalg_QR_solve_r (QR, T, b, x);

      if (status)
        return status;

      return gsl_permute_vector_inverse (p, x);
    }
}

/*
gsl_linalg_QRPT_lssolve_r()
  Least squares solution of the overdetermined system A x = b, M >= N,
A of full column rank, using the factorization A P = Q R from
gsl_linalg_QRPT_decomp_r()

Inputs: QR       - M-by-N QRPT factored matrix
        T        - nb-by-N block reflector
        p        - permutation
        b        - right hand side, length M
        x        - (output) solution, length N
        residual - (output) residual b - A x, length M
        work     - workspace, length N
*/

int
gsl_linalg_QRPT_lssolve_r (const gsl_matrix * QR, const gsl_matrix * T, const gsl_permutation * p,
                           const gsl_vector * b, gsl_vector * x, gsl_vector * residual, gsl_vector * work)
{
  return gsl_linalg_QRPT_lssolve2_r (QR, T, p, b, QR->size2, x, residual, work);
}

/*
gsl_linalg_QRPT_lssolve2_r()
  Least squares solution of the overdetermined system A x = b, M >= N,
using the leading rank-by-rank block R11 of R: the basic solution
x = P [ R11^{-1} (Q^T b)(0:rank-1) ; 0 ]

Inputs: QR       - M-by-N QRPT factored matrix
        T        - nb-by-N block reflector
        p        - permutation
        b        - right hand side, length M
        rank     - rank to use, 0 < rank <= N (e.g. from gsl_linalg_QRPT_rank())
        x        - (output) solution, length N
        residual - (output) residual b - A x, length M
        work     - workspace, length N
*/

int
gsl_linalg_QRPT_lssolve2_r (const gsl_matrix * QR, const gsl_matrix * T, const gsl_permutation * p,
                            const gsl_vector * b, const size_t rank, gsl_vector * x,
                            gsl_vector * residual, gsl_vector * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("QR matrix must have M >= N", GSL_EBADLEN);
    }
  else if (M != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (rank == 0 || rank > N)
    {
      GSL_ERROR ("rank must have 0 < rank <= N", GSL_EBADLEN);
    }
  else if (N != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (M != residual->size)
    {
      GSL_ERROR ("matrix size must match residual size", GSL_EBADLEN);
    }
  else if (N != p->size)
    {
      GSL_ERROR ("matrix size must match permutation size", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_const_view R11 = gsl_matrix_const_submatrix (QR, 0, 0, rank, rank);
      gsl_vector_view QTb1 = gsl_vector_subvector (residual, 0, rank);
      gsl_vector_view x1 = gsl_vector_subvector (x, 0, rank);
      int status;

      /* residual := Q^T b */
      gsl_vector_memcpy (residual, b);
      status = gsl_linalg_QR_QTvec_r (QR, T, residual, work);
      if (status)
        return status;

      /* x = P [ R11^{-1} (Q^T b)(0:rank-1) ; 0 ] */
      gsl_vector_set_zero (x);
      gsl_vector_memcpy (&x1.vector, &QTb1.vector);
      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, &R11.matrix, &x1.vector);
      gsl_permute_vector_inverse (p, x);

      /* residual = b - A x = Q [ 0 ; (Q^T b)(rank:M-1) ] */
      gsl_vector_set_zero (&QTb1.vector);

      return gsl_linalg_QR_Qvec_r (QR, T, residual, work);
    }
}

int
gsl_linalg_QRPT_QRsolve (const gsl_matrix * Q, const gsl_matrix * R,
                         const gsl_permutation * p,
                         const gsl_vector * b,
                         gsl_vector * x)
{
  if (Q->size1 != Q->size2 || R->size1 != R->size2)
    {
      return GSL_ENOTSQR;
    }
  else if (Q->size1 != p->size || Q->size1 != R->size1
           || Q->size1 != b->size)
    {
      return GSL_EBADLEN;
    }
  else
    {
      /* compute b' = Q^T b */

      gsl_blas_dgemv (CblasTrans, 1.0, Q, b, 0.0, x);

      /* Solve R x = b', storing x inplace */

      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, R, x);

      /* Apply permutation to solution in place */

      gsl_permute_vector_inverse (p, x);

      return GSL_SUCCESS;
    }
}

int
gsl_linalg_QRPT_Rsolve (const gsl_matrix * QR,
                        const gsl_permutation * p,
                        const gsl_vector * b,
                        gsl_vector * x)
{
  if (QR->size1 != QR->size2)
    {
      GSL_ERROR ("QR matrix must be square", GSL_ENOTSQR);
    }
  else if (QR->size1 != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (QR->size2 != x->size)
    {
      GSL_ERROR ("matrix size must match x size", GSL_EBADLEN);
    }
  else if (p->size != x->size)
    {
      GSL_ERROR ("permutation size must match x size", GSL_EBADLEN);
    }
  else
    {
      /* Copy x <- b */

      gsl_vector_memcpy (x, b);

      /* Solve R x = b, storing x inplace */

      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, QR, x);

      gsl_permute_vector_inverse (p, x);

      return GSL_SUCCESS;
    }
}


int
gsl_linalg_QRPT_Rsvx (const gsl_matrix * QR,
                      const gsl_permutation * p,
                      gsl_vector * x)
{
  if (QR->size1 != QR->size2)
    {
      GSL_ERROR ("QR matrix must be square", GSL_ENOTSQR);
    }
  else if (QR->size2 != x->size)
    {
      GSL_ERROR ("matrix size must match x size", GSL_EBADLEN);
    }
  else if (p->size != x->size)
    {
      GSL_ERROR ("permutation size must match x size", GSL_EBADLEN);
    }
  else
    {
      /* Solve R x = b, storing x inplace */

      gsl_blas_dtrsv (CblasUpper, CblasNoTrans, CblasNonUnit, QR, x);

      gsl_permute_vector_inverse (p, x);

      return GSL_SUCCESS;
    }
}



/* Update a Q R P^T factorisation for A P= Q R ,  A' = A + u v^T,

   Q' R' P^-1 = QR P^-1 + u v^T
   = Q (R + Q^T u v^T P ) P^-1
   = Q (R + w v^T P) P^-1

   where w = Q^T u.

   Algorithm from Golub and Van Loan, "Matrix Computations", Section
   12.5 (Updating Matrix Factorizations, Rank-One Changes)  */

int
gsl_linalg_QRPT_update (gsl_matrix * Q, gsl_matrix * R,
                        const gsl_permutation * p,
                        gsl_vector * w, const gsl_vector * v)
{
  const size_t M = R->size1;
  const size_t N = R->size2;

  if (Q->size1 != M || Q->size2 != M)
    {
      GSL_ERROR ("Q matrix must be M x M if R is M x N", GSL_ENOTSQR);
    }
  else if (w->size != M)
    {
      GSL_ERROR ("w must be length M if R is M x N", GSL_EBADLEN);
    }
  else if (v->size != N)
    {
      GSL_ERROR ("v must be length N if R is M x N", GSL_EBADLEN);
    }
  else
    {
      size_t j, k;
      double w0;

      /* Apply Given's rotations to reduce w to (|w|, 0, 0, ... , 0) 

         J_1^T .... J_(n-1)^T w = +/- |w| e_1

         simultaneously applied to R,  H = J_1^T ... J^T_(n-1) R
         so that H is upper Hessenberg.  (12.5.2) */

      for (k = M - 1; k > 0; k--)
        {
          double c, s;
          double wk = gsl_vector_get (w, k);
          double wkm1 = gsl_vector_get (w, k - 1);

          gsl_linalg_givens (wkm1, wk, &c, &s);
          gsl_linalg_givens_gv (w, k - 1, k, c, s);
          apply_givens_qr (M, N, Q, R, k - 1, k, c, s);
        }

      w0 = gsl_vector_get (w, 0);

      /* Add in w v^T  (Equation 12.5.3) */

      for (j = 0; j < N; j++)
        {
          double r0j = gsl_matrix_get (R, 0, j);
          size_t p_j = gsl_permutation_get (p, j);
          double vj = gsl_vector_get (v, p_j);
          gsl_matrix_set (R, 0, j, r0j + w0 * vj);
        }

      /* Apply Givens transformations R' = G_(n-1)^T ... G_1^T H  
         Equation 12.5.4 */

     for (k = 1; k < GSL_MIN(M,N+1); k++)
        {
          double c, s;
          double diag = gsl_matrix_get (R, k - 1, k - 1);
          double offdiag = gsl_matrix_get (R, k, k - 1);

          gsl_linalg_givens (diag, offdiag, &c, &s);
          apply_givens_qr (M, N, Q, R, k - 1, k, c, s);

          gsl_matrix_set (R, k, k - 1, 0.0);    /* exact zero of G^T */
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_QRPT_rank()
  Estimate rank of triangular matrix from QRPT decomposition

Inputs: QR  - QRPT decomposed matrix
        tol - tolerance for rank determination; if < 0,
              a default value is used:
              20 * (M + N) * eps(max(|diag(R)|))

Return: rank estimate
*/

size_t
gsl_linalg_QRPT_rank (const gsl_matrix * QR, const double tol)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;
  gsl_vector_const_view diag = gsl_matrix_const_diagonal(QR);
  double eps;
  size_t i;
  size_t r = 0;

  if (tol < 0.0)
    {
      double min, max, absmax;
      int ee;

      gsl_vector_minmax(&diag.vector, &min, &max);
      absmax = GSL_MAX(fabs(min), fabs(max));

      if (absmax == 0.0)
        return 0; /* R = 0 */

      ee = (int) (log(absmax) / M_LN2); /* can't use log2 since its not ANSI */

      eps = 20.0 * (M + N) * pow(2.0, (double) ee) * GSL_DBL_EPSILON;
    }
  else
    eps = tol;

  /* count number of diagonal elements with |di| > eps */
  for (i = 0; i < GSL_MIN(M, N); ++i)
    {
      double di = gsl_vector_get(&diag.vector, i);
      if (fabs(di) > eps)
        ++r;
    }

  return r;
}

int
gsl_linalg_QRPT_rcond(const gsl_matrix * QR, double * rcond, gsl_vector * work)
{
  const size_t M = QR->size1;
  const size_t N = QR->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (work->size != 3 * N)
    {
      GSL_ERROR ("work vector must have length 3*N", GSL_EBADLEN);
    }
  else
    {
      gsl_matrix_const_view R = gsl_matrix_const_submatrix (QR, 0, 0, N, N);
      int status;

      status = gsl_linalg_tri_rcond(CblasUpper, &R.matrix, rcond, work);

      return status;
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/*
qrpt_panel()
  Factor a panel of up to b columns of A(j0:M-1,j0:N-1) with column
pivoting, and update the remaining columns

Inputs: A      - M-by-N matrix, columns 0:j0-1 already factored
        j0     - first column of the panel
        b      - maximum number of columns of the panel
        p      - permutation
        signum - sign of the permutation
        work   - workspace of gsl_linalg_QRPT_decomp_r()

Return: number of columns factored, 1 <= kb <= b

Notes:
1) In local coordinates A := A(j0:M-1,j0:N-1), m-by-n, the true matrix
after k steps is A - V F^T with V = A(:,0:k-1) the Householder vectors
and F = A^T V T~ the accumulated update (F is stored as F^T in the first
rows of work). Step k updates the pivot column and computes

F(:,k) = tau_k [ A - V F^T ]^T v_k
       = tau_k A^T v_k - F(:,0:k-1) (tau_k V^T v_k)

and the pivot row, which is final, and downdates the column norms with
the final pivot row.

2) Elements F(0:k,k) are not needed; F(0:k-1,k) holds the vector
-tau_k V^T v_k.
*/

static size_t
qrpt_panel (gsl_matrix * A, const size_t j0, const size_t b, gsl_permutation * p,
            int * signum, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t m = M - j0;
  const size_t n = N - j0;
  const size_t nb = work->size1 - 3;
  const double tol3z = sqrt (GSL_DBL_EPSILON);
  gsl_matrix_view Av = gsl_matrix_submatrix (A, j0, j0, m, n);
  gsl_matrix_view Ftv = gsl_matrix_submatrix (work, 0, 0, b, n);
  gsl_vector_view vn1v = gsl_matrix_subrow (work, nb, j0, n);
  gsl_vector_view vn2v = gsl_matrix_subrow (work, nb + 1, j0, n);
  gsl_matrix * Al = &Av.matrix;
  gsl_matrix * Ft = &Ftv.matrix;
  gsl_vector * vn1 = &vn1v.vector;
  gsl_vector * vn2 = &vn2v.vector;
  size_t kb = 0;   /* columns factored */
  size_t nrecompute = 0;
  size_t k, j;

  for (k = 0; k < b && nrecompute == 0; ++k)
    {
      gsl_vector_view vn = gsl_vector_subvector (vn1, k, n - k);
      const size_t pvt = k + gsl_blas_idamax (&vn.vector);
      gsl_vector_view v = gsl_matrix_subcolumn (Al, k, k, m - k);
      double tauk, akk;

      /* bring the column of largest norm into the pivot position */
      if (pvt != k)
        {
          gsl_matrix_swap_columns (A, j0 + pvt, j0 + k);
          gsl_permutation_swap (p, j0 + pvt, j0 + k);
          *signum = -(*signum);

          for (j = 0; j < k; ++j)
            {
              double * f1 = gsl_matrix_ptr (Ft, j, pvt);
              double * f2 = gsl_matrix_ptr (Ft, j, k);
              double tmp = *f1;
              *f1 = *f2;
              *f2 = tmp;
            }

          gsl_vector_set (vn1, pvt, gsl_vector_get (vn1, k));
          gsl_vector_set (vn2, pvt, gsl_vector_get (vn2, k));
        }

      /* bring the pivot column up to date: A(k:m-1,k) -= V(k:m-1,0:k-1) F(k,0:k-1)^T */
      if (k > 0)
        {
          gsl_matrix_view V = gsl_matrix_submatrix (Al, k, 0, m - k, k);
          gsl_vector_view f = gsl_matrix_subcolumn (Ft, k, 0, k);

          gsl_blas_dgemv (CblasNoTrans, -1.0, &V.matrix, &f.vector, 1.0, &v.vector);
        }

      /* Householder reflector of the pivot column */
      tauk = gsl_linalg_householder_transform (&v.vector);
      gsl_matrix_set (work, nb + 2, j0 + k, tauk);
      akk = gsl_vector_get (&v.vector, 0);
      gsl_vector_set (&v.vector, 0, 1.0);

      if (k + 1 < n)
        {
          gsl_matrix_view A2 = gsl_matrix_submatrix (Al, k, k + 1, m - k, n - k - 1);
          gsl_vector_view fk = gsl_matrix_subrow (Ft, k, k + 1, n - k - 1);
          gsl_matrix_view F2 = gsl_matrix_submatrix (Ft, 0, k + 1, k + 1, n - k - 1);
          gsl_vector_view ak = gsl_matrix_subrow (Al, k, 0, k + 1);
          gsl_vector_view rk = gsl_matrix_subrow (Al, k, k + 1, n - k - 1);

          /* F(k+1:n-1,k) = tau_k A(k:m-1,k+1:n-1)^T v_k */
          gsl_blas_dgemv (CblasTrans, tauk, &A2.matrix, &v.vector, 0.0, &fk.vector);

          if (k > 0)
            {
              gsl_matrix_view V = gsl_matrix_submatrix (Al, k, 0, m - k, k);
              gsl_vector_view aux = gsl_matrix_subrow (Ft, k, 0, k);
              gsl_matrix_view F1 = gsl_matrix_submatrix (Ft, 0, k + 1, k, n - k - 1);

              /* aux = -tau_k V(k:m-1,0:k-1)^T v_k; F(k+1:n-1,k) += F(k+1:n-1,0:k-1) aux */
              gsl_blas_dgemv (CblasTrans, -tauk, &V.matrix, &v.vector, 0.0, &aux.vector);
              gsl_blas_dgemv (CblasTrans, 1.0, &F1.matrix, &aux.vector, 1.0, &fk.vector);
            }

          /* pivot row: A(k,k+1:n-1) -= A(k,0:k) F(k+1:n-1,0:k)^T, with A(k,k) = 1 */
          gsl_blas_dgemv (CblasTrans, -1.0, &F2.matrix, &ak.vector, 1.0, &rk.vector);

          /* downdate the norms of the remaining columns */
          for (j = k + 1; j < n; ++j)
            {
              double * nj = gsl_vector_ptr (vn1, j);

              if (*nj != 0.0)
                {
                  double t = fabs (gsl_matrix_get (Al, k, j)) / (*nj);
                  double r;

                  t = GSL_MAX ((1.0 + t) * (1.0 - t), 0.0);
                  r = (*nj) / gsl_vector_get (vn2, j);

                  if (t * r * r <= tol3z)
                    {
                      *nj = -1.0; /* recompute after the panel */
                      ++nrecompute;
                    }
                  else
                    {
                      *nj *= sqrt (t);
                    }
                }
            }
        }

      gsl_vector_set (&v.vector, 0, akk);
      ++kb;
    }

  /* update the rest of the matrix: A(kb:m-1,kb:n-1) -= V(kb:m-1,0:kb-1) F(kb:n-1,0:kb-1)^T */
  if (kb < GSL_MIN (m, n))
    {
      gsl_matrix_view V = gsl_matrix_submatrix (Al, kb, 0, m - kb, kb);
      gsl_matrix_view F2 = gsl_matrix_submatrix (Ft, 0, kb, kb, n - kb);
      gsl_matrix_view A22 = gsl_matrix_submatrix (Al, kb, kb, m - kb, n - kb);

      gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, -1.0, &V.matrix, &F2.matrix, 1.0, &A22.matrix);

      /* recompute the norms which lost accuracy */
      for (j = kb; j < n && nrecompute > 0; ++j)
        {
          if (gsl_vector_get (vn1, j) < 0.0)
            {
              gsl_vector_view c = gsl_matrix_subcolumn (Al, j, kb, m - kb);
              double x = gsl_blas_dnrm2 (&c.vector);

              gsl_vector_set (vn1, j, x);
              gsl_vector_set (vn2, j, x);
              --nrecompute;
            }
        }
    }

  return kb;
}
