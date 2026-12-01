/* linalg/cod.c
 * 
 * Copyright (C) 2016, 2017 Patrick Alken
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

/*
 * This module contains routines for factoring an M-by-N matrix A as:
 *
 * A P = Q R Z^T
 *
 * known as the Complete Orthogonal Decomposition, where:
 *
 * P is a N-by-N permutation matrix
 * Q is M-by-M orthogonal
 * R has an r-by-r upper triangular block
 * Z is N-by-N orthogonal
 *
 * When A is full rank, Z = I and this becomes the QR decomposition
 * with column pivoting. When A is rank deficient, then
 *
 * R = [ R11 0 ] where R11 is r-by-r and r = rank(A)
 *     [  0  0 ]
 */

/* rows per block of the RZ decomposition and of the application of Z */
#define COD_NB 32

static int cod_RZ(gsl_matrix * A, gsl_vector * tau, gsl_matrix * work);
static void cod_RZ_T(const gsl_matrix * V, const gsl_vector * tau, gsl_matrix * T);
static void cod_RZ_apply(const size_t i0, const gsl_matrix * V, const gsl_matrix * T, gsl_matrix * C,
                         gsl_matrix * W);
static double cod_householder_transform(double *alpha, gsl_vector * v);
static int cod_householder_mh(const double tau, const gsl_vector * v,
                              gsl_matrix * A, gsl_vector * work);
static int cod_householder_hv(const double tau, const gsl_vector * v, gsl_vector * w);
static int cod_householder_Zvec(const gsl_matrix * QRZT, const gsl_vector * tau_Z, const size_t rank,
                                gsl_vector * v);
static int cod_trireg_solve(const gsl_matrix * R, const double lambda, const gsl_vector * b,
                            gsl_matrix * S, gsl_vector * x, gsl_vector * work);

int
gsl_linalg_COD_decomp_e(gsl_matrix * A, gsl_vector * tau_Q, gsl_vector * tau_Z,
                        gsl_permutation * p, double tol, size_t * rank, gsl_vector * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (tau_Q->size != GSL_MIN (M, N))
    {
      GSL_ERROR ("size of tau_Q must be MIN(M,N)", GSL_EBADLEN);
    }
  else if (tau_Z->size != GSL_MIN (M, N))
    {
      GSL_ERROR ("size of tau_Z must be MIN(M,N)", GSL_EBADLEN);
    }
  else if (p->size != N)
    {
      GSL_ERROR ("permutation size must be N", GSL_EBADLEN);
    }
  else if (work->size != N)
    {
      GSL_ERROR ("work size must be N", GSL_EBADLEN);
    }
  else
    {
      int status, signum;
      size_t r;

      /* decompose: A P = Q R */
      status = gsl_linalg_QRPT_decomp(A, tau_Q, p, &signum, work);
      if (status)
        return status;

      /* estimate rank of A */
      r = gsl_linalg_QRPT_rank(A, tol);

      gsl_vector_set_zero(tau_Z);

      if (r > 0 && r < N)
        {
          /*
           * matrix is rank-deficient, so that the R factor is
           *
           * R = [ R11 R12 ] =~ [ R11 R12 ]
           *     [  0  R22 ]    [  0   0  ]
           *
           * compute RZ decomposition of upper trapezoidal matrix
           * [ R11 R12 ] = [ R11~ 0 ] Z
           */
          const size_t nb = GSL_MIN(COD_NB, r);
          gsl_matrix_view R_upper = gsl_matrix_submatrix(A, 0, 0, r, N);
          gsl_vector_view t = gsl_vector_subvector(tau_Z, 0, r);
          gsl_matrix * rz_work = gsl_matrix_alloc(r + nb, nb);

          if (rz_work == NULL)
            {
              GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
            }

          status = cod_RZ(&R_upper.matrix, &t.vector, rz_work);
          gsl_matrix_free(rz_work);

          if (status)
            return status;
        }

      *rank = r;

      return GSL_SUCCESS;
    }
}

int
gsl_linalg_COD_decomp(gsl_matrix * A, gsl_vector * tau_Q, gsl_vector * tau_Z,
                      gsl_permutation * p, size_t * rank, gsl_vector * work)
{
  return gsl_linalg_COD_decomp_e(A, tau_Q, tau_Z, p, -1.0, rank, work);
}

/*
gsl_linalg_COD_lssolve()
  Find the least squares solution to the overdetermined system 

min ||b - A x||^2

using the COD factorization A P = Q R Z^T. For a rank deficient or
underdetermined (M < N) system, this is the least squares solution of
minimum norm (of the matrix with R22 set to zero)

Inputs: QRZT     - matrix A, in COD compressed format, M-by-N
        tau_Q    - Householder scalars for Q, length min(M,N)
        tau_Z    - Householder scalars for Z, length min(M,N)
        perm     - permutation matrix
        rank     - rank of A
        b        - rhs vector, length M
        x        - (output) solution vector, length N
        residual - (output) residual vector, b - A x, length M
*/

int
gsl_linalg_COD_lssolve (const gsl_matrix * QRZT, const gsl_vector * tau_Q, const gsl_vector * tau_Z,
                        const gsl_permutation * perm, const size_t rank, const gsl_vector * b,
                        gsl_vector * x, gsl_vector * residual)
{
  const size_t M = QRZT->size1;
  const size_t N = QRZT->size2;

  if (M != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (rank > GSL_MIN (M, N))
    {
      GSL_ERROR ("rank must be <= MIN(M,N)", GSL_EBADLEN);
    }
  else if (N != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (M != residual->size)
    {
      GSL_ERROR ("matrix size must match residual size", GSL_EBADLEN);
    }
  else if (rank == 0)
    {
      /* A = 0: x = 0, residual = b */
      gsl_vector_set_zero(x);
      gsl_vector_memcpy(residual, b);
      return GSL_SUCCESS;
    }
  else
    {
      gsl_matrix_const_view R11 = gsl_matrix_const_submatrix (QRZT, 0, 0, rank, rank);
      gsl_vector_view QTb1 = gsl_vector_subvector(residual, 0, rank);
      gsl_vector_view x1 = gsl_vector_subvector(x, 0, rank);

      gsl_vector_set_zero(x);

      /* compute residual = Q^T b = [ c1 ; c2 ] */
      gsl_vector_memcpy(residual, b);
      gsl_linalg_QR_QTvec (QRZT, tau_Q, residual);

      /* solve x1 := R11^{-1} (Q^T b)(1:r) */
      gsl_vector_memcpy(&(x1.vector), &(QTb1.vector));
      gsl_blas_dtrsv(CblasUpper, CblasNoTrans, CblasNonUnit, &(R11.matrix), &(x1.vector));

      /* compute Z ( R11^{-1} x1; 0 ) */
      cod_householder_Zvec(QRZT, tau_Z, rank, x);

      /* compute x = P Z^T ( R11^{-1} x1; 0 ) */
      gsl_permute_vector_inverse(perm, x);

      /* compute residual = b - A x = Q (Q^T b - R [ R11^{-1} x1; 0 ]) = Q [ 0 ; c2 ] */
      gsl_vector_set_zero(&(QTb1.vector));
      gsl_linalg_QR_Qvec(QRZT, tau_Q, residual);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_COD_lssolve2()
  Find the least squares solution to the Tikhonov regularized
system in standard form:

min ||b - A x||^2 + lambda^2 ||x||^2

using the COD factorization A P = Q R Z^T (any M, N)

Inputs: lambda   - parameter
        QRZT     - matrix A, in COD compressed format, M-by-N
        tau_Q    - Householder scalars for Q, length min(M,N)
        tau_Z    - Householder scalars for Z, length min(M,N)
        perm     - permutation matrix
        rank     - rank of A
        b        - rhs vector, length M
        x        - (output) solution vector, length N
        residual - (output) residual vector, b - A x, length M
        S        - workspace, rank-by-rank
        work     - workspace, length rank
*/

int
gsl_linalg_COD_lssolve2 (const double lambda, const gsl_matrix * QRZT, const gsl_vector * tau_Q, const gsl_vector * tau_Z,
                         const gsl_permutation * perm, const size_t rank, const gsl_vector * b,
                         gsl_vector * x, gsl_vector * residual, gsl_matrix * S, gsl_vector * work)
{
  const size_t M = QRZT->size1;
  const size_t N = QRZT->size2;

  if (M != b->size)
    {
      GSL_ERROR ("matrix size must match b size", GSL_EBADLEN);
    }
  else if (rank > GSL_MIN (M, N))
    {
      GSL_ERROR ("rank must be <= MIN(M,N)", GSL_EBADLEN);
    }
  else if (N != x->size)
    {
      GSL_ERROR ("matrix size must match solution size", GSL_EBADLEN);
    }
  else if (M != residual->size)
    {
      GSL_ERROR ("matrix size must match residual size", GSL_EBADLEN);
    }
  else if (rank > 0 && (S->size1 != rank || S->size2 != rank))
    {
      GSL_ERROR ("S must be rank-by-rank", GSL_EBADLEN);
    }
  else if (rank > 0 && work->size != rank)
    {
      GSL_ERROR ("work must be length rank", GSL_EBADLEN);
    }
  else if (rank == 0)
    {
      /* A = 0: x = 0, residual = b */
      gsl_vector_set_zero(x);
      gsl_vector_memcpy(residual, b);
      return GSL_SUCCESS;
    }
  else
    {
      gsl_matrix_const_view R11 = gsl_matrix_const_submatrix (QRZT, 0, 0, rank, rank);
      gsl_vector_view c1 = gsl_vector_subvector(residual, 0, rank);
      gsl_vector_view y1 = gsl_vector_subvector(x, 0, rank);

      gsl_vector_set_zero(x);

      /* compute residual = Q^T b = [ c1 ; c2 ]*/
      gsl_vector_memcpy(residual, b);
      gsl_linalg_QR_QTvec (QRZT, tau_Q, residual);

      /* solve [ R11 ; lambda*I ] y1 = [ (Q^T b)(1:r) ; 0 ] */
      {
        int status = cod_trireg_solve(&(R11.matrix), lambda, &(c1.vector), S, &(y1.vector), work);
        if (status)
          return status;
      }

      /* save y1 for later residual calculation */
      gsl_vector_memcpy(work, &(y1.vector));

      /* compute Z [ y1; 0 ] */
      cod_householder_Zvec(QRZT, tau_Z, rank, x);

      /* compute x = P Z^T ( y1; 0 ) */
      gsl_permute_vector_inverse(perm, x);

      /* compute residual = b - A x = Q (Q^T b - [ R11 y1; 0 ]) = Q [ c1 - R11*y1 ; c2 ] */

      /* work = R11*y1 */
      gsl_blas_dtrmv(CblasUpper, CblasNoTrans, CblasNonUnit, &(R11.matrix), work);

      gsl_vector_sub(&(c1.vector), work);
      gsl_linalg_QR_Qvec(QRZT, tau_Q, residual);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_COD_unpack()
  Unpack encoded COD decomposition into the matrices Q,R,Z,P

Inputs: QRZT  - encoded COD decomposition
        tau_Q - Householder scalars for Q
        tau_Z - Householder scalars for Z
        rank  - rank of matrix (as determined from gsl_linalg_COD_decomp)
        Q     - (output) M-by-M matrix Q
        R     - (output) M-by-N matrix R
        Z     - (output) N-by-N matrix Z
*/

int
gsl_linalg_COD_unpack(const gsl_matrix * QRZT, const gsl_vector * tau_Q,
                      const gsl_vector * tau_Z, const size_t rank, gsl_matrix * Q,
                      gsl_matrix * R, gsl_matrix * Z)
{
  const size_t M = QRZT->size1;
  const size_t N = QRZT->size2;

  if (tau_Q->size != GSL_MIN (M, N))
    {
      GSL_ERROR ("size of tau_Q must be MIN(M,N)", GSL_EBADLEN);
    }
  else if (tau_Z->size != GSL_MIN (M, N))
    {
      GSL_ERROR ("size of tau_Z must be MIN(M,N)", GSL_EBADLEN);
    }
  else if (rank > GSL_MIN (M, N))
    {
      GSL_ERROR ("rank must be <= MIN(M,N)", GSL_EBADLEN);
    }
  else if (Q->size1 != M || Q->size2 != M)
    {
      GSL_ERROR ("Q must by M-by-M", GSL_EBADLEN);
    }
  else if (R->size1 != M || R->size2 != N)
    {
      GSL_ERROR ("R must by M-by-N", GSL_EBADLEN);
    }
  else if (Z->size1 != N || Z->size2 != N)
    {
      GSL_ERROR ("Z must by N-by-N", GSL_EBADLEN);
    }
  else
    {
      const size_t K = GSL_MIN (M, N);
      const size_t nb = GSL_MIN (COD_NB, K);
      gsl_matrix_const_view QR = gsl_matrix_const_submatrix(QRZT, 0, 0, M, K);
      gsl_matrix * T = gsl_matrix_alloc(nb, K);
      gsl_matrix * work = gsl_matrix_alloc(K, nb);
      size_t j;

      if (T == NULL || work == NULL)
        {
          if (T)
            gsl_matrix_free(T);
          if (work)
            gsl_matrix_free(work);
          GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
        }

      /* form Q = Q I with the block reflector, nb columns at a time */
      gsl_linalg_QR_T(&QR.matrix, tau_Q, T);
      gsl_matrix_set_identity(Q);

      for (j = 0; j < M; j += nb)
        {
          const size_t cb = GSL_MIN(nb, M - j);
          gsl_matrix_view Qj = gsl_matrix_submatrix(Q, 0, j, M, cb);
          gsl_matrix_view w = gsl_matrix_submatrix(work, 0, 0, K, cb);

          gsl_linalg_QR_Qmat_r(&QR.matrix, T, &Qj.matrix, &w.matrix);
        }

      gsl_matrix_free(T);
      gsl_matrix_free(work);

      /* form Z matrix */
      gsl_matrix_set_identity(Z);

      if (rank < N)
        {
          gsl_vector_view w = gsl_matrix_row(Z, 0); /* not used by gsl_linalg_COD_matZ */
          int status;

          /* multiply I by Z from the right */
          status = gsl_linalg_COD_matZ(QRZT, tau_Z, rank, Z, &w.vector);
          if (status)
            return status;
        }

      /* copy rank-by-rank upper triangle of QRZT into R and zero the rest */
      gsl_matrix_set_zero(R);

      if (rank > 0)
        {
          gsl_matrix_view R11 = gsl_matrix_submatrix(R, 0, 0, rank, rank);
          gsl_matrix_const_view QRZT11 = gsl_matrix_const_submatrix(QRZT, 0, 0, rank, rank);

          gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &R11.matrix, &QRZT11.matrix);
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_COD_matZ
  Multiply an M-by-N matrix A on the right by Z (N-by-N)

Inputs: QRZT  - encoded COD matrix
        tau_Z - Householder scalars for Z
        rank  - matrix rank
        A     - on input, M-by-N matrix
                on output, A * Z
        work  - workspace of length M
*/

int
gsl_linalg_COD_matZ(const gsl_matrix * QRZT, const gsl_vector * tau_Z, const size_t rank,
                    gsl_matrix * A, gsl_vector * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (tau_Z->size != GSL_MIN (QRZT->size1, QRZT->size2))
    {
      GSL_ERROR("tau_Z must be GSL_MIN(M,N)", GSL_EBADLEN);
    }
  else if (QRZT->size2 != N)
    {
      GSL_ERROR("QRZT must have N columns", GSL_EBADLEN);
    }
  else if (work->size != M)
    {
      GSL_ERROR("workspace must be length M", GSL_EBADLEN);
    }
  else if (rank > GSL_MIN (QRZT->size1, QRZT->size2))
    {
      GSL_ERROR("rank must be <= MIN(M,N)", GSL_EBADLEN);
    }
  else
    {
      /* if rank == N, then Z = I and there is nothing to do */
      if (rank > 0 && rank < N)
        {
          /*
           * A Z = A H_{r-1} ... H_0: blocks of reflectors from the last one,
           * each applied with Level 3 BLAS
           */
          const size_t nb = GSL_MIN(COD_NB, rank);
          gsl_matrix * mwork = gsl_matrix_alloc(M + nb, nb);
          gsl_vector_const_view tau = gsl_vector_const_subvector(tau_Z, 0, rank);
          size_t end = rank;

          if (mwork == NULL)
            {
              GSL_ERROR ("failed to allocate workspace", GSL_ENOMEM);
            }

          while (end > 0)
            {
              const size_t ib = GSL_MIN(nb, end);
              const size_t i0 = end - ib;
              gsl_matrix_const_view V = gsl_matrix_const_submatrix(QRZT, i0, rank, ib, N - rank);
              gsl_vector_const_view t = gsl_vector_const_subvector(&tau.vector, i0, ib);
              gsl_matrix_view T = gsl_matrix_submatrix(mwork, 0, 0, ib, ib);
              gsl_matrix_view W = gsl_matrix_submatrix(mwork, nb, 0, M, ib);

              cod_RZ_T(&V.matrix, &t.vector, &T.matrix);
              cod_RZ_apply(i0, &V.matrix, &T.matrix, A, &W.matrix);

              end = i0;
            }

          gsl_matrix_free(mwork);
        }

      (void) work;

      return GSL_SUCCESS;
    }
}


/*********************************************
 * INTERNAL ROUTINES                         *
 *********************************************/

/*
cod_RZ()
  Perform RZ decomposition of an upper trapezoidal matrix,

A = [ A11 A12 ] = [ R 0 ] Z

where A is M-by-N with N >= M, A11 is M-by-M upper triangular,
and A12 is M-by-(N-M). On output, Z is stored as Householder
reflectors in the A12 portion of A,

Z = Z(1) Z(2) ... Z(M)

Inputs: A    - M-by-N matrix with N >= M
               On input, upper trapezoidal matrix [ A11 A12 ]
               On output, A11 is overwritten by R (subdiagonal elements
               are not touched), and A12 is overwritten by Z in packed storage
        tau  - (output) Householder scalars, size M
        work - workspace, (M + nb)-by-nb, 1 <= nb <= M

Notes:
1) The reflector H_k = I - tau_k v_k v_k^T of row k, with v_k = e_k on
columns 0:M-1 and the vector stored in A(k,M:N-1) on columns M:N-1,
annihilates A(k,M:N-1); A H_{M-1} ... H_0 = [ R 0 ].

2) The rows are processed in blocks of nb from the bottom, as in LAPACK
DTZRZF: within a block the reflectors are applied one at a time to the
rows of the block, and then together to the rows above it with Level 3
BLAS (cod_RZ_apply()).
*/

static int
cod_RZ(gsl_matrix * A, gsl_vector * tau, gsl_matrix * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nb = work->size2;

  if (tau->size != M)
    {
      GSL_ERROR("tau has wrong size", GSL_EBADLEN);
    }
  else if (N < M)
    {
      GSL_ERROR("N must be >= M", GSL_EINVAL);
    }
  else if (nb == 0 || nb > M || work->size1 != M + nb)
    {
      GSL_ERROR("workspace must be (M + nb)-by-nb", GSL_EBADLEN);
    }
  else if (M == N)
    {
      /* quick return */
      gsl_vector_set_all(tau, 0.0);
      return GSL_SUCCESS;
    }
  else
    {
      size_t end = M;

      while (end > 0)
        {
          const size_t ib = GSL_MIN(nb, end);
          const size_t i0 = end - ib;
          size_t k;

          /* reflectors of rows end-1, ..., i0, applied to the rows i0:k-1 of the block */
          for (k = end; k > i0 && k--; )
            {
              double *alpha = gsl_matrix_ptr(A, k, k);
              gsl_vector_view z = gsl_matrix_subrow(A, k, M, N - M);
              double tauk;

              /* compute Householder reflection to zero [ A(k,k) A(k,M+1:N) ] */
              tauk = cod_householder_transform(alpha, &z.vector);
              gsl_vector_set(tau, k, tauk);

              if ((tauk != 0) && (k > i0))
                {
                  gsl_vector_view w = gsl_matrix_subcolumn(work, 0, nb, k - i0);
                  gsl_matrix_view B = gsl_matrix_submatrix(A, i0, k, k - i0, N - k);

                  cod_householder_mh(tauk, &z.vector, &B.matrix, &w.vector);
                }
            }

          /* rows 0:i0-1 := rows 0:i0-1 H_{end-1} ... H_{i0} */
          if (i0 > 0)
            {
              gsl_matrix_const_view V = gsl_matrix_const_submatrix(A, i0, M, ib, N - M);
              gsl_vector_const_view t = gsl_vector_const_subvector(tau, i0, ib);
              gsl_matrix_view T = gsl_matrix_submatrix(work, 0, 0, ib, ib);
              gsl_matrix_view W = gsl_matrix_submatrix(work, nb, 0, i0, ib);
              gsl_matrix_view C = gsl_matrix_submatrix(A, 0, 0, i0, N);

              cod_RZ_T(&V.matrix, &t.vector, &T.matrix);
              cod_RZ_apply(i0, &V.matrix, &T.matrix, &C.matrix, &W.matrix);
            }

          end = i0;
        }

      return GSL_SUCCESS;
    }
}

/*
cod_RZ_T()
  Triangular factor of a block of RZ reflectors (LAPACK DLARZT, forward,
rowwise): H_{i0} H_{i0+1} ... H_{i0+ib-1} = I - Y T Y^T, with the columns
of Y the vectors v_j = e_{i0+j} + [ 0 ; V(j,:)^T ]

Inputs: V   - ib-by-L, the rows of A(i0:i0+ib-1,M:N-1) holding the reflectors
        tau - Householder scalars, length ib
        T   - (output) ib-by-ib upper triangular

Notes:
1) Since the unit parts of the v_j are in different positions,
v_i^T v_j = V(i,:) V(j,:)^T, and T(0:j-1,j) = -tau_j T(0:j-1,0:j-1) V(0:j-1,:) V(j,:)^T
*/

static void
cod_RZ_T(const gsl_matrix * V, const gsl_vector * tau, gsl_matrix * T)
{
  const size_t ib = V->size1;
  size_t j;

  for (j = 0; j < ib; ++j)
    {
      const double tj = gsl_vector_get(tau, j);

      if (j > 0)
        {
          gsl_vector_view t = gsl_matrix_subcolumn(T, j, 0, j);

          if (tj == 0.0)
            {
              gsl_vector_set_zero(&t.vector);
            }
          else
            {
              gsl_matrix_const_view V0 = gsl_matrix_const_submatrix(V, 0, 0, j, V->size2);
              gsl_vector_const_view vj = gsl_matrix_const_row(V, j);
              gsl_matrix_const_view T0 = gsl_matrix_const_submatrix(T, 0, 0, j, j);

              gsl_blas_dgemv(CblasNoTrans, -tj, &V0.matrix, &vj.vector, 0.0, &t.vector);
              gsl_blas_dtrmv(CblasUpper, CblasNoTrans, CblasNonUnit, &T0.matrix, &t.vector);
            }
        }

      gsl_matrix_set(T, j, j, tj);
    }
}

/*
cod_RZ_apply()
  C := C H_{i0+ib-1} ... H_{i0} = C (I - Y T Y^T)^T = C - (C Y) T^T Y^T

Inputs: i0 - index of the first reflector of the block
        V  - ib-by-L reflectors (see cod_RZ_T()); they act on the columns
             i0:i0+ib-1 and N-L:N-1 of C
        T  - ib-by-ib triangular factor from cod_RZ_T()
        C  - m-by-N matrix
        W  - workspace, m-by-ib
*/

static void
cod_RZ_apply(const size_t i0, const gsl_matrix * V, const gsl_matrix * T, gsl_matrix * C,
             gsl_matrix * W)
{
  const size_t m = C->size1;
  const size_t N = C->size2;
  const size_t ib = V->size1;
  const size_t L = V->size2;
  gsl_matrix_view C1 = gsl_matrix_submatrix(C, 0, i0, m, ib);
  gsl_matrix_view C2 = gsl_matrix_submatrix(C, 0, N - L, m, L);

  /* W = C Y = C1 + C2 V^T */
  gsl_matrix_memcpy(W, &C1.matrix);
  gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, &C2.matrix, V, 1.0, W);

  /* W := W T^T */
  gsl_blas_dtrmm(CblasRight, CblasUpper, CblasTrans, CblasNonUnit, 1.0, T, W);

  /* C1 -= W, C2 -= W V */
  gsl_matrix_sub(&C1.matrix, W);
  gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, -1.0, W, V, 1.0, &C2.matrix);
}

static double
cod_householder_transform(double *alpha, gsl_vector * v)
{
  double beta, tau;
  double xnorm = gsl_blas_dnrm2(v);

  if (xnorm == 0)
    {
      return 0.0; /* tau = 0 */
    }

  beta = - (*alpha >= 0.0 ? +1.0 : -1.0) * gsl_hypot(*alpha, xnorm);
  tau = (beta - *alpha) / beta;

  {
    double s = (*alpha - beta);
    
    if (fabs(s) > GSL_DBL_MIN) 
      {
        gsl_blas_dscal (1.0 / s, v);
      }
    else
      {
        gsl_blas_dscal (GSL_DBL_EPSILON / s, v);
        gsl_blas_dscal (1.0 / GSL_DBL_EPSILON, v);
      }

    *alpha = beta;
  }
  
  return tau;
}

/*
cod_householder_hv
  Apply Householder reflection H = (I - tau*v*v') to vector v from the left,

w' = H * w

Inputs: tau  - Householder scalar
        v    - Householder vector, size M
        w    - on input, w vector, size M
               on output, H * w

Notes:
1) Based on LAPACK routine DLARZ
*/

static int
cod_householder_hv(const double tau, const gsl_vector * v, gsl_vector * w)
{
  if (tau == 0)
    {
      return GSL_SUCCESS; /* H = I */
    }
  else
    {
      const size_t M = w->size;
      const size_t L = v->size;
      double w0 = gsl_vector_get(w, 0);
      gsl_vector_view w1 = gsl_vector_subvector(w, M - L, L);
      double d1, d;

      /* d1 := v . w(M-L:M) */
      gsl_blas_ddot(v, &w1.vector, &d1);

      /* d := w(1) + v . w(M-L:M) */
      d = w0 + d1;

      /* w(1) = w(1) - tau * d */
      gsl_vector_set(w, 0, w0 - tau * d);

      /* w(M-L:M) = w(M-L:M) - tau * d * v */
      gsl_blas_daxpy(-tau * d, v, &w1.vector);

      return GSL_SUCCESS;
    }
}

/*
cod_householder_mh
  Apply Householder reflection H = (I - tau*v*v') to matrix A from the right

Inputs: tau  - Householder scalar
        v    - Householder vector, size N-M
        A    - matrix, size M-by-N
        work - workspace, size M

Notes:
1) Based on LAPACK routine DLARZ
*/

static int
cod_householder_mh(const double tau, const gsl_vector * v, gsl_matrix * A,
                   gsl_vector * work)
{
  if (tau == 0)
    {
      return GSL_SUCCESS; /* H = I */
    }
  else
    {
      const size_t M = A->size1;
      const size_t N = A->size2;
      const size_t L = v->size;
      gsl_vector_view A1 = gsl_matrix_subcolumn(A, 0, 0, M);
      gsl_matrix_view C = gsl_matrix_submatrix(A, 0, N - L, M, L);

      /* work(1:M) = A(1:M,1) */
      gsl_vector_memcpy(work, &A1.vector);

      /* work(1:M) = work(1:M) + A(1:M,M+1:N) * v(1:N-M) */
      gsl_blas_dgemv(CblasNoTrans, 1.0, &C.matrix, v, 1.0, work);

      /* A(1:M,1) = A(1:M,1) - tau * work(1:M) */
      gsl_blas_daxpy(-tau, work, &A1.vector);

      /* A(1:M,M+1:N) = A(1:M,M+1:N) - tau * work(1:M) * v(1:N-M)' */
      gsl_blas_dger(-tau, work, v, &C.matrix);

      return GSL_SUCCESS;
    }
}

/*
cod_householder_Zvec
  Multiply a vector by Z

Inputs: QRZT  - encoded COD matrix
        tau_Z - Householder scalars for Z
        rank  - matrix rank
        v     - on input, vector of length N
                on output, Z * v
*/

static int
cod_householder_Zvec(const gsl_matrix * QRZT, const gsl_vector * tau_Z, const size_t rank,
                     gsl_vector * v)
{
  const size_t M = QRZT->size1;
  const size_t N = QRZT->size2;

  if (tau_Z->size != GSL_MIN (M, N))
    {
      GSL_ERROR("tau_Z must be GSL_MIN(M,N)", GSL_EBADLEN);
    }
  else if (v->size != N)
    {
      GSL_ERROR("v must be length N", GSL_EBADLEN);
    }
  else
    {
      if (rank < N)
        {
          size_t i;

          for (i = 0; i < rank; ++i)
            {
              gsl_vector_const_view h = gsl_matrix_const_subrow (QRZT, i, rank, N - rank);
              gsl_vector_view w = gsl_vector_subvector (v, i, N - i);
              double ti = gsl_vector_get (tau_Z, i);
              cod_householder_hv(ti, &h.vector, &w.vector);
            }
        }

      return GSL_SUCCESS;
    }
}

/*
cod_trireg_solve()

  This function computes the solution to the least squares system

  [    R     ] x = [ b ]
  [ lambda*I ]     [ 0 ]

where R is an N-by-N upper triangular matrix, lambda is a scalar parameter,
and b is a vector of length N, with the QR decomposition of the
triangle on top of a diagonal matrix (gsl_linalg_QR_UD_decomp(), Level 3
BLAS)

Inputs: R      - upper triangular matrix
        lambda - scalar parameter lambda > 0
        b      - right hand side vector b
        S      - workspace, N-by-N
        x      - (output) least squares solution of the system
        work   - workspace of length N
*/

static int
cod_trireg_solve (const gsl_matrix * R, const double lambda, const gsl_vector * b,
                  gsl_matrix * S, gsl_vector * x, gsl_vector * work)
{
  const size_t N = R->size2;

  if (lambda <= 0.0)
    {
      GSL_ERROR("lambda must be positive", GSL_EINVAL);
    }
  else
    {
      const size_t nb = GSL_MIN(COD_NB, N);
      gsl_matrix * Y = gsl_matrix_alloc(N, N);
      gsl_matrix * T = gsl_matrix_alloc(nb, N);
      gsl_vector * v = gsl_vector_calloc(4 * N);
      gsl_vector_view bb, xx, b1, x1;
      int status;

      if (Y == NULL || T == NULL || v == NULL)
        {
          if (Y)
            gsl_matrix_free(Y);
          if (T)
            gsl_matrix_free(T);
          if (v)
            gsl_vector_free(v);
          GSL_ERROR("failed to allocate workspace", GSL_ENOMEM);
        }

      bb = gsl_vector_subvector(v, 0, 2 * N);
      xx = gsl_vector_subvector(v, 2 * N, 2 * N);
      b1 = gsl_vector_subvector(v, 0, N);
      x1 = gsl_vector_subvector(v, 2 * N, N);

      /* [ R ; lambda I ] = Q [ S ; 0 ] */
      gsl_matrix_set_zero(S);
      gsl_matrix_tricpy(CblasUpper, CblasNonUnit, S, R);
      gsl_vector_set_all(work, lambda);
      status = gsl_linalg_QR_UD_decomp(S, work, Y, T);

      if (status == GSL_SUCCESS)
        {
          /* x = S^{-1} (Q^T [ b ; 0 ])(0:N-1) */
          gsl_vector_memcpy(&b1.vector, b);
          status = gsl_linalg_QR_UD_lssolve(S, Y, T, &bb.vector, &xx.vector, work);
          gsl_vector_memcpy(x, &x1.vector);
        }

      gsl_matrix_free(Y);
      gsl_matrix_free(T);
      gsl_vector_free(v);

      return status;
    }
}
