/* linalg/test_qr.c
 *
 * Copyright (C) 2019-2020 Patrick Alken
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
#include <gsl/gsl_test.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_ieee_utils.h>
#include <gsl/gsl_permute_vector.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_permutation.h>

static int
test_QR_decomp_dim(const gsl_matrix * m, double eps)
{
  int s = 0;
  const size_t M = m->size1;
  const size_t N = m->size2;
  size_t i, j;

  gsl_matrix * qr = gsl_matrix_alloc(M, N);
  gsl_matrix * a  = gsl_matrix_alloc(M, N);
  gsl_matrix * q  = gsl_matrix_alloc(M, M);
  gsl_matrix * r  = gsl_matrix_alloc(M, N);
  gsl_vector * d = gsl_vector_alloc(N);

  gsl_matrix_memcpy(qr, m);

  s += gsl_linalg_QR_decomp(qr, d);
  s += gsl_linalg_QR_unpack(qr, d, q, r);
  
  /* compute a = q r */
  gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, 1.0, q, r, 0.0, a);

  for(i=0; i<M; i++) {
    for(j=0; j<N; j++) {
      double aij = gsl_matrix_get(a, i, j);
      double mij = gsl_matrix_get(m, i, j);
      int foo = check(aij, mij, eps);
      if(foo) {
        printf("(%3lu,%3lu)[%lu,%lu]: %22.18g   %22.18g\n", M, N, i,j, aij, mij);
      }
      s += foo;
    }
  }

  gsl_vector_free(d);
  gsl_matrix_free(qr);
  gsl_matrix_free(a);
  gsl_matrix_free(q);
  gsl_matrix_free(r);

  return s;
}

static int
test_QR_decomp(void)
{
  int f;
  int s = 0;

  f = test_QR_decomp_dim(m35, 2 * 8.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp m(3,5)");
  s += f;

  f = test_QR_decomp_dim(m53, 2 * 64.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp m(5,3)");
  s += f;

  f = test_QR_decomp_dim(hilb2, 2 * 8.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp hilbert(2)");
  s += f;

  f = test_QR_decomp_dim(hilb3, 2 * 64.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp hilbert(3)");
  s += f;

  f = test_QR_decomp_dim(hilb4, 2 * 1024.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp hilbert(4)");
  s += f;

  f = test_QR_decomp_dim(hilb12, 2 * 1024.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp hilbert(12)");
  s += f;

  f = test_QR_decomp_dim(vander2, 8.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp vander(2)");
  s += f;

  f = test_QR_decomp_dim(vander3, 64.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp vander(3)");
  s += f;

  f = test_QR_decomp_dim(vander4, 1024.0 * GSL_DBL_EPSILON);
  gsl_test(f, "  QR_decomp vander(4)");
  s += f;

  f = test_QR_decomp_dim(vander12, 0.0005); /* FIXME: bad accuracy */
  gsl_test(f, "  QR_decomp vander(12)");
  s += f;

  return s;
}

static int
test_QR_decomp_r_eps(const gsl_matrix * m, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = m->size1;
  const size_t N = m->size2;

  gsl_matrix * QR = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_matrix * A  = gsl_matrix_alloc(M, N);
  gsl_matrix * R  = gsl_matrix_alloc(N, N);
  gsl_matrix * Q  = gsl_matrix_alloc(M, M);
  gsl_matrix_view Q1 = gsl_matrix_submatrix(Q, 0, 0, M, N);

  gsl_matrix_memcpy(QR, m);

  s += gsl_linalg_QR_decomp_r(QR, T);
  s += gsl_linalg_QR_unpack_r(QR, T, Q, R);
  
  /* compute A = Q R */
  gsl_matrix_memcpy(A, &Q1.matrix);
  gsl_blas_dtrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, R, A);

  s += test_matrix_normwise(A, m, eps, desc, "");

  if (M > N)
    {
      gsl_matrix * R_alt  = gsl_matrix_alloc(M, N);
      gsl_matrix * Q_alt  = gsl_matrix_alloc(M, M);
      gsl_vector_view tau = gsl_matrix_diagonal(T);

      /* test that Q2 was computed correctly by comparing with Level 2 algorithm */
      gsl_linalg_QR_unpack(QR, &tau.vector, Q_alt, R_alt);

      s += test_matrix_normwise(Q, Q_alt, eps, desc, " Q");

      gsl_matrix_free(R_alt);
      gsl_matrix_free(Q_alt);
    }

  gsl_matrix_free(QR);
  gsl_matrix_free(T);
  gsl_matrix_free(A);
  gsl_matrix_free(Q);
  gsl_matrix_free(R);

  return s;
}

static int
test_QR_decomp_r(gsl_rng * r)
{
  int s = 0;
  size_t M, N;

  for (M = 1; M <= 50; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          gsl_matrix * A = gsl_matrix_alloc(M, N);

          create_random_matrix(A, r);
          s += test_QR_decomp_r_eps(A, 1.0e6 * M * GSL_DBL_EPSILON, "QR_decomp_r random");

          gsl_matrix_free(A);
        }
    }

  s += test_QR_decomp_r_eps(m53,   1.0e2 * GSL_DBL_EPSILON, "QR_decomp_r m(5,3)");
  s += test_QR_decomp_r_eps(hilb2, 1.0e2 * GSL_DBL_EPSILON, "QR_decomp_r hilbert(2)");
  s += test_QR_decomp_r_eps(hilb3, 1.0e2 * GSL_DBL_EPSILON, "QR_decomp_r hilbert(3)");
  s += test_QR_decomp_r_eps(hilb4, 1.0e2 * GSL_DBL_EPSILON, "QR_decomp_r hilbert(4)");
  s += test_QR_decomp_r_eps(hilb12, 1.0e2 * GSL_DBL_EPSILON, "QR_decomp_r hilbert(12)");
  s += test_QR_decomp_r_eps(vander2, 1.0e1 * GSL_DBL_EPSILON, "QR_decomp_r vander(2)");
  s += test_QR_decomp_r_eps(vander3, 1.0e1 * GSL_DBL_EPSILON, "QR_decomp_r vander(3)");
  s += test_QR_decomp_r_eps(vander4, 1.0e1 * GSL_DBL_EPSILON, "QR_decomp_r vander(4)");

  return s;
}

static int
test_QR_QTmat_r_eps(const gsl_matrix * A, const gsl_matrix * B, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = B->size2;

  gsl_matrix * QR = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_matrix * work  = gsl_matrix_alloc(N, K);
  gsl_matrix * B1 = gsl_matrix_alloc(M, K);
  gsl_matrix * B2 = gsl_matrix_alloc(M, K);
  gsl_vector_view tau = gsl_matrix_diagonal(T);

  gsl_matrix_memcpy(QR, A);
  gsl_matrix_memcpy(B1, B);
  gsl_matrix_memcpy(B2, B);

  s += gsl_linalg_QR_decomp_r(QR, T);

  /* compute Q^T B with both recursive and non-recursive methods and compare */
  s += gsl_linalg_QR_QTmat_r(QR, T, B1, work);
  s += gsl_linalg_QR_QTmat(QR, &tau.vector, B2);
  
  s += test_matrix_normwise(B1, B2, eps, desc, "");

  gsl_matrix_free(QR);
  gsl_matrix_free(T);
  gsl_matrix_free(B1);
  gsl_matrix_free(B2);
  gsl_matrix_free(work);

  return s;
}

static int
test_QR_QTmat_r(gsl_rng * r)
{
  int s = 0;
  size_t M, N;

  for (M = 1; M <= 50; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          const size_t K = GSL_MAX(N / 2, 1);
          gsl_matrix * A = gsl_matrix_alloc(M, N);
          gsl_matrix * B = gsl_matrix_alloc(M, K);

          create_random_matrix(A, r);
          create_random_matrix(B, r);
          s += test_QR_QTmat_r_eps(A, B, 1.0e6 * M * GSL_DBL_EPSILON, "QR_QTmat_r random");

          gsl_matrix_free(A);
          gsl_matrix_free(B);
        }
    }

  return s;
}

/*
 * Q b, Q^T b, Q B, Q^T B, C Q and C Q^T from the block reflectors of an
 * M-by-N decomposition with panels of nb columns, against products with the
 * explicit M-by-M matrix Q
 */
static int
test_QR_apply_r_eps(const gsl_matrix * A, const size_t nb, const double eps, gsl_rng * r)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = 3;
  gsl_matrix * QR = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(nb, N);
  gsl_matrix * Q = gsl_matrix_alloc(M, M);
  gsl_matrix * R = gsl_matrix_alloc(N, N);
  gsl_matrix * B = gsl_matrix_alloc(M, K);
  gsl_matrix * B1 = gsl_matrix_alloc(M, K);
  gsl_matrix * B2 = gsl_matrix_alloc(M, K);
  gsl_matrix * C = gsl_matrix_alloc(K, M);
  gsl_matrix * C1 = gsl_matrix_alloc(K, M);
  gsl_matrix * C2 = gsl_matrix_alloc(K, M);
  gsl_matrix * workL = gsl_matrix_alloc(N, K);
  gsl_matrix * workR = gsl_matrix_alloc(K, N);
  gsl_vector * b = gsl_vector_alloc(M);
  gsl_vector * b1 = gsl_vector_alloc(M);
  gsl_vector * b2 = gsl_vector_alloc(M);
  gsl_vector * work = gsl_vector_alloc(N);
  char desc[128];

  sprintf(desc, "QR apply_r (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  create_random_matrix(B, r);
  create_random_matrix(C, r);
  create_random_vector(b, r);

  gsl_matrix_memcpy(QR, A);
  s += gsl_linalg_QR_decomp_r(QR, T);
  s += gsl_linalg_QR_unpack_r(QR, T, Q, R);

  /* Q b */
  gsl_vector_memcpy(b1, b);
  s += gsl_linalg_QR_Qvec_r(QR, T, b1, work);
  gsl_blas_dgemv(CblasNoTrans, 1.0, Q, b, 0.0, b2);
  s += test_solution_normwise(b1, b2, eps, desc, " Qvec_r");

  /* Q^T b */
  gsl_vector_memcpy(b1, b);
  s += gsl_linalg_QR_QTvec_r(QR, T, b1, work);
  gsl_blas_dgemv(CblasTrans, 1.0, Q, b, 0.0, b2);
  s += test_solution_normwise(b1, b2, eps, desc, " QTvec_r");

  /* Q B */
  gsl_matrix_memcpy(B1, B);
  s += gsl_linalg_QR_Qmat_r(QR, T, B1, workL);
  gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, 1.0, Q, B, 0.0, B2);
  s += test_matrix_normwise(B1, B2, eps, desc, " Qmat_r");

  /* Q^T B */
  gsl_matrix_memcpy(B1, B);
  s += gsl_linalg_QR_QTmat_r(QR, T, B1, workL);
  gsl_blas_dgemm(CblasTrans, CblasNoTrans, 1.0, Q, B, 0.0, B2);
  s += test_matrix_normwise(B1, B2, eps, desc, " QTmat_r");

  /* C Q */
  gsl_matrix_memcpy(C1, C);
  s += gsl_linalg_QR_matQ_r(QR, T, C1, workR);
  gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, 1.0, C, Q, 0.0, C2);
  s += test_matrix_normwise(C1, C2, eps, desc, " matQ_r");

  /* C Q^T */
  gsl_matrix_memcpy(C1, C);
  s += gsl_linalg_QR_matQT_r(QR, T, C1, workR);
  gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, C, Q, 0.0, C2);
  s += test_matrix_normwise(C1, C2, eps, desc, " matQT_r");

  /* Q Q^T b = b */
  gsl_vector_memcpy(b1, b);
  s += gsl_linalg_QR_QTvec_r(QR, T, b1, work);
  s += gsl_linalg_QR_Qvec_r(QR, T, b1, work);
  s += test_solution_normwise(b1, b, eps, desc, " Q Q^T b");

  gsl_matrix_free(QR);
  gsl_matrix_free(T);
  gsl_matrix_free(Q);
  gsl_matrix_free(R);
  gsl_matrix_free(B);
  gsl_matrix_free(B1);
  gsl_matrix_free(B2);
  gsl_matrix_free(C);
  gsl_matrix_free(C1);
  gsl_matrix_free(C2);
  gsl_matrix_free(workL);
  gsl_matrix_free(workR);
  gsl_vector_free(b);
  gsl_vector_free(b1);
  gsl_vector_free(b2);
  gsl_vector_free(work);

  return s;
}

static int
test_QR_apply_r(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 5, 8 };
  size_t M, N, k;

  for (M = 1; M <= 30; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          const double eps = 1.0e3 * M * GSL_DBL_EPSILON;
          gsl_matrix * A = gsl_matrix_alloc(M, N);

          create_random_matrix(A, r);

          /* one block reflector of all N columns */
          s += test_QR_apply_r_eps(A, N, eps, r);

          /* panels of nb < N columns */
          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]); ++k)
            {
              if (nbs[k] < N)
                s += test_QR_apply_r_eps(A, nbs[k], eps, r);
            }

          gsl_matrix_free(A);
        }
    }

  return s;
}

static int
test_QR_solve_r_eps(const gsl_matrix * A, const gsl_vector * rhs, const gsl_vector * sol,
                    const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;

  gsl_matrix * QR = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_vector * x  = gsl_vector_alloc(N);

  gsl_matrix_memcpy(QR, A);

  s += gsl_linalg_QR_decomp_r(QR, T);
  s += gsl_linalg_QR_solve_r(QR, T, rhs, x);

  s += test_solution_normwise(x, sol, eps, desc, "");

  gsl_matrix_free(QR);
  gsl_matrix_free(T);
  gsl_vector_free(x);

  return s;
}

static int
test_QR_solve_r(gsl_rng * r)
{
  int s = 0;
  size_t N;

  for (N = 1; N <= 50; ++N)
    {
      gsl_matrix * A = gsl_matrix_alloc(N, N);
      gsl_vector * sol = gsl_vector_alloc(N);
      gsl_vector * rhs = gsl_vector_alloc(N);

      create_random_matrix(A, r);
      create_random_vector(sol, r);
      gsl_blas_dgemv(CblasNoTrans, 1.0, A, sol, 0.0, rhs);

      s += test_QR_solve_r_eps(A, rhs, sol, TEST_SOLVE_C * N * GSL_DBL_EPSILON * test_cond(A),
                               "QR_solve_r random");

      gsl_matrix_free(A);
      gsl_vector_free(sol);
      gsl_vector_free(rhs);
    }

  return s;
}

static int
test_QR_lssolve_r_eps(const gsl_matrix * A, const gsl_vector * b, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;

  gsl_matrix * QR = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_vector * x = gsl_vector_alloc(M);
  gsl_vector * work  = gsl_vector_alloc(N);

  gsl_matrix_memcpy(QR, A);
  s += gsl_linalg_QR_decomp_r(QR, T);
  s += gsl_linalg_QR_lssolve_r(QR, T, b, x, work);

  /* x(1:N) is the least squares solution (see test_lssolve_normal) */
  {
    gsl_vector_const_view x1 = gsl_vector_const_subvector(x, 0, N);
    s += test_lssolve_normal(A, b, &x1.vector, eps, desc);
  }

  if (M > N)
    {
      gsl_vector_view x1 = gsl_vector_subvector(x, 0, N);
      gsl_vector_view x2 = gsl_vector_subvector(x, N, M - N);
      double norm = gsl_blas_dnrm2(&x2.vector);

      /* check || x(N+1:end) || = || b - A x || */
      s += test_rnorm(norm, A, &x1.vector, b, eps, desc);
    }

  gsl_matrix_free(QR);
  gsl_matrix_free(T);
  gsl_vector_free(x);
  gsl_vector_free(work);

  return s;
}

static int
test_QR_lssolve_r(gsl_rng * r)
{
  int s = 0;
  size_t M, N;

  for (M = 1; M <= 30; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          gsl_matrix * A = gsl_matrix_alloc(M, N);
          gsl_vector * b = gsl_vector_alloc(M);

          create_random_matrix(A, r);
          create_random_vector(b, r);

          s += test_QR_lssolve_r_eps(A, b, 1.0e5 * M * GSL_DBL_EPSILON, "QR_lssolve_r random");

          gsl_matrix_free(A);
          gsl_vector_free(b);
        }
    }

  return s;
}

static int
test_QR_lssolvem_r_eps(const gsl_matrix * A, const gsl_matrix * B, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nrhs = B->size2;
  size_t k;

  gsl_matrix * QR = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_matrix * X = gsl_matrix_alloc(M, nrhs);
  gsl_matrix * work  = gsl_matrix_alloc(N, nrhs);

  gsl_matrix_memcpy(QR, A);
  s += gsl_linalg_QR_decomp_r(QR, T);
  s += gsl_linalg_QR_lssolvem_r(QR, T, B, X, work);

  /* column k of X(1:N,:) is the least squares solution for column k of B
     (see test_lssolve_normal) */
  for (k = 0; k < nrhs; ++k)
    {
      gsl_vector_const_view bk = gsl_matrix_const_column(B, k);
      gsl_vector_const_view xk = gsl_matrix_const_subcolumn(X, k, 0, N);

      s += test_lssolve_normal(A, &bk.vector, &xk.vector, eps, desc);
    }

  if (M > N)
    {
      for (k = 0; k < nrhs; ++k)
        {
          gsl_vector_const_view bk = gsl_matrix_const_column(B, k);
          gsl_vector_view x1 = gsl_matrix_subcolumn(X, k, 0, N);
          gsl_vector_view x2 = gsl_matrix_subcolumn(X, k, N, M - N);
          double norm = gsl_blas_dnrm2(&x2.vector);

          /* check || x(N+1:end) || = || b - A x || */
          s += test_rnorm(norm, A, &x1.vector, &bk.vector, eps, desc);
        }
    }

  gsl_matrix_free(QR);
  gsl_matrix_free(T);
  gsl_matrix_free(X);
  gsl_matrix_free(work);

  return s;
}

static int
test_QR_lssolvem_r(gsl_rng * r)
{
  int s = 0;
  size_t nrhs = 10;
  size_t M, N;

  for (M = 1; M <= 30; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          gsl_matrix * A = gsl_matrix_alloc(M, N);
          gsl_matrix * B = gsl_matrix_alloc(M, nrhs);

          create_random_matrix(A, r);
          create_random_matrix(B, r);

          s += test_QR_lssolvem_r_eps(A, B, 1.0e5 * M * GSL_DBL_EPSILON, "QR_lssolvem_r random");

          gsl_matrix_free(A);
          gsl_matrix_free(B);
        }
    }

  return s;
}

static int
test_QR_UR_decomp_eps(const gsl_matrix * S, const gsl_matrix * A, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;

  gsl_matrix * R = gsl_matrix_calloc(N, N);
  gsl_matrix * V = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_matrix * B1  = gsl_matrix_calloc(N, N);
  gsl_matrix * B2  = gsl_matrix_alloc(M, N);

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R, S);
  gsl_matrix_memcpy(V, A);

  s += gsl_linalg_QR_UR_decomp(R, V, T);
  
  /*
   * compute B = Q R = [ R - T R ]
   *                   [ -V~ T R ]
   */

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, B1, T);
  gsl_matrix_memcpy(B2, V);

  gsl_blas_dtrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, R, B1);   /* B1 = T R */
  gsl_blas_dtrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, -1.0, B1, B2); /* B2 = -V~ T R */
  gsl_matrix_sub (B1, R);                                                            /* B1 = T R - R */
  gsl_matrix_scale (B1, -1.0);                                                       /* B1 = R - T R */

  /* test S = B1 */
  s += test_matrix_normwise_upper(B1, S, eps, desc, " B1");

  /* test A = B2 */
  s += test_matrix_normwise(B2, A, eps, desc, " B2");

  gsl_matrix_free(R);
  gsl_matrix_free(V);
  gsl_matrix_free(T);
  gsl_matrix_free(B1);
  gsl_matrix_free(B2);

  return s;
}

static int
test_QR_UR_decomp(gsl_rng * r)
{
  int s = 0;
  size_t M, N;

  for (M = 1; M <= 50; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          gsl_matrix * S = gsl_matrix_alloc(N, N);
          gsl_matrix * A = gsl_matrix_alloc(M, N);

          create_random_matrix(A, r);
          create_random_matrix(S, r);
          s += test_QR_UR_decomp_eps(S, A, 1.0e6 * M * GSL_DBL_EPSILON, "QR_UR_decomp random");

          gsl_matrix_free(S);
          gsl_matrix_free(A);
        }
    }

  return s;
}

static int
test_QR_UR_lssolve_eps(const gsl_matrix * U, const gsl_matrix * A, const gsl_vector * b,
                       const double eps, const char * desc)
{
  int s = 0;
  const size_t N = U->size1;
  const size_t M = A->size1;

  gsl_matrix * R = gsl_matrix_calloc(N, N);
  gsl_matrix * Y = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_vector * x = gsl_vector_alloc(M + N);
  gsl_vector * work  = gsl_vector_alloc(N);

  gsl_matrix * B = gsl_matrix_calloc(M + N, N);

  gsl_matrix_view tmp;

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R, U);
  gsl_matrix_memcpy(Y, A);

  s += gsl_linalg_QR_UR_decomp(R, Y, T);
  s += gsl_linalg_QR_UR_lssolve(R, Y, T, b, x, work);

  tmp = gsl_matrix_submatrix(B, 0, 0, N, N);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &tmp.matrix, U);

  tmp = gsl_matrix_submatrix(B, N, 0, M, N);
  gsl_matrix_memcpy(&tmp.matrix, A);

  /* x(1:N) is the least squares solution (see test_lssolve_normal) */
  {
    gsl_vector_const_view x1 = gsl_vector_const_subvector(x, 0, N);
    s += test_lssolve_normal(B, b, &x1.vector, eps, desc);
  }

  if (M > N)
    {
      gsl_vector_view x1 = gsl_vector_subvector(x, 0, N);
      gsl_vector_view x2 = gsl_vector_subvector(x, N, M);
      double norm = gsl_blas_dnrm2(&x2.vector);

      /* check || x(N+1:end) || = || b - A x || */
      s += test_rnorm(norm, B, &x1.vector, b, eps, desc);
    }

  gsl_matrix_free(B);
  gsl_matrix_free(R);
  gsl_matrix_free(Y);
  gsl_matrix_free(T);
  gsl_vector_free(x);
  gsl_vector_free(work);

  return s;
}

static int
test_QR_UR_lssolve(gsl_rng * r)
{
  int s = 0;
  const size_t N_max = 30;
  const size_t M_max = 30;
  gsl_matrix * U = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * A = gsl_matrix_alloc(M_max, N_max);
  gsl_matrix * T = gsl_matrix_alloc(N_max, N_max);
  gsl_vector * rhs = gsl_vector_alloc(M_max + N_max);
  size_t N, M;

  for (N = 1; N <= N_max; ++N)
    {
      for (M = 1; M <= M_max; ++M)
        {
          gsl_matrix_view a = gsl_matrix_submatrix(U, 0, 0, N, N);
          gsl_matrix_view b = gsl_matrix_submatrix(A, 0, 0, M, N);
          gsl_matrix_view c = gsl_matrix_submatrix(T, 0, 0, N, N);
          gsl_vector_view rhsv = gsl_vector_subvector(rhs, 0, M + N);

          create_random_vector(&rhsv.vector, r);

          create_random_matrix(&c.matrix, r);
          gsl_matrix_set_zero(&a.matrix);
          gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &a.matrix, &c.matrix);

          create_random_matrix(&b.matrix, r);

          s += test_QR_UR_lssolve_eps(&a.matrix, &b.matrix, &rhsv.vector, 2.0e5 * GSL_MAX(N,M) * GSL_DBL_EPSILON,
                                      "QR_UR_lssolve random");
        }
    }

  gsl_matrix_free(U);
  gsl_matrix_free(A);
  gsl_matrix_free(T);
  gsl_vector_free(rhs);

  return s;
}

static int
test_QR_UZ_decomp_eps(const gsl_matrix * S, const gsl_matrix * A, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;

  gsl_matrix * R = gsl_matrix_calloc(N, N);
  gsl_matrix * V = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_matrix * B1  = gsl_matrix_calloc(N, N);
  gsl_matrix * B2  = gsl_matrix_alloc(M, N);

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R, S);
  gsl_matrix_memcpy(V, A);

  s += gsl_linalg_QR_UZ_decomp(R, V, T);

  /*
   * compute B = Q R = [ R - T R ]
   *                   [ -V~ T R ]
   */

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, B1, T);

  gsl_blas_dtrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, R, B1);   /* B1 = T R */
  gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, -1.0, V, B1, 0.0, B2);                 /* B2 = -V~ T R */
  gsl_matrix_sub (B1, R);                                                            /* B1 = T R - R */
  gsl_matrix_scale (B1, -1.0);                                                       /* B1 = R - T R */

  /* test S = B1 */
  s += test_matrix_normwise_upper(B1, S, eps, desc, " B1");

  /* test A = B2 */
  s += test_matrix_normwise(B2, A, eps, desc, " B2");

  gsl_matrix_free(R);
  gsl_matrix_free(V);
  gsl_matrix_free(T);
  gsl_matrix_free(B1);
  gsl_matrix_free(B2);

  return s;
}

static int
test_QR_UZ_decomp(gsl_rng * r)
{
  int s = 0;
  const size_t N_max = 20;
  const size_t M_max = 2*N_max;
  gsl_matrix * U1 = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * U2 = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * A = gsl_matrix_alloc(M_max, N_max);
  size_t M, N;

  for (N = 1; N <= N_max; ++N)
    {
      gsl_matrix_view S = gsl_matrix_submatrix(U1, 0, 0, N, N);
      gsl_matrix_view T = gsl_matrix_submatrix(U2, 0, 0, N, N);

      for (M = N; M <= 2*N_max; ++M)
        {
          gsl_matrix_view B = gsl_matrix_submatrix(A, 0, 0, M, N);
          gsl_matrix_view Bu = gsl_matrix_submatrix(&B.matrix, M - N, 0, N, N);

          gsl_matrix_set_zero(&B.matrix);

          if (M > N)
            {
              gsl_matrix_view Bd = gsl_matrix_submatrix(&B.matrix, 0, 0, M - N, N);
              create_random_matrix(&Bd.matrix, r);
            }

          create_random_matrix(&S.matrix, r);
          create_random_matrix(&T.matrix, r);
          gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &Bu.matrix, &T.matrix);

          s += test_QR_UZ_decomp_eps(&S.matrix, &B.matrix, 1.0e6 * M * GSL_DBL_EPSILON,
                                     "QR_UZ_decomp random");
        }
    }

  gsl_matrix_free(U1);
  gsl_matrix_free(U2);
  gsl_matrix_free(A);

  return s;
}

static int
test_QR_UU_decomp_eps(const gsl_matrix * U, const gsl_matrix * S, const double eps, const char * desc)
{
  int s = 0;
  const size_t N = U->size2;

  gsl_matrix * R = gsl_matrix_calloc(N, N);
  gsl_matrix * V = gsl_matrix_calloc(N, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_matrix * B1  = gsl_matrix_calloc(N, N);
  gsl_matrix * B2  = gsl_matrix_calloc(N, N);

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R, U);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, V, S);

  s += gsl_linalg_QR_UU_decomp(R, V, T);

  /*
   * compute B = Q R = [ R - T R ]
   *                   [ -V~ T R ]
   */

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, B1, T);

  gsl_blas_dtrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, R, B1);   /* B1 = T R */
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, B2, B1);                               /* B2 := T R */
  gsl_blas_dtrmm (CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, -1.0, V, B2);   /* B2 = -V~ T R */
  gsl_matrix_sub (B1, R);                                                            /* B1 = T R - R */
  gsl_matrix_scale (B1, -1.0);                                                       /* B1 = R - T R */

  /* test U = B1 */
  s += test_matrix_normwise_upper(B1, U, eps, desc, " B1");

  /* test S = B2 */
  s += test_matrix_normwise(B2, S, eps, desc, " B2");

  gsl_matrix_free(R);
  gsl_matrix_free(V);
  gsl_matrix_free(T);
  gsl_matrix_free(B1);
  gsl_matrix_free(B2);

  return s;
}

static int
test_QR_UU_decomp(gsl_rng * r)
{
  int s = 0;
  const size_t N_max = 50;
  gsl_matrix * U = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * S = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * T = gsl_matrix_alloc(N_max, N_max);
  size_t N;

  for (N = 1; N <= N_max; ++N)
    {
      gsl_matrix_view a = gsl_matrix_submatrix(U, 0, 0, N, N);
      gsl_matrix_view b = gsl_matrix_submatrix(S, 0, 0, N, N);
      gsl_matrix_view c = gsl_matrix_submatrix(T, 0, 0, N, N);

      create_random_matrix(&c.matrix, r);
      gsl_matrix_set_zero(&a.matrix);
      gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &a.matrix, &c.matrix);

      create_random_matrix(&c.matrix, r);
      gsl_matrix_set_zero(&b.matrix);
      gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &b.matrix, &c.matrix);

      s += test_QR_UU_decomp_eps(&a.matrix, &b.matrix, 1.0e6 * N * GSL_DBL_EPSILON,
                                 "QR_UU_decomp random");
    }

  gsl_matrix_free(U);
  gsl_matrix_free(S);
  gsl_matrix_free(T);

  return s;
}

static int
test_QR_UU_lssolve_eps(const gsl_matrix * U, const gsl_matrix * S, const gsl_vector * b,
                       const double eps, const char * desc)
{
  int s = 0;
  const size_t N = U->size1;
  const size_t M = 2 * N;

  gsl_matrix * R = gsl_matrix_calloc(N, N);
  gsl_matrix * Y = gsl_matrix_calloc(N, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_vector * x = gsl_vector_alloc(M);
  gsl_vector * work  = gsl_vector_alloc(N);

  gsl_matrix * A = gsl_matrix_calloc(M, N);

  gsl_matrix_view tmp;

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R, U);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, Y, S);

  s += gsl_linalg_QR_UU_decomp(R, Y, T);
  s += gsl_linalg_QR_UU_lssolve(R, Y, T, b, x, work);

  tmp = gsl_matrix_submatrix(A, 0, 0, N, N);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &tmp.matrix, U);

  tmp = gsl_matrix_submatrix(A, N, 0, N, N);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &tmp.matrix, S);

  /* x(1:N) is the least squares solution (see test_lssolve_normal) */
  {
    gsl_vector_const_view x1 = gsl_vector_const_subvector(x, 0, N);
    s += test_lssolve_normal(A, b, &x1.vector, eps, desc);
  }

  if (M > N)
    {
      gsl_vector_view x1 = gsl_vector_subvector(x, 0, N);
      gsl_vector_view x2 = gsl_vector_subvector(x, N, M - N);
      double norm = gsl_blas_dnrm2(&x2.vector);

      /* check || x(N+1:end) || = || b - A x || */
      s += test_rnorm(norm, A, &x1.vector, b, eps, desc);
    }

  gsl_matrix_free(A);
  gsl_matrix_free(R);
  gsl_matrix_free(Y);
  gsl_matrix_free(T);
  gsl_vector_free(x);
  gsl_vector_free(work);

  return s;
}

static int
test_QR_UU_lssolve(gsl_rng * r)
{
  int s = 0;
  const size_t N_max = 30;
  gsl_matrix * U = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * S = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * T = gsl_matrix_alloc(N_max, N_max);
  gsl_vector * rhs = gsl_vector_alloc(2*N_max);
  size_t N;

  for (N = 1; N <= N_max; ++N)
    {
      gsl_matrix_view a = gsl_matrix_submatrix(U, 0, 0, N, N);
      gsl_matrix_view b = gsl_matrix_submatrix(S, 0, 0, N, N);
      gsl_matrix_view c = gsl_matrix_submatrix(T, 0, 0, N, N);
      gsl_vector_view rhsv = gsl_vector_subvector(rhs, 0, 2*N);

      create_random_vector(&rhsv.vector, r);

      create_random_matrix(&c.matrix, r);
      gsl_matrix_set_zero(&a.matrix);
      gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &a.matrix, &c.matrix);

      create_random_matrix(&c.matrix, r);
      gsl_matrix_set_zero(&b.matrix);
      gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &b.matrix, &c.matrix);

      s += test_QR_UU_lssolve_eps(&a.matrix, &b.matrix, &rhsv.vector, 1.0e4 * N * GSL_DBL_EPSILON,
                                  "QR_UU_lssolve random");
    }

  gsl_matrix_free(U);
  gsl_matrix_free(S);
  gsl_matrix_free(T);
  gsl_vector_free(rhs);

  return s;
}

static int
test_QR_UD_decomp_eps(const gsl_matrix * U, const gsl_vector * D, const double eps, const char * desc)
{
  int s = 0;
  const size_t N = U->size2;

  gsl_matrix * R = gsl_matrix_calloc(N, N);
  gsl_matrix * V = gsl_matrix_calloc(N, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_matrix * B1  = gsl_matrix_calloc(N, N);
  gsl_matrix * B2  = gsl_matrix_calloc(N, N);

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R, U);

  s += gsl_linalg_QR_UD_decomp(R, D, V, T);

  /*
   * compute B = Q R = [ R - T R ]
   *                   [ -V~ T R ]
   */

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, B1, T);

  gsl_blas_dtrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, R, B1);   /* B1 = T R */
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, B2, B1);                               /* B2 := T R */
  gsl_blas_dtrmm (CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, -1.0, V, B2);   /* B2 = -V~ T R */
  gsl_matrix_sub (B1, R);                                                            /* B1 = T R - R */
  gsl_matrix_scale (B1, -1.0);                                                       /* B1 = R - T R */

  /* test U = B1 */
  s += test_matrix_normwise_upper(B1, U, eps, desc, " B1");

  /* test S = B2 */
  {
    gsl_matrix * DD = gsl_matrix_calloc(N, N);
    gsl_vector_view d = gsl_matrix_diagonal(DD);

    gsl_vector_memcpy(&d.vector, D);
    s += test_matrix_normwise(B2, DD, eps, desc, " B2");
    gsl_matrix_free(DD);
  }

  gsl_matrix_free(R);
  gsl_matrix_free(V);
  gsl_matrix_free(T);
  gsl_matrix_free(B1);
  gsl_matrix_free(B2);

  return s;
}

static int
test_QR_UD_decomp(gsl_rng * r)
{
  int s = 0;
  const size_t N_max = 30;
  gsl_matrix * U = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * S = gsl_matrix_alloc(N_max, N_max);
  gsl_vector * D = gsl_vector_alloc(N_max);
  size_t N;

  for (N = 1; N <= N_max; ++N)
    {
      gsl_matrix_view a = gsl_matrix_submatrix(U, 0, 0, N, N);
      gsl_matrix_view b = gsl_matrix_submatrix(S, 0, 0, N, N);
      gsl_vector_view diag = gsl_vector_subvector(D, 0, N);

      create_random_matrix(&b.matrix, r);
      gsl_matrix_set_zero(&a.matrix);
      gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &a.matrix, &b.matrix);

      create_random_vector(&diag.vector, r);

      s += test_QR_UD_decomp_eps(&a.matrix, &diag.vector, 1.0e4 * N * GSL_DBL_EPSILON,
                                 "QR_UD_decomp random");
    }

  gsl_matrix_free(U);
  gsl_matrix_free(S);
  gsl_vector_free(D);

  return s;
}

static int
test_QR_UD_lssolve_eps(const gsl_matrix * U, const gsl_vector * D, const gsl_vector * b,
                       const double eps, const char * desc)
{
  int s = 0;
  const size_t N = U->size1;
  const size_t M = 2 * N;

  gsl_matrix * R = gsl_matrix_calloc(N, N);
  gsl_matrix * Y = gsl_matrix_calloc(N, N);
  gsl_matrix * T = gsl_matrix_alloc(N, N);
  gsl_vector * x = gsl_vector_alloc(M);
  gsl_vector * work  = gsl_vector_alloc(N);

  gsl_matrix * A = gsl_matrix_calloc(M, N);

  gsl_matrix_view tmp;
  gsl_vector_view diag;

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R, U);

  s += gsl_linalg_QR_UD_decomp(R, D, Y, T);
  s += gsl_linalg_QR_UD_lssolve(R, Y, T, b, x, work);

  tmp = gsl_matrix_submatrix(A, 0, 0, N, N);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &tmp.matrix, U);

  tmp = gsl_matrix_submatrix(A, N, 0, N, N);
  diag = gsl_matrix_diagonal(&tmp.matrix);
  gsl_vector_memcpy(&diag.vector, D);

  /* x(1:N) is the least squares solution (see test_lssolve_normal) */
  {
    gsl_vector_const_view x1 = gsl_vector_const_subvector(x, 0, N);
    s += test_lssolve_normal(A, b, &x1.vector, eps, desc);
  }

  if (M > N)
    {
      gsl_vector_view x1 = gsl_vector_subvector(x, 0, N);
      gsl_vector_view x2 = gsl_vector_subvector(x, N, M - N);
      double norm = gsl_blas_dnrm2(&x2.vector);

      /* check || x(N+1:end) || = || b - A x || */
      s += test_rnorm(norm, A, &x1.vector, b, eps, desc);
    }

  gsl_matrix_free(A);
  gsl_matrix_free(R);
  gsl_matrix_free(Y);
  gsl_matrix_free(T);
  gsl_vector_free(x);
  gsl_vector_free(work);

  return s;
}

static int
test_QR_UD_lssolve(gsl_rng * r)
{
  int s = 0;
  const size_t N_max = 30;
  gsl_matrix * U = gsl_matrix_alloc(N_max, N_max);
  gsl_matrix * S = gsl_matrix_alloc(N_max, N_max);
  gsl_vector * D = gsl_vector_alloc(N_max);
  gsl_vector * rhs = gsl_vector_alloc(2*N_max);
  size_t N;

  for (N = 1; N <= N_max; ++N)
    {
      gsl_matrix_view a = gsl_matrix_submatrix(U, 0, 0, N, N);
      gsl_matrix_view b = gsl_matrix_submatrix(S, 0, 0, N, N);
      gsl_vector_view rhsv = gsl_vector_subvector(rhs, 0, 2*N);
      gsl_vector_view diag = gsl_vector_subvector(D, 0, N);

      create_random_vector(&rhsv.vector, r);
      create_random_vector(&diag.vector, r);

      create_random_matrix(&b.matrix, r);
      gsl_matrix_set_zero(&a.matrix);
      gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &a.matrix, &b.matrix);

      s += test_QR_UD_lssolve_eps(&a.matrix, &diag.vector, &rhsv.vector, 1.0e4 * N * GSL_DBL_EPSILON,
                                  "QR_UD_lssolve random");
    }

  gsl_matrix_free(U);
  gsl_matrix_free(S);
  gsl_vector_free(D);
  gsl_vector_free(rhs);

  return s;
}

/*
 * blocked factorizations: T is nb-by-N with nb < N. The results are
 * compared with the recursive factorizations (nb = N), which the tests
 * above check by reconstructing the input. The triangular inputs get
 * random values in their zero part (strict lower triangle), which must
 * not be referenced
 */

static void
fill_strict_lower(gsl_matrix * m, const size_t row0, gsl_rng * r)
{
  /* m(row0+i, j) for j < i, i.e. below the diagonal of the triangle starting at row row0 */
  size_t i, j;

  for (i = 0; row0 + i < m->size1; ++i)
    for (j = 0; j < i && j < m->size2; ++j)
      gsl_matrix_set(m, row0 + i, j, gsl_rng_uniform(r) - 0.5);
}

static int
test_QR_decomp_r_blocked_eps(const gsl_matrix * A, const size_t nb, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = 3;
  gsl_matrix * QR1 = gsl_matrix_alloc(M, N);
  gsl_matrix * QR2 = gsl_matrix_alloc(M, N);
  gsl_matrix * T1 = gsl_matrix_alloc(N, N);
  gsl_matrix * T2 = gsl_matrix_alloc(nb, N);
  gsl_matrix * Q1 = gsl_matrix_alloc(M, M);
  gsl_matrix * Q2 = gsl_matrix_alloc(M, M);
  gsl_matrix * R = gsl_matrix_alloc(N, N);
  gsl_matrix * B = gsl_matrix_alloc(M, K);
  gsl_matrix * X1 = gsl_matrix_alloc(M, K);
  gsl_matrix * X2 = gsl_matrix_alloc(M, K);
  gsl_matrix * W = gsl_matrix_alloc(N, K);
  gsl_vector * b = gsl_vector_alloc(M);
  gsl_vector * x1 = gsl_vector_alloc(M);
  gsl_vector * x2 = gsl_vector_alloc(M);
  gsl_vector * work = gsl_vector_alloc(N);
  size_t i, j;

  for (i = 0; i < M; ++i)
    {
      gsl_vector_set(b, i, 1.0 + 0.5 * sin(1.0 + i));
      for (j = 0; j < K; ++j)
        gsl_matrix_set(B, i, j, cos(1.0 + i + j));
    }

  gsl_matrix_memcpy(QR1, A);
  gsl_matrix_memcpy(QR2, A);
  s += gsl_linalg_QR_decomp_r(QR1, T1);
  s += gsl_linalg_QR_decomp_r(QR2, T2);
  s += test_matrix_normwise(QR2, QR1, eps, desc, " QR");

  s += gsl_linalg_QR_lssolve_r(QR1, T1, b, x1, work);
  s += gsl_linalg_QR_lssolve_r(QR2, T2, b, x2, work);
  s += test_solution_normwise(x2, x1, eps, desc, " lssolve_r");

  gsl_vector_memcpy(x1, b);
  gsl_vector_memcpy(x2, b);
  s += gsl_linalg_QR_QTvec_r(QR1, T1, x1, work);
  s += gsl_linalg_QR_QTvec_r(QR2, T2, x2, work);
  s += test_solution_normwise(x2, x1, eps, desc, " QTvec_r");

  gsl_matrix_memcpy(X1, B);
  gsl_matrix_memcpy(X2, B);
  s += gsl_linalg_QR_QTmat_r(QR1, T1, X1, W);
  s += gsl_linalg_QR_QTmat_r(QR2, T2, X2, W);
  s += test_matrix_normwise(X2, X1, eps, desc, " QTmat_r");

  s += gsl_linalg_QR_lssolvem_r(QR1, T1, B, X1, W);
  s += gsl_linalg_QR_lssolvem_r(QR2, T2, B, X2, W);
  s += test_matrix_normwise(X2, X1, eps, desc, " lssolvem_r");

  s += gsl_linalg_QR_unpack_r(QR1, T1, Q1, R);
  s += gsl_linalg_QR_unpack_r(QR2, T2, Q2, R);
  s += test_matrix_normwise(Q2, Q1, eps, desc, " unpack_r Q");

  if (M == N)
    {
      s += gsl_linalg_QR_solve_r(QR1, T1, b, x1);
      s += gsl_linalg_QR_solve_r(QR2, T2, b, x2);
      s += test_solution_normwise(x2, x1, eps, desc, " solve_r");
    }

  gsl_matrix_free(QR1);
  gsl_matrix_free(QR2);
  gsl_matrix_free(T1);
  gsl_matrix_free(T2);
  gsl_matrix_free(Q1);
  gsl_matrix_free(Q2);
  gsl_matrix_free(R);
  gsl_matrix_free(B);
  gsl_matrix_free(X1);
  gsl_matrix_free(X2);
  gsl_matrix_free(W);
  gsl_vector_free(b);
  gsl_vector_free(x1);
  gsl_vector_free(x2);
  gsl_vector_free(work);

  return s;
}

static int
test_QR_decomp_r_blocked(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 7 };
  size_t M, N, k;

  for (M = 1; M <= 30; ++M)
    {
      for (N = 2; N <= M; ++N)
        {
          gsl_matrix * A = gsl_matrix_alloc(M, N);

          create_random_matrix(A, r);

          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]) && nbs[k] < N; ++k)
            s += test_QR_decomp_r_blocked_eps(A, nbs[k], 1.0e6 * M * GSL_DBL_EPSILON, "QR_decomp_r blocked random");

          gsl_matrix_free(A);
        }
    }

  return s;
}

static int
test_QR_UR_blocked_eps(const gsl_matrix * S, const gsl_matrix * A, const size_t nb,
                       const double eps, const char * desc, gsl_rng * r)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * R1 = gsl_matrix_calloc(N, N);
  gsl_matrix * R2 = gsl_matrix_alloc(N, N);
  gsl_matrix * Y1 = gsl_matrix_alloc(M, N);
  gsl_matrix * Y2 = gsl_matrix_alloc(M, N);
  gsl_matrix * T1 = gsl_matrix_alloc(N, N);
  gsl_matrix * T2 = gsl_matrix_alloc(nb, N);
  gsl_vector * b = gsl_vector_alloc(M + N);
  gsl_vector * x1 = gsl_vector_alloc(M + N);
  gsl_vector * x2 = gsl_vector_alloc(M + N);
  gsl_vector * work = gsl_vector_alloc(N);
  size_t i;

  for (i = 0; i < M + N; ++i)
    gsl_vector_set(b, i, 1.0 + 0.5 * sin(1.0 + i));

  /* reference: recursive, zero strict lower triangle of S */
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R1, S);
  gsl_matrix_memcpy(Y1, A);
  s += gsl_linalg_QR_UR_decomp(R1, Y1, T1);
  s += gsl_linalg_QR_UR_lssolve(R1, Y1, T1, b, x1, work);

  /* blocked, random values below the diagonal of S */
  gsl_matrix_memcpy(R2, R1);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R2, S);
  fill_strict_lower(R2, 0, r);
  gsl_matrix_memcpy(Y2, A);
  s += gsl_linalg_QR_UR_decomp(R2, Y2, T2);
  s += test_matrix_normwise_upper(R2, R1, eps, desc, " R");
  s += test_matrix_normwise(Y2, Y1, eps, desc, " Y");

  s += gsl_linalg_QR_UR_lssolve(R2, Y2, T2, b, x2, work);
  s += test_solution_normwise(x2, x1, eps, desc, " lssolve");

  gsl_matrix_free(R1);
  gsl_matrix_free(R2);
  gsl_matrix_free(Y1);
  gsl_matrix_free(Y2);
  gsl_matrix_free(T1);
  gsl_matrix_free(T2);
  gsl_vector_free(b);
  gsl_vector_free(x1);
  gsl_vector_free(x2);
  gsl_vector_free(work);

  return s;
}

static int
test_QR_UZ_blocked_eps(const gsl_matrix * S, const gsl_matrix * A, const size_t nb,
                       const double eps, const char * desc, gsl_rng * r)
{
  /* A is M-by-N upper trapezoidal (zero below the diagonal of its last N rows); M = N: QR_UU */
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * R1 = gsl_matrix_calloc(N, N);
  gsl_matrix * R2 = gsl_matrix_alloc(N, N);
  gsl_matrix * Y1 = gsl_matrix_alloc(M, N);
  gsl_matrix * Y2 = gsl_matrix_alloc(M, N);
  gsl_matrix * T1 = gsl_matrix_alloc(N, N);
  gsl_matrix * T2 = gsl_matrix_alloc(nb, N);

  /* reference: recursive, zero strict lower triangles */
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R1, S);
  gsl_matrix_memcpy(Y1, A);
  if (M == N)
    s += gsl_linalg_QR_UU_decomp(R1, Y1, T1);
  else
    s += gsl_linalg_QR_UZ_decomp(R1, Y1, T1);

  /* blocked, random values in the zero parts */
  gsl_matrix_memcpy(R2, R1);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R2, S);
  fill_strict_lower(R2, 0, r);
  gsl_matrix_memcpy(Y2, A);
  fill_strict_lower(Y2, M - N, r);
  if (M == N)
    s += gsl_linalg_QR_UU_decomp(R2, Y2, T2);
  else
    s += gsl_linalg_QR_UZ_decomp(R2, Y2, T2);

  s += test_matrix_normwise_upper(R2, R1, eps, desc, " R");

  {
    gsl_matrix_view Y1d = gsl_matrix_submatrix(Y1, 0, 0, M - N + 1, N);
    gsl_matrix_view Y2d = gsl_matrix_submatrix(Y2, 0, 0, M - N + 1, N);
    gsl_matrix_view Y1t = gsl_matrix_submatrix(Y1, M - N, 0, N, N);
    gsl_matrix_view Y2t = gsl_matrix_submatrix(Y2, M - N, 0, N, N);

    s += test_matrix_normwise(&Y2d.matrix, &Y1d.matrix, eps, desc, " Y dense rows");
    s += test_matrix_normwise_upper(&Y2t.matrix, &Y1t.matrix, eps, desc, " Y triangle");
  }

  if (M == N)
    {
      gsl_vector * b = gsl_vector_alloc(2 * N);
      gsl_vector * x1 = gsl_vector_alloc(2 * N);
      gsl_vector * x2 = gsl_vector_alloc(2 * N);
      gsl_vector * work = gsl_vector_alloc(N);
      size_t i;

      for (i = 0; i < 2 * N; ++i)
        gsl_vector_set(b, i, 1.0 + 0.5 * sin(1.0 + i));

      s += gsl_linalg_QR_UU_lssolve(R1, Y1, T1, b, x1, work);
      s += gsl_linalg_QR_UU_lssolve(R2, Y2, T2, b, x2, work);
      s += test_solution_normwise(x2, x1, eps, desc, " lssolve");

      gsl_vector_free(b);
      gsl_vector_free(x1);
      gsl_vector_free(x2);
      gsl_vector_free(work);
    }

  gsl_matrix_free(R1);
  gsl_matrix_free(R2);
  gsl_matrix_free(Y1);
  gsl_matrix_free(Y2);
  gsl_matrix_free(T1);
  gsl_matrix_free(T2);

  return s;
}

static int
test_QR_UD_blocked_eps(const gsl_matrix * U, const gsl_vector * D, const size_t nb,
                       const double eps, const char * desc, gsl_rng * r)
{
  int s = 0;
  const size_t N = U->size1;
  gsl_matrix * R1 = gsl_matrix_calloc(N, N);
  gsl_matrix * R2 = gsl_matrix_alloc(N, N);
  gsl_matrix * Y1 = gsl_matrix_calloc(N, N);
  gsl_matrix * Y2 = gsl_matrix_alloc(N, N);
  gsl_matrix * T1 = gsl_matrix_alloc(N, N);
  gsl_matrix * T2 = gsl_matrix_alloc(nb, N);
  gsl_vector * b = gsl_vector_alloc(2 * N);
  gsl_vector * x1 = gsl_vector_alloc(2 * N);
  gsl_vector * x2 = gsl_vector_alloc(2 * N);
  gsl_vector * work = gsl_vector_alloc(N);
  size_t i;

  for (i = 0; i < 2 * N; ++i)
    gsl_vector_set(b, i, 1.0 + 0.5 * sin(1.0 + i));

  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R1, U);
  s += gsl_linalg_QR_UD_decomp(R1, D, Y1, T1);
  s += gsl_linalg_QR_UD_lssolve(R1, Y1, T1, b, x1, work);

  /* blocked: random values below the diagonal of U and in all of Y on input */
  gsl_matrix_memcpy(R2, R1);
  gsl_matrix_tricpy(CblasUpper, CblasNonUnit, R2, U);
  fill_strict_lower(R2, 0, r);
  create_random_matrix(Y2, r);
  s += gsl_linalg_QR_UD_decomp(R2, D, Y2, T2);
  s += test_matrix_normwise_upper(R2, R1, eps, desc, " R");
  s += test_matrix_normwise_upper(Y2, Y1, eps, desc, " Y");

  s += gsl_linalg_QR_UD_lssolve(R2, Y2, T2, b, x2, work);
  s += test_solution_normwise(x2, x1, eps, desc, " lssolve");

  gsl_matrix_free(R1);
  gsl_matrix_free(R2);
  gsl_matrix_free(Y1);
  gsl_matrix_free(Y2);
  gsl_matrix_free(T1);
  gsl_matrix_free(T2);
  gsl_vector_free(b);
  gsl_vector_free(x1);
  gsl_vector_free(x2);
  gsl_vector_free(work);

  return s;
}

static int
test_QR_U_blocked(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 7 };
  size_t M, N, k;

  for (N = 2; N <= 25; ++N)
    {
      gsl_matrix * S = gsl_matrix_alloc(N, N);
      gsl_vector * D = gsl_vector_alloc(N);
      size_t i;

      create_random_matrix(S, r);
      for (i = 0; i < N; ++i)
        gsl_vector_set(D, i, 0.5 + gsl_rng_uniform(r));

      for (M = N; M <= N + 9; M += 3)
        {
          gsl_matrix * A = gsl_matrix_alloc(M, N);

          create_random_matrix(A, r);

          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]) && nbs[k] < N; ++k)
            {
              s += test_QR_UR_blocked_eps(S, A, nbs[k], 1.0e6 * M * GSL_DBL_EPSILON, "QR_UR blocked random", r);

              /* A as upper trapezoidal: zero below the diagonal of its last N rows */
              {
                gsl_matrix * Z = gsl_matrix_alloc(M, N);
                gsl_matrix_view Zt = gsl_matrix_submatrix(Z, M - N, 0, N, N);
                gsl_matrix_view At = gsl_matrix_submatrix(A, M - N, 0, N, N);

                gsl_matrix_memcpy(Z, A);
                gsl_matrix_set_zero(&Zt.matrix);
                gsl_matrix_tricpy(CblasUpper, CblasNonUnit, &Zt.matrix, &At.matrix);
                s += test_QR_UZ_blocked_eps(S, Z, nbs[k], 1.0e6 * M * GSL_DBL_EPSILON,
                                            M == N ? "QR_UU blocked random" : "QR_UZ blocked random", r);
                gsl_matrix_free(Z);
              }

              if (M == N)
                s += test_QR_UD_blocked_eps(S, D, nbs[k], 1.0e6 * N * GSL_DBL_EPSILON, "QR_UD blocked random", r);
            }

          gsl_matrix_free(A);
        }

      gsl_matrix_free(S);
      gsl_vector_free(D);
    }

  return s;
}

/*
 * gsl_linalg_QR_T(): the block reflector matrix computed from a
 * decomposition of gsl_linalg_QR_decomp(), with panels of nb columns, is that
 * of gsl_linalg_QR_decomp_r(), which computes the same Householder vectors;
 * and Q^T B from (QR, T) is that from (QR, tau)
 */
static int
test_QR_T_eps(const gsl_matrix * A, const size_t nb, const double eps, gsl_rng * r)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = 3;
  gsl_matrix * QR = gsl_matrix_alloc(M, N);
  gsl_matrix * QR2 = gsl_matrix_alloc(M, N);
  gsl_matrix * T = gsl_matrix_calloc(nb, N);
  gsl_matrix * T2 = gsl_matrix_calloc(nb, N);
  gsl_matrix * B = gsl_matrix_alloc(M, K);
  gsl_matrix * B1 = gsl_matrix_alloc(M, K);
  gsl_matrix * B2 = gsl_matrix_alloc(M, K);
  gsl_matrix * work = gsl_matrix_alloc(N, K);
  gsl_vector * tau = gsl_vector_alloc(N);
  char desc[128];
  size_t i, j, k;

  sprintf(desc, "QR_T (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  create_random_matrix(B, r);

  gsl_matrix_memcpy(QR, A);
  s += gsl_linalg_QR_decomp(QR, tau);
  s += gsl_linalg_QR_T(QR, tau, T);

  gsl_matrix_memcpy(QR2, A);
  s += gsl_linalg_QR_decomp_r(QR2, T2);

  /* the triangular factors of the panels (the other elements of T2 are workspace) */
  for (j = 0; j < N; j += nb)
    {
      const size_t b = GSL_MIN(nb, N - j);

      for (i = 0; i < b; ++i)
        {
          for (k = i; k < b; ++k)
            {
              gsl_test_abs(gsl_matrix_get(T, i, j + k), gsl_matrix_get(T2, i, j + k), eps,
                           "%s T(%lu,%lu)", desc, (unsigned long) i, (unsigned long) (j + k));
            }
        }
    }

  gsl_matrix_memcpy(B1, B);
  gsl_matrix_memcpy(B2, B);
  s += gsl_linalg_QR_QTmat_r(QR, T, B1, work);
  s += gsl_linalg_QR_QTmat(QR, tau, B2);
  s += test_matrix_normwise(B1, B2, eps, desc, " Q^T B");

  gsl_matrix_free(QR);
  gsl_matrix_free(QR2);
  gsl_matrix_free(T);
  gsl_matrix_free(T2);
  gsl_matrix_free(B);
  gsl_matrix_free(B1);
  gsl_matrix_free(B2);
  gsl_matrix_free(work);
  gsl_vector_free(tau);

  return s;
}

static int
test_QR_T(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 5, 8 };
  size_t M, N, k;

  for (M = 1; M <= 24; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          const double eps = 1.0e3 * M * GSL_DBL_EPSILON;
          gsl_matrix * A = gsl_matrix_alloc(M, N);

          create_random_matrix(A, r);

          s += test_QR_T_eps(A, N, eps, r);

          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]); ++k)
            {
              if (nbs[k] < N)
                s += test_QR_T_eps(A, nbs[k], eps, r);
            }

          gsl_matrix_free(A);
        }
    }

  return s;
}

/*
 * a block reflector T with no rows is rejected with GSL_EBADLEN (instead of
 * looping or dividing by zero), and gsl_linalg_tri_rcond() returns 0 for a
 * triangular matrix with a zero diagonal element
 */
static int
test_QR_args(gsl_rng * r)
{
  int s = 0;
  const size_t M = 7, N = 4;
  gsl_matrix * A = gsl_matrix_alloc(M, N);
  gsl_matrix * S = gsl_matrix_alloc(N, N);
  gsl_matrix * T0 = gsl_matrix_alloc(0, N);
  gsl_matrix_complex * Ac = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * Sc = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * Tc0 = gsl_matrix_complex_alloc(0, N);
  gsl_vector * b = gsl_vector_alloc(M);
  gsl_vector * x = gsl_vector_alloc(M);
  gsl_vector * w = gsl_vector_alloc(N);
  gsl_vector * wr = gsl_vector_alloc(3 * N);
  gsl_error_handler_t * old = gsl_set_error_handler_off();
  double rcond;
  size_t i;

  create_random_matrix(A, r);
  create_random_matrix(S, r);
  create_random_complex_matrix(Ac, r);
  create_random_complex_matrix(Sc, r);
  create_random_vector(b, r);

  gsl_test(gsl_linalg_QR_decomp_r(A, T0) != GSL_EBADLEN, "QR_decomp_r T with 0 rows");
  gsl_test(gsl_linalg_QR_QTvec_r(A, T0, b, w) != GSL_EBADLEN, "QR_QTvec_r T with 0 rows");
  gsl_test(gsl_linalg_QR_lssolve_r(A, T0, b, x, w) != GSL_EBADLEN, "QR_lssolve_r T with 0 rows");
  gsl_test(gsl_linalg_QR_UR_decomp(S, A, T0) != GSL_EBADLEN, "QR_UR_decomp T with 0 rows");
  gsl_test(gsl_linalg_QR_UU_decomp(S, S, T0) != GSL_EBADLEN, "QR_UU_decomp T with 0 rows");
  gsl_test(gsl_linalg_complex_QR_decomp_r(Ac, Tc0) != GSL_EBADLEN, "complex QR_decomp_r T with 0 rows");
  gsl_test(gsl_linalg_complex_QR_UR_decomp(Sc, Ac, Tc0) != GSL_EBADLEN, "complex QR_UR_decomp T with 0 rows");

  {
    gsl_matrix_view Asq = gsl_matrix_submatrix(A, 0, 0, N, N);
    gsl_vector_view bN = gsl_vector_subvector(b, 0, N);
    gsl_vector_view xN = gsl_vector_subvector(x, 0, N);
    gsl_test(gsl_linalg_QR_solve_r(&Asq.matrix, T0, &bN.vector, &xN.vector) != GSL_EBADLEN, "QR_solve_r T with 0 rows");
  }

  gsl_set_error_handler(old);

  /* gsl_linalg_QR_unpack_r() sets the elements of R below the diagonal to zero */
  {
    gsl_matrix * QR = gsl_matrix_alloc(M, N);
    gsl_matrix * T = gsl_matrix_alloc(2, N);
    gsl_matrix * Q = gsl_matrix_alloc(M, M);
    gsl_matrix * R = gsl_matrix_alloc(N, N);
    size_t j;

    gsl_matrix_memcpy(QR, A);
    s += gsl_linalg_QR_decomp_r(QR, T);
    gsl_matrix_set_all(R, 7.0);
    s += gsl_linalg_QR_unpack_r(QR, T, Q, R);

    for (i = 0; i < N; ++i)
      for (j = 0; j < i; ++j)
        gsl_test(gsl_matrix_get(R, i, j) != 0.0, "QR_unpack_r R(%lu,%lu) = 0", (unsigned long) i, (unsigned long) j);

    gsl_matrix_free(QR);
    gsl_matrix_free(T);
    gsl_matrix_free(Q);
    gsl_matrix_free(R);
  }

  /* singular triangle: zero on the diagonal, not in the first position */
  for (i = 0; i < N; ++i)
    {
      gsl_matrix_set_zero(S);
      gsl_matrix_set_identity(S);
      gsl_matrix_set(S, 0, N - 1, 2.0);
      gsl_matrix_set(S, i, i, 0.0);

      s += gsl_linalg_tri_rcond(CblasUpper, S, &rcond, wr);
      gsl_test(rcond != 0.0, "tri_rcond singular upper, zero at %lu: rcond = %g", (unsigned long) i, rcond);

      gsl_matrix_transpose(S);
      s += gsl_linalg_tri_rcond(CblasLower, S, &rcond, wr);
      gsl_test(rcond != 0.0, "tri_rcond singular lower, zero at %lu: rcond = %g", (unsigned long) i, rcond);
    }

  gsl_matrix_free(A);
  gsl_matrix_free(S);
  gsl_matrix_free(T0);
  gsl_matrix_complex_free(Ac);
  gsl_matrix_complex_free(Sc);
  gsl_matrix_complex_free(Tc0);
  gsl_vector_free(b);
  gsl_vector_free(x);
  gsl_vector_free(w);
  gsl_vector_free(wr);

  return s;
}

/*
 * gsl_linalg_householder_transform(): H x = beta e_1 with |beta| = ||x||,
 * 1 <= tau <= 2 (tau = 0 for a multiple of e_1), also for tiny (subnormal)
 * and huge vectors (the accuracy allowed by the data, no overflow)
 */
static int
test_householder(gsl_rng * r)
{
  int s = 0;
  const double scales[] = { 1.0, 1.0e-310, 1.0e-200, 1.0e300 };
  size_t n, k, i;

  for (n = 1; n <= 12; ++n)
    {
      for (k = 0; k < sizeof(scales) / sizeof(scales[0]); ++k)
        {
          const double sc = scales[k];
          const double tol = (sc < GSL_DBL_MIN) ? 1.0e-11 : 1.0e2 * n * GSL_DBL_EPSILON;
          gsl_vector * x = gsl_vector_alloc(n);
          gsl_vector * v = gsl_vector_alloc(n);
          double tau, beta, xnorm;
          char desc[64];

          sprintf(desc, "householder_transform n=%lu scale=%g", (unsigned long) n, sc);

          for (i = 0; i < n; ++i)
            gsl_vector_set(x, i, sc * (2.0 * gsl_rng_uniform(r) - 1.0));

          xnorm = gsl_blas_dnrm2(x);
          gsl_vector_memcpy(v, x);
          tau = gsl_linalg_householder_transform(v);
          beta = gsl_vector_get(v, 0);

          gsl_test(!gsl_finite(tau), "%s: tau finite", desc);
          gsl_test(n > 1 && !(tau >= 1.0 && tau <= 2.0), "%s: 1 <= tau = %g <= 2", desc, tau);
          gsl_test_abs(fabs(beta) / sc, xnorm / sc, tol * xnorm / sc, "%s: |beta|", desc);

          /* H x = beta e_1 */
          s += gsl_linalg_householder_hv(tau, v, x);

          for (i = 0; i < n; ++i)
            gsl_test_abs((gsl_vector_get(x, i) - ((i == 0) ? beta : 0.0)) / xnorm, 0.0, tol,
                         "%s: (H x)(%lu)", desc, (unsigned long) i);

          /* multiple of e_1: H = I */
          gsl_vector_set_zero(v);
          gsl_vector_set(v, 0, -3.0 * sc);
          tau = gsl_linalg_householder_transform(v);
          gsl_test(tau != 0.0 || gsl_vector_get(v, 0) != -3.0 * sc, "%s: tau = 0 for a multiple of e_1", desc);

          gsl_vector_free(x);
          gsl_vector_free(v);
        }
    }

  return s;
}
