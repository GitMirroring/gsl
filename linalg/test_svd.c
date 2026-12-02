/* linalg/test_svd.c
 *
 * Copyright (C) 2024 Patrick Alken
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

static int test_SV_lssolve_eps(const double lambda, const gsl_matrix * A, const gsl_vector * b, const double eps, const char *desc);
static int test_SV_lssolve(gsl_rng * r);

/* solve: min ||b - A x||^2 + lambda^2 ||x||^2 */
static int
test_SV_lssolve_eps(const double lambda, const gsl_matrix * A, const gsl_vector * b, const double eps, const char *desc)
{
  int s = 0;
  const size_t M = A->size1, N = A->size2;

  gsl_matrix * U = gsl_matrix_alloc(M, N);
  gsl_matrix * V = gsl_matrix_alloc(N, N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector * work = gsl_vector_alloc(N);
  gsl_vector * work2 = gsl_vector_alloc(M+N);
  gsl_vector * x = gsl_vector_alloc(N);
  gsl_matrix * B = gsl_matrix_calloc(M + N, N);
  gsl_vector * f = gsl_vector_calloc(M + N);
  double rnorm;

  gsl_matrix_memcpy(U, A);
  s += gsl_linalg_SV_decomp(U, V, S, work);
  s += gsl_linalg_SV_lssolve(lambda, U, V, S, b, x, &rnorm, work2);

  /*
   * x minimizes ||b - A x||^2 + lambda^2 ||x||^2, i.e. it is the least
   * squares solution of the augmented system B x = f with B = [ A ;
   * lambda*I_N ], f = [ b ; 0 ] (see test_lssolve_normal)
   */
  {
    gsl_matrix_view m = gsl_matrix_submatrix(B, 0, 0, M, N);
    gsl_vector_view v;

    gsl_matrix_memcpy(&m.matrix, A);

    m = gsl_matrix_submatrix(B, M, 0, N, N);
    v = gsl_matrix_diagonal(&m.matrix);
    gsl_vector_set_all(&v.vector, lambda);

    v = gsl_vector_subvector(f, 0, M);
    gsl_vector_memcpy(&v.vector, b);

    s += test_lssolve_normal(B, f, x, eps, desc);
  }

  /* rnorm = ||b - A x|| (accurate to about sqrt(eps) relative to ||b||) */
  s += test_rnorm(rnorm, A, x, b, sqrt(eps), desc);

  gsl_vector_free(x);
  gsl_matrix_free(U);
  gsl_matrix_free(V);
  gsl_vector_free(S);
  gsl_vector_free(work);
  gsl_vector_free(work2);
  gsl_matrix_free(B);
  gsl_vector_free(f);

  return s;
}

static int
test_SV_lssolve(gsl_rng * r)
{
  int s = 0;
  gsl_matrix *m;
  gsl_vector *b;
  size_t M, N;
  const double lambda = 2.3;

  M = 100;
  N = 50;
  m = gsl_matrix_alloc(M, N);
  b = gsl_vector_alloc(M);
  create_random_vector(b, r);

  create_rank_matrix(26, m, r);
  test_SV_lssolve_eps(lambda, m, b, 1.0e4 * M * GSL_DBL_EPSILON, "SV_lssolve rank 26");

  create_rank_matrix(N, m, r);
  test_SV_lssolve_eps(lambda, m, b, 1.0e4 * M * GSL_DBL_EPSILON, "SV_lssolve rank N");
  test_SV_lssolve_eps(0.0, m, b, 1.0e5 * M * GSL_DBL_EPSILON, "SV_lssolve rank N unreg");

  gsl_matrix_free(m);
  gsl_vector_free(b);

  M = 500;
  N = 450;
  m = gsl_matrix_alloc(M, N);
  b = gsl_vector_alloc(M);
  create_rank_matrix(278, m, r);
  create_random_vector(b, r);
  test_SV_lssolve_eps(lambda, m, b, 1.0e6 * M * GSL_DBL_EPSILON, "SV_lssolve rank 278");
  gsl_matrix_free(m);
  gsl_vector_free(b);

  return s;
}

/*
 * SVD of wide matrices (M < N): A = U S V^T with the first M columns of U
 * orthonormal and the others zero, V orthogonal, S_i = 0 for i >= M, and
 * the last N - M columns of V a basis of the null space of A
 */

static int
test_SV_decomp_wide_eps(const gsl_matrix * A, const int method, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * U = gsl_matrix_alloc(M, N);
  gsl_matrix * V = gsl_matrix_alloc(N, N);
  gsl_matrix * X = gsl_matrix_alloc(N, N);
  gsl_matrix * B = gsl_matrix_alloc(M, N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector * work = gsl_vector_alloc(N);
  gsl_matrix_view U1 = gsl_matrix_submatrix(U, 0, 0, M, M);
  gsl_matrix_view V2 = gsl_matrix_submatrix(V, 0, M, N, N - M);
  gsl_matrix_view AV2 = gsl_matrix_submatrix(X, 0, 0, M, N - M);
  gsl_matrix_view Z = gsl_matrix_submatrix(B, 0, 0, M, N - M);
  double smax;
  size_t i, j;
  int status;

  gsl_matrix_memcpy(U, A);

  if (method == 0)
    status = gsl_linalg_SV_decomp(U, V, S, work);
  else if (method == 1)
    status = gsl_linalg_SV_decomp_mod(U, X, V, S, work);
  else
    status = gsl_linalg_SV_decomp_jacobi(U, V, S);

  gsl_test(status, "%s (%3lu,%3lu): status", desc, M, N);
  s += status;

  smax = gsl_vector_get(S, 0);

  for (i = 0; i < N; ++i)
    {
      const double si = gsl_vector_get(S, i);
      int bad = !(si >= 0.0) || (i > 0 && si > gsl_vector_get(S, i - 1)) || (i >= M && si != 0.0);

      gsl_test(bad, "%s (%3lu,%3lu): S(%lu) = %g ordered, zero beyond M", desc, M, N, i, si);
      s += bad;
    }

  /* B = U S V^T, with the first M columns (the others of U are zero) */
  {
    gsl_matrix_view US = gsl_matrix_submatrix(X, 0, 0, M, M);
    gsl_matrix_view V1 = gsl_matrix_submatrix(V, 0, 0, N, M);

    gsl_matrix_memcpy(&US.matrix, &U1.matrix);
    for (j = 0; j < M; ++j)
      {
        gsl_vector_view c = gsl_matrix_column(&US.matrix, j);
        gsl_vector_scale(&c.vector, gsl_vector_get(S, j));
      }

    gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, &US.matrix, &V1.matrix, 0.0, B);
  }
  s += test_matrix_normwise(B, A, eps, desc, " U S V^T");

  s += test_orthonormal(V, eps, desc);
  s += test_orthonormal(&U1.matrix, eps, desc);

  gsl_matrix_set_zero(&Z.matrix);
  {
    gsl_matrix_view U2 = gsl_matrix_submatrix(U, 0, M, M, N - M);
    s += test_matrix_normwise(&U2.matrix, &Z.matrix, 0.0, desc, " U(:,M:N-1) = 0");
  }

  /* A V2 = 0: null space */
  gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, 1.0, A, &V2.matrix, 0.0, &AV2.matrix);
  {
    double e = 0.0;
    for (i = 0; i < M; ++i)
      for (j = 0; j < N - M; ++j)
        e = GSL_MAX(e, fabs(gsl_matrix_get(&AV2.matrix, i, j)));
    gsl_test(!(e <= eps * smax), "%s (%3lu,%3lu): A V(:,M:N-1) = 0, |A V2| = %g", desc, M, N, e);
    s += !(e <= eps * smax);
  }

  gsl_matrix_free(U);
  gsl_matrix_free(V);
  gsl_matrix_free(X);
  gsl_matrix_free(B);
  gsl_vector_free(S);
  gsl_vector_free(work);

  return s;
}

/* minimum norm solution of a wide full rank system: A x = b, x orthogonal to the null space */
static int
test_SV_solve_wide_eps(const gsl_matrix * A, const gsl_vector * b, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * U = gsl_matrix_alloc(M, N);
  gsl_matrix * V = gsl_matrix_alloc(N, N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector * work = gsl_vector_alloc(N);
  gsl_vector * x = gsl_vector_alloc(N);
  gsl_vector * r = gsl_vector_alloc(M);
  gsl_vector * y = gsl_vector_alloc(N - M);
  gsl_matrix_view V2 = gsl_matrix_submatrix(V, 0, M, N, N - M);
  double rnorm, ynorm;

  gsl_matrix_memcpy(U, A);
  s += gsl_linalg_SV_decomp(U, V, S, work);
  s += gsl_linalg_SV_solve(U, V, S, b, x);

  gsl_vector_memcpy(r, b);
  gsl_blas_dgemv(CblasNoTrans, -1.0, A, x, 1.0, r);
  rnorm = gsl_blas_dnrm2(r);

  gsl_blas_dgemv(CblasTrans, 1.0, &V2.matrix, x, 0.0, y);
  ynorm = gsl_blas_dnrm2(y);

  gsl_test(!(rnorm <= eps * gsl_blas_dnrm2(b)), "%s (%3lu,%3lu): residual %g", desc, M, N, rnorm);
  gsl_test(!(ynorm <= eps * gsl_blas_dnrm2(x)), "%s (%3lu,%3lu): null space component %g", desc, M, N, ynorm);
  s += !(rnorm <= eps * gsl_blas_dnrm2(b)) + !(ynorm <= eps * gsl_blas_dnrm2(x));

  gsl_matrix_free(U);
  gsl_matrix_free(V);
  gsl_vector_free(S);
  gsl_vector_free(work);
  gsl_vector_free(x);
  gsl_vector_free(r);
  gsl_vector_free(y);

  return s;
}

static int
test_SV_decomp_wide(gsl_rng * r)
{
  int s = 0;
  const char * names[] = { "SV_decomp wide", "SV_decomp_mod wide", "SV_decomp_jacobi wide" };
  size_t M, N;
  int method;

  for (N = 2; N <= 30; ++N)
    {
      for (M = 1; M < N; ++M)
        {
          gsl_matrix * A = gsl_matrix_alloc(M, N);
          gsl_vector * b = gsl_vector_alloc(M);

          create_random_matrix(A, r);
          create_random_vector(b, r);

          for (method = 0; method < 3; ++method)
            s += test_SV_decomp_wide_eps(A, method, 1.0e3 * N * GSL_DBL_EPSILON, names[method]);

          s += test_SV_solve_wide_eps(A, b, 1.0e6 * N * GSL_DBL_EPSILON, "SV_solve wide");

          /* rank deficient: last row = sum of the first two */
          if (M > 2)
            {
              size_t j;

              for (j = 0; j < N; ++j)
                gsl_matrix_set(A, M - 1, j, gsl_matrix_get(A, 0, j) + gsl_matrix_get(A, 1, j));

              s += test_SV_decomp_wide_eps(A, 0, 1.0e3 * N * GSL_DBL_EPSILON, "SV_decomp wide rank deficient");
              s += test_SV_decomp_wide_eps(A, 1, 1.0e3 * N * GSL_DBL_EPSILON, "SV_decomp_mod wide rank deficient");

              /* one-sided Jacobi computes a zero singular value only to about
               * 1e-11 |A| here (also for tall matrices), and the null space
               * completion of V is accurate to that level */
              s += test_SV_decomp_wide_eps(A, 2, 1.0e-6, "SV_decomp_jacobi wide rank deficient");
            }

          gsl_matrix_free(A);
          gsl_vector_free(b);
        }
    }

  /*
   * larger matrices: the error estimates of the one-sided Jacobi method
   * once grew with every rotation, so that for N >= 100 columns were
   * skipped as noise and a wrong SVD was returned with GSL_SUCCESS
   */
  for (M = 110; M <= 130; M += 20)
    {
      gsl_matrix * A = gsl_matrix_alloc(M, 150);

      create_random_matrix(A, r);

      for (method = 0; method < 3; ++method)
        s += test_SV_decomp_wide_eps(A, method, 1.0e3 * 150 * GSL_DBL_EPSILON, names[method]);

      gsl_matrix_free(A);
    }

  return s;
}

/*
 * gsl_linalg_SV_values() with a band width nb: singular values, U^T B and
 * V^T (from C = I) against gsl_linalg_SV_decomp(). Rows of singular values above
 * 'eps' * S_0 are compared up to sign; the rows of the remaining (zero)
 * singular values, whose singular vectors are not unique, by their norm
 */
static int
test_SV_values_eps(const gsl_matrix * A, const gsl_matrix * B, const size_t nb, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = B->size2;
  gsl_matrix * U = gsl_matrix_alloc(M, N);
  gsl_matrix * V = gsl_matrix_alloc(N, N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector * work = gsl_vector_alloc(N);
  gsl_matrix * A1 = gsl_matrix_alloc(M, N);
  gsl_matrix * B1 = gsl_matrix_alloc(M, K);
  gsl_vector * S1 = gsl_vector_alloc(N);
  gsl_vector * S2 = gsl_vector_alloc(N);
  gsl_matrix * UTB = gsl_matrix_alloc(N, K);
  gsl_matrix * VT = gsl_matrix_alloc(N, N);
  gsl_matrix * wm = gsl_matrix_alloc(nb, M + 4 * N + 2 + GSL_MAX(K, N));
  double S0;
  size_t i, j;

  gsl_matrix_memcpy(U, A);
  s += gsl_linalg_SV_decomp(U, V, S, work);
  gsl_blas_dgemm(CblasTrans, CblasNoTrans, 1.0, U, B, 0.0, UTB);
  S0 = gsl_vector_get(S, 0);

  gsl_matrix_memcpy(A1, A);
  gsl_matrix_memcpy(B1, B);
  gsl_matrix_set_identity(VT);
  s += gsl_linalg_SV_values(A1, B1, VT, S1, wm);

  /* singular values only */
  gsl_matrix_memcpy(A1, A);
  s += gsl_linalg_SV_values(A1, NULL, NULL, S2, wm);

  for (i = 0; i < N; ++i)
    {
      const double Si = gsl_vector_get(S, i);
      gsl_vector_view r1 = gsl_matrix_row(B1, i);
      gsl_vector_view r0 = gsl_matrix_row(UTB, i);

      gsl_test_abs(gsl_vector_get(S1, i), Si, eps * GSL_MAX(S0, 1.0), "%s (%lu,%lu) S[%lu]",
                   desc, (unsigned long) M, (unsigned long) N, (unsigned long) i);
      gsl_test_abs(gsl_vector_get(S2, i), Si, eps * GSL_MAX(S0, 1.0), "%s (%lu,%lu) S[%lu] no B",
                   desc, (unsigned long) M, (unsigned long) N, (unsigned long) i);

      if (Si > 1.0e-8 * S0)
        {
          double dot;

          gsl_blas_ddot(&r1.vector, &r0.vector, &dot);
          if (dot < 0.0)
            gsl_vector_scale(&r1.vector, -1.0);

          /* row i of V^T has the sign of row i of U^T B; if U^T B does not
             determine it (N = 1, where the row may be tiny), V^T itself does */
          {
            gsl_vector_view vr = gsl_matrix_row(VT, i);
            gsl_vector_const_view vc = gsl_matrix_const_column(V, i);
            double vdot, e = 0.0;
            size_t l;

            gsl_blas_ddot(&vr.vector, &vc.vector, &vdot);
            if (vdot < 0.0)
              {
                gsl_vector_scale(&vr.vector, -1.0);
                gsl_test(dot >= 0.0 && fabs(dot) > 1.0e-6, "%s (%lu,%lu) signs of U^T B and V^T row %lu differ",
                         desc, (unsigned long) M, (unsigned long) N, (unsigned long) i);
              }

            for (l = 0; l < N; ++l)
              e = GSL_MAX(e, fabs(gsl_vector_get(&vr.vector, l) - gsl_vector_get(&vc.vector, l)));

            gsl_test(!(e <= 1.0e4 * eps), "%s (%lu,%lu) V^T row %lu, error %g", desc, (unsigned long) M,
                     (unsigned long) N, (unsigned long) i, e);
          }

          for (j = 0; j < K; ++j)
            {
              gsl_test_abs(gsl_vector_get(&r1.vector, j), gsl_vector_get(&r0.vector, j), 1.0e4 * eps,
                           "%s (%lu,%lu) UTB[%lu,%lu]", desc, (unsigned long) M, (unsigned long) N,
                           (unsigned long) i, (unsigned long) j);
            }
        }
    }

  /* each column of B keeps its norm (orthogonal transformation) */
  for (j = 0; j < K; ++j)
    {
      gsl_vector_const_view c0 = gsl_matrix_const_column(B, j);
      gsl_vector_const_view c1 = gsl_matrix_const_column(B1, j);

      gsl_test_rel(gsl_blas_dnrm2(&c1.vector), gsl_blas_dnrm2(&c0.vector), 1.0e2 * eps,
                   "%s (%lu,%lu) norm of column %lu", desc, (unsigned long) M, (unsigned long) N,
                   (unsigned long) j);
    }

  /* rows N to M-1: norm of the part of B outside the range of A, || B - U U^T B || */
  if (M > N && gsl_vector_get(S, N - 1) > 1.0e-8 * S0)
    {
      gsl_matrix * Res = gsl_matrix_alloc(M, K);

      gsl_matrix_memcpy(Res, B);
      gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, -1.0, U, UTB, 1.0, Res);

      for (j = 0; j < K; ++j)
        {
          gsl_vector_const_view c0 = gsl_matrix_const_column(Res, j);
          gsl_vector_const_view c1 = gsl_matrix_const_subcolumn(B1, j, N, M - N);

          gsl_test_abs(gsl_blas_dnrm2(&c1.vector), gsl_blas_dnrm2(&c0.vector), 1.0e4 * eps,
                       "%s (%lu,%lu) residual norm of column %lu", desc, (unsigned long) M,
                       (unsigned long) N, (unsigned long) j);
        }

      gsl_matrix_free(Res);
    }

  gsl_matrix_free(U);
  gsl_matrix_free(V);
  gsl_vector_free(S);
  gsl_vector_free(work);
  gsl_matrix_free(A1);
  gsl_matrix_free(B1);
  gsl_vector_free(S1);
  gsl_vector_free(S2);
  gsl_matrix_free(UTB);
  gsl_matrix_free(VT);
  gsl_matrix_free(wm);

  return s;
}

static int
test_SV_values(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 5 };
  size_t M, N, i, j, inb = 0;

  for (M = 1; M <= 24; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          const double eps = 1.0e2 * M * GSL_DBL_EPSILON;
          const size_t nb = nbs[(inb++) % 3];
          gsl_matrix * A = gsl_matrix_alloc(M, N);
          gsl_matrix * B = gsl_matrix_alloc(M, 3);

          create_random_matrix(A, r);
          create_random_matrix(B, r);
          s += test_SV_values_eps(A, B, nb, eps, "SV_values random");

          /* upper triangular, with zeros on the diagonal */
          for (i = 0; i < M; ++i)
            {
              for (j = 0; j < N; ++j)
                {
                  if (j < i || (i == j && (i % 3) == 1))
                    gsl_matrix_set(A, i, j, 0.0);
                }
            }

          s += test_SV_values_eps(A, B, nb, eps, "SV_values triangular zero diagonal");

          /* rank deficient: last column = sum of the first two */
          if (N > 2)
            {
              create_random_matrix(A, r);

              for (i = 0; i < M; ++i)
                gsl_matrix_set(A, i, N - 1, gsl_matrix_get(A, i, 0) + gsl_matrix_get(A, i, 1));

              s += test_SV_values_eps(A, B, nb, eps, "SV_values rank deficient");
            }

          gsl_matrix_set_zero(A);
          s += test_SV_values_eps(A, B, nb, eps, "SV_values zero matrix");

          gsl_matrix_free(A);
          gsl_matrix_free(B);
        }
    }

  return s;
}

/*
 * matrices scaled by large and small factors: the singular values scale
 * with the matrix (the shifts of the QR iteration are computed from
 * products of four matrix elements)
 */
static int
test_SV_scaling(gsl_rng * r)
{
  int s = 0;
  const double scales[] = { 1.0e-305, 1.0e-290, 1.0e-150, 1.0e-100, 1.0e-70, 1.0e70, 1.0e80, 1.0e100, 1.0e150,
                            1.0e290, 1.0e306, 1.5e307 };
  const size_t nscale = sizeof(scales) / sizeof(scales[0]);
  const size_t M = 12, N = 8;
  gsl_matrix * A0 = gsl_matrix_alloc(M, N);
  gsl_matrix * A = gsl_matrix_alloc(M, N);
  gsl_matrix * V = gsl_matrix_alloc(N, N);
  gsl_matrix * X = gsl_matrix_alloc(N, N);
  gsl_vector * S0 = gsl_vector_alloc(N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector * work = gsl_vector_alloc(N);
  gsl_matrix * wm = gsl_matrix_alloc(2, 4 * N + M + 2);
  size_t i, k;
  int method;

  create_random_matrix(A0, r);

  gsl_matrix_memcpy(A, A0);
  s += gsl_linalg_SV_decomp(A, V, S0, work);

  for (k = 0; k < nscale; ++k)
    {
      for (method = 0; method < 3; ++method)
        {
          const char * names[] = { "SV_decomp", "SV_decomp_mod", "SV_values" };
          int status;

          gsl_matrix_memcpy(A, A0);
          gsl_matrix_scale(A, scales[k]);

          if (method == 0)
            status = gsl_linalg_SV_decomp(A, V, S, work);
          else if (method == 1)
            status = gsl_linalg_SV_decomp_mod(A, X, V, S, work);
          else
            status = gsl_linalg_SV_values(A, NULL, NULL, S, wm);

          gsl_test(status, "%s scale %g status", names[method], scales[k]);
          s += status;

          for (i = 0; i < N; ++i)
            {
              gsl_test_rel(gsl_vector_get(S, i) / scales[k], gsl_vector_get(S0, i), 1.0e-12,
                           "%s scale %g S[%lu]", names[method], scales[k], (unsigned long) i);
            }
        }
    }

  gsl_matrix_free(A0);
  gsl_matrix_free(A);
  gsl_matrix_free(V);
  gsl_matrix_free(X);
  gsl_vector_free(S0);
  gsl_vector_free(S);
  gsl_vector_free(work);
  gsl_matrix_free(wm);

  return s;
}

/*
 * gsl_linalg_complex_SV_values() with a band width nb: with B = A and C = I
 * on input, B = U^H A = S V^H and C = V^H on output. V^H is unitary, the
 * first N rows of B are S V^H and the others are zero; and the singular
 * values are those of the real matrix [ Re A, -Im A ; Im A, Re A ], each
 * of them twice
 */
static int
test_SVc_values_eps(const gsl_matrix_complex * A, const size_t nb, const double eps)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_complex * A1 = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * B = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * VH = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * I = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * VV = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * SVH = gsl_matrix_complex_calloc(M, N);
  gsl_matrix_complex * wm = gsl_matrix_complex_alloc(nb, M + 4 * N + 2 + N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector * S2 = gsl_vector_alloc(N);
  gsl_matrix * R = gsl_matrix_alloc(2 * M, 2 * N);
  gsl_matrix * RV = gsl_matrix_alloc(2 * N, 2 * N);
  gsl_vector * RS = gsl_vector_alloc(2 * N);
  gsl_vector * rwork = gsl_vector_alloc(2 * N);
  char desc[128];
  double S0;
  size_t i, j;

  sprintf(desc, "complex SV_values (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  for (i = 0; i < M; ++i)
    {
      for (j = 0; j < N; ++j)
        {
          const gsl_complex z = gsl_matrix_complex_get(A, i, j);

          gsl_matrix_set(R, i, j, GSL_REAL(z));
          gsl_matrix_set(R, i, N + j, -GSL_IMAG(z));
          gsl_matrix_set(R, M + i, j, GSL_IMAG(z));
          gsl_matrix_set(R, M + i, N + j, GSL_REAL(z));
        }
    }

  /* for large matrices the real decomposition is not computed, and S is
     verified by U^H A = S V^H and the tests of gsl_linalg_complex_SV_decomp() */
  if (N <= 100)
    {
      s += gsl_linalg_SV_decomp(R, RV, RS, rwork);
      S0 = gsl_vector_get(RS, 0);
    }

  gsl_matrix_complex_memcpy(A1, A);
  gsl_matrix_complex_memcpy(B, A);
  gsl_matrix_complex_set_identity(VH);
  gsl_matrix_complex_set_identity(I);
  s += gsl_linalg_complex_SV_values(A1, B, VH, S, wm);

  gsl_matrix_complex_memcpy(A1, A);
  s += gsl_linalg_complex_SV_values(A1, NULL, NULL, S2, wm);

  if (N > 100)
    S0 = gsl_vector_get(S, 0);

  for (i = 0; i < N; ++i)
    {
      if (N <= 100)
        {
          gsl_test_abs(gsl_vector_get(S, i), gsl_vector_get(RS, 2 * i), eps * GSL_MAX(S0, 1.0), "%s S[%lu]", desc, (unsigned long) i);
          gsl_test_abs(gsl_vector_get(S, i), gsl_vector_get(RS, 2 * i + 1), eps * GSL_MAX(S0, 1.0), "%s S[%lu] (pair)", desc, (unsigned long) i);
        }

      gsl_test_abs(gsl_vector_get(S2, i), gsl_vector_get(S, i), eps * GSL_MAX(S0, 1.0), "%s S[%lu] no B, C", desc, (unsigned long) i);
    }

  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, VH, VH, GSL_COMPLEX_ZERO, VV);
  s += test_matrix_normwise_complex(VV, I, 1.0e2 * eps, desc, " V^H V");

  for (i = 0; i < N; ++i)
    {
      for (j = 0; j < N; ++j)
        gsl_matrix_complex_set(SVH, i, j, gsl_complex_mul_real(gsl_matrix_complex_get(VH, i, j), gsl_vector_get(S, i)));
    }

  if (S0 > 0.0)
    s += test_matrix_normwise_complex(B, SVH, 1.0e2 * eps, desc, " U^H A = S V^H");

  gsl_matrix_complex_free(A1);
  gsl_matrix_complex_free(B);
  gsl_matrix_complex_free(VH);
  gsl_matrix_complex_free(I);
  gsl_matrix_complex_free(VV);
  gsl_matrix_complex_free(SVH);
  gsl_matrix_complex_free(wm);
  gsl_vector_free(S);
  gsl_vector_free(S2);
  gsl_matrix_free(R);
  gsl_matrix_free(RV);
  gsl_vector_free(RS);
  gsl_vector_free(rwork);

  return s;
}

static int
test_SVc_values(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 5 };
  size_t M, N, i, inb = 0;

  for (M = 1; M <= 16; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          const double eps = 1.0e3 * M * GSL_DBL_EPSILON;
          const size_t nb = nbs[(inb++) % 3];
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);

          create_random_complex_matrix(A, r);
          s += test_SVc_values_eps(A, nb, eps);

          /* rank deficient: last column = sum of the first two */
          if (N > 2)
            {
              for (i = 0; i < M; ++i)
                gsl_matrix_complex_set(A, i, N - 1, gsl_complex_add(gsl_matrix_complex_get(A, i, 0),
                                                                    gsl_matrix_complex_get(A, i, 1)));

              s += test_SVc_values_eps(A, nb, eps);
            }

          /* large and small elements */
          create_random_complex_matrix(A, r);
          gsl_matrix_complex_scale(A, gsl_complex_rect(1.0e120, 0.0));
          s += test_SVc_values_eps(A, nb, eps);

          gsl_matrix_complex_set_zero(A);
          s += test_SVc_values_eps(A, nb, eps);

          gsl_matrix_complex_free(A);
        }
    }

  /* matrices large enough for the two-stage bidiagonalization */

  return s;
}

/*
 * gsl_linalg_SV_decomp2() with panels of nb Householder transformations:
 * U^T U = I, V^T V = I, U S V^T = A, and the singular values, decreasing
 * and non-negative, are those of gsl_linalg_SV_values()
 */
static int
test_SV_decomp2_eps(const gsl_matrix * A, const size_t nb, const double eps, const char * what)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = GSL_MIN(M, N);
  gsl_matrix * U = gsl_matrix_alloc(M, N);
  gsl_matrix * V = gsl_matrix_alloc(N, N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_matrix * work = gsl_matrix_alloc(nb, 2 * GSL_MAX(M, N) + 4 * GSL_MIN(M, N));
  gsl_matrix * US = gsl_matrix_alloc(M, N);
  gsl_matrix * A1 = gsl_matrix_alloc(M, N);
  gsl_matrix * UU = gsl_matrix_alloc(K, K);
  gsl_matrix * IK = gsl_matrix_alloc(K, K);
  gsl_matrix * VV = gsl_matrix_alloc(N, N);
  gsl_matrix * IN = gsl_matrix_alloc(N, N);
  gsl_matrix_view U1 = gsl_matrix_submatrix(U, 0, 0, M, K);
  char desc[128];
  size_t i;

  /* with the K-by-K matrix X (QR decomposition first for tall or wide matrices) for odd nb > 1 */
  gsl_matrix * X = (nb > 1 && nb % 2 == 1) ? gsl_matrix_alloc(K, K) : NULL;

  sprintf(desc, "SV_decomp2 %s (%lu,%lu) nb=%lu%s", what, (unsigned long) M, (unsigned long) N, (unsigned long) nb,
          X ? " X" : "");

  gsl_matrix_memcpy(U, A);
  s += gsl_linalg_SV_decomp2(U, X, V, S, work);

  if (X)
    gsl_matrix_free(X);

  for (i = 0; i < N; ++i)
    {
      const double Si = gsl_vector_get(S, i);

      gsl_test(!(Si >= 0.0) || (i > 0 && Si > gsl_vector_get(S, i - 1)), "%s S[%lu] = %g ordered", desc, (unsigned long) i, Si);
    }

  /* singular values, against the routine which does not compute the vectors */
  {
    const size_t Mt = GSL_MAX(M, N);
    gsl_matrix * At = gsl_matrix_alloc(Mt, K);
    gsl_vector * S2 = gsl_vector_alloc(K);
    gsl_matrix * w2 = gsl_matrix_alloc(4, 4 * K + Mt + 2);

    if (M >= N)
      gsl_matrix_memcpy(At, A);
    else
      gsl_matrix_transpose_memcpy(At, A);

    s += gsl_linalg_SV_values(At, NULL, NULL, S2, w2);

    for (i = 0; i < K; ++i)
      gsl_test_abs(gsl_vector_get(S, i), gsl_vector_get(S2, i), eps * GSL_MAX(gsl_vector_get(S2, 0), 1.0),
                   "%s S[%lu]", desc, (unsigned long) i);

    gsl_matrix_free(At);
    gsl_vector_free(S2);
    gsl_matrix_free(w2);
  }

  gsl_matrix_set_identity(IK);
  gsl_matrix_set_identity(IN);

  /* the first min(M,N) columns of U are orthonormal (the others are zero for M < N) */
  if (gsl_vector_get(S, K - 1) > 1.0e-8 * gsl_vector_get(S, 0))
    {
      gsl_blas_dgemm(CblasTrans, CblasNoTrans, 1.0, &U1.matrix, &U1.matrix, 0.0, UU);
      s += test_matrix_normwise(UU, IK, eps, desc, " U^T U");
    }

  gsl_blas_dgemm(CblasTrans, CblasNoTrans, 1.0, V, V, 0.0, VV);
  s += test_matrix_normwise(VV, IN, eps, desc, " V^T V");

  gsl_matrix_memcpy(US, U);
  for (i = 0; i < N; ++i)
    {
      gsl_vector_view c = gsl_matrix_column(US, i);
      gsl_vector_scale(&c.vector, gsl_vector_get(S, i));
    }

  gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, US, V, 0.0, A1);

  if (gsl_vector_get(S, 0) > 0.0)
    s += test_matrix_normwise(A1, A, eps, desc, " U S V^T");

  gsl_matrix_free(U);
  gsl_matrix_free(V);
  gsl_vector_free(S);
  gsl_matrix_free(work);
  gsl_matrix_free(US);
  gsl_matrix_free(A1);
  gsl_matrix_free(UU);
  gsl_matrix_free(IK);
  gsl_matrix_free(VV);
  gsl_matrix_free(IN);

  return s;
}

static int
test_SV_decomp2(gsl_rng * r)
{
  int s = 0;
  const size_t Ms[] = { 1, 2, 3, 5, 9, 20, 47, 48, 53, 65, 70, 96, 130, 64, 40, 150, 200, 60 };
  const size_t Ns[] = { 1, 2, 2, 5, 4, 20, 47, 48, 49, 65, 66, 96, 100, 90, 70, 150, 60, 200 };
  const size_t nbs[] = { 1, 3, 7, 32, 200 };
  size_t k, l, i;

  for (k = 0; k < sizeof(Ms) / sizeof(Ms[0]); ++k)
    {
      const size_t M = Ms[k], N = Ns[k];
      const double eps = 1.0e3 * GSL_MAX(M, N) * GSL_DBL_EPSILON;
      gsl_matrix * A = gsl_matrix_alloc(M, N);

      for (l = 0; l < sizeof(nbs) / sizeof(nbs[0]); ++l)
        {
          create_random_matrix(A, r);
          s += test_SV_decomp2_eps(A, nbs[l], eps, "random");

          /* rank deficient: last column = sum of the first two */
          if (N > 2 && M > 2)
            {
              for (i = 0; i < M; ++i)
                gsl_matrix_set(A, i, N - 1, gsl_matrix_get(A, i, 0) + gsl_matrix_get(A, i, 1));

              s += test_SV_decomp2_eps(A, nbs[l], eps, "rank deficient");
            }
        }

      gsl_matrix_set_zero(A);
      s += test_SV_decomp2_eps(A, 5, eps, "zero matrix");

      gsl_matrix_free(A);
    }

  return s;
}

/*
 * gsl_linalg_complex_SV_decomp() with panels of nb Householder
 * transformations: U^H U = I, V^H V = I, U S V^H = A, and the singular values,
 * decreasing and non-negative, are those of gsl_linalg_complex_SV_values()
 */
static int
test_SVc_decomp_eps(const gsl_matrix_complex * A, const size_t nb, const double eps, const char * what)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = GSL_MIN(M, N);
  gsl_matrix_complex * U = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * V = gsl_matrix_complex_alloc(N, N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_matrix_complex * work = gsl_matrix_complex_alloc(nb, 2 * GSL_MAX(M, N) + 4 * GSL_MIN(M, N));
  gsl_matrix_complex * US = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * A1 = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * UU = gsl_matrix_complex_alloc(K, K);
  gsl_matrix_complex * IK = gsl_matrix_complex_alloc(K, K);
  gsl_matrix_complex * VV = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * IN = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex_view U1 = gsl_matrix_complex_submatrix(U, 0, 0, M, K);
  char desc[128];
  size_t i;

  sprintf(desc, "complex SV_decomp %s (%lu,%lu) nb=%lu", what, (unsigned long) M, (unsigned long) N,
          (unsigned long) nb);

  gsl_matrix_complex_memcpy(U, A);

  {
    gsl_matrix_complex * X = (nb > 1 && nb % 2 == 1) ? gsl_matrix_complex_alloc(K, K) : NULL;

    s += gsl_linalg_complex_SV_decomp(U, X, V, S, work);

    if (X)
      gsl_matrix_complex_free(X);
  }

  for (i = 0; i < N; ++i)
    {
      const double Si = gsl_vector_get(S, i);

      gsl_test(!(Si >= 0.0) || (i > 0 && Si > gsl_vector_get(S, i - 1)), "%s S[%lu] = %g ordered", desc, (unsigned long) i, Si);
    }

  /* singular values, against the routine which does not compute the vectors */
  {
    const size_t Mt = GSL_MAX(M, N);
    gsl_matrix_complex * At = gsl_matrix_complex_alloc(Mt, K);
    gsl_vector * S2 = gsl_vector_alloc(K);
    gsl_matrix_complex * w2 = gsl_matrix_complex_alloc(4, 4 * K + Mt + 2);

    if (M >= N)
      gsl_matrix_complex_memcpy(At, A);
    else
      gsl_matrix_complex_conjtrans_memcpy(At, A);

    s += gsl_linalg_complex_SV_values(At, NULL, NULL, S2, w2);

    for (i = 0; i < K; ++i)
      gsl_test_abs(gsl_vector_get(S, i), gsl_vector_get(S2, i), eps * GSL_MAX(gsl_vector_get(S2, 0), 1.0),
                   "%s S[%lu]", desc, (unsigned long) i);

    for (i = K; i < N; ++i)
      gsl_test_abs(gsl_vector_get(S, i), 0.0, 0.0, "%s S[%lu] = 0", desc, (unsigned long) i);

    gsl_matrix_complex_free(At);
    gsl_vector_free(S2);
    gsl_matrix_complex_free(w2);
  }

  gsl_matrix_complex_set_identity(IK);
  gsl_matrix_complex_set_identity(IN);

  if (gsl_vector_get(S, K - 1) > 1.0e-8 * gsl_vector_get(S, 0))
    {
      gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &U1.matrix, &U1.matrix, GSL_COMPLEX_ZERO, UU);
      s += test_matrix_normwise_complex(UU, IK, eps, desc, " U^H U");
    }

  gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, V, V, GSL_COMPLEX_ZERO, VV);
  s += test_matrix_normwise_complex(VV, IN, eps, desc, " V^H V");

  gsl_matrix_complex_memcpy(US, U);
  for (i = 0; i < N; ++i)
    {
      gsl_vector_complex_view c = gsl_matrix_complex_column(US, i);
      gsl_blas_zdscal(gsl_vector_get(S, i), &c.vector);
    }

  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, US, V, GSL_COMPLEX_ZERO, A1);

  if (gsl_vector_get(S, 0) > 0.0)
    s += test_matrix_normwise_complex(A1, A, eps, desc, " U S V^H");

  gsl_matrix_complex_free(U);
  gsl_matrix_complex_free(V);
  gsl_vector_free(S);
  gsl_matrix_complex_free(work);
  gsl_matrix_complex_free(US);
  gsl_matrix_complex_free(A1);
  gsl_matrix_complex_free(UU);
  gsl_matrix_complex_free(IK);
  gsl_matrix_complex_free(VV);
  gsl_matrix_complex_free(IN);

  return s;
}

static int
test_SVc_decomp(gsl_rng * r)
{
  int s = 0;
  const size_t Ms[] = { 1, 2, 3, 5, 9, 20, 47, 48, 53, 70, 96, 64, 40, 3, 1, 110, 200, 60 };
  const size_t Ns[] = { 1, 2, 2, 5, 4, 20, 47, 48, 49, 66, 96, 90, 70, 7, 4, 110, 60, 200 };
  const size_t nbs[] = { 1, 3, 7, 32, 200 };
  size_t k, l, i;

  for (k = 0; k < sizeof(Ms) / sizeof(Ms[0]); ++k)
    {
      const size_t M = Ms[k], N = Ns[k];
      const double eps = 1.0e3 * GSL_MAX(M, N) * GSL_DBL_EPSILON;
      gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);

      for (l = 0; l < sizeof(nbs) / sizeof(nbs[0]); ++l)
        {
          create_random_complex_matrix(A, r);
          s += test_SVc_decomp_eps(A, nbs[l], eps, "random");

          /* rank deficient: last column = sum of the first two */
          if (N > 2 && M > 2)
            {
              for (i = 0; i < M; ++i)
                gsl_matrix_complex_set(A, i, N - 1, gsl_complex_add(gsl_matrix_complex_get(A, i, 0),
                                                                    gsl_matrix_complex_get(A, i, 1)));

              s += test_SVc_decomp_eps(A, nbs[l], eps, "rank deficient");
            }
        }

      create_random_complex_matrix(A, r);
      gsl_matrix_complex_scale(A, gsl_complex_rect(1.0e-130, 0.0));
      s += test_SVc_decomp_eps(A, 5, eps, "scaled");

      gsl_matrix_complex_set_zero(A);
      s += test_SVc_decomp_eps(A, 5, eps, "zero matrix");

      gsl_matrix_complex_free(A);
    }

  return s;
}

/*
 * gsl_linalg_bidiag_decomp2() in panels of nb columns against the same
 * function with nb >= N, which reduces one column at a time: the same
 * Householder vectors, scalars and bidiagonal matrix, up to rounding
 */
static int
test_bidiag_decomp2_eps(const gsl_matrix * A, const size_t nb, const double eps)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * A1 = gsl_matrix_alloc(M, N);
  gsl_matrix * A2 = gsl_matrix_alloc(M, N);
  gsl_vector * tU1 = gsl_vector_alloc(N);
  gsl_vector * tU2 = gsl_vector_alloc(N);
  gsl_vector * tV1 = gsl_vector_alloc(N - 1);
  gsl_vector * tV2 = gsl_vector_alloc(N - 1);
  gsl_matrix * work1 = gsl_matrix_alloc(nb, M + N + 2);
  gsl_matrix * work2 = gsl_matrix_alloc(N, M + N + 2);
  char desc[128];

  sprintf(desc, "bidiag_decomp2 (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  gsl_matrix_memcpy(A1, A);
  gsl_matrix_memcpy(A2, A);
  s += gsl_linalg_bidiag_decomp2(A1, tU1, tV1, work1);
  s += gsl_linalg_bidiag_decomp2(A2, tU2, tV2, work2);

  s += test_matrix_normwise(A1, A2, eps, desc, " A");
  s += test_solution_normwise(tU1, tU2, eps, desc, " tau_U");
  s += test_solution_normwise(tV1, tV2, eps, desc, " tau_V");

  gsl_matrix_free(A1);
  gsl_matrix_free(A2);
  gsl_vector_free(tU1);
  gsl_vector_free(tU2);
  gsl_vector_free(tV1);
  gsl_vector_free(tV2);
  gsl_matrix_free(work1);
  gsl_matrix_free(work2);

  return s;
}

static int
test_bidiag_decomp2(gsl_rng * r)
{
  int s = 0;
  const size_t Ms[] = { 131, 140, 190, 200, 260 };
  const size_t Ns[] = { 131, 135, 150, 200, 129 };
  const size_t nbs[] = { 1, 2, 5, 32 };
  size_t k, l;

  for (k = 0; k < sizeof(Ms) / sizeof(Ms[0]); ++k)
    {
      gsl_matrix * A = gsl_matrix_alloc(Ms[k], Ns[k]);

      create_random_matrix(A, r);

      for (l = 0; l < sizeof(nbs) / sizeof(nbs[0]); ++l)
        s += test_bidiag_decomp2_eps(A, nbs[l], 1.0e4 * Ms[k] * GSL_DBL_EPSILON);

      gsl_matrix_free(A);
    }

  return s;
}

/*
 * gsl_linalg_complex_bidiag_decomp() in panels of nb columns against the same
 * function with nb >= N, which reduces one column at a time: the same
 * Householder vectors, scalars and bidiagonal matrix, up to rounding
 */
static int
test_bidiagc_decomp_eps(const gsl_matrix_complex * A, const size_t nb, const double eps)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_complex * A1 = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * A2 = gsl_matrix_complex_alloc(M, N);
  gsl_vector_complex * tU1 = gsl_vector_complex_alloc(N);
  gsl_vector_complex * tU2 = gsl_vector_complex_alloc(N);
  gsl_vector_complex * tV1 = gsl_vector_complex_alloc(N - 1);
  gsl_vector_complex * tV2 = gsl_vector_complex_alloc(N - 1);
  gsl_matrix_complex * work1 = gsl_matrix_complex_alloc(nb, M + N + 2);
  gsl_matrix_complex * work2 = gsl_matrix_complex_alloc(N, M + N + 2);
  char desc[128];

  sprintf(desc, "complex bidiag_decomp (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  gsl_matrix_complex_memcpy(A1, A);
  gsl_matrix_complex_memcpy(A2, A);
  s += gsl_linalg_complex_bidiag_decomp(A1, tU1, tV1, work1);
  s += gsl_linalg_complex_bidiag_decomp(A2, tU2, tV2, work2);

  s += test_matrix_normwise_complex(A1, A2, eps, desc, " A");
  s += test_solution_normwise_complex(tU1, tU2, eps, desc, " tau_U");
  s += test_solution_normwise_complex(tV1, tV2, eps, desc, " tau_V");

  gsl_matrix_complex_free(A1);
  gsl_matrix_complex_free(A2);
  gsl_vector_complex_free(tU1);
  gsl_vector_complex_free(tU2);
  gsl_vector_complex_free(tV1);
  gsl_vector_complex_free(tV2);
  gsl_matrix_complex_free(work1);
  gsl_matrix_complex_free(work2);

  return s;
}

static int
test_bidiagc_decomp(gsl_rng * r)
{
  int s = 0;
  const size_t Ms[] = { 131, 140, 190, 200, 260 };
  const size_t Ns[] = { 131, 135, 150, 200, 129 };
  const size_t nbs[] = { 1, 2, 5, 32 };
  size_t k, l;

  for (k = 0; k < sizeof(Ms) / sizeof(Ms[0]); ++k)
    {
      gsl_matrix_complex * A = gsl_matrix_complex_alloc(Ms[k], Ns[k]);

      create_random_complex_matrix(A, r);

      for (l = 0; l < sizeof(nbs) / sizeof(nbs[0]); ++l)
        s += test_bidiagc_decomp_eps(A, nbs[l], 1.0e4 * Ms[k] * GSL_DBL_EPSILON);

      gsl_matrix_complex_free(A);
    }

  return s;
}

/*
 * graded bidiagonal matrices, d_i = f_i = 10^(-g (n-1-i)): tiny at the top
 * (the QR step must chase the bulge upwards, or it underflows and the
 * iteration stalls with GSL_EMAXITER) and the flipped matrix, tiny at the
 * bottom; real, and complex with a phase on each element
 */
static int
test_SV_graded(void)
{
  int s = 0;
  const double gs[] = { 4.0, 6.0, 8.0 };
  size_t n, k, i, j;
  int flip;

  for (n = 20; n <= 40; n += 20)
    {
      for (k = 0; k < sizeof(gs) / sizeof(gs[0]); ++k)
        {
          for (flip = 0; flip < 2; ++flip)
            {
              gsl_matrix * A = gsl_matrix_calloc(n, n);
              gsl_matrix_complex * Ac = gsl_matrix_complex_calloc(n, n);
              char desc[64];

              for (i = 0; i < n; ++i)
                {
                  const double e = pow(10.0, -gs[k] * (n - 1.0 - i) / (n / 20.0));

                  for (j = i; j <= GSL_MIN(i + 1, n - 1); ++j)
                    {
                      const size_t p = flip ? n - 1 - j : i;
                      const size_t q = flip ? n - 1 - i : j;

                      gsl_matrix_set(A, p, q, e);
                      gsl_matrix_complex_set(Ac, p, q, gsl_complex_polar(e, 0.3 + i + 2.0 * j));
                    }
                }

              sprintf(desc, "graded %s n=%lu g=%g", flip ? "tiny bottom" : "tiny top", (unsigned long) n, gs[k]);

              s += test_SV_decomp2_eps(A, 32, 1.0e2 * n * GSL_DBL_EPSILON, desc);
              s += test_SVc_decomp_eps(Ac, 32, 1.0e2 * n * GSL_DBL_EPSILON, desc);

              gsl_matrix_free(A);
              gsl_matrix_complex_free(Ac);
            }
        }
    }

  return s;
}

/*
 * rank deficient matrices scaled to tiny, subnormal and huge elements: the
 * drivers scale A by a power of 2, so that U and V are orthonormal to
 * working precision (without the scaling, the bidiagonalization lost
 * orthogonality below about 1e-300 and the iteration failed for
 * subnormal elements)
 */
/*
 * gsl_linalg_complex_SV_solve(): for A of size M-by-N with the given rank
 * (full rank, wide, rank deficient), solve with the SVD after setting the
 * singular values below 1e-10 s_0 to zero, and check that x is a least
 * squares solution (A^H (b - A x) = 0) of minimum norm (no component in
 * the null space of A: V_i^H x = 0 for S_i = 0); for a consistent system
 * also A x = b
 */
static int
test_SVc_solve_eps(const size_t M, const size_t N, const size_t rank, gsl_rng * r)
{
  int s = 0;
  const size_t K = GSL_MIN(M, N);
  const double eps = 1.0e3 * GSL_DBL_EPSILON;
  gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * U = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * V = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * work = gsl_matrix_complex_alloc(4, 2 * GSL_MAX(M, N) + 4 * K);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector_complex * b = gsl_vector_complex_alloc(M);
  gsl_vector_complex * x = gsl_vector_complex_alloc(N);
  gsl_vector_complex * res = gsl_vector_complex_alloc(M);
  gsl_vector_complex * g = gsl_vector_complex_alloc(N);
  double anorm, bnorm, xnorm, e;
  size_t i;

  if (rank < K)
    {
      gsl_matrix_complex * B = gsl_matrix_complex_alloc(M, rank);
      gsl_matrix_complex * C = gsl_matrix_complex_alloc(rank, N);

      create_random_complex_matrix(B, r);
      create_random_complex_matrix(C, r);
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, B, C, GSL_COMPLEX_ZERO, A);

      gsl_matrix_complex_free(B);
      gsl_matrix_complex_free(C);
    }
  else
    create_random_complex_matrix(A, r);

  create_random_complex_vector(b, r);

  gsl_matrix_complex_memcpy(U, A);
  s += gsl_linalg_complex_SV_decomp(U, NULL, V, S, work);

  for (i = 0; i < N; ++i)
    {
      if (gsl_vector_get(S, i) <= 1.0e-10 * gsl_vector_get(S, 0))
        gsl_vector_set(S, i, 0.0);
    }

  s += gsl_linalg_complex_SV_solve(U, V, S, b, x);

  anorm = gsl_vector_get(S, 0);
  bnorm = gsl_blas_dznrm2(b);
  xnorm = gsl_blas_dznrm2(x);

  /* res = b - A x, g = A^H res */
  gsl_vector_complex_memcpy(res, b);
  gsl_blas_zgemv(CblasNoTrans, gsl_complex_rect(-1.0, 0.0), A, x, GSL_COMPLEX_ONE, res);
  gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_ONE, A, res, GSL_COMPLEX_ZERO, g);

  e = gsl_blas_dznrm2(g) / (anorm * (anorm * xnorm + bnorm));
  gsl_test(!(e < eps), "complex SV_solve M=%lu N=%lu rank=%lu: |A^H (b - A x)| = %g",
           (unsigned long) M, (unsigned long) N, (unsigned long) rank, e);
  s += !(e < eps);

  /* consistent system: full row rank */
  if (rank == M)
    {
      e = gsl_blas_dznrm2(res) / (anorm * xnorm + bnorm);
      gsl_test(!(e < eps), "complex SV_solve M=%lu N=%lu rank=%lu: |b - A x| = %g",
               (unsigned long) M, (unsigned long) N, (unsigned long) rank, e);
      s += !(e < eps);
    }

  /* minimum norm: no component along the null space of A */
  e = 0.0;
  for (i = 0; i < N; ++i)
    {
      if (gsl_vector_get(S, i) == 0.0)
        {
          gsl_vector_complex_const_view vi = gsl_matrix_complex_const_column(V, i);
          gsl_complex d;

          gsl_blas_zdotc(&vi.vector, x, &d);
          e = GSL_MAX(e, gsl_complex_abs(d));
        }
    }

  e /= (xnorm > 0.0) ? xnorm : 1.0;
  gsl_test(!(e < eps), "complex SV_solve M=%lu N=%lu rank=%lu: null space component %g",
           (unsigned long) M, (unsigned long) N, (unsigned long) rank, e);
  s += !(e < eps);

  gsl_matrix_complex_free(A);
  gsl_matrix_complex_free(U);
  gsl_matrix_complex_free(V);
  gsl_matrix_complex_free(work);
  gsl_vector_free(S);
  gsl_vector_complex_free(b);
  gsl_vector_complex_free(x);
  gsl_vector_complex_free(res);
  gsl_vector_complex_free(g);

  return s;
}

static int
test_SVc_solve(gsl_rng * r)
{
  int s = 0;

  /* full rank: square, tall (QR first for M >= 1.3 N, N >= 48), wide */
  s += test_SVc_solve_eps(1, 1, 1, r);
  s += test_SVc_solve_eps(7, 7, 7, r);
  s += test_SVc_solve_eps(20, 9, 9, r);
  s += test_SVc_solve_eps(90, 50, 50, r);
  s += test_SVc_solve_eps(1, 4, 1, r);
  s += test_SVc_solve_eps(6, 15, 6, r);

  /* rank deficient */
  s += test_SVc_solve_eps(12, 8, 5, r);
  s += test_SVc_solve_eps(8, 8, 3, r);
  s += test_SVc_solve_eps(5, 11, 2, r);

  /* errors */
  {
    gsl_matrix_complex * U = gsl_matrix_complex_alloc(4, 3);
    gsl_matrix_complex * V = gsl_matrix_complex_alloc(3, 3);
    gsl_matrix_complex * V2 = gsl_matrix_complex_alloc(3, 2);
    gsl_vector * S = gsl_vector_alloc(3);
    gsl_vector_complex * b = gsl_vector_complex_alloc(4);
    gsl_vector_complex * b3 = gsl_vector_complex_alloc(3);
    gsl_vector_complex * x = gsl_vector_complex_alloc(3);
    gsl_vector_complex * x2 = gsl_vector_complex_alloc(2);
    gsl_error_handler_t * old = gsl_set_error_handler_off();

    gsl_test_int(gsl_linalg_complex_SV_solve(U, V, S, b3, x), GSL_EBADLEN, "complex SV_solve b length");
    gsl_test_int(gsl_linalg_complex_SV_solve(U, V2, S, b, x), GSL_ENOTSQR, "complex SV_solve V not square");
    gsl_test_int(gsl_linalg_complex_SV_solve(U, V, S, b, x2), GSL_EBADLEN, "complex SV_solve x length");

    gsl_set_error_handler(old);

    gsl_matrix_complex_free(U);
    gsl_matrix_complex_free(V);
    gsl_matrix_complex_free(V2);
    gsl_vector_free(S);
    gsl_vector_complex_free(b);
    gsl_vector_complex_free(b3);
    gsl_vector_complex_free(x);
    gsl_vector_complex_free(x2);
  }

  return s;
}

static int
test_SV_rank_scaled(gsl_rng * r)
{
  int s = 0;
  const double scales[] = { 1.0e-305, 1.0e-310, 1.0e305 };
  const size_t M = 10, N = 8, rank = 5;
  gsl_matrix * B = gsl_matrix_alloc(M, rank);
  gsl_matrix * C = gsl_matrix_alloc(rank, N);
  gsl_matrix * A0 = gsl_matrix_alloc(M, N);
  gsl_matrix * A = gsl_matrix_alloc(M, N);
  gsl_matrix * V = gsl_matrix_alloc(N, N);
  gsl_matrix * W = gsl_matrix_alloc(N, N);
  gsl_matrix * work = gsl_matrix_alloc(3, 2 * M + 4 * N);
  gsl_matrix_complex * Ac = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * Vc = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * Wc = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * workc = gsl_matrix_complex_alloc(3, 2 * M + 4 * N);
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector * S0 = gsl_vector_alloc(N);
  size_t k, i, j;

  create_random_matrix(B, r);
  create_random_matrix(C, r);
  gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, 1.0, B, C, 0.0, A0);

  gsl_matrix_memcpy(A, A0);
  s += gsl_linalg_SV_decomp2(A, NULL, V, S0, work);

  for (k = 0; k < sizeof(scales) / sizeof(scales[0]); ++k)
    {
      /* the subnormal case has about 9 significant digits */
      const double eps = (scales[k] < GSL_DBL_MIN) ? 1.0e-8 : 1.0e3 * GSL_DBL_EPSILON;
      double eu = 0.0, ev = 0.0, euc = 0.0, evc = 0.0;
      int status;

      gsl_matrix_memcpy(A, A0);
      gsl_matrix_scale(A, scales[k]);

      for (i = 0; i < M; ++i)
        for (j = 0; j < N; ++j)
          gsl_matrix_complex_set(Ac, i, j, gsl_complex_polar(gsl_matrix_get(A, i, j), 0.1 * (i + 3.0 * j)));

      /* real: U^T U = I on the range (the first rank columns), V^T V = I, S = scale * S0 */
      status = gsl_linalg_SV_decomp2(A, NULL, V, S, work);
      gsl_test(status, "SV_decomp2 rank deficient scale %g: status", scales[k]);
      s += status;

      {
        gsl_matrix_view U1 = gsl_matrix_submatrix(A, 0, 0, M, rank);
        gsl_matrix_view W1 = gsl_matrix_submatrix(W, 0, 0, rank, rank);

        gsl_blas_dgemm(CblasTrans, CblasNoTrans, 1.0, &U1.matrix, &U1.matrix, 0.0, &W1.matrix);
        for (i = 0; i < rank; ++i)
          for (j = 0; j < rank; ++j)
            eu = GSL_MAX(eu, fabs(gsl_matrix_get(W, i, j) - (i == j)));

        gsl_blas_dgemm(CblasTrans, CblasNoTrans, 1.0, V, V, 0.0, W);
        for (i = 0; i < N; ++i)
          for (j = 0; j < N; ++j)
            ev = GSL_MAX(ev, fabs(gsl_matrix_get(W, i, j) - (i == j)));
      }

      gsl_test(!(eu < eps && ev < eps), "SV_decomp2 rank deficient scale %g: |U^T U - I| = %g, |V^T V - I| = %g",
               scales[k], eu, ev);

      for (i = 0; i < rank; ++i)
        gsl_test_abs(gsl_vector_get(S, i) / scales[k], gsl_vector_get(S0, i), eps * gsl_vector_get(S0, 0),
                     "SV_decomp2 rank deficient scale %g: S(%lu)", scales[k], (unsigned long) i);

      /* complex */
      status = gsl_linalg_complex_SV_decomp(Ac, NULL, Vc, S, workc);
      gsl_test(status, "complex SV_decomp rank deficient scale %g: status", scales[k]);
      s += status;

      {
        gsl_matrix_complex_view U1 = gsl_matrix_complex_submatrix(Ac, 0, 0, M, rank);
        gsl_matrix_complex_view W1 = gsl_matrix_complex_submatrix(Wc, 0, 0, rank, rank);

        gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &U1.matrix, &U1.matrix, GSL_COMPLEX_ZERO, &W1.matrix);
        for (i = 0; i < rank; ++i)
          for (j = 0; j < rank; ++j)
            euc = GSL_MAX(euc, gsl_complex_abs(gsl_complex_sub_real(gsl_matrix_complex_get(Wc, i, j), (double) (i == j))));

        gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, Vc, Vc, GSL_COMPLEX_ZERO, Wc);
        for (i = 0; i < N; ++i)
          for (j = 0; j < N; ++j)
            evc = GSL_MAX(evc, gsl_complex_abs(gsl_complex_sub_real(gsl_matrix_complex_get(Wc, i, j), (double) (i == j))));
      }

      gsl_test(!(euc < eps && evc < eps), "complex SV_decomp rank deficient scale %g: |U^H U - I| = %g, |V^H V - I| = %g",
               scales[k], euc, evc);
    }

  gsl_matrix_free(B);
  gsl_matrix_free(C);
  gsl_matrix_free(A0);
  gsl_matrix_free(A);
  gsl_matrix_free(V);
  gsl_matrix_free(W);
  gsl_matrix_free(work);
  gsl_matrix_complex_free(Ac);
  gsl_matrix_complex_free(Vc);
  gsl_matrix_complex_free(Wc);
  gsl_matrix_complex_free(workc);
  gsl_vector_free(S);
  gsl_vector_free(S0);

  return s;
}

/*
 * tall matrices, M >= 1.3 N, N >= 48: gsl_linalg_SV_decomp(),
 * gsl_linalg_SV_decomp_mod() and gsl_linalg_SV_values() compute a QR
 * decomposition first; full rank and rank deficient
 */
static int
test_SV_tall(gsl_rng * r)
{
  int s = 0;
  const size_t Ms[] = { 64, 100, 300, 200, 300 };
  const size_t Ns[] = { 48, 48, 60, 150, 60 };
  const size_t ranks[] = { 48, 48, 60, 150, 30 };
  size_t k, j;
  int method;

  for (k = 0; k < sizeof(Ms) / sizeof(Ms[0]); ++k)
    {
      const size_t M = Ms[k], N = Ns[k];
      const double eps = 1.0e3 * M * GSL_DBL_EPSILON;
      gsl_matrix * A = gsl_matrix_alloc(M, N);
      gsl_matrix * B = gsl_matrix_alloc(M, 3);
      gsl_matrix * U = gsl_matrix_alloc(M, N);
      gsl_matrix * V = gsl_matrix_alloc(N, N);
      gsl_matrix * X = gsl_matrix_alloc(N, N);
      gsl_matrix * US = gsl_matrix_alloc(M, N);
      gsl_matrix * A1 = gsl_matrix_alloc(M, N);
      gsl_vector * S = gsl_vector_alloc(N);
      gsl_vector * work = gsl_vector_alloc(N);
      char desc[64];

      if (ranks[k] < N)
        create_rank_matrix(ranks[k], A, r);
      else
        create_random_matrix(A, r);

      create_random_matrix(B, r);

      sprintf(desc, "SV_values tall rank %lu", (unsigned long) ranks[k]);
      s += test_SV_values_eps(A, B, 8, eps, desc);

      for (method = 0; method < 3; ++method)
        {
          const char * names[] = { "SV_decomp", "SV_decomp_mod", "SV_decomp2 with X" };

          sprintf(desc, "%s tall rank %lu", names[method], (unsigned long) ranks[k]);

          gsl_matrix_memcpy(U, A);
          if (method == 0)
            s += gsl_linalg_SV_decomp(U, V, S, work);
          else if (method == 1)
            s += gsl_linalg_SV_decomp_mod(U, X, V, S, work);
          else
            {
              gsl_matrix * w2 = gsl_matrix_alloc(7, 2 * M + 4 * N);
              s += gsl_linalg_SV_decomp2(U, X, V, S, w2);
              gsl_matrix_free(w2);
            }

          /* A = U S V^T, U and V orthonormal */
          gsl_matrix_memcpy(US, U);
          for (j = 0; j < N; ++j)
            {
              gsl_vector_view c = gsl_matrix_column(US, j);
              gsl_vector_scale(&c.vector, gsl_vector_get(S, j));
            }

          gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, US, V, 0.0, A1);
          s += test_matrix_normwise(A1, A, eps, desc, " U S V^T");
          s += test_orthonormal(U, eps, desc);
          s += test_orthonormal(V, eps, desc);

          for (j = 1; j < N; ++j)
            gsl_test(gsl_vector_get(S, j) > gsl_vector_get(S, j - 1) || gsl_vector_get(S, j) < 0.0,
                     "%s (%lu,%lu) S(%lu) ordered", desc, (unsigned long) M, (unsigned long) N, (unsigned long) j);
        }

      gsl_matrix_free(A);
      gsl_matrix_free(B);
      gsl_matrix_free(U);
      gsl_matrix_free(V);
      gsl_matrix_free(X);
      gsl_matrix_free(US);
      gsl_matrix_free(A1);
      gsl_vector_free(S);
      gsl_vector_free(work);
    }

  return s;
}

/*
 * gsl_linalg_SV_values() and gsl_linalg_complex_SV_values() for matrices
 * large enough for the two-stage bidiagonalization, with a known SVD:
 *
 *   A = H1a H1b H1c D H2a H2b H2c,
 *
 * D = diag(s) (M-by-N) and the H Householder reflectors (Hermitian and
 * unitary), so that U^H B = H1c H1b H1a B and V^H C = H2a H2b H2c C. The
 * rows of U^H B and V^H C are determined up to a common sign (phase) per
 * singular value; for zero singular values only S is checked, and for the
 * rows of zero singular values and the rows N to M-1 of U^H B (the
 * components orthogonal to the range of A) their column norms
 */

/* X := H X (left) or X H (right) for H = I - 2 u u^H / (u^H u) */
static void
test_reflect_complex(gsl_matrix_complex * X, const gsl_vector_complex * u, const int right)
{
  const size_t n = right ? X->size1 : X->size2;
  gsl_vector_complex * w = gsl_vector_complex_alloc(n);
  const double unorm = gsl_blas_dznrm2(u);
  const gsl_complex alpha = gsl_complex_rect(-2.0 / (unorm * unorm), 0.0);

  if (right)
    {
      /* w = X u, X -= (2/u^H u) w u^H */
      gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, X, u, GSL_COMPLEX_ZERO, w);
      gsl_blas_zgerc(alpha, w, u, X);
    }
  else
    {
      /* w = X^H u, X -= (2/u^H u) u w^H */
      gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_ONE, X, u, GSL_COMPLEX_ZERO, w);
      gsl_blas_zgerc(alpha, u, w, X);
    }

  gsl_vector_complex_free(w);
}

/* the real case is the complex one with real data */
static int
test_SV_values_known(const size_t M, const size_t N, const size_t nb, const size_t nzero, const int cplx,
                     gsl_rng * r)
{
  int s = 0;
  const size_t K = 3;
  const double eps = 1.0e3 * M * GSL_DBL_EPSILON;
  gsl_matrix_complex * A = gsl_matrix_complex_calloc(M, N);
  gsl_matrix_complex * B = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * C = gsl_matrix_complex_alloc(N, K);
  gsl_matrix_complex * UHB = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * VHC = gsl_matrix_complex_alloc(N, K);
  gsl_vector_complex * u1[3], * u2[3];
  gsl_vector * S = gsl_vector_alloc(N);
  gsl_vector * s0 = gsl_vector_alloc(N);
  char desc[64];
  size_t i, j, k;

  sprintf(desc, "%sSV_values known (%lu,%lu) nb=%lu", cplx ? "complex " : "", (unsigned long) M,
          (unsigned long) N, (unsigned long) nb);

  /* distinct singular values, the last nzero zero */
  for (i = 0; i < N; ++i)
    {
      const double si = (i + nzero < N) ? 1.0 + (N - i) / (double) N : 0.0;
      gsl_vector_set(s0, i, si);
      gsl_matrix_complex_set(A, i, i, gsl_complex_rect(si, 0.0));
    }

  for (k = 0; k < 3; ++k)
    {
      u1[k] = gsl_vector_complex_alloc(M);
      u2[k] = gsl_vector_complex_alloc(N);

      for (i = 0; i < M; ++i)
        gsl_vector_complex_set(u1[k], i, gsl_complex_rect(gsl_rng_uniform(r) - 0.5, cplx ? gsl_rng_uniform(r) - 0.5 : 0.0));
      for (i = 0; i < N; ++i)
        gsl_vector_complex_set(u2[k], i, gsl_complex_rect(gsl_rng_uniform(r) - 0.5, cplx ? gsl_rng_uniform(r) - 0.5 : 0.0));
    }

  for (i = 0; i < M; ++i)
    for (j = 0; j < K; ++j)
      gsl_matrix_complex_set(B, i, j, gsl_complex_rect(gsl_rng_uniform(r) - 0.5, cplx ? gsl_rng_uniform(r) - 0.5 : 0.0));
  for (i = 0; i < N; ++i)
    for (j = 0; j < K; ++j)
      gsl_matrix_complex_set(C, i, j, gsl_complex_rect(gsl_rng_uniform(r) - 0.5, cplx ? gsl_rng_uniform(r) - 0.5 : 0.0));

  /* A = H1a H1b H1c D H2a H2b H2c */
  for (k = 0; k < 3; ++k)
    test_reflect_complex(A, u2[k], 1);
  for (k = 3; k-- > 0; )
    test_reflect_complex(A, u1[k], 0);

  /* U^H B = H1c H1b H1a B, V^H C = H2a H2b H2c C */
  gsl_matrix_complex_memcpy(UHB, B);
  for (k = 0; k < 3; ++k)
    test_reflect_complex(UHB, u1[k], 0);
  gsl_matrix_complex_memcpy(VHC, C);
  for (k = 3; k-- > 0; )
    test_reflect_complex(VHC, u2[k], 0);

  if (cplx)
    {
      gsl_matrix_complex * work = gsl_matrix_complex_alloc(nb, M + 4 * N + 2 + K);
      s += gsl_linalg_complex_SV_values(A, B, C, S, work);
      gsl_matrix_complex_free(work);
    }
  else
    {
      /* real views of the real parts */
      gsl_matrix_view Ar = gsl_matrix_view_array_with_tda(A->data, M, N, 2 * A->tda);
      gsl_matrix_view Br = gsl_matrix_view_array_with_tda(B->data, M, K, 2 * B->tda);
      gsl_matrix_view Cr = gsl_matrix_view_array_with_tda(C->data, N, K, 2 * C->tda);
      gsl_matrix * Ad = gsl_matrix_alloc(M, N);
      gsl_matrix * Bd = gsl_matrix_alloc(M, K);
      gsl_matrix * Cd = gsl_matrix_alloc(N, K);
      gsl_matrix * work = gsl_matrix_alloc(nb, M + 4 * N + 2 + K);

      /* (the views above have stride 2 between columns; copy them) */
      for (i = 0; i < M; ++i)
        for (j = 0; j < N; ++j)
          gsl_matrix_set(Ad, i, j, GSL_REAL(gsl_matrix_complex_get(A, i, j)));
      for (i = 0; i < M; ++i)
        for (j = 0; j < K; ++j)
          gsl_matrix_set(Bd, i, j, GSL_REAL(gsl_matrix_complex_get(B, i, j)));
      for (i = 0; i < N; ++i)
        for (j = 0; j < K; ++j)
          gsl_matrix_set(Cd, i, j, GSL_REAL(gsl_matrix_complex_get(C, i, j)));

      (void) Ar; (void) Br; (void) Cr;

      s += gsl_linalg_SV_values(Ad, Bd, Cd, S, work);

      for (i = 0; i < M; ++i)
        for (j = 0; j < K; ++j)
          gsl_matrix_complex_set(B, i, j, gsl_complex_rect(gsl_matrix_get(Bd, i, j), 0.0));
      for (i = 0; i < N; ++i)
        for (j = 0; j < K; ++j)
          gsl_matrix_complex_set(C, i, j, gsl_complex_rect(gsl_matrix_get(Cd, i, j), 0.0));

      gsl_matrix_free(Ad);
      gsl_matrix_free(Bd);
      gsl_matrix_free(Cd);
      gsl_matrix_free(work);
    }

  for (i = 0; i < N; ++i)
    {
      const double si = gsl_vector_get(s0, i);

      gsl_test_abs(gsl_vector_get(S, i), si, eps * gsl_vector_get(s0, 0), "%s S[%lu]", desc, (unsigned long) i);

      if (si > 0.0)
        {
          /* phase of row i: the one which maps (U^H B)(i,0) onto the exact value */
          const gsl_complex b0 = gsl_matrix_complex_get(B, i, 0);
          const gsl_complex e0 = gsl_matrix_complex_get(UHB, i, 0);
          const gsl_complex ph = gsl_complex_div(e0, b0);
          const gsl_complex phase = gsl_complex_div_real(ph, gsl_complex_abs(ph));

          for (j = 0; j < K; ++j)
            {
              const gsl_complex db = gsl_complex_sub(gsl_complex_mul(phase, gsl_matrix_complex_get(B, i, j)),
                                                     gsl_matrix_complex_get(UHB, i, j));
              const gsl_complex dc = gsl_complex_sub(gsl_complex_mul(phase, gsl_matrix_complex_get(C, i, j)),
                                                     gsl_matrix_complex_get(VHC, i, j));

              gsl_test_abs(gsl_complex_abs(db), 0.0, 1.0e2 * eps, "%s (U^H B)(%lu,%lu)", desc, (unsigned long) i, (unsigned long) j);
              gsl_test_abs(gsl_complex_abs(dc), 0.0, 1.0e2 * eps, "%s (V^H C)(%lu,%lu)", desc, (unsigned long) i, (unsigned long) j);
            }
        }
    }

  /* rows N to M-1 of U^H B and the rows of zero singular values (the
     components of B orthogonal to the range of A): column norms */
  if (M > N || nzero > 0)
    {
      for (j = 0; j < K; ++j)
        {
          gsl_vector_complex_view b = gsl_matrix_complex_subcolumn(B, j, N - nzero, M - N + nzero);
          gsl_vector_complex_view e = gsl_matrix_complex_subcolumn(UHB, j, N - nzero, M - N + nzero);

          gsl_test_abs(gsl_blas_dznrm2(&b.vector), gsl_blas_dznrm2(&e.vector), 1.0e2 * eps,
                       "%s residual norm of column %lu", desc, (unsigned long) j);
        }
    }

  for (k = 0; k < 3; ++k)
    {
      gsl_vector_complex_free(u1[k]);
      gsl_vector_complex_free(u2[k]);
    }

  gsl_matrix_complex_free(A);
  gsl_matrix_complex_free(B);
  gsl_matrix_complex_free(C);
  gsl_matrix_complex_free(UHB);
  gsl_matrix_complex_free(VHC);
  gsl_vector_free(S);
  gsl_vector_free(s0);

  return s;
}

static int
test_SV_values_large(gsl_rng * r)
{
  int s = 0;

  /* real: two-stage for N >= 800 (one-stage below), and QR first for M >= 1.3 N */
  s += test_SV_values_known(800, 800, 32, 0, 0, r);
  s += test_SV_values_known(845, 805, 3, 0, 0, r);
  s += test_SV_values_known(820, 820, 7, 2, 0, r);
  s += test_SV_values_known(1200, 810, 16, 0, 0, r);

  /* complex: two-stage for N >= 1400 */
  s += test_SV_values_known(1400, 1400, 16, 0, 1, r);
  s += test_SV_values_known(700, 650, 5, 1, 1, r);

  return s;
}
