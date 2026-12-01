/* linalg/test_lqc.c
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
 * recursive and blocked LQ decomposition of an M-by-N matrix, M <= N, with
 * panels of nb rows: A = [ L 0 ] Q with Q unitary; Q b, Q^H b, Q B,
 * Q^H B, C Q and C Q^H against products with the explicit Q; and the
 * minimum norm solution of A x = c
 */
static int
test_LQc_r_eps(const gsl_matrix_complex * A, const size_t nb, const double eps, gsl_rng * r)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = 3;
  gsl_matrix_complex * LQ = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_alloc(nb, M);
  gsl_matrix_complex * Q = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * L = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * I = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * QQH = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * A1 = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * B = gsl_matrix_complex_alloc(N, K);
  gsl_matrix_complex * B1 = gsl_matrix_complex_alloc(N, K);
  gsl_matrix_complex * B2 = gsl_matrix_complex_alloc(N, K);
  gsl_matrix_complex * C = gsl_matrix_complex_alloc(K, N);
  gsl_matrix_complex * C1 = gsl_matrix_complex_alloc(K, N);
  gsl_matrix_complex * C2 = gsl_matrix_complex_alloc(K, N);
  gsl_matrix_complex * workM = gsl_matrix_complex_alloc(M, K);
  gsl_vector_complex * b = gsl_vector_complex_alloc(N);
  gsl_vector_complex * b1 = gsl_vector_complex_alloc(N);
  gsl_vector_complex * b2 = gsl_vector_complex_alloc(N);
  gsl_vector_complex * c = gsl_vector_complex_alloc(M);
  gsl_vector_complex * c1 = gsl_vector_complex_alloc(M);
  gsl_vector_complex * work = gsl_vector_complex_alloc(M);
  gsl_matrix_complex_const_view Q1 = gsl_matrix_complex_const_submatrix(Q, 0, 0, M, N);
  char desc[128];

  sprintf(desc, "complex LQ_r (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  create_random_complex_matrix(B, r);
  create_random_complex_matrix(C, r);
  create_random_complex_vector(b, r);
  create_random_complex_vector(c, r);

  gsl_matrix_complex_memcpy(LQ, A);
  s += gsl_linalg_complex_LQ_decomp_r(LQ, T);
  s += gsl_linalg_complex_LQ_unpack_r(LQ, T, Q, L);

  /* Q Q^H = I */
  gsl_matrix_complex_set_identity(I);
  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, Q, Q, GSL_COMPLEX_ZERO, QQH);
  s += test_matrix_normwise_complex(QQH, I, eps, desc, " Q Q^H");

  /* [ L 0 ] Q = A */
  gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, L, &Q1.matrix, GSL_COMPLEX_ZERO, A1);
  s += test_matrix_normwise_complex(A1, A, eps, desc, " L Q");

  /* Q b */
  gsl_vector_complex_memcpy(b1, b);
  s += gsl_linalg_complex_LQ_Qvec_r(LQ, T, b1, work);
  gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, Q, b, GSL_COMPLEX_ZERO, b2);
  s += test_solution_normwise_complex(b1, b2, eps, desc, " Qvec_r");

  /* Q^H b */
  gsl_vector_complex_memcpy(b1, b);
  s += gsl_linalg_complex_LQ_QHvec_r(LQ, T, b1, work);
  gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_ONE, Q, b, GSL_COMPLEX_ZERO, b2);
  s += test_solution_normwise_complex(b1, b2, eps, desc, " QHvec_r");

  /* Q B */
  gsl_matrix_complex_memcpy(B1, B);
  s += gsl_linalg_complex_LQ_Qmat_r(LQ, T, B1, workM);
  gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, Q, B, GSL_COMPLEX_ZERO, B2);
  s += test_matrix_normwise_complex(B1, B2, eps, desc, " Qmat_r");

  /* Q^H B */
  gsl_matrix_complex_memcpy(B1, B);
  s += gsl_linalg_complex_LQ_QHmat_r(LQ, T, B1, workM);
  gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, Q, B, GSL_COMPLEX_ZERO, B2);
  s += test_matrix_normwise_complex(B1, B2, eps, desc, " QHmat_r");

  /* C Q */
  gsl_matrix_complex_memcpy(C1, C);
  s += gsl_linalg_complex_LQ_matQ_r(LQ, T, C1, workM);
  gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, C, Q, GSL_COMPLEX_ZERO, C2);
  s += test_matrix_normwise_complex(C1, C2, eps, desc, " matQ_r");

  /* C Q^H */
  gsl_matrix_complex_memcpy(C1, C);
  s += gsl_linalg_complex_LQ_matQH_r(LQ, T, C1, workM);
  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, C, Q, GSL_COMPLEX_ZERO, C2);
  s += test_matrix_normwise_complex(C1, C2, eps, desc, " matQH_r");

  /* minimum norm solution x of A x = c: A x = c, and Q x is zero in its last N - M elements */
  s += gsl_linalg_complex_LQ_lssolve_r(LQ, T, c, b1, work);
  gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, A, b1, GSL_COMPLEX_ZERO, c1);
  s += test_solution_normwise_complex(c1, c, 1.0e6 * eps, desc, " lssolve_r A x = c");

  if (N > M)
    {
      gsl_vector_complex_view t1 = gsl_vector_complex_subvector(b1, M, N - M);

      gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, Q, b1, GSL_COMPLEX_ZERO, b2);

      /* compare [ (Q x)(0:M) ; (Q x)(M:N) ] with [ (Q x)(0:M) ; 0 ], relative to its norm */
      gsl_vector_complex_memcpy(b1, b2);
      gsl_vector_complex_set_zero(&t1.vector);
      s += test_solution_normwise_complex(b2, b1, 1.0e6 * eps, desc, " lssolve_r minimum norm");
    }

  gsl_matrix_complex_free(LQ);
  gsl_matrix_complex_free(T);
  gsl_matrix_complex_free(Q);
  gsl_matrix_complex_free(L);
  gsl_matrix_complex_free(I);
  gsl_matrix_complex_free(QQH);
  gsl_matrix_complex_free(A1);
  gsl_matrix_complex_free(B);
  gsl_matrix_complex_free(B1);
  gsl_matrix_complex_free(B2);
  gsl_matrix_complex_free(C);
  gsl_matrix_complex_free(C1);
  gsl_matrix_complex_free(C2);
  gsl_matrix_complex_free(workM);
  gsl_vector_complex_free(b);
  gsl_vector_complex_free(b1);
  gsl_vector_complex_free(b2);
  gsl_vector_complex_free(c);
  gsl_vector_complex_free(c1);
  gsl_vector_complex_free(work);

  return s;
}

static int
test_LQc_r(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 5, 8 };
  size_t M, N, k;

  for (N = 1; N <= 30; ++N)
    {
      for (M = 1; M <= N; ++M)
        {
          const double eps = 1.0e3 * N * GSL_DBL_EPSILON;
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);

          create_random_complex_matrix(A, r);

          /* one block reflector of all M rows */
          s += test_LQc_r_eps(A, M, eps, r);

          /* panels of nb < M rows */
          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]); ++k)
            {
              if (nbs[k] < M)
                s += test_LQc_r_eps(A, nbs[k], eps, r);
            }

          gsl_matrix_complex_free(A);
        }
    }

  return s;
}

/*
 * gsl_linalg_complex_LQ_T(): Q^H B and C Q from (LQ, T2), with T2 computed
 * with panels of nb rows from the Householder vectors and scalars of a
 * decomposition of gsl_linalg_complex_LQ_decomp_r(), are those from (LQ, T)
 */
static int
test_LQc_T_eps(const gsl_matrix_complex * A, const size_t nb, const double eps, gsl_rng * r)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = 3;
  gsl_matrix_complex * LQ = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_calloc(M, M);
  gsl_matrix_complex * T2 = gsl_matrix_complex_calloc(nb, M);
  gsl_matrix_complex * B = gsl_matrix_complex_alloc(N, K);
  gsl_matrix_complex * B1 = gsl_matrix_complex_alloc(N, K);
  gsl_matrix_complex * B2 = gsl_matrix_complex_alloc(N, K);
  gsl_matrix_complex * C = gsl_matrix_complex_alloc(K, N);
  gsl_matrix_complex * C1 = gsl_matrix_complex_alloc(K, N);
  gsl_matrix_complex * C2 = gsl_matrix_complex_alloc(K, N);
  gsl_matrix_complex * work = gsl_matrix_complex_alloc(M, K);
  gsl_vector_complex_view tau = gsl_matrix_complex_diagonal(T);
  char desc[128];

  sprintf(desc, "complex LQ_T (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  create_random_complex_matrix(B, r);
  create_random_complex_matrix(C, r);

  gsl_matrix_complex_memcpy(LQ, A);
  s += gsl_linalg_complex_LQ_decomp_r(LQ, T);
  s += gsl_linalg_complex_LQ_T(LQ, &tau.vector, T2);

  gsl_matrix_complex_memcpy(B1, B);
  gsl_matrix_complex_memcpy(B2, B);
  s += gsl_linalg_complex_LQ_QHmat_r(LQ, T2, B1, work);
  s += gsl_linalg_complex_LQ_QHmat_r(LQ, T, B2, work);
  s += test_matrix_normwise_complex(B1, B2, eps, desc, " Q^H B");

  gsl_matrix_complex_memcpy(C1, C);
  gsl_matrix_complex_memcpy(C2, C);
  s += gsl_linalg_complex_LQ_matQ_r(LQ, T2, C1, work);
  s += gsl_linalg_complex_LQ_matQ_r(LQ, T, C2, work);
  s += test_matrix_normwise_complex(C1, C2, eps, desc, " C Q");

  gsl_matrix_complex_free(LQ);
  gsl_matrix_complex_free(T);
  gsl_matrix_complex_free(T2);
  gsl_matrix_complex_free(B);
  gsl_matrix_complex_free(B1);
  gsl_matrix_complex_free(B2);
  gsl_matrix_complex_free(C);
  gsl_matrix_complex_free(C1);
  gsl_matrix_complex_free(C2);
  gsl_matrix_complex_free(work);

  return s;
}

static int
test_LQc_T(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 5, 8 };
  size_t M, N, k;

  for (N = 1; N <= 20; ++N)
    {
      for (M = 1; M <= N; ++M)
        {
          const double eps = 1.0e3 * N * GSL_DBL_EPSILON;
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);

          create_random_complex_matrix(A, r);

          s += test_LQc_T_eps(A, M, eps, r);

          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]); ++k)
            {
              if (nbs[k] < M)
                s += test_LQc_T_eps(A, nbs[k], eps, r);
            }

          gsl_matrix_complex_free(A);
        }
    }

  return s;
}
