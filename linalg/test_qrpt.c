/* linalg/test_qrpt.c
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

/* tests of gsl_linalg_QRPT_decomp_r() and the solvers using its block reflector */

/*
check a factorization A P = Q R from gsl_linalg_QRPT_decomp_r():
Q R = A P, and the pivoting property |R(k,k)| >= || R(k:min(j,K-1),j) || for j > k
*/
static int
test_QRPT_check (const gsl_matrix * A, const gsl_matrix * QRPT, const gsl_matrix * T,
                 const gsl_permutation * p, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = GSL_MIN (M, N);
  gsl_matrix_const_view QR = gsl_matrix_const_submatrix (QRPT, 0, 0, M, K);
  gsl_matrix * B = gsl_matrix_calloc (M, N);
  gsl_matrix * AP = gsl_matrix_alloc (M, N);
  gsl_matrix * work = gsl_matrix_alloc (K, N);
  size_t i, j;

  /* B = Q R */
  for (i = 0; i < K; ++i)
    for (j = i; j < N; ++j)
      gsl_matrix_set (B, i, j, gsl_matrix_get (QRPT, i, j));

  s += gsl_linalg_QR_Qmat_r (&QR.matrix, T, B, work);

  for (j = 0; j < N; ++j)
    {
      gsl_vector_const_view a = gsl_matrix_const_column (A, gsl_permutation_get (p, j));
      gsl_vector_view c = gsl_matrix_column (AP, j);
      gsl_vector_memcpy (&c.vector, &a.vector);
    }

  s += test_matrix_normwise (B, AP, eps, desc, " Q R = A P");

  /* pivoting */
  for (i = 0; i < K; ++i)
    {
      const double rii = fabs (gsl_matrix_get (QRPT, i, i));

      for (j = i + 1; j < N; ++j)
        {
          gsl_vector_const_view c = gsl_matrix_const_subcolumn (QRPT, j, i, GSL_MIN (j + 1, K) - i);
          const double cnorm = gsl_blas_dnrm2 (&c.vector);
          int bad = !(rii >= (1.0 - 1.0e-6) * cnorm);

          gsl_test (bad, "%s: |R(%lu,%lu)| = %.12e >= || R(%lu:,%lu) || = %.12e", desc, (unsigned long) i, (unsigned long) i, rii, (unsigned long) i, (unsigned long) j, cnorm);
          s += bad;
        }
    }

  gsl_matrix_free (B);
  gsl_matrix_free (AP);
  gsl_matrix_free (work);

  return s;
}

/* factor A with panels of nb columns and check */
static int
test_QRPT_decomp_r_eps (const gsl_matrix * A, const size_t nb, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = GSL_MIN (M, N);
  gsl_matrix * QRPT = gsl_matrix_alloc (M, N);
  gsl_matrix * T = gsl_matrix_alloc (nb, K);
  gsl_matrix * work = gsl_matrix_alloc (nb + 3, N);
  gsl_permutation * p = gsl_permutation_alloc (N);
  gsl_permutation * p2 = gsl_permutation_alloc (N);
  gsl_vector * tau = gsl_vector_alloc (K);
  gsl_vector * norm = gsl_vector_alloc (N);
  gsl_matrix * QRPT2 = gsl_matrix_alloc (M, N);
  int signum, signum2;
  char str[128];
  size_t j;

  sprintf (str, "%s (%lu,%lu) nb=%lu", desc, (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  gsl_matrix_memcpy (QRPT, A);
  s += gsl_linalg_QRPT_decomp_r (QRPT, T, p, &signum, work);
  s += test_QRPT_check (A, QRPT, T, p, eps, str);

  gsl_test (signum != ((gsl_permutation_inversions (p) % 2) ? -1 : 1), "%s: signum", str);

  /* the wrapper: tau = diag(T) of its own factorization; same factorization when nb = MIN(32,K) */
  if (nb == GSL_MIN (32, K))
    {
      gsl_matrix_memcpy (QRPT2, A);
      s += gsl_linalg_QRPT_decomp (QRPT2, tau, p2, &signum2, norm);

      s += test_matrix_normwise (QRPT2, QRPT, 0.0, str, " QRPT_decomp");

      for (j = 0; j < K; ++j)
        gsl_test_abs (gsl_vector_get (tau, j), gsl_matrix_get (T, j % nb, j), 0.0, "%s: tau(%lu)", str, (unsigned long) j);

      for (j = 0; j < N; ++j)
        gsl_test (gsl_permutation_get (p, j) != gsl_permutation_get (p2, j), "%s: QRPT_decomp p(%lu)", str, (unsigned long) j);
    }

  gsl_matrix_free (QRPT);
  gsl_matrix_free (QRPT2);
  gsl_matrix_free (T);
  gsl_matrix_free (work);
  gsl_permutation_free (p);
  gsl_permutation_free (p2);
  gsl_vector_free (tau);
  gsl_vector_free (norm);

  return s;
}

/* random matrix of rank r: A = B C, B M-by-r, C r-by-N, columns scaled by 10^(-4 j / N) */
static void
create_graded_rank_matrix (gsl_matrix * A, const size_t r, gsl_rng * rng)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * B = gsl_matrix_alloc (M, r);
  gsl_matrix * C = gsl_matrix_alloc (r, N);
  size_t j;

  create_random_matrix (B, rng);
  create_random_matrix (C, rng);
  gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, 1.0, B, C, 0.0, A);

  for (j = 0; j < N; ++j)
    {
      gsl_vector_view c = gsl_matrix_column (A, j);
      gsl_blas_dscal (pow (10.0, -4.0 * j / N), &c.vector);
    }

  gsl_matrix_free (B);
  gsl_matrix_free (C);
}

static int
test_QRPT_decomp_r (gsl_rng * r)
{
  int s = 0;
  const size_t sizes[] = { 1, 2, 3, 5, 8, 13, 31, 33, 50, 70 };
  const size_t ns = sizeof (sizes) / sizeof (sizes[0]);
  size_t im, in;

  for (im = 0; im < ns; ++im)
    {
      for (in = 0; in < ns; ++in)
        {
          const size_t M = sizes[im];
          const size_t N = sizes[in];
          const size_t K = GSL_MIN (M, N);
          const size_t nbs[] = { 1, 3, 32, K };
          const double eps = 1.0e3 * GSL_MAX (M, N) * GSL_DBL_EPSILON;
          gsl_matrix * A = gsl_matrix_alloc (M, N);
          size_t i;

          create_random_matrix (A, r);

          for (i = 0; i < 4; ++i)
            {
              if (nbs[i] <= K)
                s += test_QRPT_decomp_r_eps (A, nbs[i], eps, "QRPT_decomp_r random");
            }

          /* rank deficient, rank K/2 */
          if (K >= 4)
            {
              const size_t rank = K / 2;
              const size_t nb = GSL_MIN (32, K);
              gsl_matrix * QRPT = gsl_matrix_alloc (M, N);
              gsl_matrix * T = gsl_matrix_alloc (nb, K);
              gsl_matrix * work = gsl_matrix_alloc (nb + 3, N);
              gsl_permutation * p = gsl_permutation_alloc (N);
              int signum;
              size_t rank_est;

              create_graded_rank_matrix (A, rank, r);

              s += test_QRPT_decomp_r_eps (A, 3, eps, "QRPT_decomp_r rank deficient");

              gsl_matrix_memcpy (QRPT, A);
              s += gsl_linalg_QRPT_decomp_r (QRPT, T, p, &signum, work);
              rank_est = gsl_linalg_QRPT_rank (QRPT, -1.0);
              gsl_test (rank_est != rank, "QRPT_decomp_r rank deficient (%lu,%lu): rank %lu, expected %lu",
                        (unsigned long) M, (unsigned long) N, (unsigned long) rank_est, (unsigned long) rank);

              gsl_matrix_free (QRPT);
              gsl_matrix_free (T);
              gsl_matrix_free (work);
              gsl_permutation_free (p);
            }

          gsl_matrix_free (A);
        }
    }

  return s;
}

/*
upper triangular matrix with rows graded from 1 to 1e-16 and strongly
coupled columns: the column norms decrease gradually by many orders of
magnitude, so that downdated norms lose all accuracy unless they are
recomputed in time (the pivoting fails with the criterion relative to the
previous norm instead of the last computed one)
*/
static int
test_QRPT_decomp_r_graded (gsl_rng * r)
{
  int s = 0;
  const size_t N = 100;
  gsl_matrix * A = gsl_matrix_calloc (N, N);
  size_t i, j;

  for (i = 0; i < N; ++i)
    {
      const double di = pow (10.0, -16.0 * i / N);

      for (j = i; j < N; ++j)
        gsl_matrix_set (A, i, j, di * ((j == i) ? 1.0 : -0.3 + 0.01 * gsl_rng_uniform (r)));
    }

  s += test_QRPT_decomp_r_eps (A, 1, 1.0e3 * N * GSL_DBL_EPSILON, "QRPT_decomp_r graded");
  s += test_QRPT_decomp_r_eps (A, 32, 1.0e3 * N * GSL_DBL_EPSILON, "QRPT_decomp_r graded");

  gsl_matrix_free (A);

  return s;
}

/*
gsl_linalg_QRPT_solve_r(), _lssolve_r() and _lssolve2_r() against the
routines using tau = diag(T), on the same factorization
*/
static int
test_QRPT_lssolve_r (gsl_rng * r)
{
  int s = 0;
  const size_t sizes[][2] = { { 1, 1 }, { 5, 5 }, { 40, 40 }, { 7, 3 }, { 50, 20 }, { 100, 70 } };
  size_t i;

  for (i = 0; i < sizeof (sizes) / sizeof (sizes[0]); ++i)
    {
      const size_t M = sizes[i][0];
      const size_t N = sizes[i][1];
      const size_t nb = GSL_MIN (3, N);
      const double eps = 1.0e4 * M * GSL_DBL_EPSILON;
      gsl_matrix * A = gsl_matrix_alloc (M, N);
      gsl_matrix * QRPT = gsl_matrix_alloc (M, N);
      gsl_matrix * T = gsl_matrix_alloc (nb, N);
      gsl_matrix * work = gsl_matrix_alloc (nb + 3, N);
      gsl_permutation * p = gsl_permutation_alloc (N);
      gsl_vector * tau = gsl_vector_alloc (N);
      gsl_vector * b = gsl_vector_alloc (M);
      gsl_vector * x = gsl_vector_alloc (N);
      gsl_vector * x2 = gsl_vector_alloc (N);
      gsl_vector * res = gsl_vector_alloc (M);
      gsl_vector * res2 = gsl_vector_alloc (M);
      gsl_vector * wv = gsl_vector_alloc (N);
      int signum;
      size_t j, rank;

      create_random_matrix (A, r);
      create_random_vector (b, r);

      gsl_matrix_memcpy (QRPT, A);
      s += gsl_linalg_QRPT_decomp_r (QRPT, T, p, &signum, work);

      for (j = 0; j < N; ++j)
        gsl_vector_set (tau, j, gsl_matrix_get (T, j % nb, j));

      if (M == N)
        {
          s += gsl_linalg_QRPT_solve_r (QRPT, T, p, b, x);
          s += gsl_linalg_QRPT_solve (QRPT, tau, p, b, x2);
          for (j = 0; j < N; ++j)
            gsl_test_rel (gsl_vector_get (x, j), gsl_vector_get (x2, j), eps,
                          "QRPT_solve_r (%lu,%lu) x(%lu)", (unsigned long) M, (unsigned long) N, (unsigned long) j);
        }

      for (rank = 1; rank <= N; rank += GSL_MAX (1, N / 3))
        {
          s += gsl_linalg_QRPT_lssolve2_r (QRPT, T, p, b, rank, x, res, wv);
          s += gsl_linalg_QRPT_lssolve2 (QRPT, tau, p, b, rank, x2, res2);

          for (j = 0; j < N; ++j)
            gsl_test_abs (gsl_vector_get (x, j), gsl_vector_get (x2, j), eps * gsl_blas_dnrm2 (x2),
                          "QRPT_lssolve2_r (%lu,%lu) rank %lu x(%lu)", (unsigned long) M, (unsigned long) N, (unsigned long) rank, (unsigned long) j);

          for (j = 0; j < M; ++j)
            gsl_test_abs (gsl_vector_get (res, j), gsl_vector_get (res2, j), eps * gsl_blas_dnrm2 (b),
                          "QRPT_lssolve2_r (%lu,%lu) rank %lu residual(%lu)", (unsigned long) M, (unsigned long) N, (unsigned long) rank, (unsigned long) j);
        }

      /* full rank: x minimizes || b - A x ||, so A^T residual = 0, and residual = b - A x */
      s += gsl_linalg_QRPT_lssolve_r (QRPT, T, p, b, x, res, wv);

      gsl_vector_memcpy (res2, b);
      gsl_blas_dgemv (CblasNoTrans, -1.0, A, x, 1.0, res2);
      for (j = 0; j < M; ++j)
        gsl_test_abs (gsl_vector_get (res, j), gsl_vector_get (res2, j), eps * gsl_blas_dnrm2 (b),
                      "QRPT_lssolve_r (%lu,%lu) residual(%lu)", (unsigned long) M, (unsigned long) N, (unsigned long) j);

      gsl_blas_dgemv (CblasTrans, 1.0, A, res, 0.0, x2);
      gsl_test (gsl_blas_dnrm2 (x2) > eps * gsl_blas_dnrm2 (b) * N, "QRPT_lssolve_r (%lu,%lu) A^T residual = %e",
                (unsigned long) M, (unsigned long) N, gsl_blas_dnrm2 (x2));

      gsl_matrix_free (A);
      gsl_matrix_free (QRPT);
      gsl_matrix_free (T);
      gsl_matrix_free (work);
      gsl_permutation_free (p);
      gsl_vector_free (tau);
      gsl_vector_free (b);
      gsl_vector_free (x);
      gsl_vector_free (x2);
      gsl_vector_free (res);
      gsl_vector_free (res2);
      gsl_vector_free (wv);
    }

  return s;
}
