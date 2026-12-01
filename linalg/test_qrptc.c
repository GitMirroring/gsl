/* linalg/test_qrptc.c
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

/* tests of gsl_linalg_complex_QRPT_decomp_r() and its solvers */

/*
factor A with panels of nb columns and check Q R = A P, the real
diagonal of R, the pivoting property |R(k,k)| >= || R(k:min(j,K-1),j) ||
for j > k, and signum; return the factorization in QRPT, T, p
*/
static int
test_QRPTc_decomp_eps (const gsl_matrix_complex * A, gsl_matrix_complex * QRPT, gsl_matrix_complex * T,
                       gsl_permutation * p, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = GSL_MIN (M, N);
  const size_t nb = T->size1;
  gsl_matrix_complex_view QR = gsl_matrix_complex_submatrix (QRPT, 0, 0, M, K);
  gsl_matrix_complex * work = gsl_matrix_complex_alloc (nb + 3, N);
  gsl_matrix_complex * B = gsl_matrix_complex_calloc (M, N);
  gsl_matrix_complex * AP = gsl_matrix_complex_alloc (M, N);
  gsl_matrix_complex * wq = gsl_matrix_complex_alloc (K, N);
  int signum;
  char str[128];
  size_t i, j;

  sprintf (str, "%s (%lu,%lu) nb=%lu", desc, (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  gsl_matrix_complex_memcpy (QRPT, A);
  s += gsl_linalg_complex_QRPT_decomp_r (QRPT, T, p, &signum, work);

  gsl_test (signum != ((gsl_permutation_inversions (p) % 2) ? -1 : 1), "%s: signum", str);

  /* B = Q R */
  for (i = 0; i < K; ++i)
    for (j = i; j < N; ++j)
      gsl_matrix_complex_set (B, i, j, gsl_matrix_complex_get (QRPT, i, j));

  s += gsl_linalg_complex_QR_Qmat_r (&QR.matrix, T, B, wq);

  for (j = 0; j < N; ++j)
    {
      gsl_vector_complex_const_view a = gsl_matrix_complex_const_column (A, gsl_permutation_get (p, j));
      gsl_vector_complex_view c = gsl_matrix_complex_column (AP, j);
      gsl_vector_complex_memcpy (&c.vector, &a.vector);
    }

  s += test_matrix_normwise_complex (B, AP, eps, str, " Q R = A P");

  for (i = 0; i < K; ++i)
    {
      const gsl_complex zii = gsl_matrix_complex_get (QRPT, i, i);
      const double rii = gsl_complex_abs (zii);

      gsl_test_abs (GSL_IMAG (zii), 0.0, 0.0, "%s: R(%lu,%lu) real", str, (unsigned long) i, (unsigned long) i);

      for (j = i + 1; j < N; ++j)
        {
          gsl_vector_complex_const_view c = gsl_matrix_complex_const_subcolumn (QRPT, j, i, GSL_MIN (j + 1, K) - i);
          const double cnorm = gsl_blas_dznrm2 (&c.vector);
          int bad = !(rii >= (1.0 - 1.0e-6) * cnorm);

          gsl_test (bad, "%s: |R(%lu,%lu)| = %.12e >= || R(%lu:,%lu) || = %.12e", str, (unsigned long) i,
                    (unsigned long) i, rii, (unsigned long) i, (unsigned long) j, cnorm);
          s += bad;
        }
    }

  gsl_matrix_complex_free (work);
  gsl_matrix_complex_free (B);
  gsl_matrix_complex_free (AP);
  gsl_matrix_complex_free (wq);

  return s;
}

static int
test_QRPTc_decomp (gsl_rng * r)
{
  int s = 0;
  const size_t sizes[] = { 1, 2, 3, 5, 8, 13, 33, 50 };
  const size_t ns = sizeof (sizes) / sizeof (sizes[0]);
  size_t im, in, i, j;

  for (im = 0; im < ns; ++im)
    {
      for (in = 0; in < ns; ++in)
        {
          const size_t M = sizes[im];
          const size_t N = sizes[in];
          const size_t K = GSL_MIN (M, N);
          const size_t nbs[] = { 1, 3, 32, K };
          const double eps = 1.0e3 * GSL_MAX (M, N) * GSL_DBL_EPSILON;
          gsl_matrix_complex * A = gsl_matrix_complex_alloc (M, N);
          gsl_matrix_complex * QRPT = gsl_matrix_complex_alloc (M, N);
          gsl_permutation * p = gsl_permutation_alloc (N);

          create_random_complex_matrix (A, r);

          for (i = 0; i < 4; ++i)
            {
              if (nbs[i] <= K)
                {
                  gsl_matrix_complex * T = gsl_matrix_complex_alloc (nbs[i], K);
                  s += test_QRPTc_decomp_eps (A, QRPT, T, p, eps, "complex QRPT_decomp random");
                  gsl_matrix_complex_free (T);
                }
            }

          /* rank K/2: A = B C, columns graded from 1 to 1e-4 */
          if (K >= 4)
            {
              const size_t rank = K / 2;
              gsl_matrix_complex * B = gsl_matrix_complex_alloc (M, rank);
              gsl_matrix_complex * C = gsl_matrix_complex_alloc (rank, N);
              gsl_matrix_complex * T = gsl_matrix_complex_alloc (3, K);
              size_t rank_est;

              create_random_complex_matrix (B, r);
              create_random_complex_matrix (C, r);
              gsl_blas_zgemm (CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, B, C, GSL_COMPLEX_ZERO, A);

              for (j = 0; j < N; ++j)
                {
                  gsl_vector_complex_view c = gsl_matrix_complex_column (A, j);
                  gsl_blas_zdscal (pow (10.0, -4.0 * j / N), &c.vector);
                }

              s += test_QRPTc_decomp_eps (A, QRPT, T, p, eps, "complex QRPT_decomp rank deficient");

              rank_est = gsl_linalg_complex_QRPT_rank (QRPT, -1.0);
              gsl_test (rank_est != rank, "complex QRPT_decomp rank deficient (%lu,%lu): rank %lu, expected %lu",
                        (unsigned long) M, (unsigned long) N, (unsigned long) rank_est, (unsigned long) rank);

              gsl_matrix_complex_free (B);
              gsl_matrix_complex_free (C);
              gsl_matrix_complex_free (T);
            }

          gsl_matrix_complex_free (A);
          gsl_matrix_complex_free (QRPT);
          gsl_permutation_free (p);
        }
    }

  /* graded upper triangular matrix, as in test_QRPT_decomp_r_graded() */
  {
    const size_t N = 100;
    gsl_matrix_complex * A = gsl_matrix_complex_calloc (N, N);
    gsl_matrix_complex * QRPT = gsl_matrix_complex_alloc (N, N);
    gsl_matrix_complex * T = gsl_matrix_complex_alloc (32, N);
    gsl_permutation * p = gsl_permutation_alloc (N);

    for (i = 0; i < N; ++i)
      {
        const double di = pow (10.0, -16.0 * i / N);

        for (j = i; j < N; ++j)
          {
            gsl_complex z = (j == i) ? gsl_complex_rect (di, 0.0) :
              gsl_complex_polar (di * (0.3 + 0.01 * gsl_rng_uniform (r)), M_PI + 0.1 * gsl_rng_uniform (r));
            gsl_matrix_complex_set (A, i, j, z);
          }
      }

    s += test_QRPTc_decomp_eps (A, QRPT, T, p, 1.0e3 * N * GSL_DBL_EPSILON, "complex QRPT_decomp graded");

    gsl_matrix_complex_free (A);
    gsl_matrix_complex_free (QRPT);
    gsl_matrix_complex_free (T);
    gsl_permutation_free (p);
  }

  return s;
}

/*
gsl_linalg_complex_QRPT_solve_r(), _lssolve(), _lssolve2() and _rcond():
the solution of a square system reproduces b; the least squares residual
is b - A x and orthogonal to the range of A; the solution with rank r
equals the full rank least squares solution of the first r pivoted
columns; rcond against the explicit inverse of R
*/
static int
test_QRPTc_solve (gsl_rng * r)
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
      gsl_matrix_complex * A = gsl_matrix_complex_alloc (M, N);
      gsl_matrix_complex * QRPT = gsl_matrix_complex_alloc (M, N);
      gsl_matrix_complex * T = gsl_matrix_complex_alloc (nb, N);
      gsl_permutation * p = gsl_permutation_alloc (N);
      gsl_vector_complex * b = gsl_vector_complex_alloc (M);
      gsl_vector_complex * x = gsl_vector_complex_alloc (N);
      gsl_vector_complex * y = gsl_vector_complex_alloc (N);
      gsl_vector_complex * res = gsl_vector_complex_alloc (M);
      gsl_vector_complex * res2 = gsl_vector_complex_alloc (M);
      gsl_vector_complex * wv = gsl_vector_complex_alloc (N);
      gsl_vector * wr = gsl_vector_alloc (6 * N);
      double rcond;
      size_t j, rank;

      create_random_complex_matrix (A, r);
      create_random_complex_vector (b, r);

      s += test_QRPTc_decomp_eps (A, QRPT, T, p, eps, "complex QRPT_decomp solve");

      if (M == N)
        {
          /* A x = b */
          s += gsl_linalg_complex_QRPT_solve_r (QRPT, T, p, b, x);
          gsl_vector_complex_memcpy (res, b);
          gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_NEGONE, A, x, GSL_COMPLEX_ONE, res);
          gsl_test (gsl_blas_dznrm2 (res) > eps * gsl_blas_dznrm2 (x) * N,
                    "complex QRPT_solve (%lu,%lu) || b - A x || = %e", (unsigned long) M, (unsigned long) N,
                    gsl_blas_dznrm2 (res));
        }

      /* full rank least squares */
      s += gsl_linalg_complex_QRPT_lssolve_r (QRPT, T, p, b, x, res, wv);

      gsl_vector_complex_memcpy (res2, b);
      gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_NEGONE, A, x, GSL_COMPLEX_ONE, res2);
      for (j = 0; j < M; ++j)
        {
          gsl_complex d = gsl_complex_sub (gsl_vector_complex_get (res, j), gsl_vector_complex_get (res2, j));
          gsl_test_abs (gsl_complex_abs (d), 0.0, eps * gsl_blas_dznrm2 (b),
                        "complex QRPT_lssolve (%lu,%lu) residual(%lu)", (unsigned long) M, (unsigned long) N,
                        (unsigned long) j);
        }

      gsl_blas_zgemv (CblasConjTrans, GSL_COMPLEX_ONE, A, res, GSL_COMPLEX_ZERO, y);
      gsl_test (gsl_blas_dznrm2 (y) > eps * gsl_blas_dznrm2 (b) * N, "complex QRPT_lssolve (%lu,%lu) A^H residual = %e",
                (unsigned long) M, (unsigned long) N, gsl_blas_dznrm2 (y));

      /* rank r: least squares solution with the first r pivoted columns, zero elsewhere */
      for (rank = 1; rank <= N; rank += GSL_MAX (1, N / 3))
        {
          gsl_matrix_complex * Ar = gsl_matrix_complex_alloc (M, rank);
          gsl_matrix_complex * Tr = gsl_matrix_complex_alloc (rank, rank);
          gsl_vector_complex * xr = gsl_vector_complex_alloc (M);
          gsl_vector_complex * wr2 = gsl_vector_complex_alloc (rank);
          double xnorm;

          s += gsl_linalg_complex_QRPT_lssolve2_r (QRPT, T, p, b, rank, x, res, wv);

          for (j = 0; j < rank; ++j)
            {
              gsl_vector_complex_const_view a = gsl_matrix_complex_const_column (A, gsl_permutation_get (p, j));
              gsl_vector_complex_view c = gsl_matrix_complex_column (Ar, j);
              gsl_vector_complex_memcpy (&c.vector, &a.vector);
            }

          gsl_linalg_complex_QR_decomp_r (Ar, Tr);
          gsl_linalg_complex_QR_lssolve_r (Ar, Tr, b, xr, wr2);

          gsl_vector_complex_set_zero (y);
          for (j = 0; j < rank; ++j)
            gsl_vector_complex_set (y, gsl_permutation_get (p, j), gsl_vector_complex_get (xr, j));

          xnorm = gsl_blas_dznrm2 (y);
          for (j = 0; j < N; ++j)
            {
              gsl_complex d = gsl_complex_sub (gsl_vector_complex_get (x, j), gsl_vector_complex_get (y, j));
              gsl_test_abs (gsl_complex_abs (d), 0.0, eps * xnorm, "complex QRPT_lssolve2 (%lu,%lu) rank %lu x(%lu)",
                            (unsigned long) M, (unsigned long) N, (unsigned long) rank, (unsigned long) j);
            }

          gsl_matrix_complex_free (Ar);
          gsl_matrix_complex_free (Tr);
          gsl_vector_complex_free (xr);
          gsl_vector_complex_free (wr2);
        }

      /* rcond of R against the explicit inverse, within a factor of 3 */
      if (M >= N)
        {
          gsl_matrix_complex * Rinv = gsl_matrix_complex_calloc (N, N);
          double norm = 0.0, norminv = 0.0, rcond_exact;
          size_t l;

          gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (QRPT, 0, 0, N, N);
          gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, Rinv, &R.matrix);
          gsl_linalg_complex_tri_invert (CblasUpper, CblasNonUnit, Rinv);

          for (j = 0; j < N; ++j)
            {
              double sum = 0.0, sumi = 0.0;

              for (l = 0; l <= j; ++l)
                {
                  sum += gsl_complex_abs (gsl_matrix_complex_get (QRPT, l, j));
                  sumi += gsl_complex_abs (gsl_matrix_complex_get (Rinv, l, j));
                }

              norm = GSL_MAX (norm, sum);
              norminv = GSL_MAX (norminv, sumi);
            }

          rcond_exact = 1.0 / (norm * norminv);

          s += gsl_linalg_complex_QRPT_rcond (QRPT, &rcond, wr);
          gsl_test (!(rcond > rcond_exact / 3.0 && rcond < 3.0 * rcond_exact), "complex QRPT_rcond (%lu,%lu): %e, exact %e",
                    (unsigned long) M, (unsigned long) N, rcond, rcond_exact);

          gsl_matrix_complex_free (Rinv);
        }

      gsl_matrix_complex_free (A);
      gsl_matrix_complex_free (QRPT);
      gsl_matrix_complex_free (T);
      gsl_permutation_free (p);
      gsl_vector_complex_free (b);
      gsl_vector_complex_free (x);
      gsl_vector_complex_free (y);
      gsl_vector_complex_free (res);
      gsl_vector_complex_free (res2);
      gsl_vector_complex_free (wv);
      gsl_vector_free (wr);
    }

  return s;
}
