/* tsqr/test_complex.c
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

/* tests of the complex routines, included by test.c */

static void
random_complex_matrix (gsl_matrix_complex * m, gsl_rng * r)
{
  size_t i, j;

  for (i = 0; i < m->size1; ++i)
    for (j = 0; j < m->size2; ++j)
      gsl_matrix_complex_set (m, i, j, gsl_complex_rect (2.0 * gsl_rng_uniform (r) - 1.0, 2.0 * gsl_rng_uniform (r) - 1.0));
}

/* accumulate rows i0:i0+M-1 of AB into w in blocks of nb rows */
static int
accumulate_complex_rows (const gsl_matrix_complex * AB, const size_t i0, const size_t M, const size_t nb,
                 gsl_tsqr_complex_workspace * w)
{
  int s = 0;
  size_t i;

  for (i = i0; i < i0 + M; i += nb)
    {
      const size_t m = GSL_MIN (nb, i0 + M - i);
      gsl_matrix_complex_const_view src = gsl_matrix_complex_const_submatrix (AB, i, 0, m, AB->size2);
      gsl_matrix_complex * blk = gsl_matrix_complex_alloc (m, AB->size2);

      gsl_matrix_complex_memcpy (blk, &src.matrix);
      s += gsl_tsqr_complex_accumulate (blk, w);
      gsl_matrix_complex_free (blk);
    }

  return s;
}

/*
compare the factor of w with the direct QR decomposition of AB (M >= N+k),
up to the signs of its rows, and the solutions and residual norms with
those of the direct least squares solutions
*/
static int
check_complex_factor (const gsl_matrix_complex * AB, const size_t N, const size_t k, const gsl_tsqr_complex_workspace * w,
              const double tol, const char * desc)
{
  int s = 0;
  const size_t M = AB->size1;
  const size_t pk = N + k;
  const gsl_matrix_complex * Rt = gsl_tsqr_complex_matrix_ptr (w);
  gsl_matrix_complex * QR = gsl_matrix_complex_alloc (M, pk);
  gsl_matrix_complex * T = gsl_matrix_complex_alloc (pk, pk);
  double scale = 0.0;
  size_t i, j;

  gsl_test (gsl_tsqr_complex_nrows (w) != M, "%s nrows %lu", desc, (unsigned long) gsl_tsqr_complex_nrows (w));

  gsl_matrix_complex_memcpy (QR, AB);
  gsl_linalg_complex_QR_decomp_r (QR, T);

  for (i = 0; i < pk; ++i)
    for (j = i; j < pk; ++j)
      scale = GSL_MAX (scale, gsl_complex_abs (gsl_matrix_complex_get (QR, i, j)));

  for (i = 0; i < pk; ++i)
    {
      for (j = 0; j < pk; ++j)
        {
          const gsl_complex zij = gsl_matrix_complex_get (Rt, i, j);
          const double rij = gsl_complex_abs (zij);

          if (j < i)
            {
              gsl_test (rij != 0.0, "%s R~(%lu,%lu) = %g below the diagonal", desc, (unsigned long) i, (unsigned long) j, rij);
              s += (rij != 0.0);
            }
          else
            {
              const double ref = gsl_complex_abs (gsl_matrix_complex_get (QR, i, j));
              int bad = !(fabs (rij - ref) <= tol * scale);

              gsl_test (bad, "%s |R~(%lu,%lu)| %.12e vs QR %.12e", desc, (unsigned long) i, (unsigned long) j, rij, ref);
              s += bad;
            }
        }
    }

  /* least squares solutions and residual norms, against QR_lssolve_r */
  if (k > 0)
    {
      gsl_matrix_complex_view A = gsl_matrix_complex_submatrix ((gsl_matrix_complex *) AB, 0, 0, M, N);
      gsl_matrix_complex * QRA = gsl_matrix_complex_alloc (M, N);
      gsl_matrix_complex * TA = gsl_matrix_complex_alloc (N, N);
      gsl_vector_complex * xr = gsl_vector_complex_alloc (M);
      gsl_vector_complex * work = gsl_vector_complex_alloc (N);
      gsl_vector_complex * x = gsl_vector_complex_alloc (N);

      gsl_matrix_complex_memcpy (QRA, &A.matrix);
      gsl_linalg_complex_QR_decomp_r (QRA, TA);

      for (j = 0; j < k; ++j)
        {
          gsl_vector_complex_const_view b = gsl_matrix_complex_const_column (AB, N + j);
          gsl_vector_complex_view x0 = gsl_vector_complex_subvector (xr, 0, N);
          gsl_vector_complex_view z = gsl_vector_complex_subvector (xr, N, M - N);
          double rnorm, rnorm0;
          double xnorm;
          size_t l;
          int status;

          gsl_linalg_complex_QR_lssolve_r (QRA, TA, &b.vector, xr, work);
          rnorm0 = (M > N) ? gsl_blas_dznrm2 (&z.vector) : 0.0;

          status = gsl_tsqr_complex_solve (j, x, &rnorm, w);
          gsl_test (status, "%s solve status rhs %lu", desc, (unsigned long) j);
          s += status;

          xnorm = gsl_blas_dznrm2 (&x0.vector);
          for (l = 0; l < N; ++l)
            {
              const gsl_complex xl = gsl_vector_complex_get (x, l);
              const gsl_complex x0l = gsl_vector_complex_get (&x0.vector, l);
              int bad = !(gsl_complex_abs (gsl_complex_sub (xl, x0l)) <= tol * xnorm);
              gsl_test (bad, "%s x(%lu) rhs %lu: (%.12e,%.12e) vs (%.12e,%.12e)", desc, (unsigned long) l, (unsigned long) j,
                        GSL_REAL (xl), GSL_IMAG (xl), GSL_REAL (x0l), GSL_IMAG (x0l));
              s += bad;
            }

          gsl_test_abs (rnorm, rnorm0, tol * scale, "%s rnorm rhs %lu", desc, (unsigned long) j);
          gsl_test_abs (gsl_tsqr_complex_rnorm (j, w), rnorm0, tol * scale, "%s gsl_tsqr_complex_rnorm rhs %lu", desc, (unsigned long) j);
        }

      gsl_matrix_complex_free (QRA);
      gsl_matrix_complex_free (TA);
      gsl_vector_complex_free (xr);
      gsl_vector_complex_free (work);
      gsl_vector_complex_free (x);
    }

  gsl_matrix_complex_free (QR);
  gsl_matrix_complex_free (T);

  return s;
}

static int
test_tsqr_complex (const size_t M, const size_t N, const size_t k, gsl_rng * r)
{
  int s = 0;
  const size_t blocks[] = { 1, 3, 50, 100000 };
  const double tol = 1.0e4 * M * GSL_DBL_EPSILON;
  gsl_matrix_complex * AB = gsl_matrix_complex_alloc (M, N + k);
  gsl_tsqr_complex_workspace * w = gsl_tsqr_complex_alloc (N, k);
  gsl_tsqr_complex_workspace * w2 = gsl_tsqr_complex_alloc (N, k);
  char desc[256];
  size_t b;

  random_complex_matrix (AB, r);

  for (b = 0; b < sizeof (blocks) / sizeof (blocks[0]); ++b)
    {
      gsl_tsqr_complex_reset (w);
      s += accumulate_complex_rows (AB, 0, M, blocks[b], w);
      sprintf (desc, "complex tsqr M=%lu N=%lu k=%lu rows per block %lu", (unsigned long) M, (unsigned long) N, (unsigned long) k, (unsigned long) blocks[b]);
      s += check_complex_factor (AB, N, k, w, tol, desc);
    }

  /* two workspaces, merged */
  {
    const size_t n1 = M / 3;

    gsl_tsqr_complex_reset (w);
    s += accumulate_complex_rows (AB, 0, n1, 7, w);
    s += accumulate_complex_rows (AB, n1, M - n1, 11, w2);
    s += gsl_tsqr_complex_merge (w, w2);
    sprintf (desc, "complex tsqr merge M=%lu N=%lu k=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) k);
    s += check_complex_factor (AB, N, k, w, tol, desc);
    gsl_test (gsl_tsqr_complex_nrows (w2) != 0, "%s: w2 reset", desc);
  }

  /* set: copy the factor into another workspace */
  {
    s += gsl_tsqr_complex_set (gsl_tsqr_complex_matrix_ptr (w), gsl_tsqr_complex_nrows (w), w2);
    sprintf (desc, "complex tsqr set M=%lu N=%lu k=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) k);
    s += check_complex_factor (AB, N, k, w2, tol, desc);
  }

  gsl_matrix_complex_free (AB);
  gsl_tsqr_complex_free (w);
  gsl_tsqr_complex_free (w2);

  return s;
}

/* fewer rows than parameters: R is singular */
static void
test_tsqr_complex_singular (gsl_rng * r)
{
  const size_t N = 10;
  gsl_matrix_complex * AB = gsl_matrix_complex_alloc (N - 3, N + 1);
  gsl_tsqr_complex_workspace * w = gsl_tsqr_complex_alloc (N, 1);
  gsl_vector_complex * x = gsl_vector_complex_alloc (N);
  gsl_error_handler_t * old = gsl_set_error_handler_off ();
  double rnorm;
  int status;

  random_complex_matrix (AB, r);
  gsl_tsqr_complex_accumulate (AB, w);

  status = gsl_tsqr_complex_solve (0, x, &rnorm, w);
  gsl_test (status != GSL_ESING, "complex tsqr solve with fewer rows than parameters returns GSL_ESING");

  status = gsl_tsqr_complex_solve (1, x, &rnorm, w);
  gsl_test (status != GSL_EINVAL, "complex tsqr solve with rhs index k returns GSL_EINVAL");

  gsl_set_error_handler (old);

  gsl_matrix_complex_free (AB);
  gsl_tsqr_complex_free (w);
  gsl_vector_complex_free (x);
}

/* exact reciprocal 1-norm condition number of the upper triangle of R */
static double
exact_complex_rcond (const gsl_matrix_complex * R)
{
  const size_t N = R->size1;
  gsl_matrix_complex * Ri = gsl_matrix_complex_calloc (N, N);
  double nr = 0.0, ni = 0.0;
  size_t i, j;

  gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, Ri, R);
  gsl_linalg_complex_tri_invert (CblasUpper, CblasNonUnit, Ri);

  for (j = 0; j < N; ++j)
    {
      double sr = 0.0, si = 0.0;

      for (i = 0; i <= j; ++i)
        {
          sr += gsl_complex_abs (gsl_matrix_complex_get (R, i, j));
          si += gsl_complex_abs (gsl_matrix_complex_get (Ri, i, j));
        }

      nr = GSL_MAX (nr, sr);
      ni = GSL_MAX (ni, si);
    }

  gsl_matrix_complex_free (Ri);

  return 1.0 / (nr * ni);
}

/*
complex condition estimate: within a small factor of the exact value (the
estimate of ||R^{-1}||_1 works on the real 2N-by-2N embedding, whose 1-norm
is within sqrt(2) of the complex one), and 0 for too few rows or an exactly
singular R
*/
static void
test_tsqr_complex_rcond (gsl_rng * r)
{
  const size_t N = 20, M = 60;
  const double grades[] = { 0.0, 4.0, 12.0 };
  gsl_matrix_complex * AB = gsl_matrix_complex_alloc (M, N + 1);
  gsl_tsqr_complex_workspace * w = gsl_tsqr_complex_alloc (N, 1);
  size_t g, j;

  for (g = 0; g < sizeof (grades) / sizeof (grades[0]); ++g)
    {
      double rcond, exact;

      random_complex_matrix (AB, r);
      for (j = 0; j < N; ++j)
        {
          gsl_vector_complex_view c = gsl_matrix_complex_column (AB, j);
          gsl_blas_zdscal (pow (10.0, -grades[g] * (double) j / (double) (N - 1)), &c.vector);
        }

      gsl_tsqr_complex_reset (w);
      accumulate_complex_rows (AB, 0, M, 7, w);
      gsl_test (gsl_tsqr_complex_rcond (&rcond, w), "complex tsqr rcond grade %g status", grades[g]);

      {
        gsl_matrix_complex_const_view R = gsl_matrix_complex_const_submatrix (gsl_tsqr_complex_matrix_ptr (w), 0, 0, N, N);
        exact = exact_complex_rcond (&R.matrix);
      }

      gsl_test (!(rcond >= exact / 2.0 && rcond <= 20.0 * exact),
                "complex tsqr rcond grade %g: estimate %g, exact %g", grades[g], rcond, exact);
    }

  /* fewer than N rows */
  {
    double rcond = -1.0;
    gsl_matrix_complex_view blk = gsl_matrix_complex_submatrix (AB, 0, 0, N - 1, N + 1);

    random_complex_matrix (AB, r);
    gsl_tsqr_complex_reset (w);
    gsl_tsqr_complex_accumulate (&blk.matrix, w);
    gsl_test (gsl_tsqr_complex_rcond (&rcond, w), "complex tsqr rcond fewer rows status");
    gsl_test (rcond != 0.0, "complex tsqr rcond fewer rows: %g", rcond);
  }

  /* a zero column */
  {
    double rcond = -1.0;
    gsl_vector_complex_view c;

    random_complex_matrix (AB, r);
    c = gsl_matrix_complex_column (AB, 3);
    gsl_vector_complex_set_zero (&c.vector);
    gsl_tsqr_complex_reset (w);
    accumulate_complex_rows (AB, 0, M, 13, w);
    gsl_test (gsl_tsqr_complex_rcond (&rcond, w), "complex tsqr rcond zero column status");
    gsl_test (rcond != 0.0, "complex tsqr rcond zero column: %g", rcond);
  }

  gsl_matrix_complex_free (AB);
  gsl_tsqr_complex_free (w);
}

/*
fewer accumulated rows than columns: the factor must be exactly zero below
its number of rows, and R^{H} R = [A B]^{H} [A B]; rows added one at a time,
in blocks crossing N+k, and by merging two short workspaces; a zero first
column moves the data to later rows
*/
static void
check_complex_short (gsl_tsqr_complex_workspace * w, const gsl_matrix_complex * AB, const size_t nr, const char * desc)
{
  const size_t n = AB->size2;
  const gsl_matrix_complex * R = gsl_tsqr_complex_matrix_ptr (w);
  gsl_matrix_complex_const_view A = gsl_matrix_complex_const_submatrix (AB, 0, 0, nr, n);
  gsl_matrix_complex * G1 = gsl_matrix_complex_alloc (n, n);
  gsl_matrix_complex * G2 = gsl_matrix_complex_alloc (n, n);
  double e = 0.0, a = 0.0;
  int zero = 1;
  size_t i, j;

  for (i = nr; i < n; ++i)
    for (j = 0; j < n; ++j)
      if (GSL_REAL (gsl_matrix_complex_get (R, i, j)) != 0.0 || GSL_IMAG (gsl_matrix_complex_get (R, i, j)) != 0.0)
        zero = 0;

  gsl_test (!zero, "complex tsqr %s: rows below nrows=%lu are not exactly zero", desc, (unsigned long) nr);

  gsl_blas_zgemm (CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, R, R, GSL_COMPLEX_ZERO, G1);
  gsl_blas_zgemm (CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, &A.matrix, &A.matrix, GSL_COMPLEX_ZERO, G2);

  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j)
      a = GSL_MAX (a, gsl_complex_abs (gsl_matrix_complex_get (G2, i, j)));

  gsl_matrix_complex_sub (G1, G2);

  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j)
      e = GSL_MAX (e, gsl_complex_abs (gsl_matrix_complex_get (G1, i, j)));

  gsl_test (!(e <= 1.0e-13 * a), "complex tsqr %s: nrows=%lu |R^H R - A^H A| = %g", desc, (unsigned long) nr, e / a);

  gsl_matrix_complex_free (G1);
  gsl_matrix_complex_free (G2);
}

static void
test_tsqr_complex_short (gsl_rng * r)
{
  const size_t N = 9, k = 2, n = N + k;
  gsl_matrix_complex * AB = gsl_matrix_complex_alloc (n + 4, n);
  gsl_tsqr_complex_workspace * w = gsl_tsqr_complex_alloc (N, k);
  gsl_tsqr_complex_workspace * w2 = gsl_tsqr_complex_alloc (N, k);
  size_t nr, iz;

  for (iz = 0; iz < 2; ++iz)
    {
      const char * desc = iz ? "zero first column" : "random";

      random_complex_matrix (AB, r);
      if (iz)
        {
          gsl_vector_complex_view c0 = gsl_matrix_complex_column (AB, 0);
          gsl_vector_complex_set_zero (&c0.vector);
        }

      /* one row at a time, past N+k */
      gsl_tsqr_complex_reset (w);
      for (nr = 1; nr <= n + 4; ++nr)
        {
          gsl_matrix_complex * row = gsl_matrix_complex_alloc (1, n);
          gsl_matrix_complex_const_view src = gsl_matrix_complex_const_submatrix (AB, nr - 1, 0, 1, n);

          gsl_matrix_complex_memcpy (row, &src.matrix);
          gsl_tsqr_complex_accumulate (row, w);
          gsl_matrix_complex_free (row);

          check_complex_short (w, AB, nr, desc);
        }

      /* blocks of 4 rows, crossing N+k */
      gsl_tsqr_complex_reset (w);
      for (nr = 4; nr <= n + 4; nr += 4)
        {
          gsl_matrix_complex * blk = gsl_matrix_complex_alloc (4, n);
          gsl_matrix_complex_const_view src = gsl_matrix_complex_const_submatrix (AB, nr - 4, 0, 4, n);

          gsl_matrix_complex_memcpy (blk, &src.matrix);
          gsl_tsqr_complex_accumulate (blk, w);
          gsl_matrix_complex_free (blk);

          check_complex_short (w, AB, nr, desc);
        }

      /* merge of two short workspaces: 3 + 5 rows, then 8 + 6 rows */
      {
        gsl_matrix_complex * b1 = gsl_matrix_complex_alloc (3, n);
        gsl_matrix_complex * b2 = gsl_matrix_complex_alloc (5, n);
        gsl_matrix_complex * b3 = gsl_matrix_complex_alloc (6, n);
        gsl_matrix_complex_const_view s1 = gsl_matrix_complex_const_submatrix (AB, 0, 0, 3, n);
        gsl_matrix_complex_const_view s2 = gsl_matrix_complex_const_submatrix (AB, 3, 0, 5, n);
        gsl_matrix_complex_const_view s3 = gsl_matrix_complex_const_submatrix (AB, 8, 0, 6, n);

        gsl_matrix_complex_memcpy (b1, &s1.matrix);
        gsl_matrix_complex_memcpy (b2, &s2.matrix);
        gsl_matrix_complex_memcpy (b3, &s3.matrix);

        gsl_tsqr_complex_reset (w);
        gsl_tsqr_complex_reset (w2);
        gsl_tsqr_complex_accumulate (b1, w);
        gsl_tsqr_complex_accumulate (b2, w2);
        gsl_tsqr_complex_merge (w, w2);
        check_complex_short (w, AB, 8, desc);

        gsl_tsqr_complex_accumulate (b3, w2);
        gsl_tsqr_complex_merge (w, w2);
        check_complex_short (w, AB, 14, desc);

        gsl_matrix_complex_free (b1);
        gsl_matrix_complex_free (b2);
        gsl_matrix_complex_free (b3);
      }
    }

  gsl_matrix_complex_free (AB);
  gsl_tsqr_complex_free (w);
  gsl_tsqr_complex_free (w2);
}
