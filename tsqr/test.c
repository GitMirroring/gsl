/* tsqr/test.c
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

#include <config.h>
#include <stdlib.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_test.h>
#include <gsl/gsl_ieee_utils.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_tsqr.h>

static void
random_matrix (gsl_matrix * m, gsl_rng * r)
{
  size_t i, j;

  for (i = 0; i < m->size1; ++i)
    for (j = 0; j < m->size2; ++j)
      gsl_matrix_set (m, i, j, 2.0 * gsl_rng_uniform (r) - 1.0);
}

/* accumulate rows i0:i0+M-1 of AB into w in blocks of nb rows */
static int
accumulate_rows (const gsl_matrix * AB, const size_t i0, const size_t M, const size_t nb,
                 gsl_tsqr_workspace * w)
{
  int s = 0;
  size_t i;

  for (i = i0; i < i0 + M; i += nb)
    {
      const size_t m = GSL_MIN (nb, i0 + M - i);
      gsl_matrix_const_view src = gsl_matrix_const_submatrix (AB, i, 0, m, AB->size2);
      gsl_matrix * blk = gsl_matrix_alloc (m, AB->size2);

      gsl_matrix_memcpy (blk, &src.matrix);
      s += gsl_tsqr_accumulate (blk, w);
      gsl_matrix_free (blk);
    }

  return s;
}

/*
compare the factor of w with the direct QR decomposition of AB (M >= N+k),
up to the signs of its rows, and the solutions and residual norms with
those of the direct least squares solutions
*/
static int
check_factor (const gsl_matrix * AB, const size_t N, const size_t k, const gsl_tsqr_workspace * w,
              const double tol, const char * desc)
{
  int s = 0;
  const size_t M = AB->size1;
  const size_t pk = N + k;
  const gsl_matrix * Rt = gsl_tsqr_matrix_ptr (w);
  gsl_matrix * QR = gsl_matrix_alloc (M, pk);
  gsl_matrix * T = gsl_matrix_alloc (pk, pk);
  double scale = 0.0;
  size_t i, j;

  gsl_test (gsl_tsqr_nrows (w) != M, "%s nrows %lu", desc, (unsigned long) gsl_tsqr_nrows (w));

  gsl_matrix_memcpy (QR, AB);
  gsl_linalg_QR_decomp_r (QR, T);

  for (i = 0; i < pk; ++i)
    for (j = i; j < pk; ++j)
      scale = GSL_MAX (scale, fabs (gsl_matrix_get (QR, i, j)));

  for (i = 0; i < pk; ++i)
    {
      for (j = 0; j < pk; ++j)
        {
          const double rij = gsl_matrix_get (Rt, i, j);

          if (j < i)
            {
              gsl_test (rij != 0.0, "%s R~(%lu,%lu) = %g below the diagonal", desc, (unsigned long) i, (unsigned long) j, rij);
              s += (rij != 0.0);
            }
          else
            {
              const double ref = fabs (gsl_matrix_get (QR, i, j));
              int bad = !(fabs (fabs (rij) - ref) <= tol * scale);

              gsl_test (bad, "%s |R~(%lu,%lu)| %.12e vs QR %.12e", desc, (unsigned long) i, (unsigned long) j, fabs (rij), ref);
              s += bad;
            }
        }
    }

  /* least squares solutions and residual norms, against QR_lssolve_r */
  if (k > 0)
    {
      gsl_matrix_view A = gsl_matrix_submatrix ((gsl_matrix *) AB, 0, 0, M, N);
      gsl_matrix * QRA = gsl_matrix_alloc (M, N);
      gsl_matrix * TA = gsl_matrix_alloc (N, N);
      gsl_vector * xr = gsl_vector_alloc (M);
      gsl_vector * work = gsl_vector_alloc (N);
      gsl_vector * x = gsl_vector_alloc (N);

      gsl_matrix_memcpy (QRA, &A.matrix);
      gsl_linalg_QR_decomp_r (QRA, TA);

      for (j = 0; j < k; ++j)
        {
          gsl_vector_const_view b = gsl_matrix_const_column (AB, N + j);
          gsl_vector_view x0 = gsl_vector_subvector (xr, 0, N);
          gsl_vector_view z = gsl_vector_subvector (xr, N, M - N);
          double rnorm, rnorm0;
          double xnorm;
          size_t l;
          int status;

          gsl_linalg_QR_lssolve_r (QRA, TA, &b.vector, xr, work);
          rnorm0 = (M > N) ? gsl_blas_dnrm2 (&z.vector) : 0.0;

          status = gsl_tsqr_solve (j, x, &rnorm, w);
          gsl_test (status, "%s solve status rhs %lu", desc, (unsigned long) j);
          s += status;

          xnorm = gsl_blas_dnrm2 (&x0.vector);
          for (l = 0; l < N; ++l)
            {
              int bad = !(fabs (gsl_vector_get (x, l) - gsl_vector_get (&x0.vector, l)) <= tol * xnorm);
              gsl_test (bad, "%s x(%lu) rhs %lu: %.12e vs %.12e", desc, (unsigned long) l, (unsigned long) j,
                        gsl_vector_get (x, l), gsl_vector_get (&x0.vector, l));
              s += bad;
            }

          gsl_test_abs (rnorm, rnorm0, tol * scale, "%s rnorm rhs %lu", desc, (unsigned long) j);
          gsl_test_abs (gsl_tsqr_rnorm (j, w), rnorm0, tol * scale, "%s gsl_tsqr_rnorm rhs %lu", desc, (unsigned long) j);
        }

      gsl_matrix_free (QRA);
      gsl_matrix_free (TA);
      gsl_vector_free (xr);
      gsl_vector_free (work);
      gsl_vector_free (x);
    }

  gsl_matrix_free (QR);
  gsl_matrix_free (T);

  return s;
}

static int
test_tsqr (const size_t M, const size_t N, const size_t k, gsl_rng * r)
{
  int s = 0;
  const size_t blocks[] = { 1, 3, 50, 100000 };
  const double tol = 1.0e4 * M * GSL_DBL_EPSILON;
  gsl_matrix * AB = gsl_matrix_alloc (M, N + k);
  gsl_tsqr_workspace * w = gsl_tsqr_alloc (N, k);
  gsl_tsqr_workspace * w2 = gsl_tsqr_alloc (N, k);
  char desc[256];
  size_t b;

  random_matrix (AB, r);

  for (b = 0; b < sizeof (blocks) / sizeof (blocks[0]); ++b)
    {
      gsl_tsqr_reset (w);
      s += accumulate_rows (AB, 0, M, blocks[b], w);
      sprintf (desc, "tsqr M=%lu N=%lu k=%lu rows per block %lu", (unsigned long) M, (unsigned long) N, (unsigned long) k, (unsigned long) blocks[b]);
      s += check_factor (AB, N, k, w, tol, desc);
    }

  /* two workspaces, merged */
  {
    const size_t n1 = M / 3;

    gsl_tsqr_reset (w);
    s += accumulate_rows (AB, 0, n1, 7, w);
    s += accumulate_rows (AB, n1, M - n1, 11, w2);
    s += gsl_tsqr_merge (w, w2);
    sprintf (desc, "tsqr merge M=%lu N=%lu k=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) k);
    s += check_factor (AB, N, k, w, tol, desc);
    gsl_test (gsl_tsqr_nrows (w2) != 0, "%s: w2 reset", desc);
  }

  /* set: copy the factor into another workspace */
  {
    s += gsl_tsqr_set (gsl_tsqr_matrix_ptr (w), gsl_tsqr_nrows (w), w2);
    sprintf (desc, "tsqr set M=%lu N=%lu k=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) k);
    s += check_factor (AB, N, k, w2, tol, desc);
  }

  gsl_matrix_free (AB);
  gsl_tsqr_free (w);
  gsl_tsqr_free (w2);

  return s;
}

/* fewer rows than parameters: R is singular */
static void
test_tsqr_singular (gsl_rng * r)
{
  const size_t N = 10;
  gsl_matrix * AB = gsl_matrix_alloc (N - 3, N + 1);
  gsl_tsqr_workspace * w = gsl_tsqr_alloc (N, 1);
  gsl_vector * x = gsl_vector_alloc (N);
  gsl_error_handler_t * old = gsl_set_error_handler_off ();
  double rnorm;
  int status;

  random_matrix (AB, r);
  gsl_tsqr_accumulate (AB, w);

  status = gsl_tsqr_solve (0, x, &rnorm, w);
  gsl_test (status != GSL_ESING, "tsqr solve with fewer rows than parameters returns GSL_ESING");

  status = gsl_tsqr_solve (1, x, &rnorm, w);
  gsl_test (status != GSL_EINVAL, "tsqr solve with rhs index k returns GSL_EINVAL");

  gsl_set_error_handler (old);

  gsl_matrix_free (AB);
  gsl_tsqr_free (w);
  gsl_vector_free (x);
}

/* exact reciprocal 1-norm condition number of the upper triangle of R */
static double
exact_rcond (const gsl_matrix * R)
{
  const size_t N = R->size1;
  gsl_matrix * Ri = gsl_matrix_calloc (N, N);
  double nr = 0.0, ni = 0.0;
  size_t i, j;

  gsl_matrix_tricpy (CblasUpper, CblasNonUnit, Ri, R);
  gsl_linalg_tri_invert (CblasUpper, CblasNonUnit, Ri);

  for (j = 0; j < N; ++j)
    {
      double sr = 0.0, si = 0.0;

      for (i = 0; i <= j; ++i)
        {
          sr += fabs (gsl_matrix_get (R, i, j));
          si += fabs (gsl_matrix_get (Ri, i, j));
        }

      nr = GSL_MAX (nr, sr);
      ni = GSL_MAX (ni, si);
    }

  gsl_matrix_free (Ri);

  return 1.0 / (nr * ni);
}

/*
condition estimate: within a small factor of the exact value of R (graded
columns, condition numbers up to about 1e12), and 0 for too few rows or an
exactly singular R
*/
static void
test_tsqr_rcond (gsl_rng * r)
{
  const size_t N = 20, M = 60;
  const double grades[] = { 0.0, 4.0, 12.0 };
  gsl_matrix * AB = gsl_matrix_alloc (M, N + 1);
  gsl_tsqr_workspace * w = gsl_tsqr_alloc (N, 1);
  size_t g, j;

  for (g = 0; g < sizeof (grades) / sizeof (grades[0]); ++g)
    {
      double rcond, exact;

      random_matrix (AB, r);
      for (j = 0; j < N; ++j)
        {
          gsl_vector_view c = gsl_matrix_column (AB, j);
          gsl_vector_scale (&c.vector, pow (10.0, -grades[g] * (double) j / (double) (N - 1)));
        }

      gsl_tsqr_reset (w);
      accumulate_rows (AB, 0, M, 7, w);
      gsl_test (gsl_tsqr_rcond (&rcond, w), "tsqr rcond grade %g status", grades[g]);

      {
        gsl_matrix_const_view R = gsl_matrix_const_submatrix (gsl_tsqr_matrix_ptr (w), 0, 0, N, N);
        exact = exact_rcond (&R.matrix);
      }

      /* the estimate of ||R^{-1}|| is a lower bound */
      gsl_test (!(rcond >= exact * (1.0 - 1.0e-6) && rcond <= 10.0 * exact),
                "tsqr rcond grade %g: estimate %g, exact %g", grades[g], rcond, exact);
    }

  /* fewer than N rows */
  {
    double rcond = -1.0;
    gsl_matrix_view blk = gsl_matrix_submatrix (AB, 0, 0, N - 1, N + 1);

    random_matrix (AB, r);
    gsl_tsqr_reset (w);
    gsl_tsqr_accumulate (&blk.matrix, w);
    gsl_test (gsl_tsqr_rcond (&rcond, w), "tsqr rcond fewer rows status");
    gsl_test (rcond != 0.0, "tsqr rcond fewer rows: %g", rcond);
  }

  /* a zero column */
  {
    double rcond = -1.0;
    gsl_vector_view c;

    random_matrix (AB, r);
    c = gsl_matrix_column (AB, 3);
    gsl_vector_set_zero (&c.vector);
    gsl_tsqr_reset (w);
    accumulate_rows (AB, 0, M, 13, w);
    gsl_test (gsl_tsqr_rcond (&rcond, w), "tsqr rcond zero column status");
    gsl_test (rcond != 0.0, "tsqr rcond zero column: %g", rcond);
  }

  gsl_matrix_free (AB);
  gsl_tsqr_free (w);
}

/*
fewer accumulated rows than columns: the factor must be exactly zero below
its number of rows, and R^{H} R = [A B]^{H} [A B]; rows added one at a time,
in blocks crossing N+k, and by merging two short workspaces; a zero first
column moves the data to later rows
*/
static void
check_short (gsl_tsqr_workspace * w, const gsl_matrix * AB, const size_t nr, const char * desc)
{
  const size_t n = AB->size2;
  const gsl_matrix * R = gsl_tsqr_matrix_ptr (w);
  gsl_matrix_const_view A = gsl_matrix_const_submatrix (AB, 0, 0, nr, n);
  gsl_matrix * G1 = gsl_matrix_alloc (n, n);
  gsl_matrix * G2 = gsl_matrix_alloc (n, n);
  double e = 0.0, a = 0.0;
  int zero = 1;
  size_t i, j;

  for (i = nr; i < n; ++i)
    for (j = 0; j < n; ++j)
      if (gsl_matrix_get (R, i, j) != 0.0)
        zero = 0;

  gsl_test (!zero, "tsqr %s: rows below nrows=%lu are not exactly zero", desc, (unsigned long) nr);

  gsl_blas_dgemm (CblasTrans, CblasNoTrans, 1.0, R, R, 0.0, G1);
  gsl_blas_dgemm (CblasTrans, CblasNoTrans, 1.0, &A.matrix, &A.matrix, 0.0, G2);

  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j)
      a = GSL_MAX (a, fabs (gsl_matrix_get (G2, i, j)));

  gsl_matrix_sub (G1, G2);

  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j)
      e = GSL_MAX (e, fabs (gsl_matrix_get (G1, i, j)));

  gsl_test (!(e <= 1.0e-13 * a), "tsqr %s: nrows=%lu |R^H R - A^H A| = %g", desc, (unsigned long) nr, e / a);

  gsl_matrix_free (G1);
  gsl_matrix_free (G2);
}

static void
test_tsqr_short (gsl_rng * r)
{
  const size_t N = 9, k = 2, n = N + k;
  gsl_matrix * AB = gsl_matrix_alloc (n + 4, n);
  gsl_tsqr_workspace * w = gsl_tsqr_alloc (N, k);
  gsl_tsqr_workspace * w2 = gsl_tsqr_alloc (N, k);
  size_t nr, iz;

  for (iz = 0; iz < 2; ++iz)
    {
      const char * desc = iz ? "zero first column" : "random";

      random_matrix (AB, r);
      if (iz)
        {
          gsl_vector_view c0 = gsl_matrix_column (AB, 0);
          gsl_vector_set_zero (&c0.vector);
        }

      /* one row at a time, past N+k */
      gsl_tsqr_reset (w);
      for (nr = 1; nr <= n + 4; ++nr)
        {
          gsl_matrix * row = gsl_matrix_alloc (1, n);
          gsl_matrix_const_view src = gsl_matrix_const_submatrix (AB, nr - 1, 0, 1, n);

          gsl_matrix_memcpy (row, &src.matrix);
          gsl_tsqr_accumulate (row, w);
          gsl_matrix_free (row);

          check_short (w, AB, nr, desc);
        }

      /* blocks of 4 rows, crossing N+k */
      gsl_tsqr_reset (w);
      for (nr = 4; nr <= n + 4; nr += 4)
        {
          gsl_matrix * blk = gsl_matrix_alloc (4, n);
          gsl_matrix_const_view src = gsl_matrix_const_submatrix (AB, nr - 4, 0, 4, n);

          gsl_matrix_memcpy (blk, &src.matrix);
          gsl_tsqr_accumulate (blk, w);
          gsl_matrix_free (blk);

          check_short (w, AB, nr, desc);
        }

      /* merge of two short workspaces: 3 + 5 rows, then 8 + 6 rows */
      {
        gsl_matrix * b1 = gsl_matrix_alloc (3, n);
        gsl_matrix * b2 = gsl_matrix_alloc (5, n);
        gsl_matrix * b3 = gsl_matrix_alloc (6, n);
        gsl_matrix_const_view s1 = gsl_matrix_const_submatrix (AB, 0, 0, 3, n);
        gsl_matrix_const_view s2 = gsl_matrix_const_submatrix (AB, 3, 0, 5, n);
        gsl_matrix_const_view s3 = gsl_matrix_const_submatrix (AB, 8, 0, 6, n);

        gsl_matrix_memcpy (b1, &s1.matrix);
        gsl_matrix_memcpy (b2, &s2.matrix);
        gsl_matrix_memcpy (b3, &s3.matrix);

        gsl_tsqr_reset (w);
        gsl_tsqr_reset (w2);
        gsl_tsqr_accumulate (b1, w);
        gsl_tsqr_accumulate (b2, w2);
        gsl_tsqr_merge (w, w2);
        check_short (w, AB, 8, desc);

        gsl_tsqr_accumulate (b3, w2);
        gsl_tsqr_merge (w, w2);
        check_short (w, AB, 14, desc);

        gsl_matrix_free (b1);
        gsl_matrix_free (b2);
        gsl_matrix_free (b3);
      }
    }

  gsl_matrix_free (AB);
  gsl_tsqr_free (w);
  gsl_tsqr_free (w2);
}

#include "test_complex.c"

int
main (void)
{
  gsl_rng * r = gsl_rng_alloc (gsl_rng_default);
  const size_t ps[] = { 1, 2, 5, 13, 31, 33, 70 };
  const size_t ks[] = { 0, 1, 3 };
  size_t i, j;

  gsl_ieee_env_setup ();

  for (i = 0; i < sizeof (ps) / sizeof (ps[0]); ++i)
    {
      for (j = 0; j < sizeof (ks) / sizeof (ks[0]); ++j)
        {
          const size_t N = ps[i], k = ks[j];

          test_tsqr (N + k, N, k, r);           /* square factor */
          test_tsqr (3 * (N + k) + 7, N, k, r); /* tall */

          test_tsqr_complex (N + k, N, k, r);
          test_tsqr_complex (3 * (N + k) + 7, N, k, r);
        }
    }

  test_tsqr_singular (r);
  test_tsqr_complex_singular (r);
  test_tsqr_rcond (r);
  test_tsqr_complex_rcond (r);
  test_tsqr_short (r);
  test_tsqr_complex_short (r);

  gsl_rng_free (r);

  exit (gsl_test_summary ());
}
