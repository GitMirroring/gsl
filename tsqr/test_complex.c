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
