/* multifit/test_linear.c
 * 
 * Copyright (C) 2007, 2013 Brian Gough, Patrick Alken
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

static void
test_random_vector(gsl_vector *v, const gsl_rng *r,
                   const double lower, const double upper)
{
  size_t i;
  size_t N = v->size;

  for (i = 0; i < N; ++i)
    {
      gsl_vector_set(v, i,
                     gsl_rng_uniform(r) * (upper - lower) + lower);
    }
}

static void
test_random_matrix(gsl_matrix *m, const gsl_rng *r,
                   const double lower, const double upper)
{
  size_t i, j;
  size_t M = m->size1;
  size_t N = m->size2;

  for (i = 0; i < M; ++i)
    {
      for (j = 0; j < N; ++j)
      {
        gsl_matrix_set(m, i, j,
                       gsl_rng_uniform(r) * (upper - lower) + lower);
      }
    }
}

static void
test_random_vector_noise(const gsl_rng *r, gsl_vector *y)
{
  size_t i;

  for (i = 0; i < y->size; ++i)
    {
      double *ptr = gsl_vector_ptr(y, i);
      *ptr += 1.0e-3 * gsl_rng_uniform(r);
    }
}

#include "test_longley.c"
#include "test_filip.c"
#include "test_pontius.c"
#include "test_estimator.c"
#include "test_reg.c"
#include "test_shaw.c"

/*
 * Exactly rank deficient design of bug #52322: two groups of indicator
 * columns (14 and 12 levels), each of which sums to the vector of ones, so
 * the 151-by-26 matrix has rank 25. Its zero singular value is computed as
 * a few times eps * s_0, and must be discarded by the default tolerance of
 * gsl_multifit_linear and gsl_multifit_wlinear: the solutions must agree with
 * the minimum norm solution of rank 25.
 */
static void
test_rank_deficient(void)
{
  /* cells (a,b) missing from the full 14-by-12 design */
  const size_t missing[][2] = { {1, 3}, {3, 10}, {9, 3}, {9, 5}, {9, 8}, {9, 10},
                                {10, 3}, {10, 6}, {10, 7}, {10, 8}, {10, 10},
                                {10, 11}, {12, 10}, {13, 0}, {13, 6}, {13, 8},
                                {13, 9} };
  const size_t nmissing = sizeof (missing) / sizeof (missing[0]);
  const size_t na = 14, nb = 12;
  const size_t n = na * nb - nmissing, p = na + nb;
  gsl_matrix *X = gsl_matrix_calloc (n, p);
  gsl_vector *y = gsl_vector_alloc (n);
  gsl_vector *w = gsl_vector_alloc (n);
  gsl_vector *c = gsl_vector_alloc (p);
  gsl_vector *c_expected = gsl_vector_alloc (p);
  gsl_matrix *cov = gsl_matrix_alloc (p, p);
  gsl_multifit_linear_workspace *work = gsl_multifit_linear_alloc (n, p);
  double chisq, chisq_expected;
  size_t a, b, i = 0, j, k, rank;

  for (a = 0; a < na; ++a)
    {
      for (b = 0; b < nb; ++b)
        {
          int skip = 0;

          for (k = 0; k < nmissing; ++k)
            {
              if (missing[k][0] == a && missing[k][1] == b)
                skip = 1;
            }

          if (skip)
            continue;

          gsl_matrix_set (X, i, a, 1.0);
          gsl_matrix_set (X, i, na + b, 1.0);
          gsl_vector_set (y, i, (a + 1.0) + 0.5 * (b + 1.0) + 0.1 * sin ((double) i));
          gsl_vector_set (w, i, 1.0 + (double) (i % 3));
          ++i;
        }
    }

  /* unweighted */
  gsl_multifit_linear_tsvd (X, y, 1.0e-10, c_expected, cov, &chisq_expected, &rank, work);
  gsl_test_int ((int) rank, (int) (p - 1), "rank deficient linear: rank");

  gsl_multifit_linear (X, y, c, cov, &chisq, work);

  for (j = 0; j < p; ++j)
    {
      gsl_test_rel (gsl_vector_get (c, j), gsl_vector_get (c_expected, j), 1.0e-10,
                    "rank deficient linear: c[%zu]", j);
    }

  gsl_test_rel (chisq, chisq_expected, 1.0e-10, "rank deficient linear: chisq");

  /* weighted */
  gsl_multifit_wlinear_tsvd (X, w, y, 1.0e-10, c_expected, cov, &chisq_expected, &rank, work);
  gsl_test_int ((int) rank, (int) (p - 1), "rank deficient wlinear: rank");

  gsl_multifit_wlinear (X, w, y, c, cov, &chisq, work);

  for (j = 0; j < p; ++j)
    {
      gsl_test_rel (gsl_vector_get (c, j), gsl_vector_get (c_expected, j), 1.0e-10,
                    "rank deficient wlinear: c[%zu]", j);
    }

  gsl_test_rel (chisq, chisq_expected, 1.0e-10, "rank deficient wlinear: chisq");

  /*
   * gsl_multifit_linear_solve with lambda = 0, on the SVD of X without
   * balancing: the solution must be the minimum norm solution. The null
   * space of X is spanned by v = (1, ..., 1, -1, ..., -1) (na ones), so the
   * minimum norm solution is any least squares solution (here that of
   * gsl_multifit_linear) minus its component along v.
   */
  {
    double rnorm, snorm, vc = 0.0;

    gsl_multifit_linear (X, y, c_expected, cov, &chisq, work);

    for (j = 0; j < p; ++j)
      vc += (j < na ? 1.0 : -1.0) * gsl_vector_get (c_expected, j);

    for (j = 0; j < p; ++j)
      {
        double *cj = gsl_vector_ptr (c_expected, j);

        *cj -= (j < na ? 1.0 : -1.0) * vc / (double) p;
      }

    gsl_multifit_linear_svd (X, work);
    gsl_multifit_linear_solve (0.0, X, y, c, &rnorm, &snorm, work);

    for (j = 0; j < p; ++j)
      {
        gsl_test_rel (gsl_vector_get (c, j), gsl_vector_get (c_expected, j), 1.0e-10,
                      "rank deficient linear_solve: c[%zu]", j);
      }

    gsl_test_rel (rnorm * rnorm, chisq, 1.0e-10, "rank deficient linear_solve: rnorm");
  }

  gsl_matrix_free (X);
  gsl_vector_free (y);
  gsl_vector_free (w);
  gsl_vector_free (c);
  gsl_vector_free (c_expected);
  gsl_matrix_free (cov);
  gsl_multifit_linear_free (work);
}

/* test linear regression */

void
test_linear(void)
{
  test_longley();
  test_filip();
  test_pontius();
  test_estimator();
  test_reg();
  test_shaw();
  test_rank_deficient();
}
