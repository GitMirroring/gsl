#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_tsqr.h>
#include <gsl/gsl_regls.h>

#define NCOEF 16  /* number of Chebyshev coefficients (degree 15) */

/* true coefficients of the Chebyshev series */
static double
coef (const size_t j)
{
  return 1.0 / (1.0 + j * j);
}

/* row [ T_0(t) ... T_{N-1}(t) y ] of the system */
static void
build_row (const double t, const double y, gsl_vector * row)
{
  double T0 = 1.0, T1 = t;
  size_t j;

  gsl_vector_set (row, 0, T0);
  gsl_vector_set (row, 1, T1);

  for (j = 2; j < NCOEF; ++j)
    {
      const double T2 = 2.0 * t * T1 - T0;

      gsl_vector_set (row, j, T2);
      T0 = T1;
      T1 = T2;
    }

  gsl_vector_set (row, NCOEF, y);
}

/* a block of noisy samples y = f(t) + e, at random t in [-1,1], folded into w */
static void
add_block (gsl_matrix * AB, const double sigma, gsl_rng * r, gsl_tsqr_workspace * w)
{
  size_t i, j;

  for (i = 0; i < AB->size1; ++i)
    {
      gsl_vector_view row = gsl_matrix_row (AB, i);
      const double t = 2.0 * gsl_rng_uniform (r) - 1.0;
      double f = 0.0;

      build_row (t, 0.0, &row.vector);

      for (j = 0; j < NCOEF; ++j)
        f += coef (j) * gsl_vector_get (&row.vector, j);

      gsl_vector_set (&row.vector, NCOEF, f + gsl_ran_gaussian (r, sigma));
    }

  gsl_tsqr_accumulate (AB, w);
}

int
main (void)
{
  const size_t n = 1000000;   /* number of samples */
  const size_t nblock = 1000; /* samples per block */
  const double sigma = 0.1;   /* noise standard deviation */
  gsl_rng * r = gsl_rng_alloc (gsl_rng_default);
  gsl_matrix * AB = gsl_matrix_alloc (nblock, NCOEF + 1);
  gsl_tsqr_workspace * w1 = gsl_tsqr_alloc (NCOEF, 1);
  gsl_tsqr_workspace * w2 = gsl_tsqr_alloc (NCOEF, 1);
  gsl_vector * c = gsl_vector_alloc (NCOEF);
  gsl_vector * creg = gsl_vector_alloc (NCOEF);
  gsl_vector * grid = gsl_vector_alloc (100);
  gsl_regls_workspace * wr = gsl_regls_alloc (NCOEF);
  double rnorm, rcond, emax = 0.0;
  size_t i, j;

  /* the samples arrive in blocks; the first half is accumulated in w1 and
   * the second half in w2 (as two threads would), and the two factors are
   * then combined */
  for (i = 0; i < n / 2; i += nblock)
    add_block (AB, sigma, r, w1);

  for (i = n / 2; i < n; i += nblock)
    add_block (AB, sigma, r, w2);

  gsl_tsqr_merge (w1, w2);

  /* least squares solution and its quality */
  gsl_tsqr_solve (0, c, &rnorm, w1);
  gsl_tsqr_rcond (&rcond, w1);

  for (j = 0; j < NCOEF; ++j)
    emax = GSL_MAX (emax, fabs (gsl_vector_get (c, j) - coef (j)));

  printf ("rows accumulated            = %lu\n", (unsigned long) gsl_tsqr_nrows (w1));
  printf ("reciprocal condition number = %.4e\n", rcond);
  printf ("residual norm               = %.6e\n", rnorm);
  printf ("estimated sigma             = %.6e\n", rnorm / sqrt ((double) (n - NCOEF)));
  printf ("max coefficient error       = %.4e\n", emax);

  /* the factor can also be passed to gsl_regls, to check whether the fit
   * needs regularization: here the data determine all coefficients, so
   * the GCV minimum lies at the smallest lambda of the grid (edge = -1),
   * and the residual norm without regularization already exceeds the
   * noise level, so the discrepancy principle gives lambda = 0 */
  {
    double lambda, G, snorm, d = 0.0;
    int edge;

    gsl_regls_set_tsqr (w1, 0, wr);
    gsl_regls_lambda_grid (grid, wr);
    gsl_regls_gcv_min (grid, &lambda, &G, &edge, wr);

    printf ("GCV lambda                  = %.4e (edge = %d, grid from %.4e)\n",
            lambda, edge, gsl_vector_get (grid, 0));

    gsl_regls_discrep (sigma * sqrt ((double) n), 1.0, &lambda, wr);
    gsl_regls_solve (lambda, creg, &rnorm, &snorm, wr);

    for (j = 0; j < NCOEF; ++j)
      d = GSL_MAX (d, fabs (gsl_vector_get (creg, j) - gsl_vector_get (c, j)));

    printf ("discrepancy lambda          = %.4e\n", lambda);
    printf ("max change of coefficients  = %.4e\n", d);
  }

  gsl_rng_free (r);
  gsl_matrix_free (AB);
  gsl_tsqr_free (w1);
  gsl_tsqr_free (w2);
  gsl_vector_free (c);
  gsl_vector_free (creg);
  gsl_vector_free (grid);
  gsl_regls_free (wr);

  return 0;
}
