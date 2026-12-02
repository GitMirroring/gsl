#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_regls.h>

/* signal to recover */
static double
signal (const double t)
{
  return exp (-pow ((t - 0.3) / 0.05, 2.0)) + 0.6 * exp (-pow ((t - 0.65) / 0.12, 2.0));
}

/* full width at half maximum of the averaging kernel k (on the grid t_j) */
static double
kernel_fwhm (const gsl_vector * k)
{
  const size_t n = k->size;
  const size_t p = gsl_vector_max_index (k);
  const double half = 0.5 * gsl_vector_get (k, p);
  double left = 0.0, right = (double) (n - 1);
  size_t j;

  for (j = p; j > 0; --j)
    {
      const double a = gsl_vector_get (k, j - 1), b = gsl_vector_get (k, j);

      if (a < half)
        {
          left = (double) (j - 1) + (half - a) / (b - a);
          break;
        }
    }

  for (j = p; j + 1 < n; ++j)
    {
      const double a = gsl_vector_get (k, j), b = gsl_vector_get (k, j + 1);

      if (b < half)
        {
          right = (double) j + (a - half) / (a - b);
          break;
        }
    }

  return (right - left) / n;
}

/* values of the curves at lambda */
static void
print_curves (const double lambda, gsl_regls_workspace * w)
{
  gsl_vector_view lv = gsl_vector_view_array ((double *) &lambda, 1);
  double rnorm, snorm, kappa, G, logml;
  gsl_vector_view rv = gsl_vector_view_array (&rnorm, 1);
  gsl_vector_view sv = gsl_vector_view_array (&snorm, 1);
  gsl_vector_view kv = gsl_vector_view_array (&kappa, 1);
  gsl_vector_view Gv = gsl_vector_view_array (&G, 1);
  gsl_vector_view mv = gsl_vector_view_array (&logml, 1);

  gsl_regls_lcurve (&lv.vector, &rv.vector, &sv.vector, w);
  gsl_regls_lcurve_curvature (&lv.vector, &kv.vector, w);
  gsl_regls_gcv_curve (&lv.vector, &Gv.vector, w);
  gsl_regls_ml_curve (GSL_REGLS_NOISE_PROFILE, 0.0, &lv.vector, &mv.vector, w);

  printf ("%e %e %e %e %e %e\n", lambda, rnorm, snorm, kappa, G, logml);
}

int
main (void)
{
  const size_t N = 200;        /* number of parameters (signal samples) */
  const size_t M = 200;        /* number of data */
  const size_t ngrid = 200;    /* points on the curves */
  const double width = 0.03;   /* width of the blur */
  const double sigma = 0.01;   /* noise standard deviation */
  const double delta = sigma * sqrt ((double) M); /* expected noise norm */
  const double tau = 1.0;      /* safety factor of the discrepancy principle */
  const char * names[] = { "L-curve", "GCV", "ML", "discrepancy" };
  gsl_rng * r = gsl_rng_alloc (gsl_rng_default);
  gsl_matrix * X = gsl_matrix_alloc (M, N);
  gsl_vector * y = gsl_vector_alloc (M);
  gsl_vector * f = gsl_vector_alloc (N);
  gsl_matrix * L = gsl_matrix_alloc (N - 2, N);
  gsl_vector * grid = gsl_vector_alloc (ngrid);
  gsl_matrix * x = gsl_matrix_alloc (N, 4);
  gsl_matrix * Rm = gsl_matrix_alloc (N, N);   /* resolution matrix */
  gsl_matrix * C = gsl_matrix_alloc (N, N);    /* covariance matrix */
  gsl_matrix * kern = gsl_matrix_alloc (N, 4); /* averaging kernels at t = 0.5 */
  const size_t ik = N / 2;                     /* row of the kernels */
  gsl_regls_workspace * w = gsl_regls_alloc (N);
  double lambda[4], val;
  size_t i, j;
  int edge;

  /* blurred data y = X f + noise, with X the discretized Gaussian blur
   * of the samples f_j = signal(t_j) */
  for (j = 0; j < N; ++j)
    gsl_vector_set (f, j, signal ((j + 0.5) / N));

  for (i = 0; i < M; ++i)
    {
      const double ti = (i + 0.5) / M;
      double yi = 0.0;

      for (j = 0; j < N; ++j)
        {
          const double tj = (j + 0.5) / N;
          const double u = (ti - tj) / width;
          const double Xij = exp (-0.5 * u * u) / (sqrt (2.0 * M_PI) * width * N);

          gsl_matrix_set (X, i, j, Xij);
          yi += Xij * gsl_vector_get (f, j);
        }

      gsl_vector_set (y, i, yi + gsl_ran_gaussian (r, sigma));
    }

  /* L = second differences, which penalize curvature */
  gsl_regls_L_deriv (2, L);

  gsl_regls_set_dense (X, y, NULL, w);
  gsl_regls_set_L (L, w);

  /* the four choices of lambda */
  gsl_regls_lambda_grid (grid, w);
  gsl_regls_lcurve_corner (grid, &lambda[0], &edge, w);
  gsl_regls_gcv_min (grid, &lambda[1], &val, &edge, w);
  gsl_regls_ml_max (GSL_REGLS_NOISE_PROFILE, 0.0, grid, &lambda[2], &val, &edge, w);
  gsl_regls_discrep (delta, tau, &lambda[3], w);

  /* solutions, their errors relative to the true signal, and the averaging
   * kernels at t = 0.5 (row ik of the resolution matrix) and their widths */
  fprintf (stderr, "%-12s %12s %12s %12s %12s\n", "method", "lambda", "||y - X x||", "rel. error",
           "kernel FWHM");

  for (j = 0; j < 4; ++j)
    {
      gsl_vector_view xj = gsl_matrix_column (x, j);
      gsl_vector_view kj = gsl_matrix_column (kern, j);
      gsl_vector_view row = gsl_matrix_row (Rm, ik);
      double rnorm, snorm, e = 0.0, a = 0.0;

      gsl_regls_solve (lambda[j], &xj.vector, &rnorm, &snorm, w);

      for (i = 0; i < N; ++i)
        {
          const double d = gsl_vector_get (&xj.vector, i) - gsl_vector_get (f, i);

          e += d * d;
          a += gsl_vector_get (f, i) * gsl_vector_get (f, i);
        }

      gsl_regls_resolution (lambda[j], Rm, w);
      gsl_vector_memcpy (&kj.vector, &row.vector);

      fprintf (stderr, "%-12s %12.4e %12.4e %12.4e %12.4e\n", names[j], lambda[j], rnorm, sqrt (e / a),
               kernel_fwhm (&kj.vector));
    }

  /* resolution and covariance matrices at the GCV choice; the covariance of
   * the solution is sigma^2 C */
  gsl_regls_resolution (lambda[1], Rm, w);
  gsl_regls_covar (lambda[1], C, w);
  gsl_matrix_scale (C, sigma * sigma);

  fprintf (stderr, "noise norm tau * delta = %.4e\n", tau * delta);

  /* data for the plots: curves on the grid, their values at the four
   * choices, tau * delta, and the signals */
  for (i = 0; i < ngrid; ++i)
    print_curves (gsl_vector_get (grid, i), w);

  printf ("\n\n");
  for (j = 0; j < 4; ++j)
    print_curves (lambda[j], w);

  printf ("\n\n%e\n", tau * delta);

  printf ("\n\n");
  for (i = 0; i < N; ++i)
    {
      printf ("%e %e %e", (i + 0.5) / N, gsl_vector_get (f, i), gsl_vector_get (y, i));

      for (j = 0; j < 4; ++j)
        printf (" %e", gsl_matrix_get (x, i, j));

      printf ("\n");
    }

  /* resolution matrix at the GCV choice, on every second grid point (rows
   * and columns i = 0, 2, ..., N-2), as a matrix */
  printf ("\n\n");
  for (i = 0; i < N; i += 2)
    {
      for (j = 0; j < N; j += 2)
        printf ("%s%.4e", (j > 0) ? " " : "", gsl_matrix_get (Rm, i, j));

      printf ("\n");
    }

  /* averaging kernels of the four choices at t = 0.5 */
  printf ("\n\n");
  for (i = 0; i < N; ++i)
    printf ("%e %e %e %e %e\n", (i + 0.5) / N, gsl_matrix_get (kern, i, 0), gsl_matrix_get (kern, i, 1),
            gsl_matrix_get (kern, i, 2), gsl_matrix_get (kern, i, 3));

  /* GCV solution with its standard deviation */
  printf ("\n\n");
  for (i = 0; i < N; ++i)
    printf ("%e %e %e %e\n", (i + 0.5) / N, gsl_vector_get (f, i), gsl_matrix_get (x, i, 1),
            sqrt (gsl_matrix_get (C, i, i)));

  gsl_rng_free (r);
  gsl_matrix_free (X);
  gsl_vector_free (y);
  gsl_vector_free (f);
  gsl_matrix_free (L);
  gsl_vector_free (grid);
  gsl_matrix_free (x);
  gsl_matrix_free (Rm);
  gsl_matrix_free (C);
  gsl_matrix_free (kern);
  gsl_regls_free (w);

  return 0;
}
