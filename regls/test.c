/* regls/test.c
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
 * Tests against direct computations on the dense system: the regularized
 * normal equations (X^T W X + lambda^2 L^T L) x = X^T W y + lambda^2 L^T L x0,
 * the trace of the influence matrix, and the Gaussian marginal likelihood
 * from the Mpos-by-Mpos data covariance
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
#include <gsl/gsl_deriv.h>
#include <gsl/gsl_tsqr.h>
#include <gsl/gsl_regls.h>

typedef struct
{
  const char * name;
  gsl_matrix * X;     /* M-by-N */
  gsl_vector * y;     /* M */
  gsl_vector * wts;   /* weights, or NULL */
  int Ltype;          /* 0 identity, 1 diagonal, 2 full P >= N, 3 full P < N,
                         4 P > N rank deficient, 5 P < N rank deficient,
                         6 diagonal with zeros */
  gsl_vector * d;     /* diagonal of L */
  gsl_matrix * L;     /* P-by-N */
  gsl_vector * x0;    /* prior mean, or NULL */
} problem;

static void
random_matrix (gsl_matrix * m, gsl_rng * r)
{
  size_t i, j;

  for (i = 0; i < m->size1; ++i)
    for (j = 0; j < m->size2; ++j)
      gsl_matrix_set (m, i, j, 2.0 * gsl_rng_uniform (r) - 1.0);
}

static void
random_vector (gsl_vector * v, gsl_rng * r, const double lo, const double hi)
{
  size_t i;

  for (i = 0; i < v->size; ++i)
    gsl_vector_set (v, i, lo + (hi - lo) * gsl_rng_uniform (r));
}

/* the weighted rows: Xw = sqrt(W) X, yw = sqrt(W) y */
static void
weighted (const problem * pb, gsl_matrix * Xw, gsl_vector * yw)
{
  size_t i;

  gsl_matrix_memcpy (Xw, pb->X);
  gsl_vector_memcpy (yw, pb->y);

  if (pb->wts)
    {
      for (i = 0; i < pb->X->size1; ++i)
        {
          const double s = sqrt (gsl_vector_get (pb->wts, i));
          gsl_vector_view r = gsl_matrix_row (Xw, i);

          gsl_vector_scale (&r.vector, s);
          gsl_vector_set (yw, i, s * gsl_vector_get (yw, i));
        }
    }
}

/* L^T L, N-by-N */
static void
LTL (const problem * pb, gsl_matrix * G)
{
  const size_t N = pb->X->size2;

  gsl_matrix_set_zero (G);

  if (pb->Ltype == 0)
    {
      gsl_matrix_set_identity (G);
    }
  else if ((pb->Ltype == 1 || pb->Ltype == 6))
    {
      size_t i;

      for (i = 0; i < N; ++i)
        gsl_matrix_set (G, i, i, gsl_vector_get (pb->d, i) * gsl_vector_get (pb->d, i));
    }
  else
    {
      gsl_blas_dgemm (CblasTrans, CblasNoTrans, 1.0, pb->L, pb->L, 0.0, G);
    }
}

/* reference solution of the regularized normal equations, and A^{-1} */
static void
reference (const problem * pb, const double lambda, gsl_vector * x, gsl_matrix * Ainv)
{
  const size_t M = pb->X->size1, N = pb->X->size2;
  gsl_matrix * Xw = gsl_matrix_alloc (M, N);
  gsl_vector * yw = gsl_vector_alloc (M);
  gsl_matrix * A = gsl_matrix_alloc (N, N);
  gsl_matrix * G = gsl_matrix_alloc (N, N);
  gsl_vector * rhs = gsl_vector_alloc (N);

  weighted (pb, Xw, yw);
  LTL (pb, G);

  gsl_blas_dgemm (CblasTrans, CblasNoTrans, 1.0, Xw, Xw, 0.0, A);
  gsl_matrix_scale (G, lambda * lambda);
  gsl_matrix_add (A, G);

  gsl_blas_dgemv (CblasTrans, 1.0, Xw, yw, 0.0, rhs);
  if (pb->x0)
    gsl_blas_dgemv (CblasNoTrans, 1.0, G, pb->x0, 1.0, rhs);

  gsl_linalg_cholesky_decomp1 (A);
  gsl_linalg_cholesky_solve (A, rhs, x);
  gsl_linalg_cholesky_invert (A);
  gsl_matrix_memcpy (Ainv, A);

  gsl_matrix_free (Xw);
  gsl_vector_free (yw);
  gsl_matrix_free (A);
  gsl_matrix_free (G);
  gsl_vector_free (rhs);
}

/* rnorm, snorm, and trace of the influence matrix of x for the dense system */
static void
dense_norms (const problem * pb, const gsl_vector * x, const gsl_matrix * Ainv,
             double * rnorm, double * snorm, double * trH)
{
  const size_t M = pb->X->size1, N = pb->X->size2;
  gsl_matrix * Xw = gsl_matrix_alloc (M, N);
  gsl_vector * yw = gsl_vector_alloc (M);
  gsl_vector * dx = gsl_vector_alloc (N);
  gsl_matrix * B = gsl_matrix_alloc (N, N);
  gsl_matrix * C = gsl_matrix_alloc (N, N);
  size_t i;

  weighted (pb, Xw, yw);
  gsl_blas_dgemv (CblasNoTrans, -1.0, Xw, x, 1.0, yw);
  *rnorm = gsl_blas_dnrm2 (yw);

  gsl_vector_memcpy (dx, x);
  if (pb->x0)
    gsl_vector_sub (dx, pb->x0);

  if (pb->Ltype == 0)
    *snorm = gsl_blas_dnrm2 (dx);
  else if ((pb->Ltype == 1 || pb->Ltype == 6))
    {
      gsl_vector_mul (dx, pb->d);
      *snorm = gsl_blas_dnrm2 (dx);
    }
  else
    {
      gsl_vector * Ldx = gsl_vector_alloc (pb->L->size1);
      gsl_blas_dgemv (CblasNoTrans, 1.0, pb->L, dx, 0.0, Ldx);
      *snorm = gsl_blas_dnrm2 (Ldx);
      gsl_vector_free (Ldx);
    }

  /* trace(H) = trace(A^{-1} X^T W X) */
  gsl_blas_dgemm (CblasTrans, CblasNoTrans, 1.0, Xw, Xw, 0.0, B);
  gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, 1.0, Ainv, B, 0.0, C);
  *trH = 0.0;
  for (i = 0; i < N; ++i)
    *trH += gsl_matrix_get (C, i, i);

  gsl_matrix_free (Xw);
  gsl_vector_free (yw);
  gsl_vector_free (dx);
  gsl_matrix_free (B);
  gsl_matrix_free (C);
}

/*
log N(yw; Xw x0, I + Xw (lambda^2 L^T L)^{-1} Xw^T) for sigma = 1, L of full
column rank
*/
static double
dense_logml (const problem * pb, const double lambda)
{
  const size_t M = pb->X->size1, N = pb->X->size2;
  gsl_matrix * Xw = gsl_matrix_alloc (M, N);
  gsl_vector * yw = gsl_vector_alloc (M);
  gsl_matrix * G = gsl_matrix_alloc (N, N);
  gsl_matrix * XG = gsl_matrix_alloc (M, N);
  gsl_matrix * C = gsl_matrix_alloc (M, M);
  gsl_vector * u = gsl_vector_alloc (M);
  double q, logdet = 0.0;
  size_t i;

  weighted (pb, Xw, yw);
  if (pb->x0)
    gsl_blas_dgemv (CblasNoTrans, -1.0, Xw, pb->x0, 1.0, yw);

  LTL (pb, G);
  gsl_matrix_scale (G, lambda * lambda);
  gsl_linalg_cholesky_decomp1 (G);
  gsl_linalg_cholesky_invert (G);

  gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, 1.0, Xw, G, 0.0, XG);
  gsl_matrix_set_identity (C);
  gsl_blas_dgemm (CblasNoTrans, CblasTrans, 1.0, XG, Xw, 1.0, C);

  gsl_linalg_cholesky_decomp1 (C);
  for (i = 0; i < M; ++i)
    logdet += 2.0 * log (gsl_matrix_get (C, i, i));

  gsl_linalg_cholesky_solve (C, yw, u);
  gsl_blas_ddot (yw, u, &q);

  gsl_matrix_free (Xw);
  gsl_vector_free (yw);
  gsl_matrix_free (G);
  gsl_matrix_free (XG);
  gsl_matrix_free (C);
  gsl_vector_free (u);

  return -0.5 * (q + logdet + M * log (2.0 * M_PI));
}

static int
set_L (const problem * pb, gsl_regls_workspace * w)
{
  if (pb->Ltype == 0)
    return gsl_regls_set_L_identity (w);
  else if ((pb->Ltype == 1 || pb->Ltype == 6))
    return gsl_regls_set_L_diag (pb->d, w);
  else
    return gsl_regls_set_L (pb->L, w);
}

/* set the system with method m: 0 dense, 1 TSQR, 2 reduced from a QR decomposition,
   3 reduced, not triangular */
static int
set_system (const problem * pb, const int m, gsl_regls_workspace * w)
{
  const size_t M = pb->X->size1, N = pb->X->size2;
  int s = 0;

  if (m == 0)
    {
      s += gsl_regls_set_dense (pb->X, pb->y, pb->wts, w);
    }
  else if (m == 1)
    {
      gsl_tsqr_workspace * t = gsl_tsqr_alloc (N, 1);
      gsl_matrix * AB = gsl_matrix_alloc (M, N + 1);
      gsl_matrix_view A = gsl_matrix_submatrix (AB, 0, 0, M, N);
      gsl_vector_view b = gsl_matrix_column (AB, N);
      gsl_matrix_view blk;
      size_t i;

      weighted (pb, &A.matrix, &b.vector);

      /* blocks of 5 rows */
      for (i = 0; i < M; i += 5)
        {
          blk = gsl_matrix_submatrix (AB, i, 0, GSL_MIN (5, M - i), N + 1);
          s += gsl_tsqr_accumulate (&blk.matrix, t);
        }

      s += gsl_regls_set_tsqr (t, 0, w);

      gsl_tsqr_free (t);
      gsl_matrix_free (AB);
    }
  else if (m == 3)
    {
      /* a "reduced" system that is not triangular: the weighted rows themselves */
      gsl_matrix * Xw = gsl_matrix_alloc (M, N);
      gsl_vector * yw = gsl_vector_alloc (M);

      weighted (pb, Xw, yw);
      s += gsl_regls_set_reduced (Xw, yw, 0.0, M, w);

      gsl_matrix_free (Xw);
      gsl_vector_free (yw);
    }
  else
    {
      /* R and z from the QR decomposition of the weighted system (M >= N) */
      gsl_matrix * QR = gsl_matrix_alloc (M, N);
      gsl_vector * yw = gsl_vector_alloc (M);
      gsl_vector * tau = gsl_vector_alloc (N);
      gsl_matrix * R = gsl_matrix_calloc (N, N);
      gsl_vector_view z = gsl_vector_subvector (yw, 0, N);
      double rho = 0.0;

      weighted (pb, QR, yw);
      gsl_linalg_QR_decomp (QR, tau);
      gsl_linalg_QR_QTvec (QR, tau, yw);
      {
        gsl_matrix_view R1 = gsl_matrix_submatrix (QR, 0, 0, N, N);
        gsl_matrix_tricpy (CblasUpper, CblasNonUnit, R, &R1.matrix);
      }

      if (M > N)
        {
          gsl_vector_view r = gsl_vector_subvector (yw, N, M - N);
          rho = gsl_blas_dnrm2 (&r.vector);
        }

      s += gsl_regls_set_reduced (R, &z.vector, rho, M, w);

      gsl_matrix_free (QR);
      gsl_vector_free (yw);
      gsl_vector_free (tau);
      gsl_matrix_free (R);
    }

  s += set_L (pb, w);
  s += gsl_regls_set_prior (pb->x0, w);

  return s;
}

typedef struct
{
  gsl_regls_workspace * w;
  int which;               /* 0: log rnorm, 1: log snorm */
} lc_params;

static double
lc_fn (double t, void * params)
{
  lc_params * lp = (lc_params *) params;
  double lam = exp (t), rn, sn;
  gsl_vector_view l = gsl_vector_view_array (&lam, 1);
  gsl_vector_view r = gsl_vector_view_array (&rn, 1);
  gsl_vector_view s = gsl_vector_view_array (&sn, 1);

  gsl_regls_lcurve (&l.vector, &r.vector, &s.vector, lp->w);

  return log (lp->which ? sn : rn);
}

/*
curvature of the L-curve from numerical derivatives in t = log(lambda), and
its error from the error estimates of the derivatives (large where the
residual norm is nearly constant, so that its logarithm loses digits)
*/
static double
numerical_curvature (const double lambda, double * kerr, gsl_regls_workspace * w)
{
  const gsl_deriv_parameters p1 = gsl_deriv_default_parameters (1, 4);
  const gsl_deriv_parameters p2 = gsl_deriv_default_parameters (2, 4);
  lc_params px = { 0, 0 }, py = { 0, 1 };
  gsl_function Fx, Fy;
  double X1, X2, Y1, Y2, eX1, eX2, eY1, eY2, den, h;
  unsigned int neval;

  px.w = w;
  py.w = w;
  Fx.function = lc_fn;
  Fx.params = &px;
  Fy.function = lc_fn;
  Fy.params = &py;

  gsl_deriv_adaptive (&p1, &Fx, log (lambda), &X1, &eX1, &h, &neval, NULL);
  gsl_deriv_adaptive (&p2, &Fx, log (lambda), &X2, &eX2, &h, &neval, NULL);
  gsl_deriv_adaptive (&p1, &Fy, log (lambda), &Y1, &eY1, &h, &neval, NULL);
  gsl_deriv_adaptive (&p2, &Fy, log (lambda), &Y2, &eY2, &h, &neval, NULL);

  den = pow (X1 * X1 + Y1 * Y1, 1.5);
  *kerr = (fabs (Y2) * eX1 + fabs (X1) * eY2 + fabs (Y1) * eX2 + fabs (X2) * eY1) / den;

  return (X1 * Y2 - X2 * Y1) / den;
}

/*
 * discrepancy principle: targets between the residual norms at lambda -> 0
 * and lambda -> infinity, checked with the residual norm of the solution;
 * the edge cases and the argument errors
 */
static int
test_discrep (const problem * pb, const int method, const double tol, const double smax,
              gsl_vector * x, gsl_regls_workspace * w)
{
  const char * mname[] = { "dense", "tsqr", "reduced", "reduced general" };
  const double fracs[] = { 1.0e-6, 1.0e-2, 0.5, 0.99 };
  const double tau = 1.05;
  double lam[2], rn[2], sn[2], r0, rinf, lambda, rnorm, snorm;
  gsl_vector_view lv = gsl_vector_view_array (lam, 2);
  gsl_vector_view rv = gsl_vector_view_array (rn, 2);
  gsl_vector_view sv = gsl_vector_view_array (sn, 2);
  gsl_error_handler_t * old;
  size_t k;
  int s = 0;

  lam[0] = 1.0e-100 * smax;
  lam[1] = 1.0e100 * smax;
  s += gsl_regls_lcurve (&lv.vector, &rv.vector, &sv.vector, w);
  r0 = rn[0];
  rinf = rn[1];

  if (!(rinf > r0 * (1.0 + 1.0e-8)))
    return s;

  for (k = 0; k < sizeof (fracs) / sizeof (fracs[0]); ++k)
    {
      const double target = r0 + fracs[k] * (rinf - r0);

      s += gsl_regls_discrep (target / tau, tau, &lambda, w);
      gsl_test (!(lambda > 0.0), "%s %s discrep frac=%g lambda=%g > 0", pb->name, mname[method], fracs[k], lambda);

      s += gsl_regls_solve (lambda, x, &rnorm, &snorm, w);
      gsl_test_rel (rnorm, target, tol, "%s %s discrep frac=%g rnorm", pb->name, mname[method], fracs[k]);
    }

  old = gsl_set_error_handler_off ();

  gsl_test_int (gsl_regls_discrep (0.0, tau, &lambda, w), GSL_SUCCESS, "%s %s discrep delta=0", pb->name, mname[method]);
  gsl_test (lambda != 0.0, "%s %s discrep delta=0 lambda=%g", pb->name, mname[method], lambda);
  gsl_test_int (gsl_regls_discrep (rinf, 2.0, &lambda, w), GSL_EINVAL, "%s %s discrep beyond rho(inf)", pb->name, mname[method]);
  gsl_test_int (gsl_regls_discrep (-1.0, tau, &lambda, w), GSL_EDOM, "%s %s discrep delta<0", pb->name, mname[method]);
  gsl_test_int (gsl_regls_discrep (1.0, 0.0, &lambda, w), GSL_EDOM, "%s %s discrep tau=0", pb->name, mname[method]);
  gsl_test_int (gsl_regls_discrep (GSL_NAN, tau, &lambda, w), GSL_EDOM, "%s %s discrep delta=NaN", pb->name, mname[method]);

  gsl_set_error_handler (old);

  return s;
}

static int
test_problem (const problem * pb, const int method, const double tol)
{
  const size_t M = pb->X->size1, N = pb->X->size2;
  gsl_regls_workspace * w = gsl_regls_alloc (N);
  gsl_vector * x = gsl_vector_alloc (N);
  gsl_vector * xref = gsl_vector_alloc (N);
  gsl_matrix * Ainv = gsl_matrix_alloc (N, N);
  gsl_matrix * C = gsl_matrix_alloc (N, N);
  const char * mname[] = { "dense", "tsqr", "reduced", "reduced general" };
  const double fracs[] = { 1.0e-3, 1.0e-1, 1.0 };
  size_t Mpos = M, i, k;
  double smax;
  int s = 0;

  if (pb->wts)
    {
      Mpos = 0;
      for (i = 0; i < M; ++i)
        Mpos += (gsl_vector_get (pb->wts, i) > 0.0);
    }

  s += set_system (pb, method, w);
  s += gsl_regls_smax (&smax, w);

  for (k = 0; k < sizeof (fracs) / sizeof (fracs[0]); ++k)
    {
      const double lambda = fracs[k] * smax;
      double rnorm, snorm, rref, sref, trH, dof, G, Gref;
      gsl_vector_view lv = gsl_vector_view_array ((double *) &lambda, 1);
      double rv, sv;
      gsl_vector_view rvv = gsl_vector_view_array (&rv, 1);
      gsl_vector_view svv = gsl_vector_view_array (&sv, 1);
      gsl_vector_view Gv = gsl_vector_view_array (&G, 1);

      s += gsl_regls_solve (lambda, x, &rnorm, &snorm, w);
      reference (pb, lambda, xref, Ainv);
      dense_norms (pb, xref, Ainv, &rref, &sref, &trH);

      /* normwise: the reference from the normal equations has errors of
       * order cond^2 eps relative to the largest components */
      {
        double e = 0.0, a = 0.0;

        for (i = 0; i < N; ++i)
          {
            e = GSL_MAX (e, fabs (gsl_vector_get (x, i) - gsl_vector_get (xref, i)));
            a = GSL_MAX (a, fabs (gsl_vector_get (xref, i)));
          }

        gsl_test (!(e <= tol * a), "%s %s lambda=%g x, normwise error %g", pb->name, mname[method], lambda, e / a);
        s += !(e <= tol * a);
      }

      gsl_test_rel (rnorm, rref, tol, "%s %s lambda=%g rnorm", pb->name, mname[method], lambda);
      gsl_test_rel (snorm, sref, tol, "%s %s lambda=%g snorm", pb->name, mname[method], lambda);

      /* L-curve from the SVD formulas */
      s += gsl_regls_lcurve (&lv.vector, &rvv.vector, &svv.vector, w);
      gsl_test_rel (rv, rnorm, tol, "%s %s lambda=%g lcurve rnorm", pb->name, mname[method], lambda);
      gsl_test_rel (sv, snorm, tol, "%s %s lambda=%g lcurve snorm", pb->name, mname[method], lambda);

      /* degrees of freedom and GCV */
      s += gsl_regls_dof (lambda, &dof, w);
      gsl_test_rel (dof, trH, tol, "%s %s lambda=%g dof", pb->name, mname[method], lambda);

      s += gsl_regls_gcv_curve (&lv.vector, &Gv.vector, w);
      /* the denominator (Mpos - trace(H))^2 amplifies the errors of the trace
       * (here mainly those of the reference) when trace(H) is close to Mpos */
      Gref = (Mpos > trH) ? rref * rref / ((Mpos - trH) * (Mpos - trH)) : GSL_POSINF;
      if (gsl_finite (Gref))
        gsl_test_rel (G, Gref, tol * Mpos / (Mpos - trH), "%s %s lambda=%g GCV", pb->name, mname[method], lambda);

      /* covariance */
      s += gsl_regls_covar (lambda, C, w);
      {
        double e = 0.0, a = 0.0;
        size_t j;

        for (i = 0; i < N; ++i)
          for (j = 0; j < N; ++j)
            {
              e = GSL_MAX (e, fabs (gsl_matrix_get (C, i, j) - gsl_matrix_get (Ainv, i, j)));
              a = GSL_MAX (a, fabs (gsl_matrix_get (Ainv, i, j)));
            }

        gsl_test (!(e <= tol * a), "%s %s lambda=%g covar, error %g", pb->name, mname[method], lambda, e / a);
        s += !(e <= tol * a);
      }

      /* resolution matrix: against Ainv X^T W X, and trace(Rm) = dof */
      {
        gsl_matrix * Xw = gsl_matrix_alloc (M, N);
        gsl_vector * yw = gsl_vector_alloc (M);
        gsl_matrix * XtX = gsl_matrix_alloc (N, N);
        gsl_matrix * Rref = gsl_matrix_alloc (N, N);
        double e = 0.0, a = 0.0, tr = 0.0;
        size_t j;

        weighted (pb, Xw, yw);
        gsl_blas_dgemm (CblasTrans, CblasNoTrans, 1.0, Xw, Xw, 0.0, XtX);
        gsl_blas_dgemm (CblasNoTrans, CblasNoTrans, 1.0, Ainv, XtX, 0.0, Rref);

        s += gsl_regls_resolution (lambda, C, w);

        for (i = 0; i < N; ++i)
          {
            tr += gsl_matrix_get (C, i, i);

            for (j = 0; j < N; ++j)
              {
                e = GSL_MAX (e, fabs (gsl_matrix_get (C, i, j) - gsl_matrix_get (Rref, i, j)));
                a = GSL_MAX (a, fabs (gsl_matrix_get (Rref, i, j)));
              }
          }

        a = GSL_MAX (a, 1.0);
        gsl_test (!(e <= tol * a), "%s %s lambda=%g resolution, error %g", pb->name, mname[method], lambda, e / a);
        s += !(e <= tol * a);

        gsl_test_rel (tr, dof, tol, "%s %s lambda=%g trace of resolution", pb->name, mname[method], lambda);

        gsl_matrix_free (Xw);
        gsl_vector_free (yw);
        gsl_matrix_free (XtX);
        gsl_matrix_free (Rref);
      }

      /* marginal likelihood: known sigma (L of full column rank), and the
       * profile likelihood as the known one at sigma^2 = Q / Meff */
      {
        double lk, lp, lk2;
        const double Meff = (double) Mpos - (double) (N - gsl_regls_nparams (w));
        gsl_vector_view lkv = gsl_vector_view_array (&lk, 1);
        gsl_vector_view lpv = gsl_vector_view_array (&lp, 1);
        gsl_vector_view lk2v = gsl_vector_view_array (&lk2, 1);
        const double Q = rnorm * rnorm + lambda * lambda * snorm * snorm;

        s += gsl_regls_ml_curve (GSL_REGLS_NOISE_KNOWN, 1.0, &lv.vector, &lkv.vector, w);
        if (pb->Ltype <= 2 && (pb->wts == NULL || Mpos == M))
          gsl_test_rel (lk, dense_logml (pb, lambda), tol, "%s %s lambda=%g logml known sigma",
                        pb->name, mname[method], lambda);

        s += gsl_regls_ml_curve (GSL_REGLS_NOISE_PROFILE, 0.0, &lv.vector, &lpv.vector, w);
        s += gsl_regls_ml_curve (GSL_REGLS_NOISE_KNOWN, sqrt (Q / Meff), &lv.vector, &lk2v.vector, w);
        gsl_test_rel (lp, lk2, tol, "%s %s lambda=%g logml profile", pb->name, mname[method], lambda);
      }

      /* curvature against numerical derivatives */
      {
        double kappa, kerr;
        gsl_vector_view kv = gsl_vector_view_array (&kappa, 1);
        double kn = numerical_curvature (lambda, &kerr, w);

        s += gsl_regls_lcurve_curvature (&lv.vector, &kv.vector, w);
        gsl_test_abs (kappa, kn, 1.0e-6 * (1.0 + fabs (kn)) + 10.0 * kerr, "%s %s lambda=%g curvature",
                      pb->name, mname[method], lambda);
      }
    }

  /* optima: the refined optimum is not worse than any grid point */
  {
    const size_t ng = 40;
    gsl_vector * grid = gsl_vector_alloc (ng);
    gsl_vector * vals = gsl_vector_alloc (ng);
    double lam0, f0, kappa0;
    gsl_vector_view l0 = gsl_vector_view_array (&lam0, 1);
    gsl_vector_view k0 = gsl_vector_view_array (&kappa0, 1);
    int edge;

    s += gsl_regls_lambda_grid (grid, w);

    s += gsl_regls_gcv_curve (grid, vals, w);
    if (gsl_regls_gcv_min (grid, &lam0, &f0, &edge, w) == GSL_SUCCESS)
      {
        double gmin = gsl_vector_min (vals);
        gsl_test (!(f0 <= gmin * (1.0 + 1.0e-12)), "%s %s gcv_min %g <= grid minimum %g",
                  pb->name, mname[method], f0, gmin);
      }

    s += gsl_regls_ml_curve (GSL_REGLS_NOISE_PROFILE, 0.0, grid, vals, w);
    s += gsl_regls_ml_max (GSL_REGLS_NOISE_PROFILE, 0.0, grid, &lam0, &f0, &edge, w);
    gsl_test (!(f0 >= gsl_vector_max (vals) - 1.0e-12 * fabs (f0)), "%s %s ml_max %g >= grid maximum %g",
              pb->name, mname[method], f0, gsl_vector_max (vals));

    s += gsl_regls_lcurve_curvature (grid, vals, w);
    s += gsl_regls_lcurve_corner (grid, &lam0, &edge, w);
    s += gsl_regls_lcurve_curvature (&l0.vector, &k0.vector, w);
    gsl_test (!(kappa0 >= gsl_vector_max (vals) - 1.0e-12 * fabs (gsl_vector_max (vals))), "%s %s lcurve_corner curvature %g >= grid maximum %g",
              pb->name, mname[method], kappa0, gsl_vector_max (vals));

    gsl_vector_free (grid);
    gsl_vector_free (vals);
  }

  s += test_discrep (pb, method, tol, smax, x, w);

  gsl_regls_free (w);
  gsl_vector_free (x);
  gsl_vector_free (xref);
  gsl_matrix_free (Ainv);
  gsl_matrix_free (C);

  return s;
}

/* lambda = 0 and truncated SVD with L = I: against the SVD of X */
static int
test_tsvd (const size_t M, const size_t N, gsl_rng * r)
{
  int s = 0;
  gsl_matrix * X = gsl_matrix_alloc (M, N);
  gsl_vector * y = gsl_vector_alloc (M);
  gsl_matrix * U = gsl_matrix_alloc (M, N);
  gsl_matrix * V = gsl_matrix_alloc (N, N);
  gsl_vector * S = gsl_vector_alloc (N);
  gsl_vector * work = gsl_vector_alloc (N);
  gsl_vector * x = gsl_vector_alloc (N);
  gsl_vector * xref = gsl_vector_alloc (N);
  gsl_regls_workspace * w = gsl_regls_alloc (N);
  double rnorm, snorm;
  size_t rank, i, j;

  random_matrix (X, r);
  random_vector (y, r, -1.0, 1.0);

  gsl_matrix_memcpy (U, X);
  gsl_linalg_SV_decomp (U, V, S, work);

  s += gsl_regls_set_dense (X, y, NULL, w);

  /* lambda = 0: minimum norm least squares solution */
  s += gsl_regls_solve (0.0, x, &rnorm, &snorm, w);
  gsl_linalg_SV_solve (U, V, S, y, xref);
  for (i = 0; i < N; ++i)
    gsl_test_rel (gsl_vector_get (x, i), gsl_vector_get (xref, i), 1.0e-9,
                  "regls lambda=0 M=%lu N=%lu x(%lu)", (unsigned long) M, (unsigned long) N, (unsigned long) i);

  /* truncated SVD keeping the singular values above half the median */
  {
    const double tol = 0.5 * gsl_vector_get (S, GSL_MIN (M, N) / 2) / gsl_vector_get (S, 0);
    size_t kref = 0;

    s += gsl_regls_tsvd (tol, x, &rnorm, &snorm, &rank, w);

    for (j = 0; j < N; ++j)
      {
        if (gsl_vector_get (S, j) > tol * gsl_vector_get (S, 0))
          ++kref;
        else
          gsl_vector_set (S, j, 0.0);
      }

    gsl_linalg_SV_solve (U, V, S, y, xref);

    gsl_test (rank != kref, "regls tsvd M=%lu N=%lu rank %lu vs %lu", (unsigned long) M, (unsigned long) N, (unsigned long) rank, (unsigned long) kref);
    for (i = 0; i < N; ++i)
      gsl_test_rel (gsl_vector_get (x, i), gsl_vector_get (xref, i), 1.0e-9,
                    "regls tsvd M=%lu N=%lu x(%lu)", (unsigned long) M, (unsigned long) N, (unsigned long) i);
  }

  gsl_matrix_free (X);
  gsl_vector_free (y);
  gsl_matrix_free (U);
  gsl_matrix_free (V);
  gsl_vector_free (S);
  gsl_vector_free (work);
  gsl_vector_free (x);
  gsl_vector_free (xref);
  gsl_regls_free (w);

  return s;
}

/* systems larger than the row blocks of the reductions (several blocks of data rows, of rows
   of L, and of rows of lambda L in the factor of a solution) */
static void
test_blocks (gsl_rng * r)
{
  const size_t N = 270, M = 600;
  int Lt;

  for (Lt = 0; Lt < 4; ++Lt)
    {
      problem pb;
      size_t i;

      pb.X = gsl_matrix_alloc (M, N);
      pb.y = gsl_vector_alloc (M);
      pb.wts = NULL;
      pb.Ltype = Lt;
      pb.d = gsl_vector_alloc (N);
      pb.L = NULL;
      pb.x0 = gsl_vector_alloc (N);

      random_matrix (pb.X, r);
      random_vector (pb.y, r, -1.0, 1.0);
      random_vector (pb.d, r, 0.5, 2.0);
      random_vector (pb.x0, r, -0.5, 0.5);

      if (Lt == 2)
        {
          pb.L = gsl_matrix_alloc (N + 300, N);
          random_matrix (pb.L, r);
          pb.name = "regls blocks L full P>N";
        }
      else if (Lt == 3)
        {
          pb.L = gsl_matrix_calloc (N - 1, N);
          for (i = 0; i < N - 1; ++i)
            {
              gsl_matrix_set (pb.L, i, i, -1.0);
              gsl_matrix_set (pb.L, i, i + 1, 1.0);
            }
          pb.name = "regls blocks L full P<N";
        }
      else
        {
          pb.name = (Lt == 0) ? "regls blocks L=I" : "regls blocks L=diag";
        }

      test_problem (&pb, 0, 1.0e-8);

      gsl_matrix_free (pb.X);
      gsl_vector_free (pb.y);
      gsl_vector_free (pb.d);
      if (pb.L)
        gsl_matrix_free (pb.L);
      gsl_vector_free (pb.x0);
    }
}

/*
 * Ill-conditioned L (square, of condition number 10^e). The solution, from
 * the QR factorization of [ R ; lambda L ], does not invert L: its gradient
 * X^T (y - X x) - lambda^2 L^T L x vanishes to rounding for any condition
 * number. The curves use the standard form, which inverts L, and lose
 * accuracy in proportion to cond(L): the L-curve norms agree with those of
 * the solution to about cond(L) eps.
 */
static void
test_illcond_L (gsl_rng * r)
{
  const size_t M = 40, N = 20;
  gsl_matrix * X = gsl_matrix_alloc (M, N);
  gsl_vector * y = gsl_vector_alloc (M);
  gsl_matrix * Q1 = gsl_matrix_alloc (N, N);
  gsl_matrix * Q2 = gsl_matrix_alloc (N, N);
  gsl_matrix * A = gsl_matrix_alloc (N, N);
  gsl_matrix * B = gsl_matrix_alloc (N, N);
  gsl_matrix * L = gsl_matrix_alloc (N, N);
  gsl_vector * tau = gsl_vector_alloc (N);
  gsl_vector * x = gsl_vector_alloc (N);
  gsl_vector * res = gsl_vector_alloc (M);
  gsl_vector * Lx = gsl_vector_alloc (N);
  gsl_vector * g = gsl_vector_alloc (N);
  gsl_vector * XTy = gsl_vector_alloc (N);
  gsl_regls_workspace * w = gsl_regls_alloc (N);
  const double lambda = 0.3;
  size_t i;
  int e;

  random_matrix (X, r);
  random_vector (y, r, -1.0, 1.0);

  /* random orthogonal matrices */
  random_matrix (A, r);
  gsl_linalg_QR_decomp (A, tau);
  gsl_linalg_QR_unpack (A, tau, Q1, B);
  random_matrix (A, r);
  gsl_linalg_QR_decomp (A, tau);
  gsl_linalg_QR_unpack (A, tau, Q2, B);

  gsl_blas_dgemv (CblasTrans, 1.0, X, y, 0.0, XTy);
  gsl_regls_set_dense (X, y, NULL, w);

  for (e = 0; e <= 10; e += 2)
    {
      const double cond = pow (10.0, (double) e);
      const double tol = 1.0e2 * cond * GSL_DBL_EPSILON;
      double rnorm, snorm, rv, sv;
      gsl_vector_view lv = gsl_vector_view_array ((double *) &lambda, 1);
      gsl_vector_view rvv = gsl_vector_view_array (&rv, 1);
      gsl_vector_view svv = gsl_vector_view_array (&sv, 1);
      int s = 0;

      /* L = Q1 diag(10^(-e i / (N-1))) Q2^T */
      gsl_matrix_memcpy (A, Q1);
      for (i = 0; i < N; ++i)
        {
          gsl_vector_view c = gsl_matrix_column (A, i);
          gsl_vector_scale (&c.vector, pow (10.0, -(double) e * (double) i / (N - 1.0)));
        }
      gsl_blas_dgemm (CblasNoTrans, CblasTrans, 1.0, A, Q2, 0.0, L);

      s += gsl_regls_set_L (L, w);
      s += gsl_regls_solve (lambda, x, &rnorm, &snorm, w);
      gsl_test (s, "regls cond(L)=1e%d solve", e);
      gsl_test_int ((int) gsl_regls_nparams (w), (int) N, "regls cond(L)=1e%d full rank", e);

      /* gradient of the solution */
      gsl_vector_memcpy (res, y);
      gsl_blas_dgemv (CblasNoTrans, -1.0, X, x, 1.0, res);
      gsl_blas_dgemv (CblasTrans, 1.0, X, res, 0.0, g);
      gsl_blas_dgemv (CblasNoTrans, 1.0, L, x, 0.0, Lx);
      gsl_blas_dgemv (CblasTrans, -lambda * lambda, L, Lx, 1.0, g);
      gsl_test_abs (gsl_blas_dnrm2 (g) / gsl_blas_dnrm2 (XTy), 0.0, 1.0e-12,
                    "regls cond(L)=1e%d gradient of the solution", e);

      gsl_test_rel (rnorm, gsl_blas_dnrm2 (res), 1.0e-12, "regls cond(L)=1e%d rnorm", e);
      gsl_test_rel (snorm, gsl_blas_dnrm2 (Lx), 1.0e-12, "regls cond(L)=1e%d snorm", e);

      /* the curves: accuracy cond(L) eps */
      s = gsl_regls_lcurve (&lv.vector, &rvv.vector, &svv.vector, w);
      gsl_test (s, "regls cond(L)=1e%d lcurve", e);
      gsl_test_rel (rv, rnorm, tol, "regls cond(L)=1e%d lcurve rnorm", e);
      gsl_test_rel (sv, snorm, tol, "regls cond(L)=1e%d lcurve snorm", e);
    }

  gsl_matrix_free (X);
  gsl_vector_free (y);
  gsl_matrix_free (Q1);
  gsl_matrix_free (Q2);
  gsl_matrix_free (A);
  gsl_matrix_free (B);
  gsl_matrix_free (L);
  gsl_vector_free (tau);
  gsl_vector_free (x);
  gsl_vector_free (res);
  gsl_vector_free (Lx);
  gsl_vector_free (g);
  gsl_vector_free (XTy);
  gsl_regls_free (w);
}

/*
 * The results do not depend on the scale of the data matrix (xs) or of the
 * right hand side (ys), up to the factors with which they scale
 */
static void
test_scaling (gsl_rng * r)
{
  const size_t M = 30, N = 8, ng = 30;
  const double scales[] = { 1.0, 1.0e-200, 1.0e-100, 1.0e100, 1.0e150 };
  gsl_matrix * X0 = gsl_matrix_alloc (M, N);
  gsl_vector * y0 = gsl_vector_alloc (M);
  gsl_matrix * X = gsl_matrix_alloc (M, N);
  gsl_vector * y = gsl_vector_alloc (M);
  gsl_matrix * L = gsl_matrix_calloc (N - 1, N);
  gsl_vector * x = gsl_vector_alloc (N);
  gsl_vector * grid = gsl_vector_alloc (ng);
  double ref[7];
  size_t i, k;
  int which, Lt;

  random_matrix (X0, r);
  random_vector (y0, r, -1.0, 1.0);

  for (i = 0; i < N - 1; ++i)
    {
      gsl_matrix_set (L, i, i, -1.0);
      gsl_matrix_set (L, i, i + 1, 1.0);
    }

  for (Lt = 0; Lt < 2; ++Lt)
    {
      for (which = 0; which < 2; ++which)
        {
          for (k = 0; k < sizeof (scales) / sizeof (scales[0]); ++k)
            {
              const double xs = (which == 0) ? scales[k] : 1.0;
              const double ys = (which == 1) ? scales[k] : 1.0;
              gsl_regls_workspace * w = gsl_regls_alloc (N);
              double smax, lam_gcv, G, lam_c, lam_ml, lml, rnorm, snorm, dof, lam_d, val[7];
              int edge, s = 0;
              size_t j;

              gsl_matrix_memcpy (X, X0);
              gsl_matrix_scale (X, xs);
              gsl_vector_memcpy (y, y0);
              gsl_vector_scale (y, ys);

              s += gsl_regls_set_dense (X, y, NULL, w);
              if (Lt == 1)
                s += gsl_regls_set_L (L, w);
              s += gsl_regls_smax (&smax, w);
              s += gsl_regls_lambda_grid (grid, w);
              s += gsl_regls_gcv_min (grid, &lam_gcv, &G, &edge, w);
              s += gsl_regls_lcurve_corner (grid, &lam_c, &edge, w);
              s += gsl_regls_ml_max (GSL_REGLS_NOISE_PROFILE, 0.0, grid, &lam_ml, &lml, &edge, w);
              s += gsl_regls_dof (0.1 * smax, &dof, w);
              s += gsl_regls_solve (0.1 * smax, x, &rnorm, &snorm, w);
              s += gsl_regls_discrep (rnorm, 1.0, &lam_d, w);

              gsl_test (s, "regls scaling L%d X*%g y*%g: status", Lt, xs, ys);

              val[0] = lam_gcv / smax;
              val[1] = lam_c / smax;
              val[2] = lam_ml / smax;
              val[3] = dof;
              val[4] = rnorm / ys;
              val[5] = snorm * xs / ys;
              val[6] = lam_d / smax;

              /* the discrepancy principle recovers the lambda of the residual */
              gsl_test_rel (val[6], 0.1, 1.0e-8, "regls scaling L%d X*%g y*%g: discrep", Lt, xs, ys);

              for (j = 0; j < 7; ++j)
                {
                  if (k == 0)
                    ref[j] = val[j];
                  else
                    /* the optima are located to about sqrt(eps) */
                    gsl_test_rel (val[j], ref[j], (j < 3) ? 1.0e-5 : 1.0e-8, "regls scaling L%d X*%g y*%g: quantity %lu",
                                  Lt, xs, ys, (unsigned long) j);
                }

              gsl_regls_free (w);
            }
        }
    }

  gsl_matrix_free (X0);
  gsl_vector_free (y0);
  gsl_matrix_free (X);
  gsl_vector_free (y);
  gsl_matrix_free (L);
  gsl_vector_free (x);
  gsl_vector_free (grid);
}

/*
 * Several right hand sides of a TSQR accumulation: after
 * gsl_regls_set_tsqr(), each right hand side selected with
 * gsl_regls_select_rhs() gives the results of a workspace set with that
 * right hand side alone (gsl_regls_set_reduced())
 */
static void
test_multi_rhs (gsl_rng * r)
{
  const size_t M = 40, N = 9, K = 4, ng = 12;
  gsl_matrix * AB = gsl_matrix_alloc (M, N + K);
  gsl_matrix * L = gsl_matrix_calloc (N - 1, N);
  gsl_vector * x0 = gsl_vector_alloc (N);
  gsl_vector * x = gsl_vector_alloc (N);
  gsl_vector * x1 = gsl_vector_alloc (N);
  gsl_vector * grid = gsl_vector_alloc (ng);
  gsl_vector * v = gsl_vector_alloc (ng);
  gsl_vector * v1 = gsl_vector_alloc (ng);
  gsl_tsqr_workspace * t = gsl_tsqr_alloc (N, K);
  size_t i, j, rank, rank1;
  int Lt, pass;

  random_matrix (AB, r);
  random_vector (x0, r, -0.5, 0.5);

  for (i = 0; i < N - 1; ++i)
    {
      gsl_matrix_set (L, i, i, -1.0);
      gsl_matrix_set (L, i, i + 1, 1.0);
    }

  gsl_tsqr_accumulate (AB, t);

  /* L = I without prior, and first differences (null space) with a prior */
  for (Lt = 0; Lt < 2; ++Lt)
    {
      gsl_regls_workspace * w = gsl_regls_alloc (N);
      const gsl_matrix * Rt = gsl_tsqr_matrix_ptr (t);
      gsl_matrix_const_view R = gsl_matrix_const_submatrix (Rt, 0, 0, N, N);
      int s = 0;

      s += gsl_regls_set_tsqr (t, 1, w);
      gsl_test_int ((int) gsl_regls_nrhs (w), (int) K, "regls multi rhs L%d: number of right hand sides", Lt);

      if (Lt == 1)
        {
          s += gsl_regls_set_L (L, w);
          s += gsl_regls_set_prior (x0, w);
        }

      s += gsl_regls_lambda_grid (grid, w);

      /* two passes over the right hand sides, the second in reverse order */
      for (pass = 0; pass < 2; ++pass)
        {
          for (j = 0; j < K; ++j)
            {
              const size_t k = (pass == 0) ? j : K - 1 - j;
              gsl_regls_workspace * w1 = gsl_regls_alloc (N);
              gsl_vector_const_view z = gsl_matrix_const_subcolumn (Rt, N + k, 0, N);
              double rnorm, snorm, rnorm1, snorm1, lam, lam1, G, G1;
              int edge, edge1;

              s += gsl_regls_set_reduced (&R.matrix, &z.vector, gsl_tsqr_rnorm (k, t), gsl_tsqr_nrows (t), w1);
              gsl_test_int ((int) gsl_regls_nrhs (w1), 1, "regls multi rhs L%d: one right hand side", Lt);

              if (Lt == 1)
                {
                  s += gsl_regls_set_L (L, w1);
                  s += gsl_regls_set_prior (x0, w1);
                }

              s += gsl_regls_select_rhs (k, w);

              s += gsl_regls_solve (0.2, x, &rnorm, &snorm, w);
              s += gsl_regls_solve (0.2, x1, &rnorm1, &snorm1, w1);
              gsl_test_rel (rnorm, rnorm1, 1.0e-12, "regls multi rhs L%d rhs %lu pass %d: rnorm", Lt, (unsigned long) k, pass);
              gsl_test_rel (snorm, snorm1, 1.0e-12, "regls multi rhs L%d rhs %lu pass %d: snorm", Lt, (unsigned long) k, pass);
              for (i = 0; i < N; ++i)
                gsl_test_rel (gsl_vector_get (x, i), gsl_vector_get (x1, i), 1.0e-10, "regls multi rhs L%d rhs %lu pass %d: x[%lu]",
                              Lt, (unsigned long) k, pass, (unsigned long) i);

              s += gsl_regls_gcv_curve (grid, v, w);
              s += gsl_regls_gcv_curve (grid, v1, w1);
              for (i = 0; i < ng; ++i)
                gsl_test_rel (gsl_vector_get (v, i), gsl_vector_get (v1, i), 1.0e-9, "regls multi rhs L%d rhs %lu pass %d: gcv[%lu]",
                              Lt, (unsigned long) k, pass, (unsigned long) i);

              s += gsl_regls_ml_curve (GSL_REGLS_NOISE_PROFILE, 0.0, grid, v, w);
              s += gsl_regls_ml_curve (GSL_REGLS_NOISE_PROFILE, 0.0, grid, v1, w1);
              for (i = 0; i < ng; ++i)
                gsl_test_rel (gsl_vector_get (v, i), gsl_vector_get (v1, i), 1.0e-9, "regls multi rhs L%d rhs %lu pass %d: logml[%lu]",
                              Lt, (unsigned long) k, pass, (unsigned long) i);

              s += gsl_regls_gcv_min (grid, &lam, &G, &edge, w);
              s += gsl_regls_gcv_min (grid, &lam1, &G1, &edge1, w1);
              gsl_test_rel (G, G1, 1.0e-9, "regls multi rhs L%d rhs %lu pass %d: gcv minimum", Lt, (unsigned long) k, pass);

              /* truncated SVD (singular vectors) */
              s += gsl_regls_tsvd (1.0e-3, x, &rnorm, &snorm, &rank, w);
              s += gsl_regls_tsvd (1.0e-3, x1, &rnorm1, &snorm1, &rank1, w1);
              gsl_test_int ((int) rank, (int) rank1, "regls multi rhs L%d rhs %lu pass %d: tsvd rank", Lt, (unsigned long) k, pass);
              for (i = 0; i < N; ++i)
                gsl_test_rel (gsl_vector_get (x, i), gsl_vector_get (x1, i), 1.0e-9, "regls multi rhs L%d rhs %lu pass %d: tsvd x[%lu]",
                              Lt, (unsigned long) k, pass, (unsigned long) i);

              gsl_regls_free (w1);
            }
        }

      gsl_test (s, "regls multi rhs L%d: calls", Lt);

      /* errors */
      {
        gsl_error_handler_t * old = gsl_set_error_handler_off ();
        gsl_test_int (gsl_regls_select_rhs (K, w), GSL_EINVAL, "regls multi rhs: index out of range");
        gsl_set_error_handler (old);
      }

      gsl_regls_free (w);
    }

  gsl_matrix_free (AB);
  gsl_matrix_free (L);
  gsl_vector_free (x0);
  gsl_vector_free (x);
  gsl_vector_free (x1);
  gsl_vector_free (grid);
  gsl_vector_free (v);
  gsl_vector_free (v1);
  gsl_tsqr_free (t);
}

/* error returns, and the state of the workspace across changes of L, x0 and the system */
static void
test_errors_state (gsl_rng * r)
{
  const size_t M = 20, N = 6;
  gsl_matrix * X = gsl_matrix_alloc (M, N);
  gsl_vector * y = gsl_vector_alloc (M);
  gsl_matrix * L = gsl_matrix_calloc (N - 1, N);
  gsl_vector * d = gsl_vector_calloc (N);
  gsl_vector * x0 = gsl_vector_alloc (N);
  gsl_vector * x = gsl_vector_alloc (N);
  gsl_vector * x1 = gsl_vector_alloc (N);
  gsl_vector * grid = gsl_vector_alloc (10);
  gsl_vector * v1 = gsl_vector_alloc (10);
  gsl_vector * v2 = gsl_vector_alloc (10);
  gsl_matrix * C = gsl_matrix_alloc (N, N);
  gsl_regls_workspace * w = gsl_regls_alloc (N);
  gsl_regls_workspace * w1 = gsl_regls_alloc (N);
  gsl_error_handler_t * old = gsl_set_error_handler_off ();
  double rnorm, snorm, rnorm1, snorm1, lam, G;
  int edge;
  size_t i;

  random_matrix (X, r);
  random_vector (y, r, -1.0, 1.0);
  random_vector (x0, r, -0.5, 0.5);

  /* no system set */
  gsl_test_int (gsl_regls_solve (0.1, x, &rnorm, &snorm, w), GSL_EINVAL, "regls solve, no system");
  gsl_test_int (gsl_regls_gcv_curve (grid, v1, w), GSL_EINVAL, "regls gcv, no system");
  gsl_test_int (gsl_regls_covar (0.1, C, w), GSL_EINVAL, "regls covar, no system");

  /* zero regularization matrices */
  gsl_test_int (gsl_regls_set_L (L, w), GSL_EINVAL, "regls set_L zero matrix");
  gsl_test_int (gsl_regls_set_L_diag (d, w), GSL_EINVAL, "regls set_L_diag zero");
  gsl_vector_set (d, 0, -1.0);
  gsl_test_int (gsl_regls_set_L_diag (d, w), GSL_EDOM, "regls set_L_diag negative");

  /* the data do not determine the null space of L: X has a zero last column,
     and L (the first N-1 rows of the identity) does not penalize x_{N-1} */
  {
    gsl_matrix * X2 = gsl_matrix_alloc (M, N);
    gsl_vector_view c = gsl_matrix_column (X2, N - 1);

    gsl_matrix_memcpy (X2, X);
    gsl_vector_set_zero (&c.vector);

    for (i = 0; i < N - 1; ++i)
      gsl_matrix_set (L, i, i, 1.0);

    gsl_regls_set_dense (X2, y, NULL, w);
    gsl_test_int (gsl_regls_set_L (L, w), GSL_SUCCESS, "regls set_L");
    gsl_test_int (gsl_regls_solve (0.1, x, &rnorm, &snorm, w), GSL_ESING, "regls solve, unidentifiable null space");
    gsl_test_int (gsl_regls_lambda_grid (grid, w), GSL_ESING, "regls lambda_grid, unidentifiable null space");
    gsl_test_int (gsl_regls_dof (0.1, &G, w), GSL_ESING, "regls dof, unidentifiable null space");
    gsl_test_int (gsl_regls_covar (0.1, C, w), GSL_ESING, "regls covar, unidentifiable null space");
    gsl_test_int ((int) gsl_regls_nparams (w), (int) N - 1, "regls nparams (rank of L), unidentifiable null space");

    /* the same L with data that determine x_{N-1} */
    gsl_regls_set_dense (X, y, NULL, w);
    gsl_test_int (gsl_regls_solve (0.1, x, &rnorm, &snorm, w), GSL_SUCCESS, "regls solve after new data");
    gsl_test_int ((int) gsl_regls_nparams (w), (int) N - 1, "regls nparams of L with N-1 rows");

    gsl_matrix_free (X2);
  }

  /* singular covariance: lambda = 0 with fewer data than parameters */
  {
    gsl_matrix_const_view X3 = gsl_matrix_const_submatrix (X, 0, 0, N - 2, N);
    gsl_vector_const_view y3 = gsl_vector_const_subvector (y, 0, N - 2);

    gsl_regls_set_dense (&X3.matrix, &y3.vector, NULL, w);
    gsl_regls_set_L_identity (w);
    gsl_test_int (gsl_regls_covar (0.0, C, w), GSL_ESING, "regls covar singular");
    gsl_test_int (gsl_regls_covar (0.1, C, w), GSL_SUCCESS, "regls covar regularized");
  }

  /*
   * state: a workspace that has been through other systems, regularization
   * matrices, priors and calls gives the results of a fresh one
   */
  {
    int s = 0;

    s += gsl_regls_set_dense (X, y, NULL, w);
    s += gsl_regls_set_L (L, w);
    s += gsl_regls_lambda_grid (grid, w);
    s += gsl_regls_gcv_curve (grid, v1, w);
    s += gsl_regls_solve (0.3, x, &rnorm, &snorm, w);       /* factor after the curves */
    s += gsl_regls_tsvd (0.0, x, &rnorm, &snorm, &i, w);    /* full SVD */
    s += gsl_regls_set_prior (x0, w);
    s += gsl_regls_gcv_curve (grid, v1, w);                 /* curves after a new prior */
    s += gsl_regls_gcv_min (grid, &lam, &G, &edge, w);
    s += gsl_regls_solve (0.3, x, &rnorm, &snorm, w);
    s += gsl_regls_covar (0.3, C, w);                       /* reuses the factor */
    s += gsl_regls_gcv_curve (grid, v1, w);

    s += gsl_regls_set_dense (X, y, NULL, w1);
    s += gsl_regls_set_L (L, w1);
    s += gsl_regls_set_prior (x0, w1);
    s += gsl_regls_solve (0.3, x1, &rnorm1, &snorm1, w1);
    s += gsl_regls_gcv_curve (grid, v2, w1);

    gsl_test (s, "regls state: calls");
    gsl_test_rel (rnorm, rnorm1, 1.0e-12, "regls state: rnorm");
    gsl_test_rel (snorm, snorm1, 1.0e-12, "regls state: snorm");

    for (i = 0; i < N; ++i)
      gsl_test_rel (gsl_vector_get (x, i), gsl_vector_get (x1, i), 1.0e-10, "regls state: x[%lu]", (unsigned long) i);

    for (i = 0; i < grid->size; ++i)
      gsl_test_rel (gsl_vector_get (v1, i), gsl_vector_get (v2, i), 1.0e-10, "regls state: gcv[%lu]", (unsigned long) i);

    /* identity after a general L, prior removed */
    s = gsl_regls_set_L_identity (w);
    s += gsl_regls_set_prior (NULL, w);
    s += gsl_regls_solve (0.3, x, &rnorm, &snorm, w);
    s += gsl_regls_gcv_curve (grid, v1, w);

    gsl_regls_free (w1);
    w1 = gsl_regls_alloc (N);
    s += gsl_regls_set_dense (X, y, NULL, w1);
    s += gsl_regls_solve (0.3, x1, &rnorm1, &snorm1, w1);
    s += gsl_regls_gcv_curve (grid, v2, w1);

    gsl_test (s, "regls state 2: calls");
    gsl_test_rel (snorm, snorm1, 1.0e-12, "regls state 2: snorm");

    for (i = 0; i < N; ++i)
      gsl_test_rel (gsl_vector_get (x, i), gsl_vector_get (x1, i), 1.0e-10, "regls state 2: x[%lu]", (unsigned long) i);

    for (i = 0; i < grid->size; ++i)
      gsl_test_rel (gsl_vector_get (v1, i), gsl_vector_get (v2, i), 1.0e-10, "regls state 2: gcv[%lu]", (unsigned long) i);
  }

  gsl_set_error_handler (old);

  gsl_matrix_free (X);
  gsl_vector_free (y);
  gsl_matrix_free (L);
  gsl_vector_free (d);
  gsl_vector_free (x0);
  gsl_vector_free (x);
  gsl_vector_free (x1);
  gsl_vector_free (grid);
  gsl_vector_free (v1);
  gsl_vector_free (v2);
  gsl_matrix_free (C);
  gsl_regls_free (w);
  gsl_regls_free (w1);
}

#include "test_complex.c"

/*
gsl_regls_L_deriv(): the stencils of low orders, L_k applied to the powers
t^m on the integer grid (exactly 0 for m < k and k! for m = k), the
coefficients for k up to 54 against Pascal's triangle, and the size checks
*/
/*
resolution matrix: Rm = I for lambda = 0 and full column rank, and
Rm v = v for v in the null space of L (L = second differences: v linear)
*/
static void
test_resolution (gsl_rng * r)
{
  const size_t M = 15, N = 8;
  gsl_matrix * X = gsl_matrix_alloc (M, N);
  gsl_vector * y = gsl_vector_alloc (M);
  gsl_matrix * L = gsl_matrix_alloc (N - 2, N);
  gsl_matrix * Rm = gsl_matrix_alloc (N, N);
  gsl_vector * v = gsl_vector_alloc (N);
  gsl_vector * Rv = gsl_vector_alloc (N);
  gsl_regls_workspace * w = gsl_regls_alloc (N);
  double e = 0.0;
  size_t i, j, k;

  random_matrix (X, r);
  random_vector (y, r, -1.0, 1.0);
  gsl_regls_L_deriv (2, L);

  gsl_regls_set_dense (X, y, NULL, w);
  gsl_regls_set_L (L, w);

  gsl_test (gsl_regls_resolution (0.0, Rm, w), "regls resolution lambda=0 status");
  for (i = 0; i < N; ++i)
    for (j = 0; j < N; ++j)
      e = GSL_MAX (e, fabs (gsl_matrix_get (Rm, i, j) - (double) (i == j)));
  gsl_test (!(e < 1.0e-12), "regls resolution lambda=0: |Rm - I| = %g", e);

  for (k = 0; k < 3; ++k)
    {
      const double lambda = pow (10.0, (double) k);

      gsl_regls_resolution (lambda, Rm, w);

      for (j = 0; j < 2; ++j)
        {
          for (i = 0; i < N; ++i)
            gsl_vector_set (v, i, (j == 0) ? 1.0 : (double) i);

          gsl_blas_dgemv (CblasNoTrans, 1.0, Rm, v, 0.0, Rv);
          gsl_vector_sub (Rv, v);
          e = gsl_blas_dnrm2 (Rv) / gsl_blas_dnrm2 (v);
          gsl_test (!(e < 1.0e-10), "regls resolution lambda=%g: null space vector %lu, error %g",
                    lambda, (unsigned long) j, e);
        }
    }

  gsl_matrix_free (X);
  gsl_vector_free (y);
  gsl_matrix_free (L);
  gsl_matrix_free (Rm);
  gsl_vector_free (v);
  gsl_vector_free (Rv);
  gsl_regls_free (w);
}

static void
test_L_deriv (void)
{
  const double stencil[5][5] = { { 1, 0, 0, 0, 0 }, { -1, 1, 0, 0, 0 }, { 1, -2, 1, 0, 0 },
                                 { -1, 3, -3, 1, 0 }, { 1, -4, 6, -4, 1 } };
  const size_t N = 20;
  size_t k, i, j, m;

  for (k = 0; k <= 4; ++k)
    {
      gsl_matrix * L = gsl_matrix_alloc (N - k, N);
      int ok = 1;

      gsl_test (gsl_regls_L_deriv (k, L), "regls L_deriv k=%lu status", (unsigned long) k);

      for (i = 0; i < N - k; ++i)
        for (j = 0; j < N; ++j)
          {
            const double e = (j >= i && j <= i + k) ? stencil[k][j - i] : 0.0;
            ok &= (gsl_matrix_get (L, i, j) == e);
          }

      gsl_test (!ok, "regls L_deriv k=%lu stencil", (unsigned long) k);
      gsl_matrix_free (L);
    }

  for (k = 1; k <= 6; ++k)
    {
      gsl_matrix * L = gsl_matrix_alloc (N - k, N);
      gsl_vector * v = gsl_vector_alloc (N);
      gsl_vector * Lv = gsl_vector_alloc (N - k);
      double kfact = 1.0;

      for (i = 2; i <= k; ++i)
        kfact *= (double) i;

      gsl_regls_L_deriv (k, L);

      for (m = 0; m <= k; ++m)
        {
          int ok = 1;

          for (i = 0; i < N; ++i)
            gsl_vector_set (v, i, gsl_pow_uint ((double) i, (unsigned int) m));

          gsl_blas_dgemv (CblasNoTrans, 1.0, L, v, 0.0, Lv);

          for (i = 0; i < N - k; ++i)
            ok &= (gsl_vector_get (Lv, i) == ((m < k) ? 0.0 : kfact));

          gsl_test (!ok, "regls L_deriv k=%lu applied to t^%lu", (unsigned long) k, (unsigned long) m);
        }

      gsl_matrix_free (L);
      gsl_vector_free (v);
      gsl_vector_free (Lv);
    }

  /* coefficients against Pascal's triangle (sums of integers below 2^53) */
  {
    const size_t kmax = 54;
    gsl_vector * row = gsl_vector_calloc (kmax + 1);
    gsl_matrix * L = gsl_matrix_alloc (1, kmax + 1);

    gsl_vector_set (row, 0, 1.0);

    for (k = 1; k <= kmax; ++k)
      {
        gsl_matrix_view Lk = gsl_matrix_submatrix (L, 0, 0, 1, k + 1);
        int ok = 1;

        for (j = k; j > 0; --j)
          gsl_vector_set (row, j, gsl_vector_get (row, j) + gsl_vector_get (row, j - 1));

        gsl_regls_L_deriv (k, &Lk.matrix);

        for (j = 0; j <= k; ++j)
          {
            const double sign = ((k - j) % 2 == 0) ? 1.0 : -1.0;
            ok &= (gsl_matrix_get (&Lk.matrix, 0, j) == sign * gsl_vector_get (row, j));
          }

        gsl_test (!ok, "regls L_deriv k=%lu binomial coefficients", (unsigned long) k);
      }

    gsl_vector_free (row);
    gsl_matrix_free (L);
  }

  /* sizes */
  {
    gsl_matrix * L1 = gsl_matrix_alloc (N - 1, N);
    gsl_matrix * L2 = gsl_matrix_alloc (3, 3);
    gsl_error_handler_t * old = gsl_set_error_handler_off ();

    gsl_test_int (gsl_regls_L_deriv (2, L1), GSL_EBADLEN, "regls L_deriv wrong number of rows");
    gsl_test_int (gsl_regls_L_deriv (3, L2), GSL_EBADLEN, "regls L_deriv k >= N");

    gsl_set_error_handler (old);
    gsl_matrix_free (L1);
    gsl_matrix_free (L2);
  }
}

int
main (void)
{
  gsl_rng * r = gsl_rng_alloc (gsl_rng_default);
  const size_t ps[] = { 1, 4, 13, 30 };
  const char * Lnames[] = { "L=I", "L=diag", "L full P>N", "L full P<N", "L P>N rank deficient",
                            "L P<N rank deficient", "L=diag with zeros" };
  size_t ip, in;
  int Lt, m;

  gsl_ieee_env_setup ();

  for (ip = 0; ip < sizeof (ps) / sizeof (ps[0]); ++ip)
    {
      const size_t N = ps[ip];
      size_t ns[3];

      ns[0] = 3 * N + 5;    /* tall */
      ns[1] = N;            /* square */
      ns[2] = (N + 1) / 2;  /* underdetermined */

      for (in = 0; in < 3; ++in)
        {
          const size_t M = ns[in];

          if (M == 0)
            continue;

          for (Lt = 0; Lt < 7; ++Lt)
            {
              char name[128];
              problem pb;
              int weighted_rows;

              if (Lt >= 3 && N < 2)
                continue;

              /* null space of L of dimension 2: N >= 3, and more than 2 data rows (2
                 determine the null space, leaving none for the regularized part) */
              if (Lt >= 5 && (N < 3 || M < 3))
                continue;

              for (weighted_rows = 0; weighted_rows < 2; ++weighted_rows)
                {
                  pb.X = gsl_matrix_alloc (M, N);
                  pb.y = gsl_vector_alloc (M);
                  pb.wts = weighted_rows ? gsl_vector_alloc (M) : NULL;
                  pb.Ltype = Lt;
                  pb.d = gsl_vector_alloc (N);
                  pb.L = NULL;
                  pb.x0 = gsl_vector_alloc (N);

                  random_matrix (pb.X, r);
                  random_vector (pb.y, r, -1.0, 1.0);
                  random_vector (pb.d, r, 0.5, 2.0);
                  random_vector (pb.x0, r, -0.5, 0.5);
                  if (pb.wts)
                    random_vector (pb.wts, r, 0.5, 2.0);

                  if (Lt == 2)
                    {
                      pb.L = gsl_matrix_alloc (N + 2, N);
                      random_matrix (pb.L, r);
                    }
                  else if (Lt == 3)
                    {
                      /* first differences: null space = constants */
                      size_t i;

                      pb.L = gsl_matrix_calloc (N - 1, N);
                      for (i = 0; i < N - 1; ++i)
                        {
                          gsl_matrix_set (pb.L, i, i, -1.0);
                          gsl_matrix_set (pb.L, i, i + 1, 1.0);
                        }
                    }

                  else if (Lt == 4)
                    {
                      /* first differences, repeated, and zero rows: rank N - 1 */
                      size_t i;

                      pb.L = gsl_matrix_calloc (2 * N + 1, N);
                      for (i = 0; i < N - 1; ++i)
                        {
                          gsl_matrix_set (pb.L, i, i, -1.0);
                          gsl_matrix_set (pb.L, i, i + 1, 1.0);
                          gsl_matrix_set (pb.L, N + 1 + i, i, 0.5);
                          gsl_matrix_set (pb.L, N + 1 + i, i + 1, -0.5);
                        }
                    }
                  else if (Lt == 5)
                    {
                      /* first differences of x_1 .. x_{N-1}, the first one twice: rank N - 2 */
                      size_t i;

                      pb.L = gsl_matrix_calloc (N - 1, N);
                      for (i = 0; i < N - 2; ++i)
                        {
                          gsl_matrix_set (pb.L, i + 1, i + 1, -1.0);
                          gsl_matrix_set (pb.L, i + 1, i + 2, 1.0);
                        }

                      gsl_matrix_set (pb.L, 0, 1, -1.0);
                      gsl_matrix_set (pb.L, 0, 2, 1.0);
                    }
                  else if (Lt == 6)
                    {
                      gsl_vector_set (pb.d, 0, 0.0);
                      gsl_vector_set (pb.d, N - 1, 0.0);
                    }

                  sprintf (name, "regls M=%lu N=%lu %s%s", (unsigned long) M, (unsigned long) N, Lnames[Lt], weighted_rows ? " weighted" : "");
                  pb.name = name;

                  for (m = 0; m < 4; ++m)
                    {
                      if (m == 2 && M < N)
                        continue;   /* reduced from QR: M >= N */

                      test_problem (&pb, m, 1.0e-8);
                    }

                  gsl_matrix_free (pb.X);
                  gsl_vector_free (pb.y);
                  if (pb.wts)
                    gsl_vector_free (pb.wts);
                  gsl_vector_free (pb.d);
                  if (pb.L)
                    gsl_matrix_free (pb.L);
                  gsl_vector_free (pb.x0);
                }
            }
        }

      test_tsvd (3 * N + 5, N, r);
      if (N > 1)
        test_tsvd (N / 2 + 1, N, r);   /* underdetermined: minimum norm solution */
    }

  test_blocks (r);
  test_illcond_L (r);
  test_scaling (r);
  test_multi_rhs (r);
  test_errors_state (r);
  test_L_deriv ();
  test_resolution (r);
  test_complex (r);

  gsl_rng_free (r);

  exit (gsl_test_summary ());
}
