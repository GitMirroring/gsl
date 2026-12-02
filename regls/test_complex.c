/* regls/test_complex.c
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
 * Tests of the complex functions (included by test.c), against the real
 * functions on the real problem of twice the size: with
 *
 *   E(A) = [ Re A  -Im A ]     e(v) = [ Re v ]
 *          [ Im A   Re A ]            [ Im v ]
 *
 * || y - X x || = || e(y) - E(X) e(x) || and || L x || = || E(L) e(x) ||, so
 * that the complex problem and the real problem (E(X), e(y), E(L), e(x0))
 * have the same solutions e(x), residual and solution norms, L-curve,
 * curvature and optima of lambda. Every singular value of the complex
 * standard form is a double singular value of the real one, so that the
 * real trace and number of parameters are twice the complex ones, the real
 * GCV function is a quarter of the complex one, |beta_i|^2 is the sum of the
 * squares of the two real coefficients, and the covariance matrix of the
 * real problem is E(C). The circular complex noise of variance sigma^2 is
 * real noise of variance sigma^2 / 2 in each component: the complex
 * marginal likelihood is the real one with sigma / sqrt(2).
 */

typedef struct
{
  const char * name;
  gsl_matrix_complex * X;
  gsl_vector_complex * y;
  gsl_vector * wts;
  int Ltype;                 /* as in problem */
  gsl_vector * d;
  gsl_matrix_complex * L;
  gsl_vector_complex * x0;
} cproblem;

static void
crandom_matrix (gsl_matrix_complex * m, gsl_rng * r)
{
  size_t i, j;

  for (i = 0; i < m->size1; ++i)
    for (j = 0; j < m->size2; ++j)
      gsl_matrix_complex_set (m, i, j, gsl_complex_rect (2.0 * gsl_rng_uniform (r) - 1.0,
                                                         2.0 * gsl_rng_uniform (r) - 1.0));
}

static void
crandom_vector (gsl_vector_complex * v, gsl_rng * r, const double a)
{
  size_t i;

  for (i = 0; i < v->size; ++i)
    gsl_vector_complex_set (v, i, gsl_complex_rect (a * (2.0 * gsl_rng_uniform (r) - 1.0),
                                                    a * (2.0 * gsl_rng_uniform (r) - 1.0)));
}

/* the real embedding E(A), 2m-by-2n */
static gsl_matrix *
embed_matrix (const gsl_matrix_complex * A)
{
  const size_t m = A->size1, n = A->size2;
  gsl_matrix * E = gsl_matrix_alloc (2 * m, 2 * n);
  size_t i, j;

  for (i = 0; i < m; ++i)
    {
      for (j = 0; j < n; ++j)
        {
          const gsl_complex a = gsl_matrix_complex_get (A, i, j);

          gsl_matrix_set (E, i, j, GSL_REAL (a));
          gsl_matrix_set (E, i, n + j, -GSL_IMAG (a));
          gsl_matrix_set (E, m + i, j, GSL_IMAG (a));
          gsl_matrix_set (E, m + i, n + j, GSL_REAL (a));
        }
    }

  return E;
}

/* e(v), length 2n */
static gsl_vector *
embed_vector (const gsl_vector_complex * v)
{
  const size_t n = v->size;
  gsl_vector * e = gsl_vector_alloc (2 * n);
  size_t i;

  for (i = 0; i < n; ++i)
    {
      gsl_vector_set (e, i, GSL_REAL (gsl_vector_complex_get (v, i)));
      gsl_vector_set (e, n + i, GSL_IMAG (gsl_vector_complex_get (v, i)));
    }

  return e;
}

/* [ v ; v ] */
static gsl_vector *
double_vector (const gsl_vector * v)
{
  const size_t n = v->size;
  gsl_vector * e = gsl_vector_alloc (2 * n);
  gsl_vector_view e1 = gsl_vector_subvector (e, 0, n);
  gsl_vector_view e2 = gsl_vector_subvector (e, n, n);

  gsl_vector_memcpy (&e1.vector, v);
  gsl_vector_memcpy (&e2.vector, v);

  return e;
}

static void
cweighted (const cproblem * pb, gsl_matrix_complex * Xw, gsl_vector_complex * yw)
{
  size_t i;

  gsl_matrix_complex_memcpy (Xw, pb->X);
  gsl_vector_complex_memcpy (yw, pb->y);

  if (pb->wts)
    {
      for (i = 0; i < pb->X->size1; ++i)
        {
          const double sw = sqrt (gsl_vector_get (pb->wts, i));
          gsl_vector_complex_view row = gsl_matrix_complex_row (Xw, i);

          gsl_blas_zdscal (sw, &row.vector);
          gsl_vector_complex_set (yw, i, gsl_complex_mul_real (gsl_vector_complex_get (yw, i), sw));
        }
    }
}

/* set the complex system with method m: 0 dense, 1 TSQR, 2 reduced from a QR
   decomposition (M >= N), 3 reduced, not triangular */
static int
cset_system (const cproblem * pb, const int m, gsl_regls_complex_workspace * w)
{
  const size_t M = pb->X->size1, N = pb->X->size2;
  int s = 0;

  if (m == 0)
    {
      s += gsl_regls_complex_set_dense (pb->X, pb->y, pb->wts, w);
    }
  else if (m == 1)
    {
      gsl_tsqr_complex_workspace * t = gsl_tsqr_complex_alloc (N, 1);
      gsl_matrix_complex * AB = gsl_matrix_complex_alloc (M, N + 1);
      gsl_matrix_complex_view A = gsl_matrix_complex_submatrix (AB, 0, 0, M, N);
      gsl_vector_complex_view b = gsl_matrix_complex_column (AB, N);
      size_t i;

      cweighted (pb, &A.matrix, &b.vector);

      for (i = 0; i < M; i += 5)
        {
          gsl_matrix_complex_view blk = gsl_matrix_complex_submatrix (AB, i, 0, GSL_MIN (5, M - i), N + 1);
          s += gsl_tsqr_complex_accumulate (&blk.matrix, t);
        }

      s += gsl_regls_complex_set_tsqr (t, 0, w);

      gsl_tsqr_complex_free (t);
      gsl_matrix_complex_free (AB);
    }
  else if (m == 3)
    {
      gsl_matrix_complex * Xw = gsl_matrix_complex_alloc (M, N);
      gsl_vector_complex * yw = gsl_vector_complex_alloc (M);

      cweighted (pb, Xw, yw);
      s += gsl_regls_complex_set_reduced (Xw, yw, 0.0, M, w);

      gsl_matrix_complex_free (Xw);
      gsl_vector_complex_free (yw);
    }
  else
    {
      gsl_matrix_complex * QR = gsl_matrix_complex_alloc (M, N);
      gsl_vector_complex * yw = gsl_vector_complex_alloc (M);
      gsl_matrix_complex * T = gsl_matrix_complex_alloc (N, N);
      gsl_matrix_complex * R = gsl_matrix_complex_calloc (N, N);
      gsl_vector_complex * work = gsl_vector_complex_alloc (N);
      gsl_vector_complex_view z = gsl_vector_complex_subvector (yw, 0, N);
      double rho = 0.0;

      cweighted (pb, QR, yw);
      gsl_linalg_complex_QR_decomp_r (QR, T);
      gsl_linalg_complex_QR_QHvec_r (QR, T, yw, work);
      {
        gsl_matrix_complex_view R1 = gsl_matrix_complex_submatrix (QR, 0, 0, N, N);
        gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, R, &R1.matrix);
      }

      if (M > N)
        {
          gsl_vector_complex_view rr = gsl_vector_complex_subvector (yw, N, M - N);
          rho = gsl_blas_dznrm2 (&rr.vector);
        }

      s += gsl_regls_complex_set_reduced (R, &z.vector, rho, M, w);

      gsl_matrix_complex_free (QR);
      gsl_vector_complex_free (yw);
      gsl_matrix_complex_free (T);
      gsl_matrix_complex_free (R);
      gsl_vector_complex_free (work);
    }

  if (pb->Ltype == 0)
    s += gsl_regls_complex_set_L_identity (w);
  else if (pb->Ltype == 1 || pb->Ltype == 6)
    s += gsl_regls_complex_set_L_diag (pb->d, w);
  else
    s += gsl_regls_complex_set_L (pb->L, w);

  s += gsl_regls_complex_set_prior (pb->x0, w);

  return s;
}

/* the real problem (E(X), e(y), weights twice, E(L) or [ d ; d ], e(x0)) */
static int
rset_embedded (const cproblem * pb, gsl_regls_workspace * w)
{
  gsl_matrix * Xr = embed_matrix (pb->X);
  gsl_vector * yr = embed_vector (pb->y);
  gsl_vector * wr = pb->wts ? double_vector (pb->wts) : NULL;
  gsl_vector * x0r = embed_vector (pb->x0);
  int s = 0;

  s += gsl_regls_set_dense (Xr, yr, wr, w);

  if (pb->Ltype == 0)
    {
      s += gsl_regls_set_L_identity (w);
    }
  else if (pb->Ltype == 1 || pb->Ltype == 6)
    {
      gsl_vector * dr = double_vector (pb->d);
      s += gsl_regls_set_L_diag (dr, w);
      gsl_vector_free (dr);
    }
  else
    {
      gsl_matrix * Lr = embed_matrix (pb->L);
      s += gsl_regls_set_L (Lr, w);
      gsl_matrix_free (Lr);
    }

  s += gsl_regls_set_prior (x0r, w);

  gsl_matrix_free (Xr);
  gsl_vector_free (yr);
  if (wr)
    gsl_vector_free (wr);
  gsl_vector_free (x0r);

  return s;
}

static int
test_cproblem (const cproblem * pb, const int m, const double tol)
{
  const size_t N = pb->X->size2;
  const double lambdas[] = { 0.0, 1.0e-3, 0.1, 1.0, 10.0 };
  gsl_regls_complex_workspace * wc = gsl_regls_complex_alloc (N);
  gsl_regls_workspace * wr = gsl_regls_alloc (2 * N);
  gsl_vector_complex * x = gsl_vector_complex_alloc (N);
  gsl_vector * xr = gsl_vector_alloc (2 * N);
  gsl_matrix_complex * C = gsl_matrix_complex_alloc (N, N);
  gsl_matrix * Cr = gsl_matrix_alloc (2 * N, 2 * N);
  gsl_error_handler_t * old;
  char desc[256];
  size_t il, i, j, ns, nsr;
  int status_c, status_r;

  sprintf (desc, "%s method %d", pb->name, m);

  status_c = cset_system (pb, m, wc);
  status_r = rset_embedded (pb, wr);
  gsl_test (status_c || status_r, "%s: set", desc);

  ns = gsl_regls_complex_nparams (wc);
  nsr = gsl_regls_nparams (wr);
  gsl_test (nsr != 2 * ns, "%s: nparams %lu, real %lu", desc, (unsigned long) ns, (unsigned long) nsr);

  /* the data must determine the null space of L: the same status (GSL_ESING) */
  old = gsl_set_error_handler_off ();

  for (il = 0; il < sizeof (lambdas) / sizeof (lambdas[0]); ++il)
    {
      const double lambda = lambdas[il];
      double rc, sc, rr, sr, dofc, dofr;

      status_c = gsl_regls_complex_solve (lambda, x, &rc, &sc, wc);
      status_r = gsl_regls_solve (lambda, xr, &rr, &sr, wr);

      gsl_test (status_c != status_r, "%s lambda=%g: status %d, real %d", desc, lambda, status_c, status_r);
      if (status_c || status_r)
        continue;

      {
        double xn = gsl_blas_dnrm2 (xr);

        for (i = 0; i < N; ++i)
          {
            const gsl_complex xi = gsl_vector_complex_get (x, i);
            gsl_test_abs (GSL_REAL (xi), gsl_vector_get (xr, i), tol * GSL_MAX (xn, 1.0), "%s lambda=%g: Re x(%lu)",
                          desc, lambda, (unsigned long) i);
            gsl_test_abs (GSL_IMAG (xi), gsl_vector_get (xr, N + i), tol * GSL_MAX (xn, 1.0), "%s lambda=%g: Im x(%lu)",
                          desc, lambda, (unsigned long) i);
          }
      }

      gsl_test_abs (rc, rr, tol * GSL_MAX (rr, gsl_blas_dznrm2 (pb->y)), "%s lambda=%g: rnorm", desc, lambda);
      gsl_test_abs (sc, sr, tol * GSL_MAX (sr, 1.0), "%s lambda=%g: snorm", desc, lambda);

      gsl_regls_complex_dof (lambda, &dofc, wc);
      gsl_regls_dof (lambda, &dofr, wr);
      gsl_test_abs (2.0 * dofc, dofr, tol * GSL_MAX (dofr, 1.0), "%s lambda=%g: dof", desc, lambda);

      if (lambda > 0.0)
        {
          status_c = gsl_regls_complex_covar (lambda, C, wc);
          status_r = gsl_regls_covar (lambda, Cr, wr);
          gsl_test (status_c != status_r, "%s lambda=%g: covar status", desc, lambda);

          if (status_c == 0 && status_r == 0)
            {
              double cmax = 0.0;

              for (i = 0; i < 2 * N; ++i)
                for (j = 0; j < 2 * N; ++j)
                  cmax = GSL_MAX (cmax, fabs (gsl_matrix_get (Cr, i, j)));

              for (i = 0; i < N; ++i)
                {
                  for (j = 0; j < N; ++j)
                    {
                      const gsl_complex cij = gsl_matrix_complex_get (C, i, j);
                      gsl_test_abs (GSL_REAL (cij), gsl_matrix_get (Cr, i, j), tol * cmax, "%s lambda=%g: Re C(%lu,%lu)",
                                    desc, lambda, (unsigned long) i, (unsigned long) j);
                      gsl_test_abs (GSL_IMAG (cij), gsl_matrix_get (Cr, N + i, j), tol * cmax, "%s lambda=%g: Im C(%lu,%lu)",
                                    desc, lambda, (unsigned long) i, (unsigned long) j);
                    }
                }
            }

          /* resolution matrix: Rm of the real embedding is the embedding of Rm */
          status_c = gsl_regls_complex_resolution (lambda, C, wc);
          status_r = gsl_regls_resolution (lambda, Cr, wr);
          gsl_test (status_c != status_r, "%s lambda=%g: resolution status", desc, lambda);

          if (status_c == 0 && status_r == 0)
            {
              double rmax = 0.0;

              for (i = 0; i < 2 * N; ++i)
                for (j = 0; j < 2 * N; ++j)
                  rmax = GSL_MAX (rmax, fabs (gsl_matrix_get (Cr, i, j)));

              for (i = 0; i < N; ++i)
                {
                  for (j = 0; j < N; ++j)
                    {
                      const gsl_complex rij = gsl_matrix_complex_get (C, i, j);
                      gsl_test_abs (GSL_REAL (rij), gsl_matrix_get (Cr, i, j), tol * rmax, "%s lambda=%g: Re Rm(%lu,%lu)",
                                    desc, lambda, (unsigned long) i, (unsigned long) j);
                      gsl_test_abs (GSL_IMAG (rij), gsl_matrix_get (Cr, N + i, j), tol * rmax, "%s lambda=%g: Im Rm(%lu,%lu)",
                                    desc, lambda, (unsigned long) i, (unsigned long) j);
                    }
                }
            }
        }
    }

  gsl_set_error_handler (old);

  /* functions of the spectrum, if the standard form exists */
  old = gsl_set_error_handler_off ();
  {
    double smax, smaxr;
    status_c = gsl_regls_complex_smax (&smax, wc);
    status_r = gsl_regls_smax (&smaxr, wr);
    gsl_set_error_handler (old);

    gsl_test (status_c != status_r, "%s: smax status %d, real %d", desc, status_c, status_r);

    if (status_c == 0 && status_r == 0 && smax > 0.0)
      {
        const size_t ng = 7;
        gsl_vector * s = gsl_vector_alloc (ns);
        gsl_vector * sr = gsl_vector_alloc (2 * ns);
        gsl_vector * b = gsl_vector_alloc (ns);
        gsl_vector * br = gsl_vector_alloc (2 * ns);
        gsl_vector * lam = gsl_vector_alloc (ng);
        gsl_vector * lamr = gsl_vector_alloc (ng);
        gsl_vector * v1 = gsl_vector_alloc (ng);
        gsl_vector * v2 = gsl_vector_alloc (ng);
        gsl_vector * u1 = gsl_vector_alloc (ng);
        gsl_vector * u2 = gsl_vector_alloc (ng);
        double lc, lr, fc, fr;
        int ec, er;

        gsl_test_rel (smax, smaxr, tol, "%s: smax", desc);

        gsl_regls_complex_svals (s, wc);
        gsl_regls_svals (sr, wr);
        gsl_regls_complex_picard (b, wc);
        gsl_regls_picard (br, wr);

        for (i = 0; i < ns; ++i)
          {
            const double si = gsl_vector_get (s, i);

            gsl_test_abs (si, gsl_vector_get (sr, 2 * i), tol * smax, "%s: s(%lu)", desc, (unsigned long) i);
            gsl_test_abs (si, gsl_vector_get (sr, 2 * i + 1), tol * smax, "%s: s(%lu) twice", desc, (unsigned long) i);

            if (si > 1.0e-6 * smax)
              {
                const double bb = gsl_hypot (gsl_vector_get (br, 2 * i), gsl_vector_get (br, 2 * i + 1));
                gsl_test_abs (gsl_vector_get (b, i), bb, 1.0e2 * tol * GSL_MAX (bb, 1.0), "%s: |beta(%lu)|",
                              desc, (unsigned long) i);
              }
          }

        /* lambda grid, L-curve, curvature, GCV */
        gsl_regls_complex_lambda_grid (lam, wc);
        gsl_regls_lambda_grid (lamr, wr);

        for (i = 0; i < ng; ++i)
          gsl_test_rel (gsl_vector_get (lam, i), gsl_vector_get (lamr, i), tol, "%s: lambda grid(%lu)", desc, (unsigned long) i);

        gsl_regls_complex_lcurve (lam, v1, u1, wc);
        gsl_regls_lcurve (lam, v2, u2, wr);

        for (i = 0; i < ng; ++i)
          {
            gsl_test_rel (gsl_vector_get (v1, i), gsl_vector_get (v2, i), tol, "%s: lcurve rnorm(%lu)", desc, (unsigned long) i);
            gsl_test_abs (gsl_vector_get (u1, i), gsl_vector_get (u2, i), tol * GSL_MAX (gsl_vector_get (u2, i), 1.0),
                          "%s: lcurve snorm(%lu)", desc, (unsigned long) i);
          }

        gsl_regls_complex_lcurve_curvature (lam, v1, wc);
        gsl_regls_lcurve_curvature (lam, v2, wr);

        for (i = 0; i < ng; ++i)
          {
            const double k1 = gsl_vector_get (v1, i), k2 = gsl_vector_get (v2, i);

            if (gsl_finite (k2))
              gsl_test_abs (k1, k2, 1.0e2 * tol * GSL_MAX (fabs (k2), 1.0), "%s: curvature(%lu)", desc, (unsigned long) i);
          }

        gsl_regls_complex_gcv_curve (lam, v1, wc);
        gsl_regls_gcv_curve (lam, v2, wr);

        for (i = 0; i < ng; ++i)
          {
            const double g1 = gsl_vector_get (v1, i), g2 = gsl_vector_get (v2, i);

            if (gsl_finite (g2))
              gsl_test_rel (g1, 4.0 * g2, tol, "%s: G(%lu)", desc, (unsigned long) i);
          }

        old = gsl_set_error_handler_off ();

        status_c = gsl_regls_complex_gcv_min (lam, &lc, &fc, &ec, wc);
        status_r = gsl_regls_gcv_min (lam, &lr, &fr, &er, wr);
        if (status_c == 0 && status_r == 0)
          {
            gsl_test_rel (lc, lr, 1.0e-6, "%s: GCV minimum lambda", desc);
            gsl_test_rel (fc, 4.0 * fr, 1.0e-6, "%s: GCV minimum value", desc);
            gsl_test (ec != er, "%s: GCV edge", desc);
          }

        status_c = gsl_regls_complex_lcurve_corner (lam, &lc, &ec, wc);
        status_r = gsl_regls_lcurve_corner (lam, &lr, &er, wr);
        if (status_c == 0 && status_r == 0)
          {
            gsl_test_rel (lc, lr, 1.0e-6, "%s: L-curve corner", desc);
            gsl_test (ec != er, "%s: L-curve corner edge", desc);
          }

        /* marginal likelihood: complex sigma = real sigma * sqrt(2) */
        status_c = gsl_regls_complex_ml_curve (GSL_REGLS_NOISE_KNOWN, 0.3, lam, v1, wc);
        status_r = gsl_regls_ml_curve (GSL_REGLS_NOISE_KNOWN, 0.3 / M_SQRT2, lam, v2, wr);
        if (status_c == 0 && status_r == 0)
          {
            for (i = 0; i < ng; ++i)
              gsl_test_abs (gsl_vector_get (v1, i), gsl_vector_get (v2, i), tol * GSL_MAX (fabs (gsl_vector_get (v2, i)), 1.0),
                            "%s: logml known(%lu)", desc, (unsigned long) i);
          }

        status_c = gsl_regls_complex_ml_curve (GSL_REGLS_NOISE_PROFILE, 0.0, lam, v1, wc);
        status_r = gsl_regls_ml_curve (GSL_REGLS_NOISE_PROFILE, 0.0, lam, v2, wr);
        if (status_c == 0 && status_r == 0)
          {
            for (i = 0; i < ng; ++i)
              {
                const double l2 = gsl_vector_get (v2, i);

                if (gsl_finite (l2))
                  gsl_test_abs (gsl_vector_get (v1, i), l2, tol * GSL_MAX (fabs (l2), 1.0), "%s: logml profile(%lu)",
                                desc, (unsigned long) i);
              }
          }

        status_c = gsl_regls_complex_ml_max (GSL_REGLS_NOISE_PROFILE, 0.0, lam, &lc, &fc, &ec, wc);
        status_r = gsl_regls_ml_max (GSL_REGLS_NOISE_PROFILE, 0.0, lam, &lr, &fr, &er, wr);
        if (status_c == 0 && status_r == 0)
          {
            /* the maximizer is determined only if the likelihood is not flat
               (e.g. it is for as many data as parameters) */
            double vmin, vmax;

            gsl_vector_minmax (v1, &vmin, &vmax);

            if (gsl_finite (vmin) && vmax - vmin > 1.0e-6 * GSL_MAX (fabs (vmax), 1.0))
              gsl_test_rel (lc, lr, 1.0e-6, "%s: ML maximum lambda", desc);

            gsl_test_abs (fc, fr, 1.0e-6 * GSL_MAX (fabs (fr), 1.0), "%s: ML maximum value", desc);
          }

        /* discrepancy principle: the residual norms of the two problems agree */
        {
          double l2[2], r2[2], s2[2];
          gsl_vector_view l2v = gsl_vector_view_array (l2, 2);
          gsl_vector_view r2v = gsl_vector_view_array (r2, 2);
          gsl_vector_view s2v = gsl_vector_view_array (s2, 2);
          double smax;

          gsl_regls_smax (&smax, wr);
          l2[0] = 1.0e-100 * smax;
          l2[1] = 1.0e100 * smax;
          gsl_regls_lcurve (&l2v.vector, &r2v.vector, &s2v.vector, wr);

          if (r2[1] > r2[0] * (1.0 + 1.0e-8))
            {
              const double delta = 0.5 * (r2[0] + r2[1]);

              status_c = gsl_regls_complex_discrep (delta, 1.0, &lc, wc);
              status_r = gsl_regls_discrep (delta, 1.0, &lr, wr);
              gsl_test (status_c != status_r, "%s: discrep status", desc);
              if (status_c == 0 && status_r == 0)
                gsl_test_rel (lc, lr, 1.0e-6, "%s: discrep lambda", desc);
            }
        }

        gsl_set_error_handler (old);

        /* truncated SVD: twice the rank, the same solution */
        {
          size_t rc, rr;
          double a, bnorm, c, e;

          old = gsl_set_error_handler_off ();
          status_c = gsl_regls_complex_tsvd (0.1, x, &a, &bnorm, &rc, wc);
          status_r = gsl_regls_tsvd (0.1, xr, &c, &e, &rr, wr);
          gsl_set_error_handler (old);

          if (status_c == 0 && status_r == 0)
            {
              const double xn = gsl_blas_dnrm2 (xr);

              gsl_test (rr != 2 * rc, "%s: tsvd rank %lu, real %lu", desc, (unsigned long) rc, (unsigned long) rr);

              for (i = 0; i < N && rr == 2 * rc; ++i)
                {
                  const gsl_complex xi = gsl_vector_complex_get (x, i);
                  gsl_test_abs (GSL_REAL (xi), gsl_vector_get (xr, i), 1.0e2 * tol * GSL_MAX (xn, 1.0), "%s: tsvd Re x(%lu)",
                                desc, (unsigned long) i);
                  gsl_test_abs (GSL_IMAG (xi), gsl_vector_get (xr, N + i), 1.0e2 * tol * GSL_MAX (xn, 1.0), "%s: tsvd Im x(%lu)",
                                desc, (unsigned long) i);
                }
            }
        }

        gsl_vector_free (s);
        gsl_vector_free (sr);
        gsl_vector_free (b);
        gsl_vector_free (br);
        gsl_vector_free (lam);
        gsl_vector_free (lamr);
        gsl_vector_free (v1);
        gsl_vector_free (v2);
        gsl_vector_free (u1);
        gsl_vector_free (u2);
      }
  }

  gsl_regls_complex_free (wc);
  gsl_regls_free (wr);
  gsl_vector_complex_free (x);
  gsl_vector_free (xr);
  gsl_matrix_complex_free (C);
  gsl_matrix_free (Cr);

  return 0;
}

/*
 * multiple right hand sides of a complex TSQR accumulation: the solutions
 * for each right hand side equal those of the system set with that right
 * hand side alone
 */
static void
test_complex_multi_rhs (gsl_rng * r)
{
  const size_t M = 40, N = 7, k = 3;
  gsl_tsqr_complex_workspace * t = gsl_tsqr_complex_alloc (N, k);
  gsl_tsqr_complex_workspace * t1 = gsl_tsqr_complex_alloc (N, 1);
  gsl_regls_complex_workspace * w = gsl_regls_complex_alloc (N);
  gsl_regls_complex_workspace * w1 = gsl_regls_complex_alloc (N);
  gsl_matrix_complex * AB = gsl_matrix_complex_alloc (M, N + k);
  gsl_matrix_complex * AB1 = gsl_matrix_complex_alloc (M, N + 1);
  gsl_matrix_complex * AB2 = gsl_matrix_complex_alloc (M, N + k);
  gsl_vector_complex * x = gsl_vector_complex_alloc (N);
  gsl_vector_complex * x1 = gsl_vector_complex_alloc (N);
  gsl_vector * lam = gsl_vector_alloc (9);
  gsl_vector * G = gsl_vector_alloc (9);
  gsl_vector * G1 = gsl_vector_alloc (9);
  size_t j, i;

  crandom_matrix (AB, r);
  gsl_matrix_complex_memcpy (AB2, AB);
  gsl_tsqr_complex_accumulate (AB2, t);
  gsl_regls_complex_set_tsqr (t, 0, w);

  gsl_regls_complex_lambda_grid (lam, w);

  for (j = 0; j < k; ++j)
    {
      double rn, sn, rn1, sn1;
      gsl_matrix_complex_view A = gsl_matrix_complex_submatrix (AB, 0, 0, M, N);
      gsl_matrix_complex_view A1 = gsl_matrix_complex_submatrix (AB1, 0, 0, M, N);
      gsl_vector_complex_view b = gsl_matrix_complex_column (AB, N + j);
      gsl_vector_complex_view b1 = gsl_matrix_complex_column (AB1, N);

      gsl_regls_complex_select_rhs (j, w);
      gsl_test (gsl_regls_complex_nrhs (w) != k, "complex regls multi rhs: nrhs");

      gsl_matrix_complex_memcpy (&A1.matrix, &A.matrix);
      gsl_vector_complex_memcpy (&b1.vector, &b.vector);
      gsl_tsqr_complex_reset (t1);
      gsl_tsqr_complex_accumulate (AB1, t1);
      gsl_regls_complex_set_tsqr (t1, 0, w1);

      gsl_regls_complex_solve (0.2, x, &rn, &sn, w);
      gsl_regls_complex_solve (0.2, x1, &rn1, &sn1, w1);

      for (i = 0; i < N; ++i)
        {
          gsl_complex d = gsl_complex_sub (gsl_vector_complex_get (x, i), gsl_vector_complex_get (x1, i));
          gsl_test_abs (gsl_complex_abs (d), 0.0, 1.0e-10, "complex regls multi rhs %lu: x(%lu)", (unsigned long) j,
                        (unsigned long) i);
        }

      gsl_test_rel (rn, rn1, 1.0e-10, "complex regls multi rhs %lu: rnorm", (unsigned long) j);

      gsl_regls_complex_gcv_curve (lam, G, w);
      gsl_regls_complex_gcv_curve (lam, G1, w1);

      for (i = 0; i < lam->size; ++i)
        gsl_test_rel (gsl_vector_get (G, i), gsl_vector_get (G1, i), 1.0e-10, "complex regls multi rhs %lu: G(%lu)",
                      (unsigned long) j, (unsigned long) i);
    }

  gsl_tsqr_complex_free (t);
  gsl_tsqr_complex_free (t1);
  gsl_regls_complex_free (w);
  gsl_regls_complex_free (w1);
  gsl_matrix_complex_free (AB);
  gsl_matrix_complex_free (AB1);
  gsl_matrix_complex_free (AB2);
  gsl_vector_complex_free (x);
  gsl_vector_complex_free (x1);
  gsl_vector_free (lam);
  gsl_vector_free (G);
  gsl_vector_free (G1);
}

static void
test_complex (gsl_rng * r)
{
  const size_t ps[] = { 1, 4, 13 };
  const char * Lnames[] = { "L=I", "L=diag", "L full P>N", "L full P<N", "L P>N rank deficient",
                            "L P<N rank deficient", "L=diag with zeros" };
  size_t ip, in;
  int Lt, m;

  for (ip = 0; ip < sizeof (ps) / sizeof (ps[0]); ++ip)
    {
      const size_t N = ps[ip];
      size_t ns[3];

      ns[0] = 3 * N + 5;
      ns[1] = N;
      ns[2] = (N + 1) / 2;

      for (in = 0; in < 3; ++in)
        {
          const size_t M = ns[in];

          for (Lt = 0; Lt < 7; ++Lt)
            {
              char name[128];
              cproblem pb;
              int weighted_rows;
              size_t i;

              if (Lt >= 3 && N < 2)
                continue;

              if (Lt >= 5 && (N < 3 || M < 3))
                continue;

              for (weighted_rows = 0; weighted_rows < 2; ++weighted_rows)
                {
                  pb.X = gsl_matrix_complex_alloc (M, N);
                  pb.y = gsl_vector_complex_alloc (M);
                  pb.wts = weighted_rows ? gsl_vector_alloc (M) : NULL;
                  pb.Ltype = Lt;
                  pb.d = gsl_vector_alloc (N);
                  pb.L = NULL;
                  pb.x0 = gsl_vector_complex_alloc (N);

                  crandom_matrix (pb.X, r);
                  crandom_vector (pb.y, r, 1.0);
                  random_vector (pb.d, r, 0.5, 2.0);
                  crandom_vector (pb.x0, r, 0.5);
                  if (pb.wts)
                    random_vector (pb.wts, r, 0.5, 2.0);

                  if (Lt == 2)
                    {
                      pb.L = gsl_matrix_complex_alloc (N + 2, N);
                      crandom_matrix (pb.L, r);
                    }
                  else if (Lt == 3)
                    {
                      /* first differences with complex weights: null space = constants */
                      pb.L = gsl_matrix_complex_calloc (N - 1, N);
                      for (i = 0; i < N - 1; ++i)
                        {
                          const gsl_complex c = gsl_complex_polar (1.0, 0.3 * i);
                          gsl_matrix_complex_set (pb.L, i, i, gsl_complex_negative (c));
                          gsl_matrix_complex_set (pb.L, i, i + 1, c);
                        }
                    }
                  else if (Lt == 4)
                    {
                      /* first differences, repeated, and zero rows: rank N - 1 */
                      pb.L = gsl_matrix_complex_calloc (2 * N + 1, N);
                      for (i = 0; i < N - 1; ++i)
                        {
                          gsl_matrix_complex_set (pb.L, i, i, gsl_complex_rect (-1.0, 0.0));
                          gsl_matrix_complex_set (pb.L, i, i + 1, gsl_complex_rect (1.0, 0.0));
                          gsl_matrix_complex_set (pb.L, N + 1 + i, i, gsl_complex_rect (0.0, 0.5));
                          gsl_matrix_complex_set (pb.L, N + 1 + i, i + 1, gsl_complex_rect (0.0, -0.5));
                        }
                    }
                  else if (Lt == 5)
                    {
                      /* rank N - 2 */
                      pb.L = gsl_matrix_complex_calloc (N - 1, N);
                      for (i = 0; i < N - 2; ++i)
                        {
                          gsl_matrix_complex_set (pb.L, i + 1, i + 1, gsl_complex_rect (-1.0, 0.0));
                          gsl_matrix_complex_set (pb.L, i + 1, i + 2, gsl_complex_rect (1.0, 0.0));
                        }

                      gsl_matrix_complex_set (pb.L, 0, 1, gsl_complex_rect (-1.0, 0.0));
                      gsl_matrix_complex_set (pb.L, 0, 2, gsl_complex_rect (1.0, 0.0));
                    }
                  else if (Lt == 6)
                    {
                      gsl_vector_set (pb.d, 0, 0.0);
                      gsl_vector_set (pb.d, N - 1, 0.0);
                    }

                  sprintf (name, "complex regls M=%lu N=%lu %s%s", (unsigned long) M, (unsigned long) N, Lnames[Lt],
                           weighted_rows ? " weighted" : "");
                  pb.name = name;

                  for (m = 0; m < 4; ++m)
                    {
                      if (m == 2 && M < N)
                        continue;

                      test_cproblem (&pb, m, 1.0e-8);
                    }

                  gsl_matrix_complex_free (pb.X);
                  gsl_vector_complex_free (pb.y);
                  if (pb.wts)
                    gsl_vector_free (pb.wts);
                  gsl_vector_free (pb.d);
                  if (pb.L)
                    gsl_matrix_complex_free (pb.L);
                  gsl_vector_complex_free (pb.x0);
                }
            }
        }
    }

  test_complex_multi_rhs (r);
}
