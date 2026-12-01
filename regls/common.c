/* regls/common.c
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
 * Private routines shared by regls.c and curve.c (included by both): the
 * standard form of the reduced system, the singular values of its matrix,
 * and the filter factors
 *
 * Standard form. With x = x0 + dx and zeff = z - R x0, the problem is
 *
 *   min || zeff - R dx ||^2 + lambda^2 || L dx ||^2
 *
 * where L is N-by-N upper triangular (the triangular factor of the L given
 * by the caller), of any rank r >= 1.
 *
 * 1) L nonsingular (w->sf_full): v = L dx,
 *
 *   min_v || zeff - (R L^{-1}) v ||^2 + lambda^2 || v ||^2
 *
 * 2) L singular. A QR decomposition of L^T,
 *
 *   L^T (P) = K [ T ]  r        K = [ K_p  K_o ]  orthogonal,
 *               [ 0 ]  N - r          r    N-r
 *
 * gives the range of L^T (K_p) and the null space of L (K_o), and
 * || L dx || = || G K_p^T dx || with an r-by-r nonsingular triangular G.
 * In the variables v = G K_p^T dx and w_o = K_o^T dx,
 *
 *   R dx = (R K_p G^{-1}) v + (R K_o) w_o
 *
 * and w_o, which is not regularized, is eliminated with the QR
 * decomposition R K_o = H [ T_o ; 0 ]:
 *
 *   H^T (R K_p G^{-1}) = [ B_1 ]  N - r     H^T zeff = [ c_1 ]  N - r
 *                        [ Xs  ]  r                    [ ys  ]  r
 *
 *   min_v || ys - Xs v ||^2 + lambda^2 || v ||^2,   T_o w_o = c_1 - B_1 v
 *
 * (Elden; Hansen, Regularization Tools, section 2.6.1). T_o must be
 * nonsingular: the data must determine the components of x in the null
 * space of L (GSL_ESING otherwise).
 *
 * 2a) a regularization matrix of r < N rows, of full row rank: the QR
 * decomposition (blocked, without pivoting) of its N-by-r transpose,
 * K_p T, and G = T^T.
 *
 * 2b) otherwise (L of deficient row rank): the QR decomposition with
 * column pivoting of L^T, of numerical rank r, and G the triangular factor
 * of T(0:r,:)^T. This is the general case, but the pivoted decomposition
 * is not blocked.
 *
 * Storage: w->K holds the Householder vectors of K below the diagonal and
 * the triangular matrix of G in its leading r-by-r upper triangle (G is
 * its transpose in case 2a: w->G_trans, where w->KT holds the triangular
 * factors of the block reflectors of K); w->H holds [ B_1 ; Xs ] in its
 * first r columns and the QR decomposition of R K_o in the last N - r.
 *
 * For L = I and L = diag(d), d_i > 0, the standard form is Xs = R (R D^{-1}),
 * ys = zeff, and none of this is needed.
 */

static int regls_tri_singular (const gsl_matrix * T, int * singular, gsl_regls_workspace * w);
static int regls_stdform_L (gsl_regls_workspace * w);
static int regls_stdform (gsl_regls_workspace * w);
static int regls_prepare (const int full, gsl_regls_workspace * w);
static void regls_active_rhs (gsl_regls_workspace * w);
static void regls_filter (const double s, const double lambda, double * f, double * g);
static double regls_trace (const double lambda, const gsl_regls_workspace * w);

/* is the n-by-n upper triangular matrix T (n <= N) numerically singular? */
static int
regls_tri_singular (const gsl_matrix * T, int * singular, gsl_regls_workspace * w)
{
  const size_t n = T->size1;
  gsl_vector_view work = gsl_vector_subvector (w->work3, 0, 3 * n);
  double rcond = 0.0;
  size_t i;

  *singular = 1;

  for (i = 0; i < n; ++i)
    {
      if (gsl_matrix_get (T, i, i) == 0.0)
        return GSL_SUCCESS;
    }

  {
    int status = gsl_linalg_tri_rcond (CblasUpper, T, &rcond, &work.vector);

    if (status)
      return status;
  }

  *singular = !(rcond > w->N * GSL_DBL_EPSILON);

  return GSL_SUCCESS;
}

/*
regls_stdform_L()
  The part of the standard form which depends on L only (if not already
valid): w->sf_full, or K, G and the rank w->ns
*/

static int
regls_stdform_L (gsl_regls_workspace * w)
{
  const size_t N = w->N;
  int status, singular;

  if (w->K_valid)
    return GSL_SUCCESS;

  /* a matrix of fewer than N rows is singular */
  singular = 1;

  if (w->Lrows == N)
    {
      status = regls_tri_singular (w->L, &singular, w);
      if (status)
        return status;
    }

  w->sf_full = !singular;

  if (w->sf_full)
    {
      w->ns = N;
      w->nnull = 0;
      w->K_valid = 1;
      return GSL_SUCCESS;
    }

  w->fac_valid = 0; /* W and T are used */

  /* case 2a: a matrix of Lrows < N rows, if of full row rank */
  if (w->Lrows < N)
    {
      const size_t r = w->Lrows;
      gsl_matrix_view K1 = gsl_matrix_submatrix (w->K, 0, 0, N, r);
      gsl_matrix_const_view T1 = gsl_matrix_const_submatrix (w->K, 0, 0, r, r);
      gsl_matrix_view T = gsl_matrix_submatrix (w->KT, 0, 0, GSL_MIN (w->KT->size1, r), r);
      size_t i;

      /* K(:,0:r) holds L^T of the r rows given by the caller */
      status = gsl_linalg_QR_decomp_r (&K1.matrix, &T.matrix);
      if (status)
        return status;

      status = regls_tri_singular (&T1.matrix, &singular, w);
      if (status)
        return status;

      if (!singular)
        {
          /* Householder scalars: the diagonals of the panels' triangular factors */
          for (i = 0; i < r; ++i)
            gsl_vector_set (w->Ktau, i, gsl_matrix_get (&T.matrix, i % T.matrix.size1, i));

          w->ns = r;
          w->nnull = N - r;
          w->nK = r;
          w->G_trans = 1;
          w->K_valid = 1;

          return GSL_SUCCESS;
        }

      /* K no longer holds L^T: only the pivoted decomposition applies from now on */
      w->Lrows = N;
    }

  /* case 2b: L^T P = K T with column pivoting */
  {
    int signum;
    size_t r, i, j;
    double dmax = 0.0;

    gsl_matrix_transpose_memcpy (w->K, w->L);
    status = gsl_linalg_QRPT_decomp (w->K, w->Ktau, w->perm, &signum, w->work);
    if (status)
      return status;

    for (i = 0; i < N; ++i)
      dmax = GSL_MAX (dmax, fabs (gsl_matrix_get (w->K, i, i)));

    if (!(dmax > 0.0))
      {
        GSL_ERROR ("regularization matrix is zero", GSL_EINVAL);
      }

    r = gsl_linalg_QRPT_rank (w->K, -1.0);

    /* G: triangular factor of T(0:r,:)^T, stored over T */
    {
      gsl_matrix_view TT = gsl_matrix_submatrix (w->W, 0, 0, N, r);
      gsl_matrix_view G = gsl_matrix_submatrix (w->K, 0, 0, r, r);
      gsl_matrix_view G1 = gsl_matrix_submatrix (w->W, 0, 0, r, r);
      gsl_matrix_view T = gsl_matrix_submatrix (w->T, 0, 0, GSL_MIN (w->T->size1, r), r);

      for (j = 0; j < N; ++j)
        {
          for (i = 0; i < r; ++i)
            gsl_matrix_set (&TT.matrix, j, i, (j >= i) ? gsl_matrix_get (w->K, i, j) : 0.0);
        }

      status = gsl_linalg_QR_decomp_r (&TT.matrix, &T.matrix);
      if (status)
        return status;

      gsl_matrix_tricpy (CblasUpper, CblasNonUnit, &G.matrix, &G1.matrix);
    }

    w->ns = r;
    w->nnull = N - r;
    w->nK = N;
    w->G_trans = 0;
    w->K_valid = 1;
  }

  return GSL_SUCCESS;
}

/*
regls_stdform()
  Matrix part of the standard form for a general L (if not already valid);
sets w->ns and w->nnull
*/

static int
regls_stdform (gsl_regls_workspace * w)
{
  const size_t N = w->N;

  if (w->L_type != GSL_REGLS_L_MATRIX)
    {
      w->ns = N;
      w->nnull = 0;
      return GSL_SUCCESS;
    }
  else if (w->sf_valid)
    {
      return GSL_SUCCESS;
    }
  else
    {
      int status = regls_stdform_L (w);
      size_t r, nnull;

      if (status)
        return status;

      if (w->sf_full)
        {
          w->sf_valid = 1;
          return GSL_SUCCESS;
        }

      r = w->ns;
      nnull = w->nnull;
      w->fac_valid = 0; /* W and T are used */

      /* H = R K = [ R K_p  R K_o ] */
      {
        gsl_matrix_const_view K1 = gsl_matrix_const_submatrix (w->K, 0, 0, N, w->nK);
        gsl_vector_const_view tau = gsl_vector_const_subvector (w->Ktau, 0, w->nK);

        if (w->G_trans)
          {
            /* blocked, with the triangular factors w->KT of the panels' block reflectors */
            gsl_matrix_const_view T = gsl_matrix_const_submatrix (w->KT, 0, 0, GSL_MIN (w->KT->size1, r), r);
            gsl_matrix_view work = gsl_matrix_submatrix (w->W, 0, 0, N, r);

            gsl_matrix_memcpy (w->H, w->R);

            status = gsl_linalg_QR_matQ_r (&K1.matrix, &T.matrix, w->H, &work.matrix);
            if (status)
              return status;
          }
        else
          {
            gsl_matrix_memcpy (w->H, w->R);

            status = gsl_linalg_QR_matQ (&K1.matrix, &tau.vector, w->H);
            if (status)
              return status;
          }
      }

      /* first r columns: R K_p G^{-1} */
      {
        gsl_matrix_const_view G = gsl_matrix_const_submatrix (w->K, 0, 0, r, r);
        gsl_matrix_view Hp = gsl_matrix_submatrix (w->H, 0, 0, N, r);

        gsl_blas_dtrsm (CblasRight, CblasUpper, w->G_trans ? CblasTrans : CblasNoTrans, CblasNonUnit,
                        1.0, &G.matrix, &Hp.matrix);
      }

      /* eliminate the null space of L: R K_o = H [ T_o ; 0 ] */
      {
        gsl_matrix_view Ho = gsl_matrix_submatrix (w->H, 0, r, N, nnull);
        gsl_matrix_view Hp = gsl_matrix_submatrix (w->H, 0, 0, N, r);
        gsl_matrix_const_view To = gsl_matrix_const_submatrix (w->H, 0, r, nnull, nnull);
        gsl_matrix_view T = gsl_matrix_submatrix (w->T, 0, 0, GSL_MIN (w->T->size1, nnull), nnull);
        gsl_matrix_view work = gsl_matrix_submatrix (w->W, 0, 0, nnull, r);
        int singular;
        size_t i;

        status = gsl_linalg_QR_decomp_r (&Ho.matrix, &T.matrix);
        if (status)
          return status;

        status = regls_tri_singular (&To.matrix, &singular, w);
        if (status)
          return status;

        if (singular)
          {
            GSL_ERROR ("the data do not determine the null space of the regularization matrix",
                       GSL_ESING);
          }

        status = gsl_linalg_QR_QTmat_r (&Ho.matrix, &T.matrix, &Hp.matrix, &work.matrix);
        if (status)
          return status;

        for (i = 0; i < nnull; ++i)
          gsl_vector_set (w->Htau, i, gsl_matrix_get (&T.matrix, i % T.matrix.size1, i));
      }

      w->sf_valid = 1;

      return GSL_SUCCESS;
    }
}

/*
regls_prepare()
  Singular values S of the standard form matrix and the coefficients
beta = U^T ys of its right hand side (if not already valid)

Inputs: full - 0: singular values only (gsl_linalg_SV_values())
               1: also the right singular vectors w->V (which the caller
                  has allocated), for solutions from the SVD

Notes:
1) beta is computed for all the right hand sides of a TSQR accumulation
(w->nrhs) in the same decomposition
        w    - workspace
*/

static int
regls_prepare (const int full, gsl_regls_workspace * w)
{
  const size_t N = w->N;
  int status;

  if (!w->set)
    {
      GSL_ERROR ("no least squares system has been set", GSL_EINVAL);
    }

  if (w->svd_valid && (w->svd_full || !full))
    return GSL_SUCCESS;

  status = regls_stdform (w);
  if (status)
    return status;

  {
    const size_t ns = w->ns;
    const size_t nnull = w->nnull;
    const size_t K = w->nrhs;
    const int general = (w->L_type == GSL_REGLS_L_MATRIX && !w->sf_full);
    gsl_matrix_view Xs = gsl_matrix_submatrix (w->W, 0, 0, ns, ns);
    gsl_vector_view S = gsl_vector_subvector (w->S, 0, ns);
    gsl_vector_view beta = gsl_vector_subvector (w->beta, 0, ns);
    gsl_matrix_view B = (K > 1) ? gsl_matrix_submatrix (w->Beta, 0, 0, ns, K)
                                : gsl_matrix_view_vector (&beta.vector, ns, 1);
    double tol;
    size_t i, j;

    /* standard form matrix */
    if (w->L_type == GSL_REGLS_L_MATRIX && w->sf_full)
      {
        /* Xs = R L^{-1} */
        gsl_matrix_memcpy (&Xs.matrix, w->R);
        gsl_blas_dtrsm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, 1.0, w->L, &Xs.matrix);
      }
    else if (general)
      {
        gsl_matrix_const_view Xs0 = gsl_matrix_const_submatrix (w->H, nnull, 0, ns, ns);
        gsl_matrix_memcpy (&Xs.matrix, &Xs0.matrix);
      }
    else
      {
        gsl_matrix_memcpy (&Xs.matrix, w->R);

        if (w->L_type == GSL_REGLS_L_DIAG)
          {
            for (i = 0; i < N; ++i)
              {
                gsl_vector_view c = gsl_matrix_column (&Xs.matrix, i);
                gsl_vector_scale (&c.vector, 1.0 / gsl_vector_get (w->Ldiag, i));
              }
          }
      }

    /*
     * standard form right hand sides ys, in the columns of B: for each
     * right hand side, zeff = z - R x0 and hz = H^T zeff (zeff itself if
     * the null space of L is not eliminated)
     */
    for (j = 0; j < K; ++j)
      {
        gsl_vector_view hz = (K > 1) ? gsl_matrix_column (w->HZ, j) : gsl_vector_subvector (w->hz, 0, N);
        gsl_vector_const_view ys = gsl_vector_const_subvector (&hz.vector, general ? nnull : 0, ns);
        gsl_vector_view bj = gsl_matrix_column (&B.matrix, j);

        if (K > 1)
          {
            gsl_vector_const_view zj = gsl_matrix_const_column (w->Z, j);
            gsl_vector_memcpy (&hz.vector, &zj.vector);
          }
        else
          {
            gsl_vector_memcpy (&hz.vector, w->z);
          }

        if (w->prior)
          gsl_blas_dgemv (CblasNoTrans, -1.0, w->R, w->x0, 1.0, &hz.vector);

        if (general && nnull > 0)
          {
            gsl_matrix_const_view Ho = gsl_matrix_const_submatrix (w->H, 0, ns, N, nnull);
            gsl_vector_const_view tau = gsl_vector_const_subvector (w->Htau, 0, nnull);

            status = gsl_linalg_QR_QTvec (&Ho.matrix, &tau.vector, &hz.vector);
            if (status)
              return status;
          }

        gsl_vector_memcpy (&bj.vector, &ys.vector);
      }

    w->fac_valid = 0; /* W is used */
    w->svd_valid = 0;

    if (full)
      {
        gsl_matrix_view V = gsl_matrix_submatrix (w->V, 0, 0, ns, ns);
        gsl_vector_view ys = gsl_vector_subvector (w->work2, 0, ns);

        status = gsl_linalg_SV_decomp2 (&Xs.matrix, NULL, &V.matrix, &S.vector, w->SVwork);
        if (status)
          return status;

        /* beta = U^T ys */
        for (j = 0; j < K; ++j)
          {
            gsl_vector_view bj = gsl_matrix_column (&B.matrix, j);

            gsl_vector_memcpy (&ys.vector, &bj.vector);
            gsl_blas_dgemv (CblasTrans, 1.0, &Xs.matrix, &ys.vector, 0.0, &bj.vector);
          }
      }
    else
      {
        /* singular values and beta = U^T ys of all the right hand sides */
        status = gsl_linalg_SV_values (&Xs.matrix, &B.matrix, NULL, &S.vector, w->SVwork);
        if (status)
          return status;
      }

    /* numerical rank: singular values below ns eps s_max are zero (they are
       zero to rounding for a rank deficient system, e.g. fewer data than
       parameters, and would make the lambda = 0 solution meaningless) */
    tol = ns * GSL_DBL_EPSILON * gsl_vector_get (&S.vector, 0);
    for (i = 0; i < ns; ++i)
      {
        if (gsl_vector_get (&S.vector, i) <= tol)
          gsl_vector_set (&S.vector, i, 0.0);
      }

    /* the standard form is square, so ys is in the range of U, and the only
       residual not reduced by the fit is that outside the reduced system, rho */
  }

  w->svd_valid = 1;
  w->svd_full = full;

  /* hz and beta of the active right hand side */
  regls_active_rhs (w);

  return GSL_SUCCESS;
}

/*
regls_active_rhs()
  Copy the quantities of the active right hand side, of several
(w->nrhs > 1), to w->z, w->rho and, if the singular values are valid,
w->hz and w->beta
*/

static void
regls_active_rhs (gsl_regls_workspace * w)
{
  if (w->nrhs > 1)
    {
      gsl_vector_const_view z = gsl_matrix_const_column (w->Z, w->irhs);

      gsl_vector_memcpy (w->z, &z.vector);
      w->rho = gsl_vector_get (w->rhos, w->irhs);

      if (w->svd_valid)
        {
          gsl_vector_const_view hz = gsl_matrix_const_column (w->HZ, w->irhs);
          gsl_vector_const_view beta = gsl_matrix_const_column (w->Beta, w->irhs);

          gsl_vector_memcpy (w->hz, &hz.vector);
          gsl_vector_memcpy (w->beta, &beta.vector);
        }
    }
}

/*
 * Functions of lambda on the SVD of the standard form (w prepared): with
 * filter factors f_i = s_i^2 / (s_i^2 + lambda^2),
 *
 *   ||y - X x||^2      = sum ((1 - f_i) beta_i)^2 + rho^2
 *   ||L (x - x0)||^2   = sum (f_i beta_i / s_i)^2
 *   trace of influence = sum f_i + nnull
 */

/*
regls_filter()
  Filter factor f = s^2 / (s^2 + lambda^2) and g = 1 - f, from the ratio of
lambda and s: no overflow or underflow of the squares for any scale of the
problem, and g without cancellation. f = 0 for s = 0.
*/

static void
regls_filter (const double s, const double lambda, double * f, double * g)
{
  if (s == 0.0)
    {
      *f = 0.0;
      *g = 1.0;
    }
  else if (lambda <= s)
    {
      const double q = lambda / s;
      const double d = 1.0 + q * q;

      *f = 1.0 / d;
      *g = q * q / d;
    }
  else
    {
      const double p = s / lambda;
      const double d = 1.0 + p * p;

      *f = p * p / d;
      *g = 1.0 / d;
    }
}

static double
regls_trace (const double lambda, const gsl_regls_workspace * w)
{
  double sum = (double) w->nnull;
  size_t i;

  for (i = 0; i < w->ns; ++i)
    {
      double f, g;

      regls_filter (gsl_vector_get (w->S, i), lambda, &f, &g);
      sum += f;
    }

  return sum;
}
