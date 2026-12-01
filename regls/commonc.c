/* regls/commonc.c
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
 * Private routines shared by reglsc.c and curvec.c (included by both): the
 * standard form of a complex reduced system and the singular values of its
 * matrix. This is common.c for complex data, with conjugate transposes:
 *
 * 1) L nonsingular (w->sf_full): v = L dx, min || zeff - (R L^{-1}) v ||^2
 * + lambda^2 || v ||^2
 *
 * 2) L singular. With a QR decomposition of L^H, K = [ K_p K_o ],
 * || L dx || = || G K_p^H dx || with an r-by-r nonsingular triangular G, and
 * in the variables v = G K_p^H dx and w_o = K_o^H dx, w_o is eliminated
 * with the QR decomposition R K_o = H [ T_o ; 0 ]:
 *
 *   H^H (R K_p G^{-1}) = [ B_1 ; Xs ],   H^H zeff = [ c_1 ; ys ]
 *
 *   min_v || ys - Xs v ||^2 + lambda^2 || v ||^2,   T_o w_o = c_1 - B_1 v
 *
 * 2a) r < N rows of full row rank: L^H = K_p T (blocked QR), G = T^H
 * (w->G_trans)
 *
 * 2b) otherwise: L^H P = K T with column pivoting (blocked), of numerical
 * rank r, and G the triangular factor of T(0:r,:)^H
 *
 * In both cases w->KT holds the triangular factors of the block reflectors
 * of K, for the products with K.
 */

#include "spectrum.c"

static int regls_tri_singular (const gsl_matrix_complex * T, int * singular, gsl_regls_complex_workspace * w);
static int regls_stdform_L (gsl_regls_complex_workspace * w);
static int regls_stdform (gsl_regls_complex_workspace * w);
static int regls_prepare (const int full, gsl_regls_complex_workspace * w);
static void regls_active_rhs (gsl_regls_complex_workspace * w);
static void regls_get_spectrum (const gsl_regls_complex_workspace * w, regls_spectrum * sp);

/* is the n-by-n upper triangular matrix T (n <= N) numerically singular? */
static int
regls_tri_singular (const gsl_matrix_complex * T, int * singular, gsl_regls_complex_workspace * w)
{
  const size_t n = T->size1;
  gsl_vector_view work = gsl_vector_subvector (w->rwork, 0, 6 * n);
  double rcond = 0.0;
  size_t i;

  *singular = 1;

  for (i = 0; i < n; ++i)
    {
      const gsl_complex Tii = gsl_matrix_complex_get (T, i, i);

      if (GSL_REAL (Tii) == 0.0 && GSL_IMAG (Tii) == 0.0)
        return GSL_SUCCESS;
    }

  {
    int status = gsl_linalg_complex_tri_rcond (CblasUpper, T, &rcond, &work.vector);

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
regls_stdform_L (gsl_regls_complex_workspace * w)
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
      gsl_matrix_complex_view K1 = gsl_matrix_complex_submatrix (w->K, 0, 0, N, r);
      gsl_matrix_complex_const_view T1 = gsl_matrix_complex_const_submatrix (w->K, 0, 0, r, r);
      gsl_matrix_complex_view T = gsl_matrix_complex_submatrix (w->KT, 0, 0, GSL_MIN (w->KT->size1, r), r);

      /* K(:,0:r) holds L^H of the r rows given by the caller */
      status = gsl_linalg_complex_QR_decomp_r (&K1.matrix, &T.matrix);
      if (status)
        return status;

      status = regls_tri_singular (&T1.matrix, &singular, w);
      if (status)
        return status;

      if (!singular)
        {
          w->ns = r;
          w->nnull = N - r;
          w->nK = r;
          w->G_trans = 1;
          w->K_valid = 1;

          return GSL_SUCCESS;
        }

      /* K no longer holds L^H: only the pivoted decomposition applies from now on */
      w->Lrows = N;
    }

  /* case 2b: L^H P = K T with column pivoting */
  {
    const size_t nb = GSL_MIN (w->KT->size1, N);
    gsl_matrix_complex_view KT = gsl_matrix_complex_submatrix (w->KT, 0, 0, nb, N);
    gsl_matrix_complex_view qwork = gsl_matrix_complex_submatrix (w->AB, 0, 0, nb + 3, N);
    int signum;
    size_t r, i, j;
    double dmax = 0.0;

    gsl_matrix_complex_conjtrans_memcpy (w->K, w->L);
    status = gsl_linalg_complex_QRPT_decomp_r (w->K, &KT.matrix, w->perm, &signum, &qwork.matrix);
    if (status)
      return status;

    for (i = 0; i < N; ++i)
      dmax = GSL_MAX (dmax, gsl_complex_abs (gsl_matrix_complex_get (w->K, i, i)));

    if (!(dmax > 0.0))
      {
        GSL_ERROR ("regularization matrix is zero", GSL_EINVAL);
      }

    r = gsl_linalg_complex_QRPT_rank (w->K, -1.0);

    /* G: triangular factor of T(0:r,:)^H, stored over T */
    {
      gsl_matrix_complex_view TT = gsl_matrix_complex_submatrix (w->W, 0, 0, N, r);
      gsl_matrix_complex_view G = gsl_matrix_complex_submatrix (w->K, 0, 0, r, r);
      gsl_matrix_complex_view G1 = gsl_matrix_complex_submatrix (w->W, 0, 0, r, r);
      gsl_matrix_complex_view T = gsl_matrix_complex_submatrix (w->T, 0, 0, GSL_MIN (w->T->size1, r), r);

      for (j = 0; j < N; ++j)
        {
          for (i = 0; i < r; ++i)
            {
              const gsl_complex t = (j >= i) ? gsl_complex_conjugate (gsl_matrix_complex_get (w->K, i, j))
                                             : GSL_COMPLEX_ZERO;
              gsl_matrix_complex_set (&TT.matrix, j, i, t);
            }
        }

      status = gsl_linalg_complex_QR_decomp_r (&TT.matrix, &T.matrix);
      if (status)
        return status;

      gsl_matrix_complex_tricpy (CblasUpper, CblasNonUnit, &G.matrix, &G1.matrix);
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
regls_stdform (gsl_regls_complex_workspace * w)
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
        const size_t nK = w->nK;
        gsl_matrix_complex_const_view K1 = gsl_matrix_complex_const_submatrix (w->K, 0, 0, N, nK);
        gsl_matrix_complex_const_view T = gsl_matrix_complex_const_submatrix (w->KT, 0, 0, GSL_MIN (w->KT->size1, nK), nK);
        gsl_matrix_complex_view work = gsl_matrix_complex_submatrix (w->W, 0, 0, N, nK);

        gsl_matrix_complex_memcpy (w->H, w->R);

        status = gsl_linalg_complex_QR_matQ_r (&K1.matrix, &T.matrix, w->H, &work.matrix);
        if (status)
          return status;
      }

      /* first r columns: R K_p G^{-1} */
      {
        gsl_matrix_complex_const_view G = gsl_matrix_complex_const_submatrix (w->K, 0, 0, r, r);
        gsl_matrix_complex_view Hp = gsl_matrix_complex_submatrix (w->H, 0, 0, N, r);

        gsl_blas_ztrsm (CblasRight, CblasUpper, w->G_trans ? CblasConjTrans : CblasNoTrans, CblasNonUnit,
                        GSL_COMPLEX_ONE, &G.matrix, &Hp.matrix);
      }

      /* eliminate the null space of L: R K_o = H [ T_o ; 0 ] */
      {
        gsl_matrix_complex_view Ho = gsl_matrix_complex_submatrix (w->H, 0, r, N, nnull);
        gsl_matrix_complex_view Hp = gsl_matrix_complex_submatrix (w->H, 0, 0, N, r);
        gsl_matrix_complex_const_view To = gsl_matrix_complex_const_submatrix (w->H, 0, r, nnull, nnull);
        gsl_matrix_complex_view T = gsl_matrix_complex_submatrix (w->T, 0, 0, GSL_MIN (w->T->size1, nnull), nnull);
        gsl_matrix_complex_view work = gsl_matrix_complex_submatrix (w->W, 0, 0, nnull, r);
        int singular;
        size_t i;

        status = gsl_linalg_complex_QR_decomp_r (&Ho.matrix, &T.matrix);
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

        status = gsl_linalg_complex_QR_QHmat_r (&Ho.matrix, &T.matrix, &Hp.matrix, &work.matrix);
        if (status)
          return status;

        for (i = 0; i < nnull; ++i)
          gsl_vector_complex_set (w->Htau, i, gsl_matrix_complex_get (&T.matrix, i % T.matrix.size1, i));
      }

      w->sf_valid = 1;

      return GSL_SUCCESS;
    }
}

/*
regls_prepare()
  Singular values S of the standard form matrix and the coefficients
beta = U^H ys of its right hand side (if not already valid)

Inputs: full - 0: singular values only (gsl_linalg_complex_SV_values())
               1: also the right singular vectors w->V (which the caller
                  has allocated), for solutions from the SVD
        w    - workspace
*/

static int
regls_prepare (const int full, gsl_regls_complex_workspace * w)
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
    gsl_matrix_complex_view Xs = gsl_matrix_complex_submatrix (w->W, 0, 0, ns, ns);
    gsl_vector_view S = gsl_vector_subvector (w->S, 0, ns);
    gsl_vector_complex_view beta = gsl_vector_complex_subvector (w->beta, 0, ns);
    gsl_matrix_complex_view B = (K > 1) ? gsl_matrix_complex_submatrix (w->Beta, 0, 0, ns, K)
                                        : gsl_matrix_complex_view_vector (&beta.vector, ns, 1);
    double tol;
    size_t i, j;

    /* standard form matrix */
    if (w->L_type == GSL_REGLS_L_MATRIX && w->sf_full)
      {
        /* Xs = R L^{-1} */
        gsl_matrix_complex_memcpy (&Xs.matrix, w->R);
        gsl_blas_ztrsm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, w->L, &Xs.matrix);
      }
    else if (general)
      {
        gsl_matrix_complex_const_view Xs0 = gsl_matrix_complex_const_submatrix (w->H, nnull, 0, ns, ns);
        gsl_matrix_complex_memcpy (&Xs.matrix, &Xs0.matrix);
      }
    else
      {
        gsl_matrix_complex_memcpy (&Xs.matrix, w->R);

        if (w->L_type == GSL_REGLS_L_DIAG)
          {
            for (i = 0; i < N; ++i)
              {
                gsl_vector_complex_view c = gsl_matrix_complex_column (&Xs.matrix, i);
                gsl_blas_zdscal (1.0 / gsl_vector_get (w->Ldiag, i), &c.vector);
              }
          }
      }

    /* standard form right hand sides ys, in the columns of B */
    for (j = 0; j < K; ++j)
      {
        gsl_vector_complex_view hz = (K > 1) ? gsl_matrix_complex_column (w->HZ, j)
                                             : gsl_vector_complex_subvector (w->hz, 0, N);
        gsl_vector_complex_const_view ys = gsl_vector_complex_const_subvector (&hz.vector, general ? nnull : 0, ns);
        gsl_vector_complex_view bj = gsl_matrix_complex_column (&B.matrix, j);

        if (K > 1)
          {
            gsl_vector_complex_const_view zj = gsl_matrix_complex_const_column (w->Z, j);
            gsl_vector_complex_memcpy (&hz.vector, &zj.vector);
          }
        else
          {
            gsl_vector_complex_memcpy (&hz.vector, w->z);
          }

        if (w->prior)
          gsl_blas_zgemv (CblasNoTrans, GSL_COMPLEX_NEGONE, w->R, w->x0, GSL_COMPLEX_ONE, &hz.vector);

        if (general && nnull > 0)
          {
            gsl_matrix_complex_const_view Ho = gsl_matrix_complex_const_submatrix (w->H, 0, ns, N, nnull);
            gsl_vector_complex_const_view tau = gsl_vector_complex_const_subvector (w->Htau, 0, nnull);

            status = gsl_linalg_complex_QR_QHvec (&Ho.matrix, &tau.vector, &hz.vector);
            if (status)
              return status;
          }

        gsl_vector_complex_memcpy (&bj.vector, &ys.vector);
      }

    w->fac_valid = 0; /* W is used */
    w->svd_valid = 0;

    if (full)
      {
        gsl_matrix_complex_view V = gsl_matrix_complex_submatrix (w->V, 0, 0, ns, ns);
        gsl_vector_complex_view ys = gsl_vector_complex_subvector (w->work2, 0, ns);

        status = gsl_linalg_complex_SV_decomp (&Xs.matrix, NULL, &V.matrix, &S.vector, w->SVwork);
        if (status)
          return status;

        /* beta = U^H ys */
        for (j = 0; j < K; ++j)
          {
            gsl_vector_complex_view bj = gsl_matrix_complex_column (&B.matrix, j);

            gsl_vector_complex_memcpy (&ys.vector, &bj.vector);
            gsl_blas_zgemv (CblasConjTrans, GSL_COMPLEX_ONE, &Xs.matrix, &ys.vector, GSL_COMPLEX_ZERO, &bj.vector);
          }
      }
    else
      {
        /* singular values and beta = U^H ys of all the right hand sides */
        status = gsl_linalg_complex_SV_values (&Xs.matrix, &B.matrix, NULL, &S.vector, w->SVwork);
        if (status)
          return status;
      }

    /* numerical rank: singular values below ns eps s_max are zero */
    tol = ns * GSL_DBL_EPSILON * gsl_vector_get (&S.vector, 0);
    for (i = 0; i < ns; ++i)
      {
        if (gsl_vector_get (&S.vector, i) <= tol)
          gsl_vector_set (&S.vector, i, 0.0);
      }
  }

  w->svd_valid = 1;
  w->svd_full = full;

  /* hz, beta and |beta| of the active right hand side */
  regls_active_rhs (w);

  return GSL_SUCCESS;
}

/*
regls_active_rhs()
  Copy the quantities of the active right hand side, of several
(w->nrhs > 1), to w->z, w->rho and, if the singular values are valid,
w->hz and w->beta; and |beta| to w->babs
*/

static void
regls_active_rhs (gsl_regls_complex_workspace * w)
{
  if (w->nrhs > 1)
    {
      gsl_vector_complex_const_view z = gsl_matrix_complex_const_column (w->Z, w->irhs);

      gsl_vector_complex_memcpy (w->z, &z.vector);
      w->rho = gsl_vector_get (w->rhos, w->irhs);

      if (w->svd_valid)
        {
          gsl_vector_complex_const_view hz = gsl_matrix_complex_const_column (w->HZ, w->irhs);
          gsl_vector_complex_const_view beta = gsl_matrix_complex_const_column (w->Beta, w->irhs);

          gsl_vector_complex_memcpy (w->hz, &hz.vector);
          gsl_vector_complex_memcpy (w->beta, &beta.vector);
        }
    }

  if (w->svd_valid)
    {
      size_t i;

      for (i = 0; i < w->ns; ++i)
        gsl_vector_set (w->babs, i, gsl_complex_abs (gsl_vector_complex_get (w->beta, i)));
    }
}

/* the spectrum of the standard form (w prepared) for the functions of spectrum.c */
static void
regls_get_spectrum (const gsl_regls_complex_workspace * w, regls_spectrum * sp)
{
  sp->M = w->M;
  sp->ns = w->ns;
  sp->nnull = w->nnull;
  sp->rho = w->rho;
  sp->S = w->S;
  sp->beta = w->babs;
  sp->cplx = 1;
}
