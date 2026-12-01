/* linalg/test_bband.c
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
 * gsl_linalg_bidiag_band_reduce() of an M-by-N matrix with nb superdiagonals,
 * A = U S V^T. With G = U^T A = S V^T (gsl_linalg_bidiag_band_UTmat()),
 * G G^T = S S^T tests U, the band S and the orthogonality of V; and S has
 * the singular values of A
 */
static int
test_bidiag_band_eps(const gsl_matrix * A, const size_t nb, const double eps)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * QB = gsl_matrix_alloc(M, N);
  gsl_matrix * TU = gsl_matrix_alloc(nb, N);
  gsl_matrix * TV = gsl_matrix_alloc(nb, N);
  gsl_matrix * work = gsl_matrix_alloc(nb, M);
  gsl_matrix * workN = gsl_matrix_alloc(nb, N);
  gsl_matrix * AB = gsl_matrix_alloc(N, nb + 1);
  gsl_matrix * S = gsl_matrix_calloc(M, N);
  gsl_matrix * G = gsl_matrix_alloc(M, N);
  gsl_matrix * GGT = gsl_matrix_alloc(M, M);
  gsl_matrix * SST = gsl_matrix_alloc(M, M);
  char desc[128];
  size_t i, k;

  sprintf(desc, "bidiag_band (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  gsl_matrix_memcpy(QB, A);
  s += gsl_linalg_bidiag_band_reduce(QB, TU, TV, work);
  s += gsl_linalg_bidiag_band_unpack_B(QB, nb, AB);

  /* dense S from the packed band */
  for (k = 0; k < N; ++k)
    {
      const size_t i0 = (k > nb) ? k - nb : 0;

      for (i = i0; i <= k; ++i)
        gsl_matrix_set(S, i, k, gsl_matrix_get(AB, k, nb + i - k));
    }

  /* G = U^T A */
  gsl_matrix_memcpy(G, A);
  s += gsl_linalg_bidiag_band_UTmat(QB, TU, G, workN);

  gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, G, G, 0.0, GGT);
  gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, S, S, 0.0, SST);
  s += test_matrix_normwise(GGT, SST, eps, desc, " U^T A A^T U = S S^T");

  gsl_matrix_free(QB);
  gsl_matrix_free(TU);
  gsl_matrix_free(TV);
  gsl_matrix_free(work);
  gsl_matrix_free(workN);
  gsl_matrix_free(AB);
  gsl_matrix_free(S);
  gsl_matrix_free(G);
  gsl_matrix_free(GGT);
  gsl_matrix_free(SST);

  return s;
}

/*
 * gsl_linalg_complex_bidiag_band_reduce() of an M-by-N matrix with nb superdiagonals,
 * A = U S V^H. With G = U^H A = S V^H (gsl_linalg_complex_bidiag_band_UHmat()),
 * G G^H = S S^H tests U, the band S and the unitarity of V; and S has
 * the singular values of A
 */
static int
test_bidiag_bandc_eps(const gsl_matrix_complex * A, const size_t nb, const double eps)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix_complex * QB = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * TU = gsl_matrix_complex_alloc(nb, N);
  gsl_matrix_complex * TV = gsl_matrix_complex_alloc(nb, N);
  gsl_matrix_complex * work = gsl_matrix_complex_alloc(nb, M);
  gsl_matrix_complex * workN = gsl_matrix_complex_alloc(nb, N);
  gsl_matrix_complex * AB = gsl_matrix_complex_alloc(N, nb + 1);
  gsl_matrix_complex * S = gsl_matrix_complex_calloc(M, N);
  gsl_matrix_complex * G = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * GGH = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * SSH = gsl_matrix_complex_alloc(M, M);
  char desc[128];
  size_t i, k;

  sprintf(desc, "complex bidiag_band (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  gsl_matrix_complex_memcpy(QB, A);
  s += gsl_linalg_complex_bidiag_band_reduce(QB, TU, TV, work);
  s += gsl_linalg_complex_bidiag_band_unpack_B(QB, nb, AB);

  /* dense S from the packed band */
  for (k = 0; k < N; ++k)
    {
      const size_t i0 = (k > nb) ? k - nb : 0;

      for (i = i0; i <= k; ++i)
        gsl_matrix_complex_set(S, i, k, gsl_matrix_complex_get(AB, k, nb + i - k));
    }

  /* G = U^H A */
  gsl_matrix_complex_memcpy(G, A);
  s += gsl_linalg_complex_bidiag_band_UHmat(QB, TU, G, workN);

  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, G, G, GSL_COMPLEX_ZERO, GGH);
  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, S, S, GSL_COMPLEX_ZERO, SSH);
  s += test_matrix_normwise_complex(GGH, SSH, eps, desc, " U^H A A^H U = S S^H");

  gsl_matrix_complex_free(QB);
  gsl_matrix_complex_free(TU);
  gsl_matrix_complex_free(TV);
  gsl_matrix_complex_free(work);
  gsl_matrix_complex_free(workN);
  gsl_matrix_complex_free(AB);
  gsl_matrix_complex_free(S);
  gsl_matrix_complex_free(G);
  gsl_matrix_complex_free(GGH);
  gsl_matrix_complex_free(SSH);

  return s;
}

/* the band matrix of gsl_linalg_bidiag_band_reduce() has the singular values of A */
static int
test_bidiag_band_svals_eps(const gsl_matrix * A, const size_t nb, const double eps)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * QB = gsl_matrix_alloc(M, N);
  gsl_matrix * TU = gsl_matrix_alloc(nb, N);
  gsl_matrix * TV = gsl_matrix_alloc(nb, N);
  gsl_matrix * work = gsl_matrix_alloc(nb, M);
  gsl_matrix * AB = gsl_matrix_alloc(N, nb + 1);
  gsl_matrix * S = gsl_matrix_calloc(N, N);
  gsl_matrix * A1 = gsl_matrix_alloc(M, N);
  gsl_vector * sv0 = gsl_vector_alloc(N);
  gsl_vector * sv1 = gsl_vector_alloc(N);
  gsl_matrix * wm = gsl_matrix_alloc(3, 2 * N + GSL_MAX(2 * N, M));
  size_t i, k;

  gsl_matrix_memcpy(A1, A);
  s += gsl_linalg_SV_values(A1, NULL, NULL, sv0, wm);

  gsl_matrix_memcpy(QB, A);
  s += gsl_linalg_bidiag_band_reduce(QB, TU, TV, work);
  s += gsl_linalg_bidiag_band_unpack_B(QB, nb, AB);

  for (k = 0; k < N; ++k)
    {
      const size_t i0 = (k > nb) ? k - nb : 0;

      for (i = i0; i <= k; ++i)
        gsl_matrix_set(S, i, k, gsl_matrix_get(AB, k, nb + i - k));
    }

  s += gsl_linalg_SV_values(S, NULL, NULL, sv1, wm);

  for (i = 0; i < N; ++i)
    {
      gsl_test_abs(gsl_vector_get(sv1, i), gsl_vector_get(sv0, i), eps * gsl_vector_get(sv0, 0),
                   "bidiag_band (%lu,%lu) nb=%lu singular value %lu", (unsigned long) M, (unsigned long) N,
                   (unsigned long) nb, (unsigned long) i);
    }

  gsl_matrix_free(QB);
  gsl_matrix_free(TU);
  gsl_matrix_free(TV);
  gsl_matrix_free(work);
  gsl_matrix_free(AB);
  gsl_matrix_free(S);
  gsl_matrix_free(A1);
  gsl_vector_free(sv0);
  gsl_vector_free(sv1);
  gsl_matrix_free(wm);

  return s;
}

static int
test_bidiag_band(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 4, 7 };
  size_t M, N, k;

  for (M = 1; M <= 24; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          const double eps = 1.0e3 * M * GSL_DBL_EPSILON;
          gsl_matrix * A = gsl_matrix_alloc(M, N);
          gsl_matrix_complex * Ac = gsl_matrix_complex_alloc(M, N);

          create_random_matrix(A, r);
          create_random_complex_matrix(Ac, r);

          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]); ++k)
            {
              if (nbs[k] <= N)
                {
                  s += test_bidiag_band_eps(A, nbs[k], eps);
                  s += test_bidiag_band_svals_eps(A, nbs[k], eps);
                  s += test_bidiag_bandc_eps(Ac, nbs[k], eps);
                }
            }

          /* nb = N: one panel */
          s += test_bidiag_band_eps(A, N, eps);
          s += test_bidiag_bandc_eps(Ac, N, eps);

          gsl_matrix_free(A);
          gsl_matrix_complex_free(Ac);
        }
    }

  return s;
}

/*
 * gsl_linalg_bidiag_band_decomp() of a random M-by-N band matrix with lb
 * subdiagonals and ub superdiagonals, A = Q B P^T: with the identity
 * matrices on input, QTB = Q^T and PTC = P^T, which are orthogonal, and
 * Q^T A P = B
 */
static int
test_bidiag_band_decomp_eps(const size_t M, const size_t N, const size_t lb, const size_t ub,
                            const double eps, gsl_rng * r)
{
  int s = 0;
  gsl_matrix * A = gsl_matrix_calloc(M, N);
  gsl_matrix * AB = gsl_matrix_calloc(N, lb + ub + 1);
  gsl_matrix * AB0 = gsl_matrix_alloc(N, lb + ub + 1);
  gsl_matrix * work = gsl_matrix_alloc(N, 2 * lb + ub + 3);
  gsl_matrix * QT = gsl_matrix_alloc(M, M);
  gsl_matrix * PT = gsl_matrix_alloc(N, N);
  gsl_matrix * IM = gsl_matrix_alloc(M, M);
  gsl_matrix * IN = gsl_matrix_alloc(N, N);
  gsl_matrix * QQ = gsl_matrix_alloc(M, M);
  gsl_matrix * PP = gsl_matrix_alloc(N, N);
  gsl_matrix * QTA = gsl_matrix_alloc(M, N);
  gsl_matrix * QTAP = gsl_matrix_alloc(M, N);
  gsl_matrix * B = gsl_matrix_calloc(M, N);
  gsl_vector * d = gsl_vector_alloc(N);
  gsl_vector * e = gsl_vector_alloc(GSL_MAX(N, 2) - 1);
  gsl_vector_view ev = gsl_vector_subvector(e, 0, N - 1);
  char desc[128];
  size_t i, j;

  sprintf(desc, "bidiag_band_decomp (%lu,%lu) lb=%lu ub=%lu", (unsigned long) M, (unsigned long) N,
          (unsigned long) lb, (unsigned long) ub);

  for (j = 0; j < N; ++j)
    {
      const size_t i0 = (j > ub) ? j - ub : 0;
      const size_t i1 = GSL_MIN(M - 1, j + lb);

      for (i = i0; i <= i1; ++i)
        {
          const double aij = gsl_rng_uniform(r) - 0.5;
          gsl_matrix_set(A, i, j, aij);
          gsl_matrix_set(AB, j, ub + i - j, aij);
        }
    }

  gsl_matrix_memcpy(AB0, AB);
  gsl_matrix_set_identity(QT);
  gsl_matrix_set_identity(PT);
  gsl_matrix_set_identity(IM);
  gsl_matrix_set_identity(IN);

  s += gsl_linalg_bidiag_band_decomp(M, lb, ub, AB, d, &ev.vector, QT, PT, work);

  /* AB is not modified */
  s += test_matrix_normwise(AB, AB0, 0.0, desc, " AB unchanged");

  gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, QT, QT, 0.0, QQ);
  s += test_matrix_normwise(QQ, IM, eps, desc, " Q^T Q");

  gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, PT, PT, 0.0, PP);
  s += test_matrix_normwise(PP, IN, eps, desc, " P^T P");

  for (i = 0; i < N; ++i)
    {
      gsl_matrix_set(B, i, i, gsl_vector_get(d, i));
      if (i + 1 < N)
        gsl_matrix_set(B, i, i + 1, gsl_vector_get(e, i));
    }

  gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, 1.0, QT, A, 0.0, QTA);
  gsl_blas_dgemm(CblasNoTrans, CblasTrans, 1.0, QTA, PT, 0.0, QTAP);
  s += test_matrix_normwise(QTAP, B, eps, desc, " Q^T A P = B");

  /* without QTB and PTC: the same bidiagonal matrix */
  {
    gsl_vector * d2 = gsl_vector_alloc(N);
    gsl_vector * e2 = gsl_vector_alloc(GSL_MAX(N, 2) - 1);
    gsl_vector_view e2v = gsl_vector_subvector(e2, 0, N - 1);

    s += gsl_linalg_bidiag_band_decomp(M, lb, ub, AB, d2, &e2v.vector, NULL, NULL, work);

    for (i = 0; i < N; ++i)
      {
        gsl_test_abs(gsl_vector_get(d2, i), gsl_vector_get(d, i), 0.0, "%s diag[%lu] without QTB/PTC", desc, (unsigned long) i);
        if (i + 1 < N)
          gsl_test_abs(gsl_vector_get(e2, i), gsl_vector_get(e, i), 0.0, "%s superdiag[%lu] without QTB/PTC", desc, (unsigned long) i);
      }

    gsl_vector_free(d2);
    gsl_vector_free(e2);
  }

  gsl_matrix_free(A);
  gsl_matrix_free(AB);
  gsl_matrix_free(AB0);
  gsl_matrix_free(work);
  gsl_matrix_free(QT);
  gsl_matrix_free(PT);
  gsl_matrix_free(IM);
  gsl_matrix_free(IN);
  gsl_matrix_free(QQ);
  gsl_matrix_free(PP);
  gsl_matrix_free(QTA);
  gsl_matrix_free(QTAP);
  gsl_matrix_free(B);
  gsl_vector_free(d);
  gsl_vector_free(e);

  return s;
}

/*
 * gsl_linalg_complex_bidiag_band_decomp() of a random M-by-N band matrix with lb
 * subdiagonals and ub superdiagonals, A = Q B P^H: with the identity
 * matrices on input, QTB = Q^H and PTC = P^H, which are unitary, and
 * Q^H A P = B
 */
static int
test_bidiag_bandc_decomp_eps(const size_t M, const size_t N, const size_t lb, const size_t ub,
                            const double eps, gsl_rng * r)
{
  int s = 0;
  gsl_matrix_complex * A = gsl_matrix_complex_calloc(M, N);
  gsl_matrix_complex * AB = gsl_matrix_complex_calloc(N, lb + ub + 1);
  gsl_matrix_complex * AB0 = gsl_matrix_complex_alloc(N, lb + ub + 1);
  gsl_matrix_complex * work = gsl_matrix_complex_alloc(N, 2 * lb + ub + 3);
  gsl_matrix_complex * QT = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * PT = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * IM = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * IN = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * QQ = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * PP = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * QTA = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * QTAP = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * B = gsl_matrix_complex_calloc(M, N);
  gsl_vector * d = gsl_vector_alloc(N);
  gsl_vector * e = gsl_vector_alloc(GSL_MAX(N, 2) - 1);
  gsl_vector_view ev = gsl_vector_subvector(e, 0, N - 1);
  char desc[128];
  size_t i, j;

  sprintf(desc, "complex bidiag_band_decomp (%lu,%lu) lb=%lu ub=%lu", (unsigned long) M, (unsigned long) N,
          (unsigned long) lb, (unsigned long) ub);

  for (j = 0; j < N; ++j)
    {
      const size_t i0 = (j > ub) ? j - ub : 0;
      const size_t i1 = GSL_MIN(M - 1, j + lb);

      for (i = i0; i <= i1; ++i)
        {
          gsl_complex aij;

          GSL_SET_COMPLEX(&aij, gsl_rng_uniform(r) - 0.5, gsl_rng_uniform(r) - 0.5);
          gsl_matrix_complex_set(A, i, j, aij);
          gsl_matrix_complex_set(AB, j, ub + i - j, aij);
        }
    }

  gsl_matrix_complex_memcpy(AB0, AB);
  gsl_matrix_complex_set_identity(QT);
  gsl_matrix_complex_set_identity(PT);
  gsl_matrix_complex_set_identity(IM);
  gsl_matrix_complex_set_identity(IN);

  s += gsl_linalg_complex_bidiag_band_decomp(M, lb, ub, AB, d, &ev.vector, QT, PT, work);

  /* AB is not modified */
  s += test_matrix_normwise_complex(AB, AB0, 0.0, desc, " AB unchanged");

  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, QT, QT, GSL_COMPLEX_ZERO, QQ);
  s += test_matrix_normwise_complex(QQ, IM, eps, desc, " Q^H Q");

  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, PT, PT, GSL_COMPLEX_ZERO, PP);
  s += test_matrix_normwise_complex(PP, IN, eps, desc, " P^H P");

  for (i = 0; i < N; ++i)
    {
      gsl_matrix_complex_set(B, i, i, gsl_complex_rect(gsl_vector_get(d, i), 0.0));
      if (i + 1 < N)
        gsl_matrix_complex_set(B, i, i + 1, gsl_complex_rect(gsl_vector_get(e, i), 0.0));

      /* the bidiagonal matrix of a complex matrix is real and non-negative */
      gsl_test(!(gsl_vector_get(d, i) >= 0.0), "%s diag[%lu] >= 0", desc, (unsigned long) i);
      if (i + 1 < N)
        gsl_test(!(gsl_vector_get(e, i) >= 0.0), "%s superdiag[%lu] >= 0", desc, (unsigned long) i);
    }

  gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, QT, A, GSL_COMPLEX_ZERO, QTA);
  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, QTA, PT, GSL_COMPLEX_ZERO, QTAP);
  s += test_matrix_normwise_complex(QTAP, B, eps, desc, " Q^H A P = B");

  /* without QTB and PTC: the same bidiagonal matrix */
  {
    gsl_vector * d2 = gsl_vector_alloc(N);
    gsl_vector * e2 = gsl_vector_alloc(GSL_MAX(N, 2) - 1);
    gsl_vector_view e2v = gsl_vector_subvector(e2, 0, N - 1);

    s += gsl_linalg_complex_bidiag_band_decomp(M, lb, ub, AB, d2, &e2v.vector, NULL, NULL, work);

    for (i = 0; i < N; ++i)
      {
        gsl_test_abs(gsl_vector_get(d2, i), gsl_vector_get(d, i), 0.0, "%s diag[%lu] without QTB/PTC", desc, (unsigned long) i);
        if (i + 1 < N)
          gsl_test_abs(gsl_vector_get(e2, i), gsl_vector_get(e, i), 0.0, "%s superdiag[%lu] without QTB/PTC", desc, (unsigned long) i);
      }

    gsl_vector_free(d2);
    gsl_vector_free(e2);
  }

  gsl_matrix_complex_free(A);
  gsl_matrix_complex_free(AB);
  gsl_matrix_complex_free(AB0);
  gsl_matrix_complex_free(work);
  gsl_matrix_complex_free(QT);
  gsl_matrix_complex_free(PT);
  gsl_matrix_complex_free(IM);
  gsl_matrix_complex_free(IN);
  gsl_matrix_complex_free(QQ);
  gsl_matrix_complex_free(PP);
  gsl_matrix_complex_free(QTA);
  gsl_matrix_complex_free(QTAP);
  gsl_matrix_complex_free(B);
  gsl_vector_free(d);
  gsl_vector_free(e);

  return s;
}

/*
 * the two stages together: A -> band -> bidiagonal; the bidiagonal matrix
 * has the singular values of A
 */
static int
test_bidiag_two_stage_eps(const gsl_matrix * A, const size_t nb, const double eps)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  gsl_matrix * QB = gsl_matrix_alloc(M, N);
  gsl_matrix * TU = gsl_matrix_alloc(nb, N);
  gsl_matrix * TV = gsl_matrix_alloc(nb, N);
  gsl_matrix * work = gsl_matrix_alloc(nb, M);
  gsl_matrix * AB = gsl_matrix_alloc(N, nb + 1);
  gsl_matrix * work2 = gsl_matrix_alloc(N, nb + 3);
  gsl_matrix * B = gsl_matrix_calloc(N, N);
  gsl_matrix * A1 = gsl_matrix_alloc(M, N);
  gsl_vector * d = gsl_vector_alloc(N);
  gsl_vector * e = gsl_vector_alloc(N - 1);
  gsl_vector * sv0 = gsl_vector_alloc(N);
  gsl_vector * sv1 = gsl_vector_alloc(N);
  gsl_matrix * wm = gsl_matrix_alloc(3, 2 * N + GSL_MAX(2 * N, M));
  size_t i;

  gsl_matrix_memcpy(A1, A);
  s += gsl_linalg_SV_values(A1, NULL, NULL, sv0, wm);

  gsl_matrix_memcpy(QB, A);
  s += gsl_linalg_bidiag_band_reduce(QB, TU, TV, work);
  s += gsl_linalg_bidiag_band_unpack_B(QB, nb, AB);
  s += gsl_linalg_bidiag_band_decomp(N, 0, nb, AB, d, e, NULL, NULL, work2);

  for (i = 0; i < N; ++i)
    {
      gsl_matrix_set(B, i, i, gsl_vector_get(d, i));
      if (i + 1 < N)
        gsl_matrix_set(B, i, i + 1, gsl_vector_get(e, i));
    }

  s += gsl_linalg_SV_values(B, NULL, NULL, sv1, wm);

  for (i = 0; i < N; ++i)
    {
      gsl_test_abs(gsl_vector_get(sv1, i), gsl_vector_get(sv0, i), eps * gsl_vector_get(sv0, 0),
                   "bidiag two-stage (%lu,%lu) nb=%lu singular value %lu", (unsigned long) M, (unsigned long) N,
                   (unsigned long) nb, (unsigned long) i);
    }

  gsl_matrix_free(QB);
  gsl_matrix_free(TU);
  gsl_matrix_free(TV);
  gsl_matrix_free(work);
  gsl_matrix_free(AB);
  gsl_matrix_free(work2);
  gsl_matrix_free(B);
  gsl_matrix_free(A1);
  gsl_vector_free(d);
  gsl_vector_free(e);
  gsl_vector_free(sv0);
  gsl_vector_free(sv1);
  gsl_matrix_free(wm);

  return s;
}

static int
test_bidiag_band_decomp(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 4, 7 };
  size_t M, N, lb, ub, k, dm;

  for (N = 2; N <= 12; ++N)
    {
      for (dm = 0; dm < 4; ++dm)
        {
          const double eps = 1.0e3 * (N + dm) * GSL_DBL_EPSILON;

          M = N + dm;

          for (lb = 0; lb <= 4 && lb < M; ++lb)
            {
              for (ub = 0; ub <= 5 && ub < N; ++ub)
                {
                  s += test_bidiag_band_decomp_eps(M, N, lb, ub, eps, r);
                  s += test_bidiag_bandc_decomp_eps(M, N, lb, ub, eps, r);
                }
            }
        }
    }

  for (M = 2; M <= 20; ++M)
    {
      for (N = 2; N <= M; ++N)
        {
          gsl_matrix * A = gsl_matrix_alloc(M, N);

          create_random_matrix(A, r);

          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]); ++k)
            {
              if (nbs[k] < N)
                s += test_bidiag_two_stage_eps(A, nbs[k], 1.0e3 * M * GSL_DBL_EPSILON);
            }

          gsl_matrix_free(A);
        }
    }

  return s;
}
