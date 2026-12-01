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
  gsl_vector * w = gsl_vector_alloc(N);
  size_t i, k;

  gsl_matrix_memcpy(A1, A);
  s += gsl_linalg_SV_values(A1, NULL, sv0, w);

  gsl_matrix_memcpy(QB, A);
  s += gsl_linalg_bidiag_band_reduce(QB, TU, TV, work);
  s += gsl_linalg_bidiag_band_unpack_B(QB, nb, AB);

  for (k = 0; k < N; ++k)
    {
      const size_t i0 = (k > nb) ? k - nb : 0;

      for (i = i0; i <= k; ++i)
        gsl_matrix_set(S, i, k, gsl_matrix_get(AB, k, nb + i - k));
    }

  s += gsl_linalg_SV_values(S, NULL, sv1, w);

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
  gsl_vector_free(w);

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
