/* linalg/test_qrc.c
 *
 * Copyright (C) 2020 Patrick Alken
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

#include <config.h>
#include <stdlib.h>
#include <gsl/gsl_test.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_ieee_utils.h>
#include <gsl/gsl_permute_vector.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_permutation.h>

static int
test_QRc_decomp_eps(const gsl_matrix_complex * m, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = m->size1;
  const size_t N = m->size2;
  size_t i, j;

  gsl_matrix_complex * qr = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * a  = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * q  = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * r  = gsl_matrix_complex_alloc(M, N);
  gsl_vector_complex * d = gsl_vector_complex_alloc(N);

  gsl_matrix_complex_memcpy(qr, m);

  s += gsl_linalg_complex_QR_decomp(qr, d);
  s += gsl_linalg_complex_QR_unpack(qr, d, q, r);
  
  /* compute a = q r */
  gsl_blas_zgemm (CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, q, r, GSL_COMPLEX_ZERO, a);

  for (i = 0; i < M; i++) {
    for (j = 0; j < N; j++) {
      gsl_complex aij = gsl_matrix_complex_get(a, i, j);
      gsl_complex mij = gsl_matrix_complex_get(m, i, j);
      int foo_r = check(GSL_REAL(aij), GSL_REAL(mij), eps);
      int foo_i = check(GSL_IMAG(aij), GSL_IMAG(mij), eps);
      if (foo_r || foo_i)
        {
          printf("%s (%3lu,%3lu)[%lu,%lu]: %22.18g   %22.18g\n", desc, M, N, i, j, GSL_REAL(aij), GSL_REAL(mij));
          printf("%s (%3lu,%3lu)[%lu,%lu]: %22.18g   %22.18g\n", desc, M, N, i, j, GSL_IMAG(aij), GSL_IMAG(mij));
        }
      s += foo_r + foo_i;
    }
  }

  gsl_vector_complex_free(d);
  gsl_matrix_complex_free(qr);
  gsl_matrix_complex_free(a);
  gsl_matrix_complex_free(q);
  gsl_matrix_complex_free(r);

  return s;
}

static int
test_QRc_decomp(gsl_rng * r)
{
  int s = 0;
  size_t N, M;

  /* test random matrices */
  for (N = 1; N <= 20; ++N)
    {
      for (M = 1; M <= 20; ++M)
        {
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(N, M);

          create_random_complex_matrix(A, r);
          test_QRc_decomp_eps(A, 1.0e6 * GSL_MAX(N, M) * GSL_DBL_EPSILON, "complex_QR_decomp random");

          gsl_matrix_complex_free(A);
        }
    }

  return s;
}

static int
test_QRc_solve_eps(const gsl_matrix_complex * A, const gsl_vector_complex * rhs, const gsl_vector_complex * sol,
                   const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;

  gsl_matrix_complex * QR = gsl_matrix_complex_alloc(M, N);
  gsl_vector_complex * tau = gsl_vector_complex_alloc(N);
  gsl_vector_complex * x  = gsl_vector_complex_alloc(N);

  gsl_matrix_complex_memcpy(QR, A);

  s += gsl_linalg_complex_QR_decomp(QR, tau);
  s += gsl_linalg_complex_QR_solve(QR, tau, rhs, x);

  s += test_solution_normwise_complex(x, sol, eps, desc, "");

  gsl_matrix_complex_free(QR);
  gsl_vector_complex_free(tau);
  gsl_vector_complex_free(x);

  return s;
}

static int
test_QRc_solve(gsl_rng * r)
{
  int s = 0;
  size_t N;

  for (N = 1; N <= 50; ++N)
    {
      gsl_matrix_complex * A = gsl_matrix_complex_alloc(N, N);
      gsl_vector_complex * sol = gsl_vector_complex_alloc(N);
      gsl_vector_complex * rhs = gsl_vector_complex_alloc(N);

      create_random_complex_matrix(A, r);
      create_random_complex_vector(sol, r);
      gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, A, sol, GSL_COMPLEX_ZERO, rhs);

      s += test_QRc_solve_eps(A, rhs, sol, TEST_SOLVE_C * N * GSL_DBL_EPSILON * test_cond_complex(A),
                              "complex_QR_solve random");

      gsl_matrix_complex_free(A);
      gsl_vector_complex_free(sol);
      gsl_vector_complex_free(rhs);
    }

  return s;
}

static int
test_QRc_lssolve_eps(const gsl_matrix_complex * A, const gsl_vector_complex * rhs, const gsl_vector_complex * sol,
                     const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  size_t i;

  gsl_matrix_complex * QR = gsl_matrix_complex_alloc(M, N);
  gsl_vector_complex * tau = gsl_vector_complex_alloc(N);
  gsl_vector_complex * x  = gsl_vector_complex_alloc(N);
  gsl_vector_complex * r  = gsl_vector_complex_alloc(M);
  gsl_vector_complex * r2  = gsl_vector_complex_alloc(M);

  gsl_matrix_complex_memcpy(QR, A);

  s += gsl_linalg_complex_QR_decomp(QR, tau);
  s += gsl_linalg_complex_QR_lssolve(QR, tau, rhs, x, r);

  for (i = 0; i < N; i++)
    {
      gsl_complex xi = gsl_vector_complex_get(x, i);
      gsl_complex yi = gsl_vector_complex_get(sol, i);

      gsl_test_rel(GSL_REAL(xi), GSL_REAL(yi), eps, "%s sol real (%3lu)[%lu]: %22.18g   %22.18g\n",
                   desc, N, i, GSL_REAL(xi), GSL_REAL(yi));
      gsl_test_rel(GSL_IMAG(xi), GSL_IMAG(yi), eps, "%s sol imag (%3lu)[%lu]: %22.18g   %22.18g\n",
                   desc, N, i, GSL_IMAG(xi), GSL_IMAG(yi));
    }

  /* compute residual and check */
  gsl_vector_complex_memcpy(r2, rhs);
  gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_NEGONE, A, sol, GSL_COMPLEX_ONE, r2);

  for (i = 0; i < M; i++)
    {
      gsl_complex xi = gsl_vector_complex_get(r, i);
      gsl_complex yi = gsl_vector_complex_get(r2, i);

      gsl_test_rel(GSL_REAL(xi), GSL_REAL(yi), eps, "%s res real (%3lu)[%lu]: %22.18g   %22.18g\n",
                   desc, N, i, GSL_REAL(xi), GSL_REAL(yi));
      gsl_test_rel(GSL_IMAG(xi), GSL_IMAG(yi), eps, "%s res imag (%3lu)[%lu]: %22.18g   %22.18g\n",
                   desc, N, i, GSL_IMAG(xi), GSL_IMAG(yi));
    }

  gsl_matrix_complex_free(QR);
  gsl_vector_complex_free(tau);
  gsl_vector_complex_free(x);
  gsl_vector_complex_free(r);
  gsl_vector_complex_free(r2);

  return s;
}

static int
test_QRc_lssolve()
{
  int s = 0;
  const double tol = 1.0e-10;

  {
    const double A_data[] = { 6.70178096995592e-01, 2.51765675689489e-01, 7.18387884271362e-01, 3.61106008613644e-01,
                              3.36342428526987e-02, 5.25755806084206e-01, 5.87596968507183e-01, 5.27700895952418e-01,
                              6.85871226549483e-01, 3.71216051930735e-01, 4.40045953339814e-01, 2.08875308141557e-01,
                              8.62676230425306e-01, 5.79995188556082e-01, 4.86983443637474e-02, 2.82915411954634e-01,
                              2.92843706013013e-01, 5.61536446182319e-01, 6.85137614758495e-02, 8.90853425372411e-01,
                              4.38527971314087e-01, 4.78136089625096e-01, 1.57942824868494e-01, 8.38451530279972e-01,
                              6.36273325487226e-01, 7.74039464290391e-02, 5.45646256301364e-01, 7.80075219450629e-01,
                              9.27400956530167e-01, 7.01700239834713e-02, 1.09682812589509e-01, 5.64047584357803e-01,
                              4.46922541620762e-02, 3.03438549353353e-01, 8.09200219159660e-01, 1.44245237525133e-01 };
    const double rhs_data[] = { 5.82246876454474e-01, 1.42259458199622e-02, 6.25588177982770e-01, 3.79195077388159e-01,
                                8.45448918385455e-02, 3.20808711881935e-01, 8.02701461544476e-01, 5.65141425118050e-01,
                                8.34227120735637e-01, 4.69005326248388e-01, 9.73712086117648e-01, 3.47197650692321e-01 };
    const double sol_data[] = { -2.07103028285037e-01, -3.77392587461962e-01,
                                 7.46590544020302e-01, -1.10976592416587e-01,
                                 6.07653916072011e-01,  2.05471935567110e-01 };
    gsl_matrix_complex_const_view A = gsl_matrix_complex_const_view_array(A_data, 6, 3);
    gsl_vector_complex_const_view rhs = gsl_vector_complex_const_view_array(rhs_data, 6);
    gsl_vector_complex_const_view sol = gsl_vector_complex_const_view_array(sol_data, 3);

    test_QRc_lssolve_eps(&A.matrix, &rhs.vector, &sol.vector, tol, "complex QR_lssolve test1");
  }

  return s;
}

static int
test_QRc_decomp_r_eps(const gsl_matrix_complex * m, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = m->size1;
  const size_t N = m->size2;

  gsl_matrix_complex * QR = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * A  = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * R  = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * Q  = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex_view Q1 = gsl_matrix_complex_submatrix(Q, 0, 0, M, N);
  gsl_vector_complex_const_view tau = gsl_matrix_complex_const_diagonal(T);

  gsl_matrix_complex_memcpy(QR, m);

  s += gsl_linalg_complex_QR_decomp_r(QR, T);
  s += gsl_linalg_complex_QR_unpack_r(QR, T, Q, R);

  /* compute A = Q R */
  gsl_matrix_complex_memcpy(A, &Q1.matrix);
  gsl_blas_ztrmm (CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, R, A);

  s += test_matrix_normwise_complex(A, m, eps, desc, "");

  if (M > N)
    {
      gsl_matrix_complex * R_alt  = gsl_matrix_complex_alloc(M, N);
      gsl_matrix_complex * Q_alt  = gsl_matrix_complex_alloc(M, M);

      /* test that Q2 was computed correctly by comparing with Level 2 algorithm */
      gsl_linalg_complex_QR_unpack(QR, &tau.vector, Q_alt, R_alt);

      s += test_matrix_normwise_complex(Q, Q_alt, eps, desc, " Q");

      gsl_matrix_complex_free(R_alt);
      gsl_matrix_complex_free(Q_alt);
    }

  gsl_matrix_complex_free(QR);
  gsl_matrix_complex_free(T);
  gsl_matrix_complex_free(A);
  gsl_matrix_complex_free(Q);
  gsl_matrix_complex_free(R);

  return s;
}

static int
test_QRc_decomp_r(gsl_rng * r)
{
  int s = 0;
  size_t M, N;

  for (M = 1; M <= 50; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);

          create_random_complex_matrix(A, r);
          s += test_QRc_decomp_r_eps(A, 1.0e6 * M * GSL_DBL_EPSILON, "complex_QR_decomp_r random");

          gsl_matrix_complex_free(A);
        }
    }

  return s;
}

static int
test_QRc_solve_r_eps(const gsl_matrix_complex * A, const gsl_vector_complex * rhs, const gsl_vector_complex * sol,
                     const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;

  gsl_matrix_complex * QR = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_alloc(N, N);
  gsl_vector_complex * x  = gsl_vector_complex_alloc(N);

  gsl_matrix_complex_memcpy(QR, A);

  s += gsl_linalg_complex_QR_decomp_r(QR, T);
  s += gsl_linalg_complex_QR_solve_r(QR, T, rhs, x);

  s += test_solution_normwise_complex(x, sol, eps, desc, "");

  gsl_matrix_complex_free(QR);
  gsl_matrix_complex_free(T);
  gsl_vector_complex_free(x);

  return s;
}

static int
test_QRc_solve_r(gsl_rng * r)
{
  int s = 0;
  size_t N;

  for (N = 1; N <= 50; ++N)
    {
      gsl_matrix_complex * A = gsl_matrix_complex_alloc(N, N);
      gsl_vector_complex * sol = gsl_vector_complex_alloc(N);
      gsl_vector_complex * rhs = gsl_vector_complex_alloc(N);

      create_random_complex_matrix(A, r);
      create_random_complex_vector(sol, r);
      gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, A, sol, GSL_COMPLEX_ZERO, rhs);

      s += test_QRc_solve_r_eps(A, rhs, sol, TEST_SOLVE_C * N * GSL_DBL_EPSILON * test_cond_complex(A),
                                "complex_QR_solve_r random");

      gsl_matrix_complex_free(A);
      gsl_vector_complex_free(sol);
      gsl_vector_complex_free(rhs);
    }

  return s;
}

static int
test_QRc_lssolve_r_eps(const gsl_matrix_complex * A, const gsl_vector_complex * rhs, const gsl_vector_complex * sol,
                       const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  size_t i;

  gsl_matrix_complex * QR = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_alloc(N, N);
  gsl_vector_complex * x  = gsl_vector_complex_alloc(M);
  gsl_vector_complex * r  = gsl_vector_complex_alloc(M);
  gsl_vector_complex * work = gsl_vector_complex_alloc(N);
  gsl_vector_complex_const_view x1 = gsl_vector_complex_const_subvector(x, N, M - N);
  double rnorm_expected, rnorm;

  gsl_matrix_complex_memcpy(QR, A);

  s += gsl_linalg_complex_QR_decomp_r(QR, T);
  s += gsl_linalg_complex_QR_lssolve_r(QR, T, rhs, x, work);

  for (i = 0; i < N; i++)
    {
      gsl_complex xi = gsl_vector_complex_get(x, i);
      gsl_complex yi = gsl_vector_complex_get(sol, i);

      gsl_test_rel(GSL_REAL(xi), GSL_REAL(yi), eps, "%s sol real (%3lu)[%lu]: %22.18g   %22.18g\n",
                   desc, N, i, GSL_REAL(xi), GSL_REAL(yi));
      gsl_test_rel(GSL_IMAG(xi), GSL_IMAG(yi), eps, "%s sol imag (%3lu)[%lu]: %22.18g   %22.18g\n",
                   desc, N, i, GSL_IMAG(xi), GSL_IMAG(yi));
    }

  /* compute residual and check */
  gsl_vector_complex_memcpy(r, rhs);
  gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_NEGONE, A, sol, GSL_COMPLEX_ONE, r);

  rnorm_expected = gsl_blas_dznrm2(r);
  rnorm = gsl_blas_dznrm2(&x1.vector);
  gsl_test_rel(rnorm, rnorm_expected, eps, "%s rnorm (%3lu): %22.18g   %22.18g\n",
               desc, N, rnorm, rnorm_expected);

  gsl_matrix_complex_free(QR);
  gsl_matrix_complex_free(T);
  gsl_vector_complex_free(x);
  gsl_vector_complex_free(r);
  gsl_vector_complex_free(work);

  return s;
}

static int
test_QRc_lssolve_r()
{
  int s = 0;
  const double tol = 1.0e-10;

  {
    const double A_data[] = { 6.70178096995592e-01, 2.51765675689489e-01, 7.18387884271362e-01, 3.61106008613644e-01,
                              3.36342428526987e-02, 5.25755806084206e-01, 5.87596968507183e-01, 5.27700895952418e-01,
                              6.85871226549483e-01, 3.71216051930735e-01, 4.40045953339814e-01, 2.08875308141557e-01,
                              8.62676230425306e-01, 5.79995188556082e-01, 4.86983443637474e-02, 2.82915411954634e-01,
                              2.92843706013013e-01, 5.61536446182319e-01, 6.85137614758495e-02, 8.90853425372411e-01,
                              4.38527971314087e-01, 4.78136089625096e-01, 1.57942824868494e-01, 8.38451530279972e-01,
                              6.36273325487226e-01, 7.74039464290391e-02, 5.45646256301364e-01, 7.80075219450629e-01,
                              9.27400956530167e-01, 7.01700239834713e-02, 1.09682812589509e-01, 5.64047584357803e-01,
                              4.46922541620762e-02, 3.03438549353353e-01, 8.09200219159660e-01, 1.44245237525133e-01 };
    const double rhs_data[] = { 5.82246876454474e-01, 1.42259458199622e-02, 6.25588177982770e-01, 3.79195077388159e-01,
                                8.45448918385455e-02, 3.20808711881935e-01, 8.02701461544476e-01, 5.65141425118050e-01,
                                8.34227120735637e-01, 4.69005326248388e-01, 9.73712086117648e-01, 3.47197650692321e-01 };
    const double sol_data[] = { -2.07103028285037e-01, -3.77392587461962e-01,
                                 7.46590544020302e-01, -1.10976592416587e-01,
                                 6.07653916072011e-01,  2.05471935567110e-01 };
    gsl_matrix_complex_const_view A = gsl_matrix_complex_const_view_array(A_data, 6, 3);
    gsl_vector_complex_const_view rhs = gsl_vector_complex_const_view_array(rhs_data, 6);
    gsl_vector_complex_const_view sol = gsl_vector_complex_const_view_array(sol_data, 3);

    test_QRc_lssolve_r_eps(&A.matrix, &rhs.vector, &sol.vector, tol, "complex_QR_lssolve_r test1");
  }

  return s;
}

static int
test_QRc_lssolvem_r_eps(const gsl_matrix_complex * A, const gsl_matrix_complex * rhs, const gsl_matrix_complex * sol,
                        const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t nrhs = rhs->size2;
  size_t k;

  gsl_matrix_complex * QR = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * X  = gsl_matrix_complex_alloc(M, nrhs);
  gsl_vector_complex * r  = gsl_vector_complex_alloc(M);
  gsl_matrix_complex * work = gsl_matrix_complex_alloc(N, nrhs);
  double rnorm_expected, rnorm;

  gsl_matrix_complex_memcpy(QR, A);

  s += gsl_linalg_complex_QR_decomp_r(QR, T);
  s += gsl_linalg_complex_QR_lssolvem_r(QR, T, rhs, X, work);

  for (k = 0; k < nrhs; ++k)
    {
      size_t i;

      for (i = 0; i < N; i++)
        {
          gsl_complex xi = gsl_matrix_complex_get(X, i, k);
          gsl_complex yi = gsl_matrix_complex_get(sol, i, k);

          gsl_test_rel(GSL_REAL(xi), GSL_REAL(yi), eps, "%s sol real nrhs=%zu (%3lu)[%lu]: %22.18g   %22.18g\n",
                       desc, k, N, i, GSL_REAL(xi), GSL_REAL(yi));
          gsl_test_rel(GSL_IMAG(xi), GSL_IMAG(yi), eps, "%s sol imag nrhs=%zu (%3lu)[%lu]: %22.18g   %22.18g\n",
                       desc, k, N, i, GSL_IMAG(xi), GSL_IMAG(yi));
        }
    }

  if (M > N)
    {
      for (k = 0; k < nrhs; ++k)
        {
          gsl_vector_complex_const_view bk = gsl_matrix_complex_const_column(rhs, k);
          gsl_vector_complex_const_view xk = gsl_matrix_complex_const_column(sol, k);
          gsl_vector_complex_const_view xk1 = gsl_matrix_complex_const_subcolumn(X, k, N, M - N);

          /* compute residual and check */
          gsl_vector_complex_memcpy(r, &bk.vector);
          gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_NEGONE, A, &xk.vector, GSL_COMPLEX_ONE, r);

          rnorm_expected = gsl_blas_dznrm2(r);
          rnorm = gsl_blas_dznrm2(&xk1.vector);
          gsl_test_rel(rnorm, rnorm_expected, eps, "%s rnorm (%3lu): %22.18g   %22.18g\n",
                       desc, N, rnorm, rnorm_expected);
        }
    }

  gsl_matrix_complex_free(QR);
  gsl_matrix_complex_free(T);
  gsl_matrix_complex_free(X);
  gsl_vector_complex_free(r);
  gsl_matrix_complex_free(work);

  return s;
}

static int
test_QRc_lssolvem_r()
{
  int s = 0;
  const double tol = 1.0e-10;

  {
    const size_t nrhs = 5;
    const double A_data[] = { 9.04790504331649e-01, 9.80435212633848e-01, 1.07618101679494e-01, 7.79400596246746e-01,
                              7.17074458548151e-02, 9.99465052961555e-01, 3.67623687681568e-01, 7.34016608406609e-01,
                              9.99137872201521e-01, 9.99760542199001e-01, 7.67700087028891e-01, 8.29518609544701e-01,
                              4.17051704278540e-01, 2.94198087611007e-01, 6.32908348756727e-01, 1.81200841370848e-01,
                              2.68194867042750e-01, 4.97933586550018e-01, 6.56758624364592e-02, 2.57540516573773e-01,
                              8.53191450378142e-02, 4.99583529639620e-01, 2.94606770783577e-01, 5.78930337518868e-01,
                              5.30036746483061e-01, 8.76677557563410e-01, 1.29849802106692e-01, 6.95550100670606e-01,
                              4.94664396679213e-01, 7.48233978718139e-01, 5.07341136165628e-01, 3.10669190125673e-01,
                              7.96563087236516e-01, 1.84325544696376e-01, 8.39834331245121e-02, 9.90211235755048e-01 };

    const double rhs_data[] = { 4.50630210620736e-01, 4.97267370874787e-01, 2.46437678597798e-01, 3.13264224526596e-01,
                                8.59862919734670e-01, 4.10534319046098e-01, 8.48140889872288e-01, 7.97459010128614e-01,
                                1.20862599967272e-01, 7.43583140495215e-01, 4.39646575695404e-01, 5.02213530490653e-01,
                                4.45202431731400e-01, 5.29837188142220e-01, 3.77373297010637e-01, 2.04301381620252e-01,
                                7.37610234103160e-01, 3.21593171018591e-02, 2.84065205401820e-01, 6.42441908117899e-01,
                                9.21949893100580e-01, 1.24339834202199e-01, 1.39002028873496e-01, 4.93512416890204e-01,
                                2.83420745911325e-01, 8.53962751052260e-01, 6.90271409983557e-01, 5.59806616331154e-01,
                                5.64317015500352e-01, 8.71286341889171e-01, 5.60509858468075e-01, 6.88618812698512e-02,
                                4.12897987432566e-01, 5.31363799358777e-01, 1.57307252759713e-01, 2.87455856467685e-01,
                                6.64390820899717e-01, 1.11089890870597e-01, 8.99127336065928e-01, 9.40791012566710e-01,
                                4.17132391185994e-01, 6.31758887284191e-01, 9.65913520975680e-01, 1.17825148790175e-02,
                                9.16116408920661e-01, 2.10997841265471e-01, 3.97233306972833e-01, 8.77769863685340e-02,
                                3.67879563639024e-01, 5.52511777336222e-01, 6.96342946659169e-01, 7.06523500046434e-01,
                                7.08686214963970e-01, 6.91010747794824e-01, 1.80929707407004e-01, 5.19890424619853e-01,
                                8.06965146055253e-01, 1.01107591119553e-01, 3.71480780095518e-01, 2.14698063161488e-01 };

    const double sol_data[] = {  2.45487279069336e-01,  3.40446092408598e-02, -8.15927948533375e-02, -4.23937029294787e-01,
                                 5.45869724954213e-01, -4.11848713945504e-01,  3.12148846456684e-01,  2.98676719739628e-01,
                                 9.45419209111303e-02,  3.59201187278154e-02,  2.05691027187336e-01,  3.26423315586977e-01,
                                -6.54555685716176e-02,  5.46341004563229e-01, -5.63805129787749e-01,  3.03538012534692e-01,
                                 1.52247863836554e-01,  2.36910372211693e-02,  2.08544695180720e-01,  3.74036652095719e-02,
                                 2.62083323936319e-01, -5.55962448024165e-01,  7.53064079686481e-01, -4.65489181638711e-01,
                                 6.54511832291737e-01, -2.34400539603719e-01,  1.13123678116990e-01, -7.62902891573756e-01,
                                 5.25979044340358e-01, -9.37725922681537e-02 };

    gsl_matrix_complex_const_view A = gsl_matrix_complex_const_view_array(A_data, 6, 3);
    gsl_matrix_complex_const_view rhs = gsl_matrix_complex_const_view_array(rhs_data, 6, nrhs);
    gsl_matrix_complex_const_view sol = gsl_matrix_complex_const_view_array(sol_data, 3, nrhs);

    test_QRc_lssolvem_r_eps(&A.matrix, &rhs.matrix, &sol.matrix, tol, "complex_QR_lssolvem_r test1");
  }

  return s;
}

/* blocked complex_QR_decomp_r (T nb-by-N, nb < N) against the recursive one (nb = N) */

static int
test_QRc_decomp_r_blocked_eps(const gsl_matrix_complex * A, const size_t nb, const double eps, const char * desc)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = 2;
  gsl_matrix_complex * QR1 = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * QR2 = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T1 = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * T2 = gsl_matrix_complex_alloc(nb, N);
  gsl_matrix_complex * Q1 = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * Q2 = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * R = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * B = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * X1 = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * X2 = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * W = gsl_matrix_complex_alloc(N, K);
  gsl_vector_complex * b = gsl_vector_complex_alloc(M);
  gsl_vector_complex * x1 = gsl_vector_complex_alloc(M);
  gsl_vector_complex * x2 = gsl_vector_complex_alloc(M);
  gsl_vector_complex * work = gsl_vector_complex_alloc(N);
  size_t i, j;

  for (i = 0; i < M; ++i)
    {
      gsl_vector_complex_set(b, i, gsl_complex_rect(1.0 + 0.5 * sin(1.0 + i), cos(2.0 + i)));
      for (j = 0; j < K; ++j)
        gsl_matrix_complex_set(B, i, j, gsl_complex_rect(cos(1.0 + i + j), sin(3.0 + i - j)));
    }

  gsl_matrix_complex_memcpy(QR1, A);
  gsl_matrix_complex_memcpy(QR2, A);
  s += gsl_linalg_complex_QR_decomp_r(QR1, T1);
  s += gsl_linalg_complex_QR_decomp_r(QR2, T2);
  s += test_matrix_normwise_complex(QR2, QR1, eps, desc, " QR");

  s += gsl_linalg_complex_QR_lssolve_r(QR1, T1, b, x1, work);
  s += gsl_linalg_complex_QR_lssolve_r(QR2, T2, b, x2, work);
  s += test_solution_normwise_complex(x2, x1, eps, desc, " lssolve_r");

  gsl_vector_complex_memcpy(x1, b);
  gsl_vector_complex_memcpy(x2, b);
  s += gsl_linalg_complex_QR_QHvec_r(QR1, T1, x1, work);
  s += gsl_linalg_complex_QR_QHvec_r(QR2, T2, x2, work);
  s += test_solution_normwise_complex(x2, x1, eps, desc, " QHvec_r");

  gsl_matrix_complex_memcpy(X1, B);
  gsl_matrix_complex_memcpy(X2, B);
  s += gsl_linalg_complex_QR_QHmat_r(QR1, T1, X1, W);
  s += gsl_linalg_complex_QR_QHmat_r(QR2, T2, X2, W);
  s += test_matrix_normwise_complex(X2, X1, eps, desc, " QHmat_r");

  s += gsl_linalg_complex_QR_lssolvem_r(QR1, T1, B, X1, W);
  s += gsl_linalg_complex_QR_lssolvem_r(QR2, T2, B, X2, W);
  s += test_matrix_normwise_complex(X2, X1, eps, desc, " lssolvem_r");

  s += gsl_linalg_complex_QR_unpack_r(QR1, T1, Q1, R);
  s += gsl_linalg_complex_QR_unpack_r(QR2, T2, Q2, R);
  s += test_matrix_normwise_complex(Q2, Q1, eps, desc, " unpack_r Q");

  if (M == N)
    {
      s += gsl_linalg_complex_QR_solve_r(QR1, T1, b, x1);
      s += gsl_linalg_complex_QR_solve_r(QR2, T2, b, x2);
      s += test_solution_normwise_complex(x2, x1, eps, desc, " solve_r");
    }

  gsl_matrix_complex_free(QR1);
  gsl_matrix_complex_free(QR2);
  gsl_matrix_complex_free(T1);
  gsl_matrix_complex_free(T2);
  gsl_matrix_complex_free(Q1);
  gsl_matrix_complex_free(Q2);
  gsl_matrix_complex_free(R);
  gsl_matrix_complex_free(B);
  gsl_matrix_complex_free(X1);
  gsl_matrix_complex_free(X2);
  gsl_matrix_complex_free(W);
  gsl_vector_complex_free(b);
  gsl_vector_complex_free(x1);
  gsl_vector_complex_free(x2);
  gsl_vector_complex_free(work);

  return s;
}

static int
test_QRc_decomp_r_blocked(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 7 };
  size_t M, N, k;

  for (M = 1; M <= 20; ++M)
    {
      for (N = 2; N <= M; ++N)
        {
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);

          create_random_complex_matrix(A, r);

          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]) && nbs[k] < N; ++k)
            s += test_QRc_decomp_r_blocked_eps(A, nbs[k], 1.0e6 * M * GSL_DBL_EPSILON, "complex_QR_decomp_r blocked random");

          gsl_matrix_complex_free(A);
        }
    }

  return s;
}

/*
 * Q b, Q^H b, Q B, Q^H B, C Q and C Q^H from the block reflectors of an
 * M-by-N decomposition with panels of nb columns, against products with the
 * explicit M-by-M matrix Q
 */
static int
test_QRc_apply_r_eps(const gsl_matrix_complex * A, const size_t nb, const double eps, gsl_rng * r)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = 3;
  gsl_matrix_complex * QR = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_alloc(nb, N);
  gsl_matrix_complex * Q = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * R = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * B = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * B1 = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * B2 = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * C = gsl_matrix_complex_alloc(K, M);
  gsl_matrix_complex * C1 = gsl_matrix_complex_alloc(K, M);
  gsl_matrix_complex * C2 = gsl_matrix_complex_alloc(K, M);
  gsl_matrix_complex * workL = gsl_matrix_complex_alloc(N, K);
  gsl_matrix_complex * workR = gsl_matrix_complex_alloc(K, N);
  gsl_vector_complex * b = gsl_vector_complex_alloc(M);
  gsl_vector_complex * b1 = gsl_vector_complex_alloc(M);
  gsl_vector_complex * b2 = gsl_vector_complex_alloc(M);
  gsl_vector_complex * work = gsl_vector_complex_alloc(N);
  char desc[128];

  sprintf(desc, "complex QR apply_r (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  create_random_complex_matrix(B, r);
  create_random_complex_matrix(C, r);
  create_random_complex_vector(b, r);

  gsl_matrix_complex_memcpy(QR, A);
  s += gsl_linalg_complex_QR_decomp_r(QR, T);
  s += gsl_linalg_complex_QR_unpack_r(QR, T, Q, R);

  /* Q b */
  gsl_vector_complex_memcpy(b1, b);
  s += gsl_linalg_complex_QR_Qvec_r(QR, T, b1, work);
  gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, Q, b, GSL_COMPLEX_ZERO, b2);
  s += test_solution_normwise_complex(b1, b2, eps, desc, " Qvec_r");

  /* Q^H b */
  gsl_vector_complex_memcpy(b1, b);
  s += gsl_linalg_complex_QR_QHvec_r(QR, T, b1, work);
  gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_ONE, Q, b, GSL_COMPLEX_ZERO, b2);
  s += test_solution_normwise_complex(b1, b2, eps, desc, " QHvec_r");

  /* Q B */
  gsl_matrix_complex_memcpy(B1, B);
  s += gsl_linalg_complex_QR_Qmat_r(QR, T, B1, workL);
  gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, Q, B, GSL_COMPLEX_ZERO, B2);
  s += test_matrix_normwise_complex(B1, B2, eps, desc, " Qmat_r");

  /* Q^H B */
  gsl_matrix_complex_memcpy(B1, B);
  s += gsl_linalg_complex_QR_QHmat_r(QR, T, B1, workL);
  gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, Q, B, GSL_COMPLEX_ZERO, B2);
  s += test_matrix_normwise_complex(B1, B2, eps, desc, " QHmat_r");

  /* C Q */
  gsl_matrix_complex_memcpy(C1, C);
  s += gsl_linalg_complex_QR_matQ_r(QR, T, C1, workR);
  gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, C, Q, GSL_COMPLEX_ZERO, C2);
  s += test_matrix_normwise_complex(C1, C2, eps, desc, " matQ_r");

  /* C Q^H */
  gsl_matrix_complex_memcpy(C1, C);
  s += gsl_linalg_complex_QR_matQH_r(QR, T, C1, workR);
  gsl_blas_zgemm(CblasNoTrans, CblasConjTrans, GSL_COMPLEX_ONE, C, Q, GSL_COMPLEX_ZERO, C2);
  s += test_matrix_normwise_complex(C1, C2, eps, desc, " matQH_r");

  /* Q Q^H b = b */
  gsl_vector_complex_memcpy(b1, b);
  s += gsl_linalg_complex_QR_QHvec_r(QR, T, b1, work);
  s += gsl_linalg_complex_QR_Qvec_r(QR, T, b1, work);
  s += test_solution_normwise_complex(b1, b, eps, desc, " Q Q^H b");

  gsl_matrix_complex_free(QR);
  gsl_matrix_complex_free(T);
  gsl_matrix_complex_free(Q);
  gsl_matrix_complex_free(R);
  gsl_matrix_complex_free(B);
  gsl_matrix_complex_free(B1);
  gsl_matrix_complex_free(B2);
  gsl_matrix_complex_free(C);
  gsl_matrix_complex_free(C1);
  gsl_matrix_complex_free(C2);
  gsl_matrix_complex_free(workL);
  gsl_matrix_complex_free(workR);
  gsl_vector_complex_free(b);
  gsl_vector_complex_free(b1);
  gsl_vector_complex_free(b2);
  gsl_vector_complex_free(work);

  return s;
}

static int
test_QRc_apply_r(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 5, 8 };
  size_t M, N, k;

  for (M = 1; M <= 30; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          const double eps = 1.0e3 * M * GSL_DBL_EPSILON;
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);

          create_random_complex_matrix(A, r);

          /* one block reflector of all N columns */
          s += test_QRc_apply_r_eps(A, N, eps, r);

          /* panels of nb < N columns */
          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]); ++k)
            {
              if (nbs[k] < N)
                s += test_QRc_apply_r_eps(A, nbs[k], eps, r);
            }

          gsl_matrix_complex_free(A);
        }
    }

  return s;
}

/*
 * gsl_linalg_complex_QR_T(): Q^H B from (QR, T), with T computed from a
 * decomposition of gsl_linalg_complex_QR_decomp() with panels of nb
 * columns, is Q^H B with the Q of gsl_linalg_complex_QR_unpack()
 */
static int
test_QRc_T_eps(const gsl_matrix_complex * A, const size_t nb, const double eps, gsl_rng * r)
{
  int s = 0;
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = 3;
  gsl_matrix_complex * QR = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_calloc(nb, N);
  gsl_matrix_complex * Q = gsl_matrix_complex_alloc(M, M);
  gsl_matrix_complex * R = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * B = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * B1 = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * B2 = gsl_matrix_complex_alloc(M, K);
  gsl_matrix_complex * work = gsl_matrix_complex_alloc(N, K);
  gsl_vector_complex * tau = gsl_vector_complex_alloc(N);
  char desc[128];

  sprintf(desc, "complex QR_T (%lu,%lu) nb=%lu", (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  create_random_complex_matrix(B, r);

  gsl_matrix_complex_memcpy(QR, A);
  s += gsl_linalg_complex_QR_decomp(QR, tau);
  s += gsl_linalg_complex_QR_T(QR, tau, T);
  s += gsl_linalg_complex_QR_unpack(QR, tau, Q, R);

  gsl_matrix_complex_memcpy(B1, B);
  s += gsl_linalg_complex_QR_QHmat_r(QR, T, B1, work);
  gsl_blas_zgemm(CblasConjTrans, CblasNoTrans, GSL_COMPLEX_ONE, Q, B, GSL_COMPLEX_ZERO, B2);
  s += test_matrix_normwise_complex(B1, B2, eps, desc, " Q^H B");

  gsl_matrix_complex_memcpy(B1, B);
  s += gsl_linalg_complex_QR_Qmat_r(QR, T, B1, work);
  gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, Q, B, GSL_COMPLEX_ZERO, B2);
  s += test_matrix_normwise_complex(B1, B2, eps, desc, " Q B");

  gsl_matrix_complex_free(QR);
  gsl_matrix_complex_free(T);
  gsl_matrix_complex_free(Q);
  gsl_matrix_complex_free(R);
  gsl_matrix_complex_free(B);
  gsl_matrix_complex_free(B1);
  gsl_matrix_complex_free(B2);
  gsl_matrix_complex_free(work);
  gsl_vector_complex_free(tau);

  return s;
}

static int
test_QRc_T(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 5, 8 };
  size_t M, N, k;

  for (M = 1; M <= 20; ++M)
    {
      for (N = 1; N <= M; ++N)
        {
          const double eps = 1.0e3 * M * GSL_DBL_EPSILON;
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);

          create_random_complex_matrix(A, r);

          s += test_QRc_T_eps(A, N, eps, r);

          for (k = 0; k < sizeof(nbs) / sizeof(nbs[0]); ++k)
            {
              if (nbs[k] < N)
                s += test_QRc_T_eps(A, nbs[k], eps, r);
            }

          gsl_matrix_complex_free(A);
        }
    }

  return s;
}

/*
 * gsl_linalg_complex_QR_UR_decomp() (type 0), _QR_UZ_decomp() (1) and
 * _QR_UU_decomp() (2) of [ S ; A ], S N-by-N upper triangular and A M-by-N
 * dense (0), upper trapezoidal (1: its last N rows a triangle) or upper
 * triangular (2: M = N).
 *
 * With T N-by-N: Q R = [ R - T R ; -V T R ] = [ S ; A ], and the diagonal
 * of R is real. With T nb-by-N (panels): the same R and V. The parts of S
 * and A which are zero by their structure are filled with other values,
 * which must be neither referenced nor changed.
 */
static int
test_QRc_U_decomp_eps(const int type, const size_t M, const size_t N, const size_t nb, const double eps,
                      gsl_rng * r)
{
  int s = 0;
  const char * names[] = { "complex QR_UR_decomp", "complex QR_UZ_decomp", "complex QR_UU_decomp" };
  gsl_matrix_complex * S = gsl_matrix_complex_alloc(N, N);     /* clean */
  gsl_matrix_complex * A = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * R = gsl_matrix_complex_alloc(N, N);     /* with other values in the zero parts */
  gsl_matrix_complex * V = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * R2 = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * V2 = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * T = gsl_matrix_complex_alloc(N, N);
  gsl_matrix_complex * T2 = gsl_matrix_complex_alloc(nb, N);
  gsl_matrix_complex * B1 = gsl_matrix_complex_calloc(N, N);
  gsl_matrix_complex * B2 = gsl_matrix_complex_alloc(M, N);
  gsl_matrix_complex * Rc = gsl_matrix_complex_calloc(N, N);
  gsl_matrix_complex * Vc = gsl_matrix_complex_calloc(M, N);
  const gsl_complex junk = gsl_complex_rect(1.0e3, -2.0e3);
  char desc[128];
  size_t i, j;

  sprintf(desc, "%s (%lu,%lu) nb=%lu", names[type], (unsigned long) M, (unsigned long) N, (unsigned long) nb);

  create_random_complex_matrix(S, r);
  create_random_complex_matrix(A, r);

  gsl_matrix_complex_memcpy(R, S);
  gsl_matrix_complex_memcpy(V, A);

  for (i = 0; i < N; ++i)
    {
      for (j = 0; j < i; ++j)
        {
          gsl_matrix_complex_set(S, i, j, GSL_COMPLEX_ZERO);
          gsl_matrix_complex_set(R, i, j, junk);
        }
    }

  if (type > 0)
    {
      /* the last N rows of A: upper triangular */
      for (i = 0; i < N; ++i)
        {
          for (j = 0; j < i; ++j)
            {
              gsl_matrix_complex_set(A, M - N + i, j, GSL_COMPLEX_ZERO);
              gsl_matrix_complex_set(V, M - N + i, j, junk);
            }
        }
    }

  gsl_matrix_complex_memcpy(R2, R);
  gsl_matrix_complex_memcpy(V2, V);

  if (type == 0)
    {
      s += gsl_linalg_complex_QR_UR_decomp(R, V, T);
      s += gsl_linalg_complex_QR_UR_decomp(R2, V2, T2);
    }
  else if (type == 1)
    {
      s += gsl_linalg_complex_QR_UZ_decomp(R, V, T);
      s += gsl_linalg_complex_QR_UZ_decomp(R2, V2, T2);
    }
  else
    {
      s += gsl_linalg_complex_QR_UU_decomp(R, V, T);
      s += gsl_linalg_complex_QR_UU_decomp(R2, V2, T2);
    }

  /* the other values are unchanged; clean copies Rc, Vc of the factors */
  for (i = 0; i < N; ++i)
    {
      for (j = 0; j < N; ++j)
        {
          if (j < i)
            {
              const gsl_complex z = gsl_matrix_complex_get(R, i, j);
              gsl_test(!(GSL_REAL(z) == GSL_REAL(junk) && GSL_IMAG(z) == GSL_IMAG(junk)), "%s lower triangle of S (%lu,%lu) unchanged",
                       desc, (unsigned long) i, (unsigned long) j);
            }
          else
            {
              gsl_matrix_complex_set(Rc, i, j, gsl_matrix_complex_get(R, i, j));
            }
        }

      gsl_test_abs(GSL_IMAG(gsl_matrix_complex_get(R, i, i)), 0.0, 0.0, "%s R(%lu,%lu) real", desc, (unsigned long) i, (unsigned long) i);
    }

  for (i = 0; i < M; ++i)
    {
      for (j = 0; j < N; ++j)
        {
          if (type > 0 && i >= M - N && j < i - (M - N))
            {
              const gsl_complex z = gsl_matrix_complex_get(V, i, j);
              gsl_test(!(GSL_REAL(z) == GSL_REAL(junk) && GSL_IMAG(z) == GSL_IMAG(junk)), "%s zero part of A (%lu,%lu) unchanged",
                       desc, (unsigned long) i, (unsigned long) j);
              gsl_matrix_complex_set(V2, i, j, GSL_COMPLEX_ZERO);
            }
          else
            {
              gsl_matrix_complex_set(Vc, i, j, gsl_matrix_complex_get(V, i, j));
            }
        }
    }

  /* B1 = R - T R, B2 = -V T R */
  gsl_matrix_complex_tricpy(CblasUpper, CblasNonUnit, B1, T);
  gsl_blas_ztrmm(CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, GSL_COMPLEX_ONE, Rc, B1);   /* B1 = T R */
  gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_NEGONE, Vc, B1, GSL_COMPLEX_ZERO, B2);  /* B2 = -V T R */
  gsl_matrix_complex_sub(B1, Rc);
  gsl_matrix_complex_scale(B1, GSL_COMPLEX_NEGONE);                                              /* B1 = R - T R */

  s += test_matrix_normwise_complex(B1, S, eps, desc, " S");
  s += test_matrix_normwise_complex(B2, A, eps, desc, " A");

  /* panels of nb columns: the same factors */
  for (i = 0; i < N; ++i)
    {
      for (j = 0; j < i; ++j)
        gsl_matrix_complex_set(R2, i, j, GSL_COMPLEX_ZERO);
    }

  s += test_matrix_normwise_complex(R2, Rc, eps, desc, " R, panels");
  s += test_matrix_normwise_complex(V2, Vc, eps, desc, " V, panels");

  gsl_matrix_complex_free(S);
  gsl_matrix_complex_free(A);
  gsl_matrix_complex_free(R);
  gsl_matrix_complex_free(V);
  gsl_matrix_complex_free(R2);
  gsl_matrix_complex_free(V2);
  gsl_matrix_complex_free(T);
  gsl_matrix_complex_free(T2);
  gsl_matrix_complex_free(B1);
  gsl_matrix_complex_free(B2);
  gsl_matrix_complex_free(Rc);
  gsl_matrix_complex_free(Vc);

  return s;
}

static int
test_QRc_U_decomp(gsl_rng * r)
{
  int s = 0;
  const size_t nbs[] = { 1, 2, 3, 5 };
  size_t M, N, k = 0;

  for (N = 1; N <= 24; ++N)
    {
      const double eps = 1.0e4 * N * GSL_DBL_EPSILON;
      const size_t nb = GSL_MIN(nbs[(k++) % 4], N);

      /* triangle on top of rectangle: any M */
      for (M = 1; M <= 30; M += 1 + M / 4)
        s += test_QRc_U_decomp_eps(0, M, N, nb, eps, r);

      /* triangle on top of trapezoid: M >= N */
      for (M = N; M <= N + 9; M += 3)
        s += test_QRc_U_decomp_eps(1, M, N, nb, eps, r);

      /* triangle on top of triangle */
      s += test_QRc_U_decomp_eps(2, N, N, nb, eps, r);
    }

  return s;
}

/*
 * gsl_linalg_complex_tri_rcond(): an estimate, within a factor of 3, of
 * 1 / (||A||_1 ||A^{-1}||_1), with the inverse of gsl_linalg_complex_tri_invert();
 * 0 for a singular matrix
 */
static int
test_tri_rcond_complex(gsl_rng * r)
{
  int s = 0;
  size_t N, i, j;
  int lower;

  for (N = 1; N <= 20; ++N)
    {
      for (lower = 0; lower < 2; ++lower)
        {
          const CBLAS_UPLO_t Uplo = lower ? CblasLower : CblasUpper;
          gsl_matrix_complex * A = gsl_matrix_complex_alloc(N, N);
          gsl_matrix_complex * Ainv = gsl_matrix_complex_alloc(N, N);
          gsl_vector * work = gsl_vector_alloc(6 * N);
          double rcond, norm = 0.0, norminv = 0.0, rcond_exact;

          create_random_complex_matrix(A, r);

          for (i = 0; i < N; ++i)
            {
              /* diagonal away from zero, with a few small elements */
              gsl_matrix_complex_set(A, i, i, gsl_complex_polar((i % 4 == 3) ? 1.0e-3 : 1.0 + i, 0.7 * i));

              for (j = 0; j < N; ++j)
                {
                  if ((lower && j > i) || (!lower && j < i))
                    gsl_matrix_complex_set(A, i, j, GSL_COMPLEX_ZERO);
                }
            }

          gsl_matrix_complex_memcpy(Ainv, A);
          s += gsl_linalg_complex_tri_invert(Uplo, CblasNonUnit, Ainv);

          for (j = 0; j < N; ++j)
            {
              double sum = 0.0, sumi = 0.0;

              for (i = 0; i < N; ++i)
                {
                  sum += gsl_complex_abs(gsl_matrix_complex_get(A, i, j));
                  sumi += gsl_complex_abs(gsl_matrix_complex_get(Ainv, i, j));
                }

              norm = GSL_MAX(norm, sum);
              norminv = GSL_MAX(norminv, sumi);
            }

          rcond_exact = 1.0 / (norm * norminv);

          s += gsl_linalg_complex_tri_rcond(Uplo, A, &rcond, work);
          gsl_test(!(rcond > rcond_exact / 3.0 && rcond < rcond_exact * 3.0), "complex tri_rcond N=%lu %s: %g, exact %g",
                   (unsigned long) N, lower ? "lower" : "upper", rcond, rcond_exact);

          /* singular */
          gsl_matrix_complex_set(A, N / 2, N / 2, GSL_COMPLEX_ZERO);
          s += gsl_linalg_complex_tri_rcond(Uplo, A, &rcond, work);
          gsl_test_abs(rcond, 0.0, 0.0, "complex tri_rcond N=%lu %s singular", (unsigned long) N, lower ? "lower" : "upper");

          gsl_matrix_complex_free(A);
          gsl_matrix_complex_free(Ainv);
          gsl_vector_free(work);
        }
    }

  return s;
}

/*
 * gsl_linalg_complex_householder_transform(), _left() and _right():
 * H^H x = beta e_1 with beta real and |beta| = ||x||, tau = 0 for a real
 * multiple of e_1, |tau - 1| <= 1; for tiny (subnormal) and huge vectors
 * (no overflow or NaN, and the accuracy allowed by the data);
 * left and right against the explicit matrix H = I - tau v v^H
 */
static int
test_complex_householder(gsl_rng * r)
{
  int s = 0;
  const double scales[] = { 1.0, 1.0e-310, 1.0e-200, 1.0e300 };
  size_t n, k, i, j;

  for (n = 1; n <= 12; ++n)
    {
      for (k = 0; k < sizeof(scales) / sizeof(scales[0]); ++k)
        {
          const double sc = scales[k];
          /* subnormal data have fewer significant digits */
          const double tol = (sc < GSL_DBL_MIN) ? 1.0e-11 : 1.0e2 * n * GSL_DBL_EPSILON;
          gsl_vector_complex * x = gsl_vector_complex_alloc(n);
          gsl_vector_complex * v = gsl_vector_complex_alloc(n);
          gsl_matrix_complex * X = gsl_matrix_complex_alloc(n, 1);
          gsl_vector_complex * w = gsl_vector_complex_alloc(1);
          gsl_complex tau, beta;
          double xnorm;
          char desc[64];

          sprintf(desc, "complex householder_transform n=%lu scale=%g", (unsigned long) n, sc);

          for (i = 0; i < n; ++i)
            gsl_vector_complex_set(x, i, gsl_complex_rect(sc * (2.0 * gsl_rng_uniform(r) - 1.0),
                                                          sc * (2.0 * gsl_rng_uniform(r) - 1.0)));

          xnorm = gsl_blas_dznrm2(x);
          gsl_vector_complex_memcpy(v, x);
          tau = gsl_linalg_complex_householder_transform(v);
          beta = gsl_vector_complex_get(v, 0);

          gsl_test(!gsl_finite(GSL_REAL(tau)) || !gsl_finite(GSL_IMAG(tau)), "%s: tau finite", desc);
          gsl_test_abs(GSL_IMAG(beta), 0.0, 0.0, "%s: beta real", desc);
          gsl_test_abs(fabs(GSL_REAL(beta)) / sc, xnorm / sc, tol * xnorm / sc, "%s: |beta|", desc);
          gsl_test(gsl_complex_abs(gsl_complex_sub_real(tau, 1.0)) > 1.0 + 1.0e-14, "%s: |tau - 1| <= 1", desc);

          /* H^H x = beta e_1 */
          for (i = 0; i < n; ++i)
            gsl_matrix_complex_set(X, i, 0, gsl_vector_complex_get(x, i));

          s += gsl_linalg_complex_householder_left(gsl_complex_conjugate(tau), v, X, w);

          for (i = 0; i < n; ++i)
            {
              const gsl_complex e = gsl_complex_sub(gsl_matrix_complex_get(X, i, 0),
                                                    (i == 0) ? beta : GSL_COMPLEX_ZERO);
              gsl_test_abs(gsl_complex_abs(e) / xnorm, 0.0, tol,
                           "%s: (H^H x)(%lu)", desc, (unsigned long) i);
            }

          /* real multiple of e_1: H = I */
          gsl_vector_complex_set_zero(v);
          gsl_vector_complex_set(v, 0, gsl_complex_rect(-3.0 * sc, 0.0));
          tau = gsl_linalg_complex_householder_transform(v);
          gsl_test(GSL_REAL(tau) != 0.0 || GSL_IMAG(tau) != 0.0, "%s: tau = 0 for real alpha e_1", desc);
          gsl_test(GSL_REAL(gsl_vector_complex_get(v, 0)) != -3.0 * sc, "%s: alpha unchanged for real alpha e_1", desc);

          gsl_vector_complex_free(x);
          gsl_vector_complex_free(v);
          gsl_matrix_complex_free(X);
          gsl_vector_complex_free(w);
        }
    }

  /* left and right against H = I - tau v v^H, v(0) = 1 (the stored v(0) is not referenced) */
  for (n = 1; n <= 9; n += 4)
    {
      const size_t m = n + 2;
      gsl_vector_complex * v = gsl_vector_complex_alloc(n);
      gsl_matrix_complex * H = gsl_matrix_complex_alloc(n, n);
      gsl_matrix_complex * A = gsl_matrix_complex_alloc(n, m);
      gsl_matrix_complex * B = gsl_matrix_complex_alloc(m, n);
      gsl_matrix_complex * C = gsl_matrix_complex_alloc(n, m);
      gsl_matrix_complex * D = gsl_matrix_complex_alloc(m, n);
      gsl_vector_complex * wm = gsl_vector_complex_alloc(m);
      const gsl_complex tau = gsl_complex_rect(1.2, -0.4);
      char desc[64];

      create_random_complex_vector(v, r);
      create_random_complex_matrix(A, r);
      create_random_complex_matrix(B, r);

      gsl_matrix_complex_set_identity(H);
      for (i = 0; i < n; ++i)
        {
          for (j = 0; j < n; ++j)
            {
              const gsl_complex vi = (i == 0) ? GSL_COMPLEX_ONE : gsl_vector_complex_get(v, i);
              const gsl_complex vj = (j == 0) ? GSL_COMPLEX_ONE : gsl_vector_complex_get(v, j);
              gsl_complex h = gsl_matrix_complex_get(H, i, j);
              h = gsl_complex_sub(h, gsl_complex_mul(tau, gsl_complex_mul(vi, gsl_complex_conjugate(vj))));
              gsl_matrix_complex_set(H, i, j, h);
            }
        }

      gsl_vector_complex_set(v, 0, gsl_complex_rect(1.0e10, 7.0)); /* not referenced */

      sprintf(desc, "complex householder_left n=%lu", (unsigned long) n);
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, H, A, GSL_COMPLEX_ZERO, C);
      s += gsl_linalg_complex_householder_left(tau, v, A, wm);
      s += test_matrix_normwise_complex(A, C, 1.0e2 * GSL_DBL_EPSILON, desc, "");

      sprintf(desc, "complex householder_right n=%lu", (unsigned long) n);
      gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, GSL_COMPLEX_ONE, B, H, GSL_COMPLEX_ZERO, D);
      s += gsl_linalg_complex_householder_right(tau, v, B, wm);
      s += test_matrix_normwise_complex(B, D, 1.0e2 * GSL_DBL_EPSILON, desc, "");

      gsl_test(GSL_REAL(gsl_vector_complex_get(v, 0)) != 1.0e10, "%s: v(0) unchanged", desc);

      gsl_vector_complex_free(v);
      gsl_matrix_complex_free(H);
      gsl_matrix_complex_free(A);
      gsl_matrix_complex_free(B);
      gsl_matrix_complex_free(C);
      gsl_matrix_complex_free(D);
      gsl_vector_complex_free(wm);
    }

  return s;
}
