/* regls/gsl_regls.h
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

#ifndef __GSL_REGLS_H__
#define __GSL_REGLS_H__

#include <stdlib.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_permutation.h>
#include <gsl/gsl_tsqr.h>

#undef __BEGIN_DECLS
#undef __END_DECLS
#ifdef __cplusplus
# define __BEGIN_DECLS extern "C" {
# define __END_DECLS }
#else
# define __BEGIN_DECLS /* empty */
# define __END_DECLS /* empty */
#endif

__BEGIN_DECLS

/* regularization matrix L */
typedef enum
{
  GSL_REGLS_L_IDENTITY,  /* L = I */
  GSL_REGLS_L_DIAG,      /* L = diag(d), d_i > 0 */
  GSL_REGLS_L_MATRIX     /* general matrix of N columns, of any rank */
} gsl_regls_L_type;

/* noise model of the marginal likelihood */
typedef enum
{
  GSL_REGLS_NOISE_KNOWN,   /* noise standard deviation sigma given */
  GSL_REGLS_NOISE_PROFILE  /* sigma estimated (profiled out) */
} gsl_regls_noise_type;

/*
 * Regularized least squares,
 *
 *   min_x || y - X x ||^2 + lambda^2 || L (x - x0) ||^2,
 *
 * from the reduced system (R, z, rho, M), ||y - X x||^2 = ||z - R x||^2 + rho^2
 */
typedef struct
{
  size_t N;                /* number of parameters */
  size_t M;                /* number of data rows */
  double rho;              /* residual norm outside the reduced system */
  gsl_matrix * R;          /* reduced matrix, N-by-N upper triangular */
  gsl_vector * z;          /* reduced right hand side, length N */
  int set;                 /* 1 if a system has been set */

  /* right hand sides of a TSQR accumulation (gsl_regls_set_tsqr()); z, rho,
     hz and beta are those of the active one */
  size_t nrhs;             /* number of right hand sides, at least 1 */
  size_t irhs;             /* active right hand side */
  size_t krhs;             /* columns allocated in Z, HZ, Beta */
  gsl_matrix * Z;          /* reduced right hand sides, N-by-krhs (nrhs > 1) */
  gsl_vector * rhos;       /* their residual norms, length krhs */
  gsl_matrix * HZ;         /* H^T zeff of each right hand side, N-by-krhs */
  gsl_matrix * Beta;       /* U^T ys of each right hand side, N-by-krhs */

  gsl_regls_L_type L_type;
  gsl_vector * Ldiag;      /* diagonal of L, length N (GSL_REGLS_L_DIAG) */
  gsl_matrix * L;          /* N-by-N triangular factor of L (GSL_REGLS_L_MATRIX) */

  gsl_vector * x0;         /* prior mean, length N */
  int prior;               /* 1 if x0 is used */

  size_t Lrows;            /* rows of the regularization matrix, at most N */

  /* standard form of a general L: the part depending on L only (valid if
     K_valid), and that depending on L and R (valid if sf_valid) */
  int K_valid;
  int sf_valid;
  int sf_full;             /* 1 if L is nonsingular (K, H not used) */
  size_t ns;               /* number of standard form parameters (rank of L) */
  size_t nnull;            /* dimension of the null space of L (N - ns) */
  gsl_matrix * K;          /* QR decomposition of L^T and factor G, N-by-N */
  gsl_vector * Ktau;       /* Householder scalars of K, length N */
  gsl_matrix * KT;         /* block reflector factors of K, nb-by-N */
  size_t nK;               /* number of Householder vectors of K */
  int G_trans;             /* 1 if G is the transpose of the triangle stored in K */
  gsl_permutation * perm;  /* column permutation of the decomposition of L^T */
  gsl_matrix * H;          /* [ B_1 ; Xs ] and QR decomposition of R K_o, N-by-N */
  gsl_vector * Htau;       /* Householder scalars of H, length N */

  /* singular values of the standard form (valid if svd_valid) */
  int svd_valid;
  int svd_full;            /* 1 if V is also valid */
  gsl_vector * zeff;       /* z - R x0, length N */
  gsl_vector * hz;         /* H^T zeff, length N */
  gsl_matrix * V;          /* right singular vectors, N-by-N */
  gsl_vector * S;          /* singular values, length N */
  gsl_vector * beta;       /* U^T ys, length N */

  /* triangular factor of [ R zeff ; lambda L 0 ] in W (valid if fac_valid) */
  int fac_valid;
  int fac_singular;        /* 1 if the factor is numerically singular */
  double fac_lambda;

  gsl_matrix * W;          /* workspace, (N+1)-by-(N+1) */
  gsl_matrix * SVwork;     /* workspace of the SVD functions, nb-by-(6*N+2+krhs) */
  gsl_matrix * T;          /* block reflector, nb-by-(N+1) */
  gsl_matrix * AB;         /* block of rows, nrows-by-(N+1) */
  gsl_tsqr_workspace * tq; /* reduction of the data rows (allocated when needed) */
  gsl_vector * work;       /* length N */
  gsl_vector * work2;      /* length N */
  gsl_vector * work3;      /* length 3*N */
} gsl_regls_workspace;

gsl_regls_workspace * gsl_regls_alloc (const size_t N);
void gsl_regls_free (gsl_regls_workspace * w);

int gsl_regls_set_reduced (const gsl_matrix * R, const gsl_vector * z, const double rho,
                           const size_t M, gsl_regls_workspace * w);
int gsl_regls_set_tsqr (const gsl_tsqr_workspace * t, const size_t i, gsl_regls_workspace * w);
int gsl_regls_select_rhs (const size_t i, gsl_regls_workspace * w);
size_t gsl_regls_nrhs (const gsl_regls_workspace * w);
int gsl_regls_set_dense (const gsl_matrix * X, const gsl_vector * y, const gsl_vector * weights,
                         gsl_regls_workspace * w);

int gsl_regls_set_L_identity (gsl_regls_workspace * w);
int gsl_regls_set_L_diag (const gsl_vector * d, gsl_regls_workspace * w);
int gsl_regls_set_L (const gsl_matrix * L, gsl_regls_workspace * w);
int gsl_regls_L_deriv (const size_t k, gsl_matrix * L);
int gsl_regls_set_prior (const gsl_vector * x0, gsl_regls_workspace * w);

int gsl_regls_solve (const double lambda, gsl_vector * x, double * rnorm, double * snorm,
                     gsl_regls_workspace * w);
int gsl_regls_tsvd (const double tol, gsl_vector * x, double * rnorm, double * snorm,
                    size_t * rank, gsl_regls_workspace * w);
int gsl_regls_dof (const double lambda, double * dof, gsl_regls_workspace * w);
int gsl_regls_covar (const double lambda, gsl_matrix * C, gsl_regls_workspace * w);
int gsl_regls_resolution (const double lambda, gsl_matrix * Rm, gsl_regls_workspace * w);

int gsl_regls_svals (gsl_vector * s, gsl_regls_workspace * w);
int gsl_regls_picard (gsl_vector * beta, gsl_regls_workspace * w);
size_t gsl_regls_nparams (gsl_regls_workspace * w);
int gsl_regls_smax (double * smax, gsl_regls_workspace * w);
int gsl_regls_lambda_grid (gsl_vector * lambda, gsl_regls_workspace * w);

int gsl_regls_lcurve (const gsl_vector * lambda, gsl_vector * rnorm, gsl_vector * snorm,
                      gsl_regls_workspace * w);
int gsl_regls_lcurve_curvature (const gsl_vector * lambda, gsl_vector * kappa,
                                gsl_regls_workspace * w);
int gsl_regls_lcurve_corner (const gsl_vector * lambda, double * lambda_corner, int * edge,
                             gsl_regls_workspace * w);
int gsl_regls_gcv_curve (const gsl_vector * lambda, gsl_vector * G, gsl_regls_workspace * w);
int gsl_regls_gcv_min (const gsl_vector * lambda, double * lambda_min, double * G_min,
                       int * edge, gsl_regls_workspace * w);
int gsl_regls_ml_curve (const gsl_regls_noise_type noise, const double sigma,
                        const gsl_vector * lambda, gsl_vector * logml, gsl_regls_workspace * w);
int gsl_regls_ml_max (const gsl_regls_noise_type noise, const double sigma,
                      const gsl_vector * lambda, double * lambda_max, double * logml_max,
                      int * edge, gsl_regls_workspace * w);
int gsl_regls_discrep (const double delta, const double tau, double * lambda, gsl_regls_workspace * w);

/*
 * Complex regularized least squares, as gsl_regls_workspace: X, y, R, z,
 * L, x0 and x complex; lambda, the weights, diag(L), the norms and the
 * singular values real
 */
typedef struct
{
  size_t N;
  size_t M;
  double rho;
  gsl_matrix_complex * R;
  gsl_vector_complex * z;
  int set;

  size_t nrhs;
  size_t irhs;
  size_t krhs;
  gsl_matrix_complex * Z;
  gsl_vector * rhos;
  gsl_matrix_complex * HZ;
  gsl_matrix_complex * Beta;

  gsl_regls_L_type L_type;
  gsl_vector * Ldiag;
  gsl_matrix_complex * L;

  gsl_vector_complex * x0;
  int prior;

  size_t Lrows;

  int K_valid;
  int sf_valid;
  int sf_full;
  size_t ns;
  size_t nnull;
  gsl_matrix_complex * K;   /* QR decomposition of L^H and factor G, N-by-N */
  gsl_matrix_complex * KT;  /* block reflector factors of K, nb-by-N */
  size_t nK;
  int G_trans;              /* 1 if G is the conjugate transpose of the triangle stored in K */
  gsl_permutation * perm;
  gsl_matrix_complex * H;
  gsl_vector_complex * Htau;

  int svd_valid;
  int svd_full;
  gsl_vector_complex * zeff;
  gsl_vector_complex * hz;
  gsl_matrix_complex * V;
  gsl_vector * S;
  gsl_vector_complex * beta;   /* U^H ys, length N */
  gsl_vector * babs;           /* |beta|, length N */

  int fac_valid;
  int fac_singular;
  double fac_lambda;

  gsl_matrix_complex * W;      /* workspace, (N+1)-by-(N+1) */
  gsl_matrix_complex * SVwork; /* workspace of the SVD functions, nb-by-(6*N+2+krhs) */
  gsl_matrix_complex * T;      /* block reflector, nb-by-(N+1) */
  gsl_matrix_complex * AB;     /* block of rows, nrows-by-(N+1) */
  gsl_tsqr_complex_workspace * tq; /* reduction of the data rows (allocated when needed) */
  gsl_vector_complex * work;   /* length N */
  gsl_vector_complex * work2;  /* length N */
  gsl_vector * rwork;          /* length 6*N */
} gsl_regls_complex_workspace;

gsl_regls_complex_workspace * gsl_regls_complex_alloc (const size_t N);
void gsl_regls_complex_free (gsl_regls_complex_workspace * w);

int gsl_regls_complex_set_reduced (const gsl_matrix_complex * R, const gsl_vector_complex * z, const double rho,
                                   const size_t M, gsl_regls_complex_workspace * w);
int gsl_regls_complex_set_tsqr (const gsl_tsqr_complex_workspace * t, const size_t i,
                                gsl_regls_complex_workspace * w);
int gsl_regls_complex_select_rhs (const size_t i, gsl_regls_complex_workspace * w);
size_t gsl_regls_complex_nrhs (const gsl_regls_complex_workspace * w);
int gsl_regls_complex_set_dense (const gsl_matrix_complex * X, const gsl_vector_complex * y,
                                 const gsl_vector * weights, gsl_regls_complex_workspace * w);

int gsl_regls_complex_set_L_identity (gsl_regls_complex_workspace * w);
int gsl_regls_complex_set_L_diag (const gsl_vector * d, gsl_regls_complex_workspace * w);
int gsl_regls_complex_set_L (const gsl_matrix_complex * L, gsl_regls_complex_workspace * w);
int gsl_regls_complex_set_prior (const gsl_vector_complex * x0, gsl_regls_complex_workspace * w);

int gsl_regls_complex_solve (const double lambda, gsl_vector_complex * x, double * rnorm, double * snorm,
                             gsl_regls_complex_workspace * w);
int gsl_regls_complex_tsvd (const double tol, gsl_vector_complex * x, double * rnorm, double * snorm,
                            size_t * rank, gsl_regls_complex_workspace * w);
int gsl_regls_complex_dof (const double lambda, double * dof, gsl_regls_complex_workspace * w);
int gsl_regls_complex_covar (const double lambda, gsl_matrix_complex * C, gsl_regls_complex_workspace * w);
int gsl_regls_complex_resolution (const double lambda, gsl_matrix_complex * Rm,
                                  gsl_regls_complex_workspace * w);

int gsl_regls_complex_svals (gsl_vector * s, gsl_regls_complex_workspace * w);
int gsl_regls_complex_picard (gsl_vector * beta, gsl_regls_complex_workspace * w);
size_t gsl_regls_complex_nparams (gsl_regls_complex_workspace * w);
int gsl_regls_complex_smax (double * smax, gsl_regls_complex_workspace * w);
int gsl_regls_complex_lambda_grid (gsl_vector * lambda, gsl_regls_complex_workspace * w);

int gsl_regls_complex_lcurve (const gsl_vector * lambda, gsl_vector * rnorm, gsl_vector * snorm,
                              gsl_regls_complex_workspace * w);
int gsl_regls_complex_lcurve_curvature (const gsl_vector * lambda, gsl_vector * kappa,
                                        gsl_regls_complex_workspace * w);
int gsl_regls_complex_lcurve_corner (const gsl_vector * lambda, double * lambda_corner, int * edge,
                                     gsl_regls_complex_workspace * w);
int gsl_regls_complex_gcv_curve (const gsl_vector * lambda, gsl_vector * G, gsl_regls_complex_workspace * w);
int gsl_regls_complex_gcv_min (const gsl_vector * lambda, double * lambda_min, double * G_min,
                               int * edge, gsl_regls_complex_workspace * w);
int gsl_regls_complex_ml_curve (const gsl_regls_noise_type noise, const double sigma,
                                const gsl_vector * lambda, gsl_vector * logml, gsl_regls_complex_workspace * w);
int gsl_regls_complex_ml_max (const gsl_regls_noise_type noise, const double sigma,
                              const gsl_vector * lambda, double * lambda_max, double * logml_max,
                              int * edge, gsl_regls_complex_workspace * w);
int gsl_regls_complex_discrep (const double delta, const double tau, double * lambda,
                               gsl_regls_complex_workspace * w);

__END_DECLS

#endif /* __GSL_REGLS_H__ */
