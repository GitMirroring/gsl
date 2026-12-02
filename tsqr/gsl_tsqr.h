/* tsqr/gsl_tsqr.h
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

#ifndef __GSL_TSQR_H__
#define __GSL_TSQR_H__

#include <stdlib.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>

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

/*
 * Sequential TSQR: the triangular factor of the rows [ A B ] of a least
 * squares system with N parameters and k right hand sides, accumulated
 * block by block of rows
 */
typedef struct
{
  size_t N;          /* number of parameters (columns of A) */
  size_t k;          /* number of right hand sides (columns of B) */
  size_t nrows;      /* number of rows accumulated */
  gsl_matrix * R;    /* (N+k)-by-(N+k) upper triangular factor of [ A B ] */
  gsl_matrix * T;    /* block reflector, nb-by-(N+k) */
  gsl_vector * work; /* workspace of the condition estimate, 3N */
} gsl_tsqr_workspace;

gsl_tsqr_workspace * gsl_tsqr_alloc (const size_t N, const size_t k);
void gsl_tsqr_free (gsl_tsqr_workspace * w);
int gsl_tsqr_reset (gsl_tsqr_workspace * w);
int gsl_tsqr_accumulate (gsl_matrix * AB, gsl_tsqr_workspace * w);
int gsl_tsqr_merge (gsl_tsqr_workspace * w1, gsl_tsqr_workspace * w2);
int gsl_tsqr_set (const gsl_matrix * R, const size_t nrows, gsl_tsqr_workspace * w);
const gsl_matrix * gsl_tsqr_matrix_ptr (const gsl_tsqr_workspace * w);
size_t gsl_tsqr_nrows (const gsl_tsqr_workspace * w);
double gsl_tsqr_rnorm (const size_t i, const gsl_tsqr_workspace * w);
int gsl_tsqr_solve (const size_t i, gsl_vector * x, double * rnorm, const gsl_tsqr_workspace * w);
int gsl_tsqr_rcond (double * rcond, gsl_tsqr_workspace * w);

/* the complex version: A, B and the factor are complex */
typedef struct
{
  size_t N;                  /* number of parameters (columns of A) */
  size_t k;                  /* number of right hand sides (columns of B) */
  size_t nrows;              /* number of rows accumulated */
  gsl_matrix_complex * R;    /* (N+k)-by-(N+k) upper triangular factor of [ A B ] */
  gsl_matrix_complex * T;    /* block reflector, nb-by-(N+k) */
  gsl_vector * work;         /* workspace of the condition estimate, 6N */
} gsl_tsqr_complex_workspace;

gsl_tsqr_complex_workspace * gsl_tsqr_complex_alloc (const size_t N, const size_t k);
void gsl_tsqr_complex_free (gsl_tsqr_complex_workspace * w);
int gsl_tsqr_complex_reset (gsl_tsqr_complex_workspace * w);
int gsl_tsqr_complex_accumulate (gsl_matrix_complex * AB, gsl_tsqr_complex_workspace * w);
int gsl_tsqr_complex_merge (gsl_tsqr_complex_workspace * w1, gsl_tsqr_complex_workspace * w2);
int gsl_tsqr_complex_set (const gsl_matrix_complex * R, const size_t nrows, gsl_tsqr_complex_workspace * w);
const gsl_matrix_complex * gsl_tsqr_complex_matrix_ptr (const gsl_tsqr_complex_workspace * w);
size_t gsl_tsqr_complex_nrows (const gsl_tsqr_complex_workspace * w);
double gsl_tsqr_complex_rnorm (const size_t i, const gsl_tsqr_complex_workspace * w);
int gsl_tsqr_complex_solve (const size_t i, gsl_vector_complex * x, double * rnorm, const gsl_tsqr_complex_workspace * w);
int gsl_tsqr_complex_rcond (double * rcond, gsl_tsqr_complex_workspace * w);

__END_DECLS

#endif /* __GSL_TSQR_H__ */
