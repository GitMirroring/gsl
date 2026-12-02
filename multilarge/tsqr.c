/* tsqr.c
 * 
 * Copyright (C) 2015, 2019, 2026 Patrick Alken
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
 * The TSQR type of gsl_multilarge_linear: the rows are folded into the
 * triangular factor of [ A b ] with gsl_tsqr (the sequential TSQR algorithm
 * of Demmel, Grigori, Hoemmen and Langou), and the regularized solutions
 * and the L-curve of the standard form problem
 *
 *   min || b - A x ||^2 + lambda^2 || x ||^2
 *
 * are computed with gsl_regls (L = I) from the factor. With
 *
 *   Q^T b = [ z_1 ] p
 *           [ z_2 ] n - p
 *
 * the right hand side returned by gsl_multilarge_linear_rhs_ptr() is
 * [ z_1 ; ||z_2|| ], and the matrix of gsl_multilarge_linear_matrix_ptr() is
 * the p-by-p triangular factor R of A.
 */

#include <config.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_multifit.h>
#include <gsl/gsl_tsqr.h>
#include <gsl/gsl_regls.h>
#include <gsl/gsl_multilarge.h>

/* rows folded into the factor at a time */
#define TSQR_BLOCK_ROWS 256

typedef struct
{
  size_t p;                     /* number of columns of LS matrix */
  int set;                      /* 1 if the system of regls is that of the factor */
  gsl_tsqr_workspace * t;       /* factor of [ A b ], (p+1)-by-(p+1) */
  gsl_regls_workspace * r;      /* regularized solutions */
  gsl_matrix R;                 /* R, the leading p-by-p block of the factor (a view) */
  gsl_vector * QTb;             /* [ z_1 ; ||z_2|| ], size p+1: gsl_tsqr stores them in the last
                                   column of its factor, but with a sign on ||z_2||; this copy is
                                   kept only for gsl_multilarge_linear_rhs_ptr() */
  gsl_matrix * AB;              /* block of rows [ A b ], TSQR_BLOCK_ROWS-by-(p+1) */
  gsl_vector * S;               /* singular values of R, size p */
  gsl_vector * work3;           /* workspace, size 3*p */
} tsqr_state_t;

static void *tsqr_alloc(const size_t p);
static void tsqr_free(void *vstate);
static int tsqr_reset(void *vstate);
static int tsqr_accumulate(gsl_matrix * A, gsl_vector * b,
                           void * vstate);
static int tsqr_solve(const double lambda, gsl_vector * x,
                      double * rnorm, double * snorm,
                      void * vstate);
static int tsqr_rcond(double * rcond, void * vstate);
static int tsqr_lcurve(gsl_vector * reg_param, gsl_vector * rho,
                       gsl_vector * eta, void * vstate);
static const gsl_matrix * tsqr_R(const void * vstate);
static const gsl_vector * tsqr_QTb(const void * vstate);
static int tsqr_set(tsqr_state_t * state);

/*
tsqr_alloc()
  Allocate workspace for solving large linear least squares
problems using the TSQR approach

Inputs: p - number of columns of LS matrix

Return: pointer to workspace
*/

static void *
tsqr_alloc(const size_t p)
{
  tsqr_state_t *state;

  if (p == 0)
    {
      GSL_ERROR_NULL("p must be a positive integer",
                     GSL_EINVAL);
    }

  state = calloc(1, sizeof(tsqr_state_t));
  if (!state)
    {
      GSL_ERROR_NULL("failed to allocate tsqr state", GSL_ENOMEM);
    }

  state->p = p;
  state->set = 0;

  state->t = gsl_tsqr_alloc(p, 1);
  state->r = gsl_regls_alloc(p);
  state->QTb = gsl_vector_calloc(p + 1);
  state->AB = gsl_matrix_alloc(TSQR_BLOCK_ROWS, p + 1);
  state->S = gsl_vector_alloc(p);
  state->work3 = gsl_vector_alloc(3 * p);

  if (state->t == NULL || state->r == NULL || state->QTb == NULL || state->AB == NULL ||
      state->S == NULL || state->work3 == NULL)
    {
      tsqr_free(state);
      GSL_ERROR_NULL("failed to allocate tsqr state", GSL_ENOMEM);
    }

  {
    gsl_matrix_const_view R = gsl_matrix_const_submatrix(gsl_tsqr_matrix_ptr(state->t), 0, 0, p, p);
    state->R = R.matrix;
  }

  return state;
}

static void
tsqr_free(void *vstate)
{
  tsqr_state_t *state = (tsqr_state_t *) vstate;

  if (state->t)
    gsl_tsqr_free(state->t);

  if (state->r)
    gsl_regls_free(state->r);

  if (state->QTb)
    gsl_vector_free(state->QTb);

  if (state->AB)
    gsl_matrix_free(state->AB);

  if (state->S)
    gsl_vector_free(state->S);

  if (state->work3)
    gsl_vector_free(state->work3);

  free(state);
}

static int
tsqr_reset(void *vstate)
{
  tsqr_state_t *state = (tsqr_state_t *) vstate;

  gsl_tsqr_reset(state->t);
  gsl_vector_set_zero(state->QTb);
  state->set = 0;

  return GSL_SUCCESS;
}

/*
tsqr_accumulate()
  Add a new block of rows to the QR system

Inputs: A      - new block of rows, n-by-p
        b      - new rhs vector n-by-1
        vstate - workspace

Return: success/error

Notes:
1) The rows are folded into the factor TSQR_BLOCK_ROWS at a time (copied
with b into state->AB); A and b are not modified
*/

static int
tsqr_accumulate(gsl_matrix * A, gsl_vector * b, void * vstate)
{
  tsqr_state_t *state = (tsqr_state_t *) vstate;
  const size_t n = A->size1;
  const size_t p = A->size2;

  if (p != state->p)
    {
      GSL_ERROR("columns of A do not match workspace", GSL_EBADLEN);
    }
  else if (n != b->size)
    {
      GSL_ERROR("A and b have different numbers of rows", GSL_EBADLEN);
    }
  else
    {
      const gsl_matrix * Rt = gsl_tsqr_matrix_ptr(state->t);
      size_t i;

      for (i = 0; i < n; i += TSQR_BLOCK_ROWS)
        {
          const size_t m = GSL_MIN(TSQR_BLOCK_ROWS, n - i);
          gsl_matrix_const_view Ai = gsl_matrix_const_submatrix(A, i, 0, m, p);
          gsl_vector_const_view bi = gsl_vector_const_subvector(b, i, m);
          gsl_matrix_view blk = gsl_matrix_submatrix(state->AB, 0, 0, m, p + 1);
          gsl_matrix_view blkA = gsl_matrix_submatrix(state->AB, 0, 0, m, p);
          gsl_vector_view blkb = gsl_matrix_subcolumn(state->AB, p, 0, m);
          int status;

          gsl_matrix_memcpy(&blkA.matrix, &Ai.matrix);
          gsl_vector_memcpy(&blkb.vector, &bi.vector);

          status = gsl_tsqr_accumulate(&blk.matrix, state->t);
          if (status)
            return status;
        }

      /* [ z_1 ; ||z_2|| ] */
      {
        gsl_vector_const_view z1 = gsl_matrix_const_subcolumn(Rt, p, 0, p);
        gsl_vector_view QTb0 = gsl_vector_subvector(state->QTb, 0, p);

        gsl_vector_memcpy(&QTb0.vector, &z1.vector);
        gsl_vector_set(state->QTb, p, gsl_tsqr_rnorm(0, state->t));
      }

      state->set = 0;

      return GSL_SUCCESS;
    }
}

/*
tsqr_solve()
  Solve the least squares system:

chi^2 = || QTb - R x ||^2 + lambda^2 || x ||^2

with gsl_regls_solve()

Inputs: lambda - regularization parameter
        x      - (output) solution vector p-by-1
        rnorm  - (output) residual norm ||b - A x||
        snorm  - (output) solution norm ||x||
        vstate - workspace

Return: success/error
*/

static int
tsqr_solve(const double lambda, gsl_vector * x,
           double * rnorm, double * snorm,
           void * vstate)
{
  tsqr_state_t *state = (tsqr_state_t *) vstate;

  if (x->size != state->p)
    {
      GSL_ERROR ("solution vector does not match workspace", GSL_EBADLEN);
    }
  else if (lambda < 0.0)
    {
      GSL_ERROR ("regularization parameter should be non-negative", GSL_EINVAL);
    }
  else if (gsl_tsqr_nrows(state->t) < state->p)
    {
      GSL_ERROR ("at least p rows must be accumulated before solving", GSL_EINVAL);
    }
  else
    {
      int status = tsqr_set(state);

      if (status)
        return status;

      return gsl_regls_solve(lambda, x, rnorm, snorm, state->r);
    }
}

/*
tsqr_lcurve()
  Compute L-curve of least squares system

Inputs: reg_param - (output) vector of regularization parameters,
                    logarithmically spaced between the smallest and
                    largest singular values of R (gsl_multifit_linear_lreg())
        rho       - (output) vector of residual norms
        eta       - (output) vector of solution norms
        vstate    - workspace

Return: success/error
*/

static int
tsqr_lcurve(gsl_vector * reg_param, gsl_vector * rho,
            gsl_vector * eta, void * vstate)
{
  tsqr_state_t *state = (tsqr_state_t *) vstate;
  const size_t N = rho->size;

  if (gsl_tsqr_nrows(state->t) < state->p)
    {
      GSL_ERROR ("at least p rows must be accumulated before computing L-curve", GSL_EINVAL);
    }
  else if (N < 3)
    {
      GSL_ERROR ("at least 3 points are needed for L-curve analysis", GSL_EBADLEN);
    }
  else if (N != eta->size)
    {
      GSL_ERROR ("size of rho and eta vectors do not match", GSL_EBADLEN);
    }
  else if (reg_param->size != eta->size)
    {
      GSL_ERROR ("size of reg_param and eta vectors do not match", GSL_EBADLEN);
    }
  else
    {
      int status = tsqr_set(state);

      if (status)
        return status;

      status = gsl_regls_svals(state->S, state->r);
      if (status)
        return status;

      status = gsl_multifit_linear_lreg(gsl_vector_get(state->S, state->p - 1),
                                        gsl_vector_get(state->S, 0), reg_param);
      if (status)
        return status;

      return gsl_regls_lcurve(reg_param, rho, eta, state->r);
    }
}

static const gsl_matrix *
tsqr_R(const void * vstate)
{
  const tsqr_state_t *state = (const tsqr_state_t *) vstate;
  return &state->R;
}

static const gsl_vector *
tsqr_QTb(const void * vstate)
{
  const tsqr_state_t *state = (const tsqr_state_t *) vstate;
  return state->QTb;
}

static int
tsqr_rcond(double * rcond, void * vstate)
{
  tsqr_state_t *state = (tsqr_state_t *) vstate;

  if (gsl_tsqr_nrows(state->t) < state->p)
    {
      GSL_ERROR ("at least p rows must be accumulated before computing rcond", GSL_EINVAL);
    }

  return gsl_linalg_tri_rcond(CblasUpper, &state->R, rcond, state->work3);
}

/* the system of the regls workspace: the current factor (if not already set) */
static int
tsqr_set(tsqr_state_t * state)
{
  if (!state->set)
    {
      int status = gsl_regls_set_tsqr(state->t, 0, state->r);

      if (status)
        return status;

      state->set = 1;
    }

  return GSL_SUCCESS;
}

static const gsl_multilarge_linear_type tsqr_type =
{
  "tsqr",
  tsqr_alloc,
  tsqr_reset,
  tsqr_accumulate,
  tsqr_solve,
  tsqr_rcond,
  tsqr_lcurve,
  tsqr_R,
  tsqr_QTb,
  tsqr_free
};

const gsl_multilarge_linear_type * gsl_multilarge_linear_tsqr = &tsqr_type;
