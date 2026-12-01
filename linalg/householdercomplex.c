/* linalg/householdercomplex.c
 * 
 * Copyright (C) 2001, 2007 Brian Gough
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

/* Computes a householder transformation matrix H such that
 *
 *       H' v = -/+ |v| e_1
 *
 * where e_1 is the first unit vector.  On exit the matrix H can be
 * computed from the return values (tau, v)
 *
 *       H = I - tau * w * w'
 *
 * where w = (1, v(2), ..., v(N)). The nonzero element of the result
 * vector -/+|v| e_1 is stored in v(1).
 *
 * Note that the matrix H' in the householder transformation is the
 * hermitian conjugate of H.  To compute H'v, pass the conjugate of
 * tau as the first argument to gsl_linalg_householder_hm() rather
 * than tau itself. See the LAPACK function CLARFG for details of this
 * convention.  */

#include <config.h>
#include <stdlib.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_complex_math.h>

#include <gsl/gsl_linalg.h>

#include "householdercomplex_common.c"

gsl_complex
gsl_linalg_complex_householder_transform (gsl_vector_complex * v)
{
  /* replace v[0:n-1] with a householder vector (v[0:n-1]) and
     coefficient tau that annihilate v[1:n-1] */

  const size_t n = v->size;
  gsl_complex * alpha = gsl_vector_complex_ptr (v, 0);

  if (n == 1)
    {
      return householder_complex_transform (alpha, NULL);
    }
  else
    {
      gsl_vector_complex_view x = gsl_vector_complex_subvector (v, 1, n - 1);
      return householder_complex_transform (alpha, &x.vector);
    }
}

int
gsl_linalg_complex_householder_hv (gsl_complex tau, const gsl_vector_complex * v, gsl_vector_complex *  w)
{
  const size_t N = v->size;

  if (GSL_REAL(tau) == 0.0 && GSL_IMAG(tau) == 0.0)
    return GSL_SUCCESS;

  if (N == 1)
    {
      gsl_complex w0 = gsl_vector_complex_get(w, 0);
      gsl_complex a, b;

      GSL_SET_COMPLEX(&a, 1.0 - GSL_REAL(tau), -GSL_IMAG(tau)); /* a = 1 - tau */
      b = gsl_complex_mul(a, w0);                               /* b = (1 - tau) w0 */
      gsl_vector_complex_set(w, 0, b);
    }
  else
    {
      /* compute z = v'w */

      gsl_complex z0 = gsl_vector_complex_get(w,0);
      gsl_complex z1, z;
      gsl_complex tz, ntz;
    
      gsl_vector_complex_const_view v1 = gsl_vector_complex_const_subvector(v, 1, N-1);
      gsl_vector_complex_view w1 = gsl_vector_complex_subvector(w, 1, N-1);

      gsl_blas_zdotc(&v1.vector, &w1.vector, &z1);
    
      z = gsl_complex_add (z0, z1);

      tz = gsl_complex_mul(tau, z);
      ntz = gsl_complex_negative (tz);

      /* compute w = w - tau * (v'w) * v   */

      {
        gsl_complex w0 = gsl_vector_complex_get(w, 0);
        gsl_complex w0ntz = gsl_complex_add (w0, ntz);
        gsl_vector_complex_set (w, 0, w0ntz);
      }

      gsl_blas_zaxpy(ntz, &v1.vector, &w1.vector);
    }

  return GSL_SUCCESS;
}

/*
gsl_linalg_complex_householder_left()
  Apply a Householder reflector

H = I - tau v v^H

to a M-by-N matrix A from the left

Inputs: tau  - Householder coefficient
        v    - Householder vector, length M; its first element is taken
               to be 1 and is not referenced
        A    - (input/output) M-by-N matrix on input; on output, H*A
        work - workspace, length N

Notes:
1) To apply H^H, pass conj(tau)

2) This routine replaces gsl_linalg_complex_householder_hm
*/

int
gsl_linalg_complex_householder_left(const gsl_complex tau, const gsl_vector_complex * v,
                                    gsl_matrix_complex * A, gsl_vector_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (v->size != M)
    {
      GSL_ERROR ("matrix must match Householder vector dimensions", GSL_EBADLEN);
    }
  else if (work->size != N)
    {
      GSL_ERROR ("workspace must match matrix", GSL_EBADLEN);
    }
  else
    {
      gsl_vector_complex_view a0 = gsl_matrix_complex_row(A, 0);
      gsl_complex mtau;

      /* quick return */
      if (GSL_REAL(tau) == 0.0 && GSL_IMAG(tau) == 0.0)
        return GSL_SUCCESS;

      GSL_SET_COMPLEX(&mtau, -GSL_REAL(tau), -GSL_IMAG(tau));

      /* work := A^H v = conj(A(0,:))^T + A(1:M-1,:)^H v(1:M-1) */
      gsl_vector_complex_conj_memcpy(work, &a0.vector);

      if (M > 1)
        {
          gsl_vector_complex_const_view v1 = gsl_vector_complex_const_subvector(v, 1, M - 1);
          gsl_matrix_complex_view A1 = gsl_matrix_complex_submatrix(A, 1, 0, M - 1, N);

          gsl_blas_zgemv(CblasConjTrans, GSL_COMPLEX_ONE, &A1.matrix, &v1.vector, GSL_COMPLEX_ONE, work);

          /* A(1:M-1,:) -= tau v(1:M-1) work^H */
          gsl_blas_zgerc(mtau, &v1.vector, work, &A1.matrix);
        }

      /* A(0,:) -= tau work^H */
      gsl_vector_complex_conjugate(work);
      gsl_blas_zaxpy(mtau, work, &a0.vector);

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_householder_right()
  Apply a Householder reflector

H = I - tau v v^H

to a M-by-N matrix A from the right

Inputs: tau  - Householder coefficient
        v    - Householder vector, length N; its first element is taken
               to be 1 and is not referenced
        A    - (input/output) M-by-N matrix on input; on output, A*H
        work - workspace, length M

Notes:
1) This routine replaces gsl_linalg_complex_householder_mh
*/

int
gsl_linalg_complex_householder_right(const gsl_complex tau, const gsl_vector_complex * v,
                                     gsl_matrix_complex * A, gsl_vector_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (v->size != N)
    {
      GSL_ERROR ("matrix must match Householder vector dimensions", GSL_EBADLEN);
    }
  else if (work->size != M)
    {
      GSL_ERROR ("workspace must match matrix", GSL_EBADLEN);
    }
  else
    {
      gsl_vector_complex_view a0 = gsl_matrix_complex_column(A, 0);
      gsl_complex mtau;

      /* quick return */
      if (GSL_REAL(tau) == 0.0 && GSL_IMAG(tau) == 0.0)
        return GSL_SUCCESS;

      GSL_SET_COMPLEX(&mtau, -GSL_REAL(tau), -GSL_IMAG(tau));

      /* work := A v = A(:,0) + A(:,1:N-1) v(1:N-1) */
      gsl_vector_complex_memcpy(work, &a0.vector);

      if (N > 1)
        {
          gsl_vector_complex_const_view v1 = gsl_vector_complex_const_subvector(v, 1, N - 1);
          gsl_matrix_complex_view A1 = gsl_matrix_complex_submatrix(A, 0, 1, M, N - 1);

          gsl_blas_zgemv(CblasNoTrans, GSL_COMPLEX_ONE, &A1.matrix, &v1.vector, GSL_COMPLEX_ONE, work);

          /* A(:,1:N-1) -= tau work v(1:N-1)^H */
          gsl_blas_zgerc(mtau, work, &v1.vector, &A1.matrix);
        }

      /* A(:,0) -= tau work */
      gsl_blas_zaxpy(mtau, work, &a0.vector);

      return GSL_SUCCESS;
    }
}

#ifndef GSL_DISABLE_DEPRECATED

int
gsl_linalg_complex_householder_hm (gsl_complex tau, const gsl_vector_complex * v, gsl_matrix_complex * A)
{
  /* applies a householder transformation v,tau to matrix m */

  size_t i, j;

  if (GSL_REAL(tau) == 0.0 && GSL_IMAG(tau) == 0.0)
    {
      return GSL_SUCCESS;
    }

  /* w = (v' A)^T */

  for (j = 0; j < A->size2; j++)
    {
      gsl_complex tauwj;
      gsl_complex wj = gsl_matrix_complex_get(A,0,j);  

      for (i = 1; i < A->size1; i++)  /* note, computed for v(0) = 1 above */
        {
          gsl_complex Aij = gsl_matrix_complex_get(A,i,j);
          gsl_complex vi = gsl_vector_complex_get(v,i);
          gsl_complex Av = gsl_complex_mul (Aij, gsl_complex_conjugate(vi));
          wj = gsl_complex_add (wj, Av);
        }

      tauwj = gsl_complex_mul (tau, wj);

      /* A = A - v w^T */
      
      {
        gsl_complex A0j = gsl_matrix_complex_get (A, 0, j);
        gsl_complex Atw = gsl_complex_sub (A0j, tauwj);
        /* store A0j - tau  * wj */
        gsl_matrix_complex_set (A, 0, j, Atw);
      }
      
      for (i = 1; i < A->size1; i++)
        {
          gsl_complex vi = gsl_vector_complex_get (v, i);
          gsl_complex tauvw = gsl_complex_mul(vi, tauwj);
          gsl_complex Aij = gsl_matrix_complex_get (A, i, j);
          gsl_complex Atwv = gsl_complex_sub (Aij, tauvw);
          /* store Aij - tau * vi * wj */
          gsl_matrix_complex_set (A, i, j, Atwv);
        }
    }
      
  return GSL_SUCCESS;
}

int
gsl_linalg_complex_householder_mh (gsl_complex tau, const gsl_vector_complex * v, gsl_matrix_complex * A)
{
  /* applies a householder transformation v,tau to matrix m on the right */

  size_t i, j;

  if (GSL_REAL(tau) == 0.0 && GSL_IMAG(tau) == 0.0)
    {
      return GSL_SUCCESS;
    }

  /* A -> A - A*tau*v*v^h */

  for (i = 0; i < A->size1; i++)
    {
      gsl_complex tauwi;
      gsl_complex Ai0 = gsl_matrix_complex_get (A, i, 0);
      gsl_complex wi = Ai0;

      /* compute w = A v */
      for (j = 1; j < A->size2; j++)  /* note, computed for v(0) = 1 above */
        {
          gsl_complex Aij = gsl_matrix_complex_get(A, i, j);
          gsl_complex vj = gsl_vector_complex_get(v, j);
          gsl_complex Av = gsl_complex_mul (Aij, vj);
          wi = gsl_complex_add (wi, Av);
        }

      tauwi = gsl_complex_mul (tau, wi);

      /* A = A - w v^H */
      
      {
        gsl_complex Atw = gsl_complex_sub (Ai0, tauwi);
        /* store Ai0 - tau  * wi */
        gsl_matrix_complex_set (A, i, 0, Atw);
      }
      
      for (j = 1; j < A->size2; j++)
        {
          gsl_complex vj = gsl_vector_complex_get (v, j);
          gsl_complex tauwv = gsl_complex_mul(gsl_complex_conjugate(vj), tauwi);
          gsl_complex Aij = gsl_matrix_complex_get (A, i, j);
          gsl_complex Atwv = gsl_complex_sub (Aij, tauwv);
          /* store Aij - tau * wi * conj(vj) */
          gsl_matrix_complex_set (A, i, j, Atwv);
        }
    }
      
  return GSL_SUCCESS;
}

#endif
