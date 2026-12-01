/* linalg/svdstep.c 
 *
 * Copyright (C) 2007, 2010 Brian Gough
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
 * Private routines shared by svd.c and svdc.c (included by both): the
 * implicit QR iteration on a real bidiagonal matrix
 */

/*
 * largest number of columns and rows which the SVD functions reduce
 * together in the one-stage bidiagonalization (the number of rows of the
 * workspace passed to gsl_linalg_bidiag_decomp2()): smaller than the panels
 * of the other steps, for which the workspace of the SVD is dimensioned
 */
#define SVD_BIDIAG_NB 16

static void
chop_small_elements (gsl_vector * d, gsl_vector * f)
{
  const size_t N = d->size;
  double d_i = gsl_vector_get (d, 0);

  size_t i;

  for (i = 0; i < N - 1; i++)
    {
      double f_i = gsl_vector_get (f, i);
      double d_ip1 = gsl_vector_get (d, i + 1);

      if (fabs (f_i) < GSL_DBL_EPSILON * (fabs (d_i) + fabs (d_ip1)))
        {
          gsl_vector_set (f, i, 0.0);
        }

      d_i = d_ip1;
    }

}

/*
trailing_eigenvalue()
  Shift of the QR step: the eigenvalue of the trailing 2-by-2 block of
B^T B closest to its last diagonal element, where da, db are the last two
diagonal elements of the upper bidiagonal B and fa, fb the last two
superdiagonal elements (fa = 0 for a 2-by-2 matrix)
*/

static double
trailing_eigenvalue (const double da, const double db, const double fa, const double fb)
{
  double mu;

#if GOLUB_VAN_LOAN_8_3_2

  /* Golub and van Loan, Algorithm 8.3.2 
     The full SVD algorithm is described in section 8.6.2 */

  double ta = da * da + fa * fa;
  double tb = db * db + fb * fb;
  double tab = da * fb;

  double dt = (ta - tb) / 2.0;


  if (dt >= 0)
    {
      mu = tb - (tab * tab) / (dt + hypot (dt, tab));
    }
  else 
    {
      mu = tb + (tab * tab) / ((-dt) + hypot (dt, tab));
    }

#else
  {
    /* We can compute mu more accurately than using the formula above
       since we know the roots cannot be negative.  This also avoids
       the possibility of NaNs in the formula above.

       The matrix is [ da^2 + fa^2,  da fb      ;
                       da fb      , db^2 + fb^2 ]
       and mu is the eigenvalue closest to the bottom right element.
    */
    
    double ta = da * da + fa * fa;
    double tb = db * db + fb * fb;
    double tab = da * fb;
    
    double dt = (ta - tb) / 2.0;
    
    double S = ta + tb;
    double da2 = da * da, db2 = db * db;
    double fa2 = fa * fa, fb2 = fb * fb;
    double P = (da2 * db2) + (fa2 * db2) + (fa2 * fb2);
    double D = hypot(dt, tab);
    double r1 = S/2 + D;
    
    if (dt >= 0)
      {
        /* tb < ta, choose smaller root */
        mu = (r1 > 0) ?  P / r1 : 0.0;
      }
    else 
      {
        /* tb > ta, choose larger root */
        mu = r1;
      }
  }
    
#endif

  return mu;
}

static void
create_schur (double d0, double f0, double d1, double * c, double * s)
{
  double apq = 2.0 * d0 * f0;

  if (d0 == 0 || f0 == 0)
    {
      *c = 1.0;
      *s = 0.0;
      return;
    }

  /* Check if we need to rescale to avoid underflow/overflow */
  if (fabs(d0) < GSL_SQRT_DBL_MIN || fabs(d0) > GSL_SQRT_DBL_MAX
      || fabs(f0) < GSL_SQRT_DBL_MIN || fabs(f0) > GSL_SQRT_DBL_MAX
      || fabs(d1) < GSL_SQRT_DBL_MIN || fabs(d1) > GSL_SQRT_DBL_MAX)
    {
      double scale;
      int d0_exp, f0_exp;
      gsl_frexp(d0, &d0_exp);
      gsl_frexp(f0, &f0_exp);
      /* Bring |d0*f0| into the range GSL_DBL_MIN to GSL_DBL_MAX */
      scale = gsl_ldexp(1.0, -(d0_exp + f0_exp)/4);
      d0 *= scale;
      f0 *= scale;
      d1 *= scale;
      apq = 2.0 * d0 * f0;
    }

  if (apq != 0.0)
    {
      double t;
      double tau = (f0*f0 + (d1 + d0)*(d1 - d0)) / apq;
      
      if (tau >= 0.0)
        {
          t = 1.0/(tau + hypot(1.0, tau));
        }
      else
        {
          t = -1.0/(-tau + hypot(1.0, tau));
        }

      *c = 1.0 / hypot(1.0, t);
      *s = t * (*c);
    }
  else
    {
      *c = 1.0;
      *s = 0.0;
    }
}

/*
svd_max_abs()
  Largest absolute value of the elements of A; NaN if A has a NaN element
(the matrix is then not scaled, and the results contain NaNs)
*/

static double
svd_max_abs (const gsl_matrix * A)
{
  double amin, amax;

  gsl_matrix_minmax (A, &amin, &amax);

  return GSL_MAX (fabs (amin), fabs (amax));
}

/*
svd_scale_exponent()
  Exponent e of a power of 2 by which a matrix whose largest element has
magnitude anrm is to be scaled, A := 2^(-e) A, so that its largest
element is of order 1 when anrm is outside the range
[ sqrt(DBL_MIN) / DBL_EPSILON, DBL_EPSILON / sqrt(DBL_MIN) ] (as LAPACK
DGESVD), where the bidiagonalization and the singular vectors lose
accuracy to underflow or overflow; 0 otherwise, also for A = 0
*/

static int
svd_scale_exponent (const double anrm)
{
  const double smlnum = GSL_SQRT_DBL_MIN / GSL_DBL_EPSILON;
  const double bignum = 1.0 / smlnum;
  int e = 0;

  if (anrm > 0.0 && gsl_finite (anrm) && (anrm < smlnum || anrm > bignum))
    frexp (anrm, &e);

  return e;
}

/* A := 2^e A, in two steps so that the factors do not overflow */
static void
svd_scale_matrix (gsl_matrix * A, const int e)
{
  if (e != 0)
    {
      const int e1 = e / 2;

      gsl_matrix_scale (A, ldexp (1.0, e1));
      gsl_matrix_scale (A, ldexp (1.0, e - e1));
    }
}

/* S := 2^e S */
static void
svd_scale_vector (gsl_vector * S, const int e)
{
  if (e != 0)
    {
      size_t i;

      for (i = 0; i < S->size; ++i)
        gsl_vector_set (S, i, ldexp (gsl_vector_get (S, i), e));
    }
}

/*
 * The routines below apply the rotations of the bidiagonal SVD iteration to
 * the columns of U and V, and to the rows of C and D (C <= G^T C for each
 * rotation U <= U G, and D <= G^T D for each rotation V <= V G). Each of
 * U, V, C and D may be NULL, in which case it is not updated.
 *
 * U and V may be complex matrices, passed as real matrices of twice the
 * number of columns (real and imaginary parts alternating): es is the
 * number of real elements per element, 1 or 2, and column p of the matrix
 * consists of the real columns es*p, ..., es*p + es - 1. The rotations are
 * real, and are applied to the real and imaginary parts separately.
 */

static void
svd_rot_rows (gsl_matrix * C, const size_t p, const size_t q, const double c, const double s)
{
  if (C != NULL)
    {
      const size_t K = C->size2;
      size_t j;

      for (j = 0; j < K; j++)
        {
          double Cpj = gsl_matrix_get (C, p, j);
          double Cqj = gsl_matrix_get (C, q, j);
          gsl_matrix_set (C, p, j, c * Cpj - s * Cqj);
          gsl_matrix_set (C, q, j, s * Cpj + c * Cqj);
        }
    }
}

/* rotate the columns p and q of U: U <= U G */
static void
svd_rot_col2 (gsl_matrix * U, const size_t es, const size_t p, const size_t q, const double c, const double s)
{
  if (U != NULL)
    {
      const size_t M = U->size1;
      size_t i, e;

      for (i = 0; i < M; i++)
        {
          for (e = 0; e < es; e++)
            {
              const double Uip = gsl_matrix_get (U, i, es * p + e);
              const double Uiq = gsl_matrix_get (U, i, es * q + e);

              gsl_matrix_set (U, i, es * p + e, c * Uip - s * Uiq);
              gsl_matrix_set (U, i, es * q + e, s * Uip + c * Uiq);
            }
        }
    }
}

/* swap the columns p and q of U */
static void
svd_swap_col2 (gsl_matrix * U, const size_t es, const size_t p, const size_t q)
{
  if (U != NULL)
    {
      size_t e;

      for (e = 0; e < es; e++)
        gsl_matrix_swap_columns (U, es * p + e, es * q + e);
    }
}

/*
 * number of consecutive rotations of a QR step which are stored and then
 * applied together to the columns of U and V (svd_rot_cols())
 */
#define SVD_ROT_CHUNK 64

/*
 * Apply the n rotations (c[j], s[j]) of the adjacent columns (k0+j, k0+j+1),
 * j = 0, ..., n-1, to the matrix U: U <= U G_0 G_1 ... G_{n-1}. The rows
 * of U are independent, so all the rotations are applied to one row before
 * the next one; the elements of a row are adjacent in memory, while those
 * of a column are a row apart. The result is the same, to the last bit,
 * as that of applying one rotation at a time to two whole columns.
 *
 * The rotations of one row (of its real or imaginary parts) form a chain
 * of dependent operations; four independent chains are computed in the
 * time of one: four rows at a time for es = 1, and the real and imaginary
 * parts of two rows for es = 2.
 */
static void
svd_rot_cols (gsl_matrix * U, const size_t es, const size_t k0, const size_t n, const double * c,
              const double * s)
{
  if (U != NULL)
    {
      const size_t M = U->size1;
      const size_t tda = U->tda;
      size_t i = 0, j, e;

      if (es == 1)
        {
          for (; i + 4 <= M; i += 4)
            {
              double * r0 = U->data + i * tda + k0;
              double * r1 = r0 + tda;
              double * r2 = r1 + tda;
              double * r3 = r2 + tda;
              double u0 = r0[0], u1 = r1[0], u2 = r2[0], u3 = r3[0];

              for (j = 0; j < n; j++)
                {
                  const double cj = c[j], sj = s[j];
                  const double q0 = r0[j + 1], q1 = r1[j + 1], q2 = r2[j + 1], q3 = r3[j + 1];

                  r0[j] = cj * u0 - sj * q0;
                  r1[j] = cj * u1 - sj * q1;
                  r2[j] = cj * u2 - sj * q2;
                  r3[j] = cj * u3 - sj * q3;

                  u0 = sj * u0 + cj * q0;
                  u1 = sj * u1 + cj * q1;
                  u2 = sj * u2 + cj * q2;
                  u3 = sj * u3 + cj * q3;
                }

              r0[n] = u0;
              r1[n] = u1;
              r2[n] = u2;
              r3[n] = u3;
            }
        }
      else if (es == 2)
        {
          for (; i + 2 <= M; i += 2)
            {
              double * r0 = U->data + i * tda + 2 * k0;
              double * r1 = r0 + tda;
              double u0 = r0[0], v0 = r0[1], u1 = r1[0], v1 = r1[1];

              for (j = 0; j < n; j++)
                {
                  const double cj = c[j], sj = s[j];
                  const double p0 = r0[2 * j + 2], q0 = r0[2 * j + 3];
                  const double p1 = r1[2 * j + 2], q1 = r1[2 * j + 3];

                  r0[2 * j] = cj * u0 - sj * p0;
                  r0[2 * j + 1] = cj * v0 - sj * q0;
                  r1[2 * j] = cj * u1 - sj * p1;
                  r1[2 * j + 1] = cj * v1 - sj * q1;

                  u0 = sj * u0 + cj * p0;
                  v0 = sj * v0 + cj * q0;
                  u1 = sj * u1 + cj * p1;
                  v1 = sj * v1 + cj * q1;
                }

              r0[2 * n] = u0;
              r0[2 * n + 1] = v0;
              r1[2 * n] = u1;
              r1[2 * n + 1] = v1;
            }
        }

      /* remaining rows, one chain at a time */
      for (; i < M; i++)
        {
          for (e = 0; e < es; e++)
            {
              double * row = U->data + i * tda + es * k0 + e;
              double up = row[0];

              for (j = 0; j < n; j++)
                {
                  const double uq = row[es * (j + 1)];

                  row[es * j] = c[j] * up - s[j] * uq;
                  up = s[j] * up + c[j] * uq;
                }

              row[es * n] = up;
            }
        }
    }
}

/*
 * As svd_rot_cols(), with the rotations in the opposite direction: the
 * rotation (c[j], s[j]) of the columns (q0-j-1, q0-j), j = 0, ..., n-1,
 * U <= U G_0 G_1 ... G_{n-1}, for the QR steps which chase the bulge from
 * the bottom of the bidiagonal matrix to the top
 */
static void
svd_rot_cols_rev (gsl_matrix * U, const size_t es, const size_t q0, const size_t n, const double * c,
                  const double * s)
{
  if (U != NULL)
    {
      const size_t M = U->size1;
      const size_t tda = U->tda;
      size_t i = 0, j, e;

      if (es == 1)
        {
          for (; i + 4 <= M; i += 4)
            {
              double * r0 = U->data + i * tda + q0;
              double * r1 = r0 + tda;
              double * r2 = r1 + tda;
              double * r3 = r2 + tda;
              double u0 = r0[0], u1 = r1[0], u2 = r2[0], u3 = r3[0];

              for (j = 0; j < n; j++)
                {
                  const double cj = c[j], sj = s[j];
                  const double p0 = *(r0 - j - 1), p1 = *(r1 - j - 1), p2 = *(r2 - j - 1), p3 = *(r3 - j - 1);

                  *(r0 - j) = sj * p0 + cj * u0;
                  *(r1 - j) = sj * p1 + cj * u1;
                  *(r2 - j) = sj * p2 + cj * u2;
                  *(r3 - j) = sj * p3 + cj * u3;

                  u0 = cj * p0 - sj * u0;
                  u1 = cj * p1 - sj * u1;
                  u2 = cj * p2 - sj * u2;
                  u3 = cj * p3 - sj * u3;
                }

              *(r0 - n) = u0;
              *(r1 - n) = u1;
              *(r2 - n) = u2;
              *(r3 - n) = u3;
            }
        }
      else if (es == 2)
        {
          for (; i + 2 <= M; i += 2)
            {
              double * r0 = U->data + i * tda + 2 * q0;
              double * r1 = r0 + tda;
              double u0 = r0[0], v0 = r0[1], u1 = r1[0], v1 = r1[1];

              for (j = 0; j < n; j++)
                {
                  const double cj = c[j], sj = s[j];
                  const double p0 = *(r0 - 2 * j - 2), q0r = *(r0 - 2 * j - 1);
                  const double p1 = *(r1 - 2 * j - 2), q1r = *(r1 - 2 * j - 1);

                  *(r0 - 2 * j) = sj * p0 + cj * u0;
                  *(r0 - 2 * j + 1) = sj * q0r + cj * v0;
                  *(r1 - 2 * j) = sj * p1 + cj * u1;
                  *(r1 - 2 * j + 1) = sj * q1r + cj * v1;

                  u0 = cj * p0 - sj * u0;
                  v0 = cj * q0r - sj * v0;
                  u1 = cj * p1 - sj * u1;
                  v1 = cj * q1r - sj * v1;
                }

              *(r0 - 2 * n) = u0;
              *(r0 - 2 * n + 1) = v0;
              *(r1 - 2 * n) = u1;
              *(r1 - 2 * n + 1) = v1;
            }
        }

      /* remaining rows, one chain at a time */
      for (; i < M; i++)
        {
          for (e = 0; e < es; e++)
            {
              double * row = U->data + i * tda + es * q0 + e;
              double uq = row[0];

              for (j = 0; j < n; j++)
                {
                  const double up = *(row - es * (j + 1));

                  *(row - es * j) = s[j] * up + c[j] * uq;
                  uq = c[j] * up - s[j] * uq;
                }

              *(row - es * n) = uq;
            }
        }
    }
}

static void
svd2 (gsl_vector * d, gsl_vector * f, gsl_matrix * U, gsl_matrix * V, gsl_matrix * C, gsl_matrix * D,
      const size_t es)
{
  double c, s, a11, a12, a21, a22;

  double d0 = gsl_vector_get (d, 0);
  double f0 = gsl_vector_get (f, 0);
  
  double d1 = gsl_vector_get (d, 1);

  if (d0 == 0.0)
    {
      /* Eliminate off-diagonal element in [0,f0;0,d1] to make [d,0;0,0] */

      gsl_linalg_givens (f0, d1, &c, &s);

      /* compute B <= G^T B X,  where X = [0,1;1,0] */

      gsl_vector_set (d, 0, c * f0 - s * d1);
      gsl_vector_set (f, 0, s * f0 + c * d1);
      gsl_vector_set (d, 1, 0.0);

      /* Compute U <= U G */

      svd_rot_col2 (U, es, 0, 1, c, s);

      svd_rot_rows (C, 0, 1, c, s);

      /* Compute V <= V X */

      svd_swap_col2 (V, es, 0, 1);

      if (D != NULL)
        gsl_matrix_swap_rows (D, 0, 1);

      return;
    }
  else if (d1 == 0.0)
    {
      /* Eliminate off-diagonal element in [d0,f0;0,0] */

      gsl_linalg_givens (d0, f0, &c, &s);

      /* compute B <= B G */

      gsl_vector_set (d, 0, d0 * c - f0 * s);
      gsl_vector_set (f, 0, 0.0);

      /* Compute V <= V G */

      svd_rot_col2 (V, es, 0, 1, c, s);

      svd_rot_rows (D, 0, 1, c, s);

      return;
    }
  else
    {
      /* Make columns orthogonal, A = [d0, f0; 0, d1] * G */

      create_schur (d0, f0, d1, &c, &s);

      /* compute B <= B G */
      
      a11 = c * d0 - s * f0;
      a21 = - s * d1;
      
      a12 = s * d0 + c * f0;
      a22 = c * d1;
      
      /* Compute V <= V G */
      
      svd_rot_col2 (V, es, 0, 1, c, s);

      svd_rot_rows (D, 0, 1, c, s);
      
      /* Eliminate off-diagonal elements, bring column with largest
         norm to first column */
      
      if (hypot(a11, a21) < hypot(a12,a22))
        {
          double t1, t2;

          /* B <= B X */

          t1 = a11; a11 = a12; a12 = t1;
          t2 = a21; a21 = a22; a22 = t2;

          /* V <= V X */

          svd_swap_col2 (V, es, 0, 1);

          if (D != NULL)
            gsl_matrix_swap_rows(D, 0, 1);
        }

      gsl_linalg_givens (a11, a21, &c, &s);
      
      /* compute B <= G^T B */
      
      gsl_vector_set (d, 0, c * a11 - s * a21);
      gsl_vector_set (f, 0, c * a12 - s * a22);
      gsl_vector_set (d, 1, s * a12 + c * a22);
      
      /* Compute U <= U G */
      
      svd_rot_col2 (U, es, 0, 1, c, s);

      svd_rot_rows (C, 0, 1, c, s);

      return;
    }
}


static void
chase_out_intermediate_zero (gsl_vector * d, gsl_vector * f, gsl_matrix * U, gsl_matrix * C, size_t k0,
                             const size_t es)
{
  const size_t n = d->size;
  double c, s;
  double x, y;
  size_t k;

  x = gsl_vector_get (f, k0);
  y = gsl_vector_get (d, k0+1);

  for (k = k0; k < n - 1; k++)
    {
      gsl_linalg_givens (y, -x, &c, &s);
      
      /* Compute U <= U G */

      svd_rot_rows (C, k0, k + 1, c, s);

      svd_rot_col2 (U, es, k0, k + 1, c, s);
      
      /* compute B <= G^T B */
      
      gsl_vector_set (d, k + 1, s * x + c * y);

      if (k == k0)
        gsl_vector_set (f, k, c * x - s * y );

      if (k < n - 2) 
        {
          double z = gsl_vector_get (f, k + 1);
          gsl_vector_set (f, k + 1, c * z); 

          x = -s * z ;
          y = gsl_vector_get (d, k + 2); 
        }
    }
}

static void
chase_out_trailing_zero (gsl_vector * d, gsl_vector * f, gsl_matrix * V, gsl_matrix * D, const size_t es)
{
  const size_t n = d->size;
  double c, s;
  double x, y;
  size_t k;

  x = gsl_vector_get (d, n - 2);
  y = gsl_vector_get (f, n - 2);

  for (k = n - 1; k-- > 0;)
    {
      gsl_linalg_givens (x, y, &c, &s);

      /* Compute V <= V G where G = [c, s ; -s, c] */

      svd_rot_rows (D, k, n - 1, c, s);

      svd_rot_col2 (V, es, k, n - 1, c, s);

      /* compute B <= B G */
      
      gsl_vector_set (d, k, c * x - s * y);

      if (k == n - 2)
        gsl_vector_set (f, k, s * x + c * y );

      if (k > 0) 
        {
          double z = gsl_vector_get (f, k - 1);
          gsl_vector_set (f, k - 1, c * z); 

          x = gsl_vector_get (d, k - 1); 
          y = s * z ;
        }
    }
}

/*
qrstep()
  One implicit-shift QR step on the unreduced upper bidiagonal block (d, f)

Inputs: d, f - diagonal and superdiagonal
        U, V, C, D, es - see svd_bidiag_iterate()
        up   - 0 to chase the bulge from the top to the bottom, with the
               shift from the bottom of the block; 1 to chase it from the
               bottom to the top, with the shift from the top

Notes:
1) The upward step is the downward step on the flipped matrix
B' = J B^T J (J the reversal permutation), which is upper bidiagonal with
d'(k) = d(n-1-k), f'(k) = f(n-2-k). B' := G1^T B' G2 is
B := (J G2 J)^T B (J G1 J): a rotation (c, s) of the columns (k, k+1) of
B' is the rotation (c, -s) of the rows (n-2-k, n-1-k) of B, which is
accumulated in U and C, and a rotation of the rows of B' is a rotation of
the columns of B, accumulated in V and D

2) The direction is chosen as in LAPACK DBDSQR: from the larger end of
the diagonal towards the smaller one. For a graded matrix which is tiny at
the top, the downward bulge underflows and the iteration stalls
*/

static void
qrstep (gsl_vector * d, gsl_vector * f, gsl_matrix * U, gsl_matrix * V, gsl_matrix * C, gsl_matrix * D,
        const size_t es, const int up)
{
  const size_t n = d->size;
  double y, z;
  double ak, bk, zk, ap, bp, aq;
  double cu[SVD_ROT_CHUNK], su[SVD_ROT_CHUNK], cv[SVD_ROT_CHUNK], sv[SVD_ROT_CHUNK];
  size_t k0 = 0;   /* first rotation of the current chunk */
  size_t i, k;

/* elements of the (flipped, for up = 1) bidiagonal matrix */
#define QR_D(k) (up ? n - 1 - (k) : (k))
#define QR_F(k) (up ? n - 2 - (k) : (k))

  if (n == 1)
    return;  /* shouldn't happen */

  /* Compute 2x2 svd directly */

  if (n == 2)
    {
      svd2 (d, f, U, V, C, D, es);
      return;
    }

  /* Chase out any zeroes on the diagonal */

  for (i = 0; i < n - 1; i++)
    {
      double d_i = gsl_vector_get (d, i);

      if (d_i == 0.0)
        {
          chase_out_intermediate_zero (d, f, U, C, i, es);
          return;
        }
    }

  /* Chase out any zero at the end of the diagonal */

  {
    double d_nm1 = gsl_vector_get (d, n - 1);

    if (d_nm1 == 0.0)
      {
        chase_out_trailing_zero (d, f, V, D, es);
        return;
      }
  }

  /* Apply QR reduction steps to the diagonal and offdiagonal */

  {
    double d0 = gsl_vector_get (d, QR_D (0));
    double f0 = gsl_vector_get (f, QR_F (0));
    double d1 = gsl_vector_get (d, QR_D (1));

    {
      double mu = trailing_eigenvalue (gsl_vector_get (d, QR_D (n - 2)), gsl_vector_get (d, QR_D (n - 1)),
                                       (n > 2) ? gsl_vector_get (f, QR_F (n - 3)) : 0.0,
                                       gsl_vector_get (f, QR_F (n - 2)));

      y = d0 * d0 - mu;
      z = d0 * f0;
    }

    /* Set up the recurrence for Givens rotations on a bidiagonal matrix */

    ak = 0;
    bk = 0;

    ap = d0;
    bp = f0;

    aq = d1;
  }

  for (k = 0; k < n - 1; k++)
    {
      double c, s;
      gsl_linalg_givens (y, z, &c, &s);

      /* rotation of the columns k, k+1 of B' */
      if (up)
        {
          svd_rot_rows (C, n - 2 - k, n - 1 - k, c, -s);
          cu[k - k0] = c;
          su[k - k0] = -s;
        }
      else
        {
          svd_rot_rows (D, k, k + 1, c, s);
          cv[k - k0] = c;
          sv[k - k0] = s;
        }

      /* compute B <= B G */

      {
        double bk1 = c * bk - s * z;

        double ap1 = c * ap - s * bp;
        double bp1 = s * ap + c * bp;
        double zp1 = -s * aq;

        double aq1 = c * aq;

        if (k > 0)
          {
            gsl_vector_set (f, QR_F (k - 1), bk1);
          }

        ak = ap1;
        bk = bp1;
        zk = zp1;

        ap = aq1;

        if (k < n - 2)
          {
            bp = gsl_vector_get (f, QR_F (k + 1));
          }
        else
          {
            bp = 0.0;
          }

        y = ak;
        z = zk;
      }

      gsl_linalg_givens (y, z, &c, &s);

      /* rotation of the rows k, k+1 of B' */
      if (up)
        {
          svd_rot_rows (D, n - 2 - k, n - 1 - k, c, -s);
          cv[k - k0] = c;
          sv[k - k0] = -s;
        }
      else
        {
          svd_rot_rows (C, k, k + 1, c, s);
          cu[k - k0] = c;
          su[k - k0] = s;
        }

      /* apply the stored rotations of the columns of U and V */
      if (k - k0 + 1 == SVD_ROT_CHUNK || k == n - 2)
        {
          if (up)
            {
              svd_rot_cols_rev (V, es, n - 1 - k0, k - k0 + 1, cv, sv);
              svd_rot_cols_rev (U, es, n - 1 - k0, k - k0 + 1, cu, su);
            }
          else
            {
              svd_rot_cols (V, es, k0, k - k0 + 1, cv, sv);
              svd_rot_cols (U, es, k0, k - k0 + 1, cu, su);
            }

          k0 = k + 1;
        }

      /* compute B <= G^T B */

      {
        double ak1 = c * ak - s * zk;
        double bk1 = c * bk - s * ap;
        double zk1 = -s * bp;

        double ap1 = s * bk + c * ap;
        double bp1 = c * bp;

        gsl_vector_set (d, QR_D (k), ak1);

        ak = ak1;
        bk = bk1;
        zk = zk1;

        ap = ap1;
        bp = bp1;

        if (k < n - 2)
          {
            aq = gsl_vector_get (d, QR_D (k + 2));
          }
        else
          {
            aq = 0.0;
          }

        y = bk;
        z = zk;
      }
    }

  gsl_vector_set (f, QR_F (n - 2), bk);
  gsl_vector_set (d, QR_D (n - 1), ap);

#undef QR_D
#undef QR_F
}

/*
svd_bidiag_iterate()
  Implicit QR iteration on an upper bidiagonal matrix B = (S, f)

Inputs: S - diagonal of B, length N >= 2; on output, the singular values
            (not sorted, and of either sign)
        f - superdiagonal of B, length N-1; destroyed
        U - matrix with N columns, updated by the left rotations
            (U <= U G), or NULL
        V - matrix with N columns, updated by the right rotations, or NULL
        C - matrix with N rows, updated by the left rotations
            (C <= G^T C), or NULL
        D - matrix with N rows, updated by the right rotations
            (D <= G^T D for V <= V G), or NULL
        es - 1, or 2 if U and V are complex matrices passed as real
             matrices with 2*N columns (see svdstep.c)

Return: success/error
*/

static int
svd_bidiag_iterate (gsl_vector * S, gsl_vector * f, gsl_matrix * U, gsl_matrix * V, gsl_matrix * C,
                    gsl_matrix * D, const size_t es)
{
  const size_t N = S->size;
  size_t a, b, i, iter;

  /* apply reduction steps to B=(S,Sd) */

  chop_small_elements (S, f);

  /* Progressively reduce the matrix until it is diagonal */

  b = N - 1;
  iter = 0;

  while (b > 0)
    {
      double fbm1 = gsl_vector_get (f, b - 1);

      if (fbm1 == 0.0 || gsl_isnan (fbm1))
        {
          b--;
          continue;
        }

      /* Find the largest unreduced block (a,b) starting from b
         and working backwards */

      a = b - 1;

      while (a > 0)
        {
          double fam1 = gsl_vector_get (f, a - 1);

          if (fam1 == 0.0 || gsl_isnan (fam1))
            {
              break;
            }

          a--;
        }

      iter++;

      if (iter > 100 * N) 
        {
          GSL_ERROR("SVD decomposition failed to converge", GSL_EMAXITER);
        }

      {
        const size_t n_block = b - a + 1;
        gsl_vector_view S_block = gsl_vector_subvector (S, a, n_block);
        gsl_vector_view f_block = gsl_vector_subvector (f, a, n_block - 1);

        gsl_matrix_view U_block, V_block, C_block, D_block;
        gsl_matrix * Ub = NULL, * Vb = NULL, * Cb = NULL, * Db = NULL;

        int rescale = 0;
        double scale = 1; 
        double norm = 0;

        /* Find the maximum absolute values of the diagonal and subdiagonal */

        for (i = 0; i < n_block; i++) 
          {
            double s_i = gsl_vector_get (&S_block.vector, i);
            double a = fabs(s_i);
            if (a > norm) norm = a;
          }

        for (i = 0; i < n_block - 1; i++) 
          {
            double f_i = gsl_vector_get (&f_block.vector, i);
            double a = fabs(f_i);
            if (a > norm) norm = a;
          }

        /*
         * Temporarily scale the submatrix if necessary. The shift of the
         * QR step (trailing_eigenvalue()) is computed from products of
         * four elements, which overflow for elements above
         * DBL_MAX^(1/4) ~ 1e77 and lose their accuracy to underflow for
         * small elements, so the block is scaled to a norm of order 1,
         * by a power of 2 (no rounding errors)
         */

        if ((norm > GSL_ROOT4_DBL_MAX / 16.0 ||
             norm < GSL_ROOT4_DBL_MIN / GSL_DBL_EPSILON) && norm > 0 && gsl_finite (norm))
          {
            int e;

            frexp (norm, &e);

            /* 1 / scale must not overflow for subnormal elements */
            if (e < -1000)
              e = -1000;

            scale = ldexp (1.0, e);
            rescale = 1;
          }

        if (rescale) 
          {
            gsl_blas_dscal(1.0 / scale, &S_block.vector);
            gsl_blas_dscal(1.0 / scale, &f_block.vector);
          }

        /* Perform the implicit QR step */

        if (U != NULL)
          {
            U_block = gsl_matrix_submatrix (U, 0, es * a, U->size1, es * n_block);
            Ub = &U_block.matrix;
          }

        if (V != NULL)
          {
            V_block = gsl_matrix_submatrix (V, 0, es * a, V->size1, es * n_block);
            Vb = &V_block.matrix;
          }

        if (C != NULL)
          {
            C_block = gsl_matrix_submatrix (C, a, 0, n_block, C->size2);
            Cb = &C_block.matrix;
          }

        if (D != NULL)
          {
            D_block = gsl_matrix_submatrix (D, a, 0, n_block, D->size2);
            Db = &D_block.matrix;
          }

        /* chase the bulge from the larger end of the diagonal (LAPACK DBDSQR) */
        {
          const int up = fabs (gsl_vector_get (&S_block.vector, 0)) <
                         fabs (gsl_vector_get (&S_block.vector, n_block - 1));

          qrstep (&S_block.vector, &f_block.vector, Ub, Vb, Cb, Db, es, up);
        }

        /* remove any small off-diagonal elements */

        chop_small_elements (&S_block.vector, &f_block.vector);

        /* Undo the scaling if needed */

        if (rescale)
          {
            gsl_blas_dscal(scale, &S_block.vector);
            gsl_blas_dscal(scale, &f_block.vector);
          }
      }

    }

  return GSL_SUCCESS;
}

/*
svd_values_finish()
  Singular values of a real upper bidiagonal matrix B2 = (S, f), and the
products with matrices of its singular vectors: B2 = U2 S V2^T

Inputs: S - diagonal of B2, length N >= 2; on output, the singular values
            in decreasing order
        f - superdiagonal of B2, length N-1; destroyed
        C - matrix with N rows replaced by U2^T C, or NULL
        D - matrix with N rows replaced by V2^T D, or NULL

Return: success/error
*/

static int
svd_values_finish (gsl_vector * S, gsl_vector * f, gsl_matrix * C, gsl_matrix * D)
{
  const size_t N = S->size;
  int status = svd_bidiag_iterate (S, f, NULL, NULL, C, D, 1);
  size_t i, j;

  if (status)
    return status;

  /* singular values are made positive by reflections of the columns of V2 */
  for (j = 0; j < N; j++)
    {
      const double Sj = gsl_vector_get (S, j);

      if (Sj < 0.0)
        {
          gsl_vector_set (S, j, -Sj);

          if (D != NULL)
            {
              gsl_vector_view row = gsl_matrix_row (D, j);
              gsl_vector_scale (&row.vector, -1.0);
            }
        }
    }

  /* sort into decreasing order */
  for (i = 0; i < N; i++)
    {
      double S_max = gsl_vector_get (S, i);
      size_t i_max = i;

      for (j = i + 1; j < N; j++)
        {
          const double Sj = gsl_vector_get (S, j);

          if (Sj > S_max)
            {
              S_max = Sj;
              i_max = j;
            }
        }

      if (i_max != i)
        {
          gsl_vector_swap_elements (S, i, i_max);

          if (C != NULL)
            gsl_matrix_swap_rows (C, i, i_max);

          if (D != NULL)
            gsl_matrix_swap_rows (D, i, i_max);
        }
    }

  return GSL_SUCCESS;
}
