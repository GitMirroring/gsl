/* linalg/bbandc.c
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

#include <config.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>

/*
 * Reduction of a dense M-by-N matrix A, M >= N, to upper band form with
 * Level 3 BLAS, the first stage of a two-stage bidiagonalization (Grosser
 * and Lang, Efficient parallel reduction to bidiagonal form, Parallel
 * Computing 25, 969-986, 1999):
 *
 *   A = U S V^H
 *
 * with U M-by-M and V N-by-N unitary, and S M-by-N upper banded with nb
 * superdiagonals. For each panel of nb columns j:j+b-1,
 *
 * 1) the QR decomposition of A(j:M-1,j:j+b-1) leaves an upper triangle in
 *    the diagonal block, and its Q^H is applied to the columns on the right;
 *
 * 2) the LQ decomposition of A(j:j+b-1,j+b:N-1) leaves a lower triangle in
 *    the block to the right of the diagonal block, and its Q^H is applied
 *    from the right to the rows below.
 *
 * Both are computed with the recursive algorithm of Elmroth and Gustavson
 * (gsl_linalg_complex_QR_decomp_r(), gsl_linalg_complex_LQ_decomp_r()). The two triangles
 * of each panel are the band: S(i,k) is nonzero only for i <= k <= i + nb.
 *
 * Storage: on output the band of A holds S; the Householder vectors of the
 * QR panels are stored below the diagonal (as by gsl_linalg_complex_QR_decomp_r())
 * and those of the LQ panels to the right of the band (as by
 * gsl_linalg_complex_LQ_decomp_r()). The triangular factors of the block reflectors
 * of the panel starting at column j are stored in TU(0:b-1,j:j+b-1) and
 * TV(0:b-1,j:j+b-1), and
 *
 *   U = Q_1 Q_2 ...,   V^H = ... P_2 P_1
 *
 * with Q_k the Q of the QR decomposition of panel k and P_k the Q of its LQ
 * decomposition.
 */

static int bband_check (const gsl_matrix_complex * A, const gsl_matrix_complex * TU,
                        const gsl_matrix_complex * TV);
static gsl_complex * bband_ptr (gsl_matrix_complex * W, const size_t qw, const size_t i, const size_t j);
static void bband_rowgen (const gsl_complex x, const gsl_complex y, double * c, gsl_complex * s);
static void bband_colgen (const gsl_complex a, const gsl_complex b, double * c, gsl_complex * s);
static void bband_rot (const double c, const gsl_complex s, gsl_complex * x, gsl_complex * y);
static void bband_colrot (const double c, const gsl_complex s, gsl_complex * x, gsl_complex * y);
static void bband_rot_rows (gsl_matrix_complex * B, const size_t p, const size_t q, const double c,
                            const gsl_complex s);

/*
gsl_linalg_complex_bidiag_band_reduce()
  Reduce a dense matrix to upper band form, A = U S V^H

Inputs: A    - M-by-N matrix, M >= N; on output, the band S and the
               Householder vectors of U (below the diagonal) and of V
               (to the right of the band)
        TU   - (output) block reflector factors of U, nb-by-N, 1 <= nb <= N;
               nb is the number of superdiagonals of S
        TV   - (output) block reflector factors of V, nb-by-N
        work - workspace, nb-by-M

Return: success/error
*/

int
gsl_linalg_complex_bidiag_band_reduce (gsl_matrix_complex * A, gsl_matrix_complex * TU,
                                       gsl_matrix_complex * TV, gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  int status = bband_check(A, TU, TV);

  if (status)
    {
      return status;
    }
  else if (work->size1 != TU->size1 || work->size2 != M)
    {
      GSL_ERROR ("workspace must be nb-by-M", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = TU->size1;
      size_t j;

      for (j = 0; j < N; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - j);
          const size_t nc = N - j - b;        /* columns on the right of the panel */
          gsl_matrix_complex_view Aj = gsl_matrix_complex_submatrix(A, j, j, M - j, b);
          gsl_matrix_complex_view TUj = gsl_matrix_complex_submatrix(TU, 0, j, b, b);

          /* A(j:M,j:j+b) = Q [ R ; 0 ] */
          status = gsl_linalg_complex_QR_decomp_r(&Aj.matrix, &TUj.matrix);
          if (status)
            return status;

          if (nc > 0)
            {
              /* LQ decomposition of the first bl rows of the block on the
                 right: with fewer than b columns left, the remaining rows of
                 the block are already inside the band */
              const size_t bl = GSL_MIN (b, nc);
              const size_t nr = M - j - bl;   /* rows below the LQ panel */
              gsl_matrix_complex_view C = gsl_matrix_complex_submatrix(A, j, j + b, M - j, nc);
              gsl_matrix_complex_view Lj = gsl_matrix_complex_submatrix(A, j, j + b, bl, nc);
              gsl_matrix_complex_view TVj = gsl_matrix_complex_submatrix(TV, 0, j, bl, bl);
              gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(work, 0, 0, b, nc);

              /* A(j:M,j+b:N) := Q^H A(j:M,j+b:N) */
              status = gsl_linalg_complex_QR_QHmat_r(&Aj.matrix, &TUj.matrix, &C.matrix, &W.matrix);
              if (status)
                return status;

              /* A(j:j+bl,j+b:N) = [ L 0 ] P */
              status = gsl_linalg_complex_LQ_decomp_r(&Lj.matrix, &TVj.matrix);
              if (status)
                return status;

              if (nr > 0)
                {
                  gsl_matrix_complex_view D = gsl_matrix_complex_submatrix(A, j + bl, j + b, nr, nc);
                  gsl_matrix_complex_view W2 = gsl_matrix_complex_submatrix(work, 0, 0, bl, nr);

                  /* A(j+bl:M,j+b:N) := A(j+bl:M,j+b:N) P^H */
                  status = gsl_linalg_complex_LQ_matQH_r(&Lj.matrix, &TVj.matrix, &D.matrix, &W2.matrix);
                  if (status)
                    return status;
                }
            }
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_bidiag_band_unpack_B()
  Copy the band matrix S of a decomposition computed by
gsl_linalg_complex_bidiag_band_reduce() into packed band storage

Inputs: A  - matrix from gsl_linalg_complex_bidiag_band_reduce(), M-by-N
        nb - number of superdiagonals of S (rows of TU)
        AB - (output) the leading N-by-N part of S (its other rows are zero)
             in packed band format, N-by-(nb+1): a (0,nb) banded matrix,
             AB(k, nb + i - k) = S(i,k) for max(0,k-nb) <= i <= k; the
             unused elements are set to zero

Return: success/error
*/

int
gsl_linalg_complex_bidiag_band_unpack_B (const gsl_matrix_complex * A, const size_t nb,
                                         gsl_matrix_complex * AB)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (nb == 0 || nb > N)
    {
      GSL_ERROR ("nb must be between 1 and N", GSL_EDOM);
    }
  else if (AB->size1 != N || AB->size2 != nb + 1)
    {
      GSL_ERROR ("AB must be N-by-(nb+1)", GSL_EBADLEN);
    }
  else
    {
      size_t i, k;

      gsl_matrix_complex_set_zero(AB);

      for (k = 0; k < N; ++k)
        {
          const size_t i0 = (k > nb) ? k - nb : 0;

          for (i = i0; i <= k; ++i)
            gsl_matrix_complex_set(AB, k, nb + i - k, gsl_matrix_complex_get(A, i, k));
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_bidiag_band_UHmat()
  Apply U^H of a decomposition computed by gsl_linalg_complex_bidiag_band_reduce()
to the M-by-K matrix B

Inputs: A    - matrix from gsl_linalg_complex_bidiag_band_reduce(), M-by-N
        TU   - block reflector factors of U, nb-by-N
        B    - M-by-K matrix replaced by U^H B on output
        work - workspace, nb-by-K

Return: success/error

Notes:
1) U^H = ... Q_2^H Q_1^H is applied one panel at a time with Level 3 BLAS
*/

int
gsl_linalg_complex_bidiag_band_UHmat (const gsl_matrix_complex * A, const gsl_matrix_complex * TU,
                                      gsl_matrix_complex * B, gsl_matrix_complex * work)
{
  const size_t M = A->size1;
  const size_t N = A->size2;
  const size_t K = B->size2;
  int status = bband_check(A, TU, TU);

  if (status)
    {
      return status;
    }
  else if (B->size1 != M)
    {
      GSL_ERROR ("B matrix must have M rows", GSL_EBADLEN);
    }
  else if (work->size1 != TU->size1 || work->size2 != K)
    {
      GSL_ERROR ("workspace must be nb-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = TU->size1;
      size_t j;

      for (j = 0; j < N; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - j);
          gsl_matrix_complex_const_view Aj = gsl_matrix_complex_const_submatrix(A, j, j, M - j, b);
          gsl_matrix_complex_const_view TUj = gsl_matrix_complex_const_submatrix(TU, 0, j, b, b);
          gsl_matrix_complex_view Bj = gsl_matrix_complex_submatrix(B, j, 0, M - j, K);
          gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(work, 0, 0, b, K);

          status = gsl_linalg_complex_QR_QHmat_r(&Aj.matrix, &TUj.matrix, &Bj.matrix, &W.matrix);
          if (status)
            return status;
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_bidiag_band_VHmat()
  Apply V^H of a decomposition computed by gsl_linalg_complex_bidiag_band_reduce()
to the N-by-K matrix C

Inputs: A    - matrix from gsl_linalg_complex_bidiag_band_reduce(), M-by-N
        TV   - block reflector factors of V, nb-by-N
        C    - N-by-K matrix replaced by V^H C on output
        work - workspace, nb-by-K

Return: success/error

Notes:
1) V^H = ... P_2 P_1 is applied one panel at a time with Level 3 BLAS
*/

int
gsl_linalg_complex_bidiag_band_VHmat (const gsl_matrix_complex * A, const gsl_matrix_complex * TV,
                                      gsl_matrix_complex * C, gsl_matrix_complex * work)
{
  const size_t N = A->size2;
  const size_t K = C->size2;
  int status = bband_check(A, TV, TV);

  if (status)
    {
      return status;
    }
  else if (C->size1 != N)
    {
      GSL_ERROR ("C matrix must have N rows", GSL_EBADLEN);
    }
  else if (work->size1 != TV->size1 || work->size2 != K)
    {
      GSL_ERROR ("workspace must be nb-by-K", GSL_EBADLEN);
    }
  else
    {
      const size_t nb = TV->size1;
      size_t j;

      for (j = 0; j < N; j += nb)
        {
          const size_t b = GSL_MIN (nb, N - j);
          const size_t nc = N - j - b;

          if (nc > 0)
            {
              const size_t bl = GSL_MIN (b, nc);
              gsl_matrix_complex_const_view Lj = gsl_matrix_complex_const_submatrix(A, j, j + b, bl, nc);
              gsl_matrix_complex_const_view TVj = gsl_matrix_complex_const_submatrix(TV, 0, j, bl, bl);
              gsl_matrix_complex_view Cj = gsl_matrix_complex_submatrix(C, j + b, 0, nc, K);
              gsl_matrix_complex_view W = gsl_matrix_complex_submatrix(work, 0, 0, bl, K);

              status = gsl_linalg_complex_LQ_Qmat_r(&Lj.matrix, &TVj.matrix, &Cj.matrix, &W.matrix);
              if (status)
                return status;
            }
        }

      return GSL_SUCCESS;
    }
}

/*
gsl_linalg_complex_bidiag_band_decomp()
  Reduce a band matrix to real upper bidiagonal form, A = Q B P^H

Inputs: M         - number of rows of A, M >= N
        lb        - number of subdiagonals of A
        ub        - number of superdiagonals of A
        AB        - A in packed band format, N-by-(lb+ub+1):
                    AB(j, ub + i - j) = A(i,j) for max(0,j-ub) <= i <= min(M-1,j+lb)
        diag      - (output) diagonal of B, length N
        superdiag - (output) superdiagonal of B, length N-1
        QTB       - M-by-K matrix replaced by Q^H QTB on output, or NULL
        PTC       - N-by-K matrix replaced by P^H PTC on output, or NULL
        work      - workspace, N-by-(2*lb+ub+3)

Return: success/error

Notes:
1) The subdiagonals are first eliminated column by column with rotations
of adjacent rows, which gives an upper triangular band matrix with lb + ub
superdiagonals (the QR decomposition of a band matrix).

2) The superdiagonals k = lb+ub, ..., 2 are then eliminated one at a time,
from the outermost one (Rutishauser; Schwarz). The element (i,i+k) is
annihilated by a rotation of the columns i+k-1 and i+k, which creates a
nonzero element below the diagonal; this is removed by a rotation of two
rows, which creates a nonzero element on superdiagonal k+1 further down
(the bulge), and so on, k rows and columns at a time, until the bulge
leaves the matrix. The cost is O(N^2 (lb + ub)).

3) The rotations of rows are applied to QTB and those of columns to PTC,
so that Q and P need not be stored; with the identity matrix on input,
QTB = Q^H and PTC = P^H on output.

4) The rotations have a real cosine and a complex sine. The bidiagonal
matrix they give is complex; its elements are made real and non-negative
by multiplying its rows and columns by phase factors, which are applied to
QTB and PTC as well.
*/

int
gsl_linalg_complex_bidiag_band_decomp (const size_t M, const size_t lb, const size_t ub,
                                       const gsl_matrix_complex * AB, gsl_vector * diag,
                                       gsl_vector * superdiag, gsl_matrix_complex * QTB,
                                       gsl_matrix_complex * PTC, gsl_matrix_complex * work)
{
  const size_t N = AB->size1;

  if (N == 0)
    {
      GSL_ERROR ("matrix must have N > 0", GSL_EBADLEN);
    }
  else if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (lb >= M)
    {
      GSL_ERROR ("lower bandwidth must be less than M", GSL_EDOM);
    }
  else if (ub >= N)
    {
      GSL_ERROR ("upper bandwidth must be less than N", GSL_EDOM);
    }
  else if (AB->size2 != lb + ub + 1)
    {
      GSL_ERROR ("AB must be N-by-(lb+ub+1)", GSL_EBADLEN);
    }
  else if (diag->size != N)
    {
      GSL_ERROR ("diag must have length N", GSL_EBADLEN);
    }
  else if (superdiag->size + 1 != N)
    {
      GSL_ERROR ("superdiag must have length N-1", GSL_EBADLEN);
    }
  else if (QTB != NULL && QTB->size1 != M)
    {
      GSL_ERROR ("QTB must have M rows", GSL_EBADLEN);
    }
  else if (PTC != NULL && PTC->size1 != N)
    {
      GSL_ERROR ("PTC must have N rows", GSL_EBADLEN);
    }
  else if (work->size1 != N || work->size2 != 2 * lb + ub + 3)
    {
      GSL_ERROR ("workspace must be N-by-(2*lb+ub+3)", GSL_EBADLEN);
    }
  else
    {
      /*
       * working band matrix with lb+1 subdiagonals and qw = lb+ub+1
       * superdiagonals: element (i,j) is work(j, qw + i - j)
       */
      const size_t qw = lb + ub + 1;
      const size_t kmax = GSL_MIN (N - 1, lb + ub);
      size_t i, j, k, c;
      double cs;
      gsl_complex sn;

      gsl_matrix_complex_set_zero(work);

      for (j = 0; j < N; ++j)
        {
          const size_t i0 = (j > ub) ? j - ub : 0;
          const size_t i1 = GSL_MIN (M - 1, j + lb);

          for (i = i0; i <= i1; ++i)
            *bband_ptr(work, qw, i, j) = gsl_matrix_complex_get(AB, j, ub + i - j);
        }

      /* eliminate the subdiagonals */
      for (j = 0; j < N && lb > 0; ++j)
        {
          const size_t c1 = GSL_MIN (N - 1, j + lb + ub);

          for (i = GSL_MIN (M - 1, j + lb); i > j; --i)
            {
              gsl_complex * x = bband_ptr(work, qw, i - 1, j);
              gsl_complex * y = bband_ptr(work, qw, i, j);

              if (GSL_REAL(*y) == 0.0 && GSL_IMAG(*y) == 0.0)
                continue;

              bband_rowgen(*x, *y, &cs, &sn);

              for (c = j; c <= c1; ++c)
                bband_rot(cs, sn, bband_ptr(work, qw, i - 1, c), bband_ptr(work, qw, i, c));

              *y = GSL_COMPLEX_ZERO;
              bband_rot_rows(QTB, i - 1, i, cs, sn);
            }
        }

      /* eliminate the superdiagonals k = kmax, ..., 2 */
      for (k = kmax; k >= 2; --k)
        {
          for (i = 0; i + k < N; ++i)
            {
              size_t r1 = i;          /* row of the element to annihilate */
              size_t c2 = i + k;      /* its column */

              {
                const gsl_complex z = *bband_ptr(work, qw, r1, c2);

                if (GSL_REAL(z) == 0.0 && GSL_IMAG(z) == 0.0)
                  continue;
              }

              for (;;)
                {
                  const size_t c1 = c2 - 1;
                  size_t r;

                  /* rotate columns c1, c2 to annihilate (r1,c2); fills (c2,c1) */
                  bband_colgen(*bband_ptr(work, qw, r1, c1), *bband_ptr(work, qw, r1, c2), &cs, &sn);

                  for (r = r1; r <= c2; ++r)
                    bband_colrot(cs, sn, bband_ptr(work, qw, r, c1), bband_ptr(work, qw, r, c2));

                  *bband_ptr(work, qw, r1, c2) = GSL_COMPLEX_ZERO;
                  bband_rot_rows(PTC, c1, c2, cs, sn);

                  /* rotate rows c1, c2 to annihilate (c2,c1); fills (c1,c2+k) */
                  {
                    const size_t cend = GSL_MIN (N - 1, c2 + k);

                    bband_rowgen(*bband_ptr(work, qw, c1, c1), *bband_ptr(work, qw, c2, c1), &cs, &sn);

                    for (c = c1; c <= cend; ++c)
                      bband_rot(cs, sn, bband_ptr(work, qw, c1, c), bband_ptr(work, qw, c2, c));

                    *bband_ptr(work, qw, c2, c1) = GSL_COMPLEX_ZERO;
                    bband_rot_rows(QTB, c1, c2, cs, sn);
                  }

                  /* the bulge (c1,c2+k), if it is inside the matrix */
                  if (c2 + k > N - 1)
                    break;

                  r1 = c1;
                  c2 = c2 + k;
                }
            }
        }

      /* make the bidiagonal matrix real: phase factors of the rows and columns */
      for (i = 0; i < N; ++i)
        {
          gsl_complex * d = bband_ptr(work, qw, i, i);
          double a = gsl_complex_abs(*d);

          if (a > 0.0)
            {
              /* row i := conj(phase(d)) * row i */
              const gsl_complex ph = gsl_complex_conjugate(gsl_complex_div_real(*d, a));

              if (i + 1 < N)
                {
                  gsl_complex * e = bband_ptr(work, qw, i, i + 1);
                  *e = gsl_complex_mul(*e, ph);
                }

              if (QTB != NULL)
                {
                  gsl_vector_complex_view row = gsl_matrix_complex_row(QTB, i);
                  gsl_vector_complex_scale(&row.vector, ph);
                }
            }

          gsl_vector_set(diag, i, a);

          if (i + 1 < N)
            {
              gsl_complex * e = bband_ptr(work, qw, i, i + 1);

              a = gsl_complex_abs(*e);

              if (a > 0.0)
                {
                  /* column i+1 := conj(phase(e)) * column i+1 */
                  const gsl_complex ph = gsl_complex_div_real(*e, a);
                  gsl_complex * d1 = bband_ptr(work, qw, i + 1, i + 1);

                  *d1 = gsl_complex_mul(*d1, gsl_complex_conjugate(ph));

                  if (PTC != NULL)
                    {
                      gsl_vector_complex_view row = gsl_matrix_complex_row(PTC, i + 1);
                      gsl_vector_complex_scale(&row.vector, ph);
                    }
                }

              gsl_vector_set(superdiag, i, a);
            }
        }

      return GSL_SUCCESS;
    }
}

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/* check the dimensions of a decomposition (A, TU, TV) */
static int
bband_check (const gsl_matrix_complex * A, const gsl_matrix_complex * TU, const gsl_matrix_complex * TV)
{
  const size_t M = A->size1;
  const size_t N = A->size2;

  if (M < N)
    {
      GSL_ERROR ("M must be >= N", GSL_EBADLEN);
    }
  else if (N == 0)
    {
      GSL_ERROR ("N must be positive", GSL_EBADLEN);
    }
  else if (TU->size1 == 0 || TU->size1 > N || TU->size2 != N)
    {
      GSL_ERROR ("TU matrix must be nb-by-N with 1 <= nb <= N", GSL_EBADLEN);
    }
  else if (TV->size1 != TU->size1 || TV->size2 != N)
    {
      GSL_ERROR ("TV matrix must be nb-by-N", GSL_EBADLEN);
    }

  return GSL_SUCCESS;
}

/* element (i,j) of the working band matrix of gsl_linalg_complex_bidiag_band_decomp() */
static gsl_complex *
bband_ptr (gsl_matrix_complex * W, const size_t qw, const size_t i, const size_t j)
{
  return gsl_matrix_complex_ptr(W, j, qw + i - j);
}

/*
rotation (c,s), c real, which annihilates y:

  [ c s ; -conj(s) c ] [ x ; y ] = [ r ; 0 ]
*/
static void
bband_rowgen (const gsl_complex x, const gsl_complex y, double * c, gsl_complex * s)
{
  const double ax = gsl_complex_abs(x);
  const double ay = gsl_complex_abs(y);
  const double r = gsl_hypot(ax, ay);

  if (r == 0.0)
    {
      *c = 1.0;
      *s = GSL_COMPLEX_ZERO;
    }
  else if (ax == 0.0)
    {
      *c = 0.0;
      *s = gsl_complex_div_real(gsl_complex_conjugate(y), ay);
    }
  else
    {
      /* s = (x / |x|) conj(y) / r */
      *c = ax / r;
      *s = gsl_complex_div_real(gsl_complex_mul(x, gsl_complex_conjugate(y)), ax * r);
    }
}

/*
rotation (c,s) of two columns which annihilates the element b of the second
one with the element a of the first (bband_colrot()): -s a + c b = 0
*/
static void
bband_colgen (const gsl_complex a, const gsl_complex b, double * c, gsl_complex * s)
{
  const double aa = gsl_complex_abs(a);
  const double ab = gsl_complex_abs(b);
  const double r = gsl_hypot(aa, ab);

  if (r == 0.0)
    {
      *c = 1.0;
      *s = GSL_COMPLEX_ZERO;
    }
  else if (aa == 0.0)
    {
      *c = 0.0;
      *s = gsl_complex_div_real(b, ab);
    }
  else
    {
      /* s = b conj(a) / (|a| r) */
      *c = aa / r;
      *s = gsl_complex_div_real(gsl_complex_mul(b, gsl_complex_conjugate(a)), aa * r);
    }
}

/* [ x ; y ] := [ c s ; -conj(s) c ] [ x ; y ] */
static void
bband_rot (const double c, const gsl_complex s, gsl_complex * x, gsl_complex * y)
{
  const double sr = GSL_REAL(s), si = GSL_IMAG(s);
  const double xr = GSL_REAL(*x), xi = GSL_IMAG(*x);
  const double yr = GSL_REAL(*y), yi = GSL_IMAG(*y);

  /* x := c x + s y */
  GSL_SET_COMPLEX(x, c * xr + (sr * yr - si * yi), c * xi + (sr * yi + si * yr));

  /* y := c y - conj(s) x */
  GSL_SET_COMPLEX(y, c * yr - (sr * xr + si * xi), c * yi - (sr * xi - si * xr));
}

/* [ x y ] := [ x y ] [ c -s ; conj(s) c ], x and y elements of two columns */
static void
bband_colrot (const double c, const gsl_complex s, gsl_complex * x, gsl_complex * y)
{
  const double sr = GSL_REAL(s), si = GSL_IMAG(s);
  const double xr = GSL_REAL(*x), xi = GSL_IMAG(*x);
  const double yr = GSL_REAL(*y), yi = GSL_IMAG(*y);

  /* x := c x + conj(s) y */
  GSL_SET_COMPLEX(x, c * xr + (sr * yr + si * yi), c * xi + (sr * yi - si * yr));

  /* y := c y - s x */
  GSL_SET_COMPLEX(y, c * yr - (sr * xr - si * xi), c * yi - (sr * xi + si * xr));
}

/* rows p and q of B := [ c s ; -conj(s) c ] [ row p ; row q ] (B may be NULL) */
static void
bband_rot_rows (gsl_matrix_complex * B, const size_t p, const size_t q, const double c,
                const gsl_complex s)
{
  if (B != NULL && B->size2 > 0)
    {
      const size_t K = B->size2;
      const double sr = GSL_REAL(s), si = GSL_IMAG(s);
      double * x = (double *) gsl_matrix_complex_ptr(B, p, 0);
      double * y = (double *) gsl_matrix_complex_ptr(B, q, 0);
      size_t j;

      /* the rows are contiguous: the loop of bband_rot() over both of them */
      for (j = 0; j < 2 * K; j += 2)
        {
          const double xr = x[j], xi = x[j + 1];
          const double yr = y[j], yi = y[j + 1];

          x[j] = c * xr + (sr * yr - si * yi);
          x[j + 1] = c * xi + (sr * yi + si * yr);
          y[j] = c * yr - (sr * xr + si * xi);
          y[j + 1] = c * yi - (sr * xi - si * xr);
        }
    }
}
