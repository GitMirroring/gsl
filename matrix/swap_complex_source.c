/* matrix/swap_complex_source.c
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

int
FUNCTION (gsl_matrix, conjtrans_memcpy) (TYPE (gsl_matrix) * dest, 
                                         const TYPE (gsl_matrix) * src)
{
  const size_t src_size1 = src->size1;
  const size_t src_size2 = src->size2;
  const size_t dest_size1 = dest->size1;
  const size_t dest_size2 = dest->size2;
  size_t i;

  if (dest_size2 != src_size1 || dest_size1 != src_size2)
    {
      GSL_ERROR ("dimensions of dest matrix must be transpose of src matrix", 
                 GSL_EBADLEN);
    }

  for (i = 0; i < dest_size1; i++)
    {
      size_t j;

      for (j = 0 ; j < dest_size2; j++) 
        {
          size_t e1 = (i *  dest->tda + j) * 2;
          size_t e2 = (j *  src->tda + i) * 2;

          dest->data[e1] = src->data[e2];
          dest->data[e1 + 1] = -src->data[e2 + 1];
        }
    }

  return GSL_SUCCESS;
}

/*
conjtrans_tricpy()
  Copy the conjugate transpose of a triangle of src into dest:
dest(j,i) = conj(src(i,j)) for (i,j) in the lower (Uplo_src = CblasLower)
or upper (CblasUpper) triangle of the leading MIN(M,N)-by-MIN(M,N) block
of src; the diagonal is copied only for Diag = CblasNonUnit. The other
elements of dest are not changed. dest must be N-by-M for an M-by-N src.
*/

int
FUNCTION (gsl_matrix, conjtrans_tricpy) (CBLAS_UPLO_t Uplo_src,
                                         CBLAS_DIAG_t Diag,
                                         TYPE (gsl_matrix) * dest,
                                         const TYPE (gsl_matrix) * src)
{
  const size_t M = src->size1;
  const size_t N = src->size2;
  const size_t K = GSL_MIN (M, N);
  size_t i, j;

  if (M != dest->size2 || N != dest->size1)
    {
      GSL_ERROR ("dimensions of dest matrix must be transpose of src matrix", GSL_EBADLEN);
    }

  for (i = 0; i < K; i++)
    {
      const size_t j0 = (Uplo_src == CblasLower) ? 0 : i + 1;
      const size_t j1 = (Uplo_src == CblasLower) ? i : K;

      for (j = j0; j < j1; j++)
        {
          const size_t e1 = (j * dest->tda + i) * 2;
          const size_t e2 = (i * src->tda + j) * 2;

          dest->data[e1] = src->data[e2];
          dest->data[e1 + 1] = -src->data[e2 + 1];
        }

      if (Diag == CblasNonUnit)
        {
          const size_t e1 = (i * dest->tda + i) * 2;
          const size_t e2 = (i * src->tda + i) * 2;

          dest->data[e1] = src->data[e2];
          dest->data[e1 + 1] = -src->data[e2 + 1];
        }
    }

  return GSL_SUCCESS;
}
