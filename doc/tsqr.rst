.. index::
   single: TSQR
   single: least squares, large systems
   single: QR decomposition, sequential (TSQR)

.. _chap_tsqr:

***************************
Sequential QR Accumulation
***************************

This chapter describes routines for accumulating the :math:`QR`
decomposition of a least squares system one block of rows at a time, with
the sequential TSQR algorithm (Demmel et al., 2008). Only a small triangular
factor is stored, of size independent of the number of rows, so systems far
too large to fit in memory can be processed. Factors accumulated separately,
for example from different parts of the data or in different threads of the
caller, can be merged. The accumulated factor gives the least squares
solution directly, and is the input of the regularization routines of
:ref:`chap_regls`.

The functions described in this chapter are declared in the header file
:file:`gsl_tsqr.h`.

Overview
========

For a system with :math:`N` parameters and :math:`k` right hand sides,
the rows :math:`[ A \; B ]` (:math:`A` with :math:`N` columns, :math:`B`
with :math:`k`) are folded into the :math:`(N+k)`-by-:math:`(N+k)` upper
triangular factor

.. only:: not texinfo

   .. math:: \tilde{R} = \begin{pmatrix} R & Q^T B \\ 0 & R_r \end{pmatrix}

.. only:: texinfo

   ::

      R~ = [ R   Q^T B ]  N
           [ 0    R_r  ]  k

of all the rows so far. :math:`R` is the triangular factor of :math:`A`,
:math:`Q^T B` the first :math:`N` rows of :math:`Q^T B`, and :math:`R_r`
the triangular factor of the residual matrix :math:`B - A X` of the least
squares solution :math:`X`: the norm of column :math:`j` of :math:`R_r` is
the residual norm of right hand side :math:`j`. Each block is folded in with
the blocked triangle-on-top-of-rectangle factorization
:func:`gsl_linalg_QR_UR_decomp`, and blocks may have any number of rows,
also fewer than :math:`N+k`.

The workspace
=============

.. type:: gsl_tsqr_workspace

   This workspace holds the accumulated factor and the number of rows.

.. function:: gsl_tsqr_workspace * gsl_tsqr_alloc (const size_t N, const size_t k)

   This function allocates a workspace for :math:`N \ge 1` parameters and
   :math:`k \ge 0` right hand sides. Its size is :math:`O((N+k)^2)`.

.. function:: void gsl_tsqr_free (gsl_tsqr_workspace * w)

   This function frees the memory associated with the workspace :data:`w`.

.. function:: int gsl_tsqr_reset (gsl_tsqr_workspace * w)

   This function resets the workspace :data:`w` to contain no rows.

Accumulating rows
=================

.. function:: int gsl_tsqr_accumulate (gsl_matrix * AB, gsl_tsqr_workspace * w)

   This function folds the :math:`n` rows of the :math:`n`-by-:math:`(N+k)`
   matrix :data:`AB` (the rows :math:`[ A \; B ]`) into the factor. The
   matrix :data:`AB` is overwritten. Row weights are applied by multiplying
   each row by the square root of its weight before it is added. While
   fewer than :math:`N+k` rows have been accumulated, the factor is kept
   exactly zero below its number of rows (the rows are folded in two
   steps, the second a plain QR decomposition of the new rows), so that a
   system with fewer data than parameters has an exactly rank deficient
   factor.

.. function:: int gsl_tsqr_merge (gsl_tsqr_workspace * w1, gsl_tsqr_workspace * w2)

   This function folds the factor of :data:`w2` into :data:`w1`, which then
   holds the factor of the rows added to either workspace; :data:`w2` is
   reset. The workspaces must have the same :math:`N` and :math:`k`, and
   must be different. This function performs no threading itself; it allows
   a caller to accumulate in several workspaces, e.g. in parallel threads,
   and to combine them.

.. function:: int gsl_tsqr_set (const gsl_matrix * R, const size_t nrows, gsl_tsqr_workspace * w)

   This function sets the factor of :data:`w` to the upper triangle of the
   :math:`(N+k)`-by-:math:`(N+k)` matrix :data:`R`, accumulated from
   :data:`nrows` rows, for example a factor saved earlier. The strict lower
   triangle of :data:`R` is not referenced. If :data:`nrows` is less than
   :math:`N+k`, rows :data:`nrows` to :math:`N+k-1` are taken as zero.

Results
=======

.. function:: const gsl_matrix * gsl_tsqr_matrix_ptr (const gsl_tsqr_workspace * w)

   This function returns a pointer to the :math:`(N+k)`-by-:math:`(N+k)`
   factor :math:`\tilde{R}`, which is zero below the diagonal.

.. function:: size_t gsl_tsqr_nrows (const gsl_tsqr_workspace * w)

   This function returns the number of rows accumulated.

.. function:: double gsl_tsqr_rnorm (const size_t i, const gsl_tsqr_workspace * w)

   This function returns the residual norm :math:`\| B_i - A x \|` of the least
   squares solution for right hand side :math:`i < k`.

.. function:: int gsl_tsqr_solve (const size_t i, gsl_vector * x, double * rnorm, const gsl_tsqr_workspace * w)

   This function computes the least squares solution :data:`x` of
   :math:`A x = B_i` for right hand side :math:`i < k`, by solving
   :math:`R x = (Q^T B)_i`, and its residual norm :data:`rnorm`. It returns
   :macro:`GSL_ESING` if fewer than :math:`N` rows were accumulated or
   :math:`R` has a zero diagonal element. An ill-conditioned :math:`R` is
   not an error, but the solution loses about :math:`\log_{10}` of the
   condition number in significant digits relative to the data (up to twice
   as many for a large residual, as for any least squares solution): compare
   :func:`gsl_tsqr_rcond` with the relative accuracy of the data. For
   ill-conditioned or underdetermined systems, use the regularized solutions
   of :ref:`chap_regls`.

.. function:: int gsl_tsqr_rcond (double * rcond, gsl_tsqr_workspace * w)

   This function computes an estimate of the reciprocal condition number
   :math:`1 / (\|R\|_1 \|R^{-1}\|_1)` of :math:`R`, stored in :data:`rcond`
   (see :func:`gsl_linalg_tri_rcond`). It is of the same order of magnitude
   as the reciprocal condition number of :math:`A` in the 2-norm. It is 0 if
   fewer than :math:`N` rows were accumulated or :math:`R` is singular.

Complex systems
===============

The functions above have complex counterparts for systems with complex
:math:`A` and :math:`B`, with the same arguments and behaviour. The factor is
complex upper triangular, with :math:`Q^H B` in place of :math:`Q^T B`, and
blocks are folded in with :func:`gsl_linalg_complex_QR_UR_decomp`.

.. type:: gsl_tsqr_complex_workspace

   This workspace holds the accumulated complex factor and the number of rows.

.. function:: gsl_tsqr_complex_workspace * gsl_tsqr_complex_alloc (const size_t N, const size_t k)
              void gsl_tsqr_complex_free (gsl_tsqr_complex_workspace * w)
              int gsl_tsqr_complex_reset (gsl_tsqr_complex_workspace * w)

   These functions allocate, free and reset a complex workspace, as
   :func:`gsl_tsqr_alloc`, :func:`gsl_tsqr_free` and :func:`gsl_tsqr_reset`.

.. function:: int gsl_tsqr_complex_accumulate (gsl_matrix_complex * AB, gsl_tsqr_complex_workspace * w)
              int gsl_tsqr_complex_merge (gsl_tsqr_complex_workspace * w1, gsl_tsqr_complex_workspace * w2)
              int gsl_tsqr_complex_set (const gsl_matrix_complex * R, const size_t nrows, gsl_tsqr_complex_workspace * w)

   These functions fold the rows of :data:`AB` into the factor, merge two
   workspaces, and set the factor, as :func:`gsl_tsqr_accumulate`,
   :func:`gsl_tsqr_merge` and :func:`gsl_tsqr_set`.

.. function:: const gsl_matrix_complex * gsl_tsqr_complex_matrix_ptr (const gsl_tsqr_complex_workspace * w)
              size_t gsl_tsqr_complex_nrows (const gsl_tsqr_complex_workspace * w)
              double gsl_tsqr_complex_rnorm (const size_t i, const gsl_tsqr_complex_workspace * w)
              int gsl_tsqr_complex_solve (const size_t i, gsl_vector_complex * x, double * rnorm, const gsl_tsqr_complex_workspace * w)
              int gsl_tsqr_complex_rcond (double * rcond, gsl_tsqr_complex_workspace * w)

   These functions return the factor, the number of rows and the residual
   norm, and compute the least squares solution, as
   :func:`gsl_tsqr_matrix_ptr`, :func:`gsl_tsqr_nrows`,
   :func:`gsl_tsqr_rnorm` and :func:`gsl_tsqr_solve`.

Examples
========

The following program fits a Chebyshev series of degree 15,

.. math:: f(t) = \sum_{j=0}^{15} c_j T_j(t), \quad c_j = {1 \over 1 + j^2}

to :math:`n = 10^6` samples :math:`y_i = f(t_i) + e_i` at random points
:math:`t_i` of :math:`[-1,1]`, with noise of standard deviation
:math:`\sigma = 0.1`. The samples are generated and folded into the factor
in blocks of 1000 rows, so the :math:`n`-by-16 matrix is never stored. The
first half of the data is accumulated in one workspace and the second half
in another, as two threads would do, and the factors are combined with
:func:`gsl_tsqr_merge`.

The factor is then passed to :func:`gsl_regls_set_tsqr` to check whether the
fit needs regularization. It does not: the minimum of the GCV function lies
at the smallest :math:`\lambda` of the grid returned by
:func:`gsl_regls_lambda_grid` (the smallest singular value, signalled by
:data:`edge` = -1), and the residual norm of the least squares solution
already exceeds the noise level :math:`\sigma \sqrt{n}`, so the
discrepancy principle gives :math:`\lambda = 0`. The program is given below.

.. include:: examples/tsqr.c
   :code:

Its output is

.. include:: examples/tsqr.txt
   :code:

The system is well conditioned, and the residual norm estimates
:math:`\sigma` to 4 digits. The largest coefficient error is about three
times the standard error :math:`\sigma \sqrt{2/n} \approx 1.4 \times
10^{-4}` of the coefficients, as expected for the largest of 16 errors.

References
==========

* J. Demmel, L. Grigori, M. F. Hoemmen and J. Langou, Communication-optimal
  parallel and sequential QR and LU factorizations, UCB/EECS-2008-89, 2008.
