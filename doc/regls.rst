.. index::
   single: regularized least squares
   single: Tikhonov regularization
   single: L-curve
   single: generalized cross validation
   single: marginal likelihood

.. _chap_regls:

*************************
Regularized Least Squares
*************************

This chapter describes routines for the regularized linear least squares
problem

.. only:: not texinfo

   .. math:: \min_x \| y - X x \|^2 + \lambda^2 \| L (x - x_0) \|^2

.. only:: texinfo

   ::

      min_x || y - X x ||^2 + lambda^2 || L (x - x0) ||^2

with a regularization matrix :math:`L` (the identity, a diagonal matrix, or
a general :math:`P`-by-:math:`N` matrix of any :math:`P` and any rank), an
optional prior mean
:math:`x_0`, and the choice of the regularization parameter :math:`\lambda`
by the L-curve, generalized cross validation (GCV), the marginal
likelihood or the discrepancy principle. The system may be given as dense data, or as the triangular
factor accumulated with the routines of the previous chapter, so the same
routines serve small and very large problems; the number of data may also
be smaller than the number of parameters.

The functions described in this chapter are declared in the header file
:file:`gsl_regls.h`.

Overview
========

All routines work on a reduced form of the :math:`M` data rows. A QR
factorization of the data matrix,

.. only:: not texinfo

   .. math:: X = Q \left( \begin{array}{c} R \\ 0 \end{array} \right), \qquad Q^T y = \left( \begin{array}{c} z \\ z_2 \end{array} \right)

.. only:: texinfo

   ::

      X = Q [ R ]      Q^T y = [ z  ]
            [ 0 ]              [ z2 ]

defines the :math:`N`-by-:math:`N` upper triangular matrix :math:`R`, the
vector :math:`z` of length :math:`N`, and the scalar

.. only:: not texinfo

   .. math:: \rho = \| z_2 \|

.. only:: texinfo

   ::

      rho = || z2 ||

which is the norm of the part of :math:`y` orthogonal to the columns of
:math:`X`: the part of the residual which no choice of :math:`x` can
reduce (the residual norm of the unregularized least squares solution, if
:math:`R` is nonsingular). Then

.. only:: not texinfo

   .. math:: \| y - X x \|^2 = \| z - R x \|^2 + \rho^2

.. only:: texinfo

   ::

      || y - X x ||^2 = || z - R x ||^2 + rho^2

for all :math:`x`, so the reduced system :math:`(R, z, \rho, M)` carries
everything the routines of this chapter need from the data. If
:math:`M < N`, the last :math:`N - M` rows of :math:`R` and elements of
:math:`z` are zero, and :math:`\rho = 0`. The reduced system is computed
by :func:`gsl_regls_set_dense`, taken from a :type:`gsl_tsqr_workspace` by
:func:`gsl_regls_set_tsqr`, or given directly with
:func:`gsl_regls_set_reduced`.

The matrix :math:`L`
can be chosen, and changed, after the data have been accumulated; only its
:math:`N`-by-:math:`N` triangular factor is stored, so it may have any
number of rows.

A solution for a given :math:`\lambda` is computed from the triangular
factor of the matrix

.. only:: not texinfo

   .. math:: \left( \begin{array}{c} R \\ \lambda L \end{array} \right)

.. only:: texinfo

   ::

      [ R        ]
      [ lambda L ]

by a blocked QR factorization, which also gives the covariance matrix of
the solution. No singular value decomposition is needed, and the normal
equations are not formed.

To choose :math:`\lambda`, the problem is transformed to Tikhonov standard
form (Elden) for the current :math:`L`, and the singular values of the
standard form matrix are computed, once for each :math:`L` and right hand
side. Every point of the curves below then costs :math:`O(N)` work. The
singular vectors are not computed (see :func:`gsl_linalg_SV_values`), which
makes this step much faster than a full singular value decomposition; they
are computed only for the truncated SVD solution and for systems which are
numerically singular. Singular values below :math:`N \epsilon s_{max}` are
taken as zero.

The solution and its covariance do not involve the inverse of :math:`L`,
and are computed stably for any :math:`L`. The standard form does: the
values of the curves, the degrees of freedom and the truncated SVD solution
have a relative accuracy of about :math:`\kappa(L) \epsilon`, where
:math:`\kappa(L)` is the condition number of :math:`L` (of its part outside
the null space). This is of no concern for the usual regularization
matrices, such as scaled identities and finite difference operators, but
the curves of a matrix with :math:`\kappa(L)` of :math:`10^{10}` or more
are accurate to a few digits only. A matrix with
:math:`\kappa(L) > 1 / (N \epsilon)` is treated as rank deficient: its
smallest singular directions are added to the null space.

If :math:`L` has a null space (for example a matrix of :math:`P < N` rows,
or a finite difference matrix), the components of :math:`x` in it are not
regularized: the data must determine them. If they do not, there is no
unique solution for any :math:`\lambda`, and the routines return
:macro:`GSL_ESING`.

Setting up the problem
======================

.. type:: gsl_regls_workspace

   This workspace holds the reduced system, the regularization matrix and the
   singular values of the standard form.

.. function:: gsl_regls_workspace * gsl_regls_alloc (const size_t N)

   This function allocates a workspace for :math:`N` parameters. The
   regularization matrix is initially the identity, with no prior mean. The
   workspace holds about :math:`2 N^2` numbers; the storage for a general
   regularization matrix (:math:`3 N^2`) and for the singular vectors
   (:math:`N^2`) is allocated when it is first needed.

.. function:: void gsl_regls_free (gsl_regls_workspace * w)

   This function frees the memory associated with the workspace :data:`w`.

.. function:: int gsl_regls_set_dense (const gsl_matrix * X, const gsl_vector * y, const gsl_vector * weights, gsl_regls_workspace * w)

   This function sets the system from the :math:`M`-by-:math:`N` matrix
   :data:`X` and the right hand side :data:`y`, with optional row weights
   :math:`w_i \ge 0` (the residual is then :math:`\sum w_i r_i^2`), or
   :code:`NULL`. Any :math:`M` is allowed, also :math:`M < N`. The rows are
   reduced in blocks by a blocked QR factorization; :data:`X` and
   :data:`y` are not modified, and no :math:`M`-by-:math:`N` storage is used. Rows of zero weight are not counted in
   :math:`M`.

.. function:: int gsl_regls_set_tsqr (const gsl_tsqr_workspace * t, const size_t i, gsl_regls_workspace * w)

   This function sets the system from a :type:`gsl_tsqr_workspace` with
   :math:`N` parameters, with its right hand side :math:`i` as the active
   one. All the right hand sides of :data:`t` are stored.

.. function:: int gsl_regls_select_rhs (const size_t i, gsl_regls_workspace * w)
              size_t gsl_regls_nrhs (const gsl_regls_workspace * w)

   The function :func:`gsl_regls_select_rhs` changes the active right hand
   side of a system set by :func:`gsl_regls_set_tsqr` to :math:`i`, which
   must be less than the number of right hand sides returned by
   :func:`gsl_regls_nrhs`. The singular values of the standard form, and
   the coefficients needed for the curves below, are computed once for all
   the right hand sides, so that changing the active one costs only
   :math:`O(N)` work; a solution for the new right hand side needs its own
   triangular factorization. Systems set by :func:`gsl_regls_set_dense` or
   :func:`gsl_regls_set_reduced` have one right hand side.

.. function:: int gsl_regls_set_reduced (const gsl_matrix * R, const gsl_vector * z, const double rho, const size_t M, gsl_regls_workspace * w)

   This function sets the reduced system directly: the :math:`m`-by-:math:`N`
   matrix :data:`R`, the right hand side :data:`z` of length :math:`m`, the
   norm :data:`rho` :math:`\ge 0` of the part of the residual which does not
   depend on :math:`x` (:math:`\rho` of the Overview; 0 if :data:`R` and
   :data:`z` are the complete data), and the number of data rows :data:`M`. If :data:`R` is not upper triangular with
   :math:`m \le N`, it is first reduced to that form.

.. function:: int gsl_regls_set_L_identity (gsl_regls_workspace * w)
              int gsl_regls_set_L_diag (const gsl_vector * d, gsl_regls_workspace * w)
              int gsl_regls_set_L (const gsl_matrix * L, gsl_regls_workspace * w)

   These functions set the regularization matrix to the identity, to the
   diagonal matrix with diagonal :math:`d_i \ge 0`, or to the general
   :math:`P`-by-:math:`N` matrix :data:`L`. :data:`L` may have any number of
   rows :math:`P \ge 1` and any rank; it may have a null space (for example
   a finite difference matrix, or a diagonal with zero entries), linearly
   dependent rows and zero rows. A matrix which is zero is an error
   (:macro:`GSL_EINVAL`).

   A weighted sum of several penalties,
   :math:`\sum_j \alpha_j^2 \| L_j x \|^2` (for example a Sobolev norm,
   with :math:`L_j` the difference operators of several orders), is set by
   stacking the matrices :math:`\alpha_j L_j` into one matrix :data:`L`,
   since :math:`\| L x \|^2` is then the sum.

.. function:: int gsl_regls_L_deriv (const size_t k, gsl_matrix * L)

   This function stores in the :math:`(N-k)`-by-:math:`N` matrix :data:`L`
   the difference operator of order :data:`k` on a regular grid, which
   approximates the :math:`k`-th derivative (up to the factor :math:`h^k` of
   the grid spacing :math:`h`): row :math:`i` has the entries
   :math:`(-1)^{k-j} \binom{k}{j}` in columns :math:`i+j`,
   :math:`j = 0, \dots, k`, e.g. :math:`(-1, 1)` for :math:`k = 1` and
   :math:`(1, -2, 1)` for :math:`k = 2`; :math:`k = 0` gives the identity.
   Its null space is the polynomials of degree less than :math:`k`, which
   are not penalized. It is the same matrix as that of
   :func:`gsl_multifit_linear_Lk`.

.. function:: int gsl_regls_set_prior (const gsl_vector * x0, gsl_regls_workspace * w)

   This function sets the prior mean :data:`x0`, or no prior mean if
   :data:`x0` is :code:`NULL`.

Solutions
=========

.. function:: int gsl_regls_solve (const double lambda, gsl_vector * x, double * rnorm, double * snorm, gsl_regls_workspace * w)

   This function computes the regularized solution :data:`x` for
   :math:`\lambda \ge 0`, its residual norm :math:`\| y - X x \|` in
   :data:`rnorm` and solution norm :math:`\| L (x - x_0) \|` in :data:`snorm`.
   For :math:`\lambda = 0` it is the least squares solution which minimizes
   :math:`\| L (x - x_0) \|` among all least squares solutions (the minimum
   norm solution for :math:`L = I`). The function returns
   :macro:`GSL_ESING` if the data do not determine the null space of
   :math:`L`.

.. function:: int gsl_regls_tsvd (const double tol, gsl_vector * x, double * rnorm, double * snorm, size_t * rank, gsl_regls_workspace * w)

   This function computes the truncated SVD solution of the standard form
   problem, using the singular values :math:`s_i > tol \; s_{max}`; their
   number is returned in :data:`rank`.

.. function:: int gsl_regls_covar (const double lambda, gsl_matrix * C, gsl_regls_workspace * w)

   This function computes the :math:`N`-by-:math:`N` matrix
   :math:`C = (R^T R + \lambda^2 L^T L)^{-1}`, the covariance matrix of the
   solution for unit noise variance (the posterior covariance of the Gaussian
   model of the marginal likelihood), from the triangular factor used by
   :func:`gsl_regls_solve` (which is reused if :data:`lambda` is the same).
   It returns :macro:`GSL_ESING` if the matrix is numerically singular.

   This is the posterior covariance, which includes the uncertainty of the
   prior. The covariance of the regularized estimate over repeated noise
   (which ignores its bias) is :math:`R_m C`, with the resolution matrix
   :math:`R_m` of :func:`gsl_regls_resolution`.

.. function:: int gsl_regls_resolution (const double lambda, gsl_matrix * Rm, gsl_regls_workspace * w)

   This function computes the :math:`N`-by-:math:`N` model resolution
   matrix

   .. math:: R_m = (R^T R + \lambda^2 L^T L)^{-1} R^T R

   which maps the true parameters to the expected value of the regularized
   solution, :math:`E[x] = R_m x_{true} + (I - R_m) x_0`. :math:`R_m = I`
   is perfect resolution; row :math:`i` (the averaging kernel of parameter
   :math:`i`) shows which true parameters its estimate combines. Its trace
   is the effective number of parameters of :func:`gsl_regls_dof`, and
   :math:`R_m v = v` for :math:`v` in the null space of :math:`L`. It is
   computed from the triangular factor of :func:`gsl_regls_solve` by two
   triangular solves and a triangular product (reused if :data:`lambda` is
   the same), and returns :macro:`GSL_ESING` in the same cases as
   :func:`gsl_regls_covar`.

.. function:: int gsl_regls_dof (const double lambda, double * dof, gsl_regls_workspace * w)

   This function computes the effective number of parameters, the trace of
   the influence matrix, :math:`\sum_i f_i + (N - r)` with the filter
   factors :math:`f_i = s_i^2 / (s_i^2 + \lambda^2)` and :math:`r` the rank
   of :math:`L`.

Choosing the regularization parameter
=====================================

The curves below are evaluated for a vector of values of :math:`\lambda`
given by the caller, so that they can be plotted on any grid, and the
optimum of each is searched on a grid (increasing, of at least 3 points)
and refined between the neighbours of the best grid point. The argument
:data:`edge` of the search functions is set to 0 if the optimum lies inside
the grid, and to :math:`-1` or :math:`+1` if it is at its first or last
point: then the grid does not bracket the optimum, and the data may not
determine :math:`\lambda` at all.

.. function:: int gsl_regls_lambda_grid (gsl_vector * lambda, gsl_regls_workspace * w)

   This function fills :data:`lambda` with logarithmically spaced values from
   the smallest nonzero singular value of the standard form (at least
   :math:`16 \epsilon s_{max}`) to the largest, :math:`s_{max}`. If all the
   singular values are equal, the grid spans three decades below :math:`s_{max}`.

.. function:: int gsl_regls_lcurve (const gsl_vector * lambda, gsl_vector * rnorm, gsl_vector * snorm, gsl_regls_workspace * w)

   This function computes the residual norms and solution norms of the
   L-curve for each value of :data:`lambda`.

.. function:: int gsl_regls_lcurve_curvature (const gsl_vector * lambda, gsl_vector * kappa, gsl_regls_workspace * w)
              int gsl_regls_lcurve_corner (const gsl_vector * lambda, double * lambda_corner, int * edge, gsl_regls_workspace * w)

   These functions compute the curvature of the L-curve
   :math:`(\log \| y - X x \|, \log \| L (x - x_0) \|)`, positive at its
   corner, and the corner, the point of maximum curvature.

.. function:: int gsl_regls_gcv_curve (const gsl_vector * lambda, gsl_vector * G, gsl_regls_workspace * w)
              int gsl_regls_gcv_min (const gsl_vector * lambda, double * lambda_min, double * G_min, int * edge, gsl_regls_workspace * w)

   These functions compute the GCV function
   :math:`G(\lambda) = \| y - X x \|^2 / (M - \textrm{tr}(H))^2`, with
   :math:`\textrm{tr}(H)` the effective number of parameters, and its
   minimum. :math:`G` is :math:`+\infty` where
   :math:`\textrm{tr}(H) \ge M`, as for :math:`\lambda \to 0` when
   :math:`M \le N`.

.. enum:: gsl_regls_noise_type

   .. macro:: GSL_REGLS_NOISE_KNOWN

      The noise standard deviation :math:`\sigma` is given.

   .. macro:: GSL_REGLS_NOISE_PROFILE

      :math:`\sigma` is estimated: it is replaced by its maximum likelihood
      value (the likelihood is profiled).

.. function:: int gsl_regls_ml_curve (const gsl_regls_noise_type noise, const double sigma, const gsl_vector * lambda, gsl_vector * logml, gsl_regls_workspace * w)
              int gsl_regls_ml_max (const gsl_regls_noise_type noise, const double sigma, const gsl_vector * lambda, double * lambda_max, double * logml_max, int * edge, gsl_regls_workspace * w)

   These functions compute the log marginal likelihood
   :math:`\log p(y | \lambda)` of the Gaussian model

   .. only:: not texinfo

      .. math:: y = X x + e, \quad e \sim N(0, \sigma^2 I), \quad L (x - x_0) \sim N(0, \sigma^2 / \lambda^2 I)

   .. only:: texinfo

      ::

         y = X x + e,  e ~ N(0, sigma^2 I),  L (x - x0) ~ N(0, sigma^2 / lambda^2 I)

   and its maximum. If :math:`L` has a null space, its components have a
   flat prior and are integrated out (as in restricted maximum likelihood,
   REML), and the value is defined up to a constant independent of
   :math:`\lambda`. If the residuals contain correlated signal which the
   model does not describe, the estimated :math:`\sigma` is too small, and
   the marginal likelihood favours too little regularization; weights which
   are the inverse variances of the full error budget, with
   :macro:`GSL_REGLS_NOISE_KNOWN`, avoid this.

.. function:: int gsl_regls_discrep (const double delta, const double tau, double * lambda, gsl_regls_workspace * w)

   This function chooses :math:`\lambda` by the discrepancy principle
   (Morozov): the residual norm of the regularized solution is made equal to
   the expected norm of the noise,

   .. math:: || y - X x_\lambda || = \tau \delta

   where :data:`delta` is the norm of the noise in the (weighted) data,
   for example :math:`\delta = \sigma \sqrt{M}` for independent errors of
   standard deviation :math:`\sigma` (or :math:`\sigma \sqrt{M - N}`, to
   allow for the degrees of freedom of the fit; the choice is left to the
   caller), and :data:`tau` :math:`\ge 1` is a safety factor, typically 1 to
   1.1. The residual norm increases with :math:`\lambda`, so the solution is
   unique; it is found by a root search on the spectrum of the standard
   form, without a grid. If the residual norm without regularization is
   already at least :math:`\tau \delta`, :data:`lambda` is set to 0. If
   :math:`\tau \delta` is not smaller than the residual norm for
   :math:`\lambda \to \infty` (the fit by the null space of :math:`L`
   alone, or :math:`x = x_0`), no :math:`\lambda` satisfies the equation, and
   the function returns :macro:`GSL_EINVAL`. The method needs a good estimate
   of the noise level: an underestimate gives too little regularization.

Diagnostics
===========

.. function:: size_t gsl_regls_nparams (gsl_regls_workspace * w)

   This function returns the number of parameters of the standard form, the
   rank of :math:`L` (:math:`N` if :math:`L` has no null space), or 0 on
   error.

.. function:: int gsl_regls_svals (gsl_vector * s, gsl_regls_workspace * w)
              int gsl_regls_picard (gsl_vector * beta, gsl_regls_workspace * w)
              int gsl_regls_smax (double * smax, gsl_regls_workspace * w)

   These functions return the singular values :math:`s_i` of the standard
   form, the coefficients :math:`\beta_i = u_i^T y_s` of its right hand side
   (plotted together with :math:`s_i` and :math:`|\beta_i| / s_i`, the Picard
   plot shows where the data are dominated by noise), and the largest
   singular value. The vectors have length :func:`gsl_regls_nparams`.

Complex systems
===============

All the functions of this chapter have complex counterparts, for complex
:math:`X`, :math:`y`, :math:`L`, :math:`x_0` and solution :math:`x`, which
minimize :math:`\| y - X x \|^2 + \lambda^2 \| L (x - x_0) \|^2` with real
:math:`\lambda \ge 0`. They have the same arguments and behaviour, with the
following conventions:

* :math:`\lambda`, the weights of the rows, the diagonal :data:`d` of
  :func:`gsl_regls_complex_set_L_diag`, the norms, the degrees of freedom,
  the singular values and all the curves are real;
* :func:`gsl_regls_complex_picard` returns the magnitudes :math:`|\beta_i|`
  of the coefficients :math:`\beta_i = u_i^{\dagger} y_s`;
* :func:`gsl_regls_complex_covar` returns the Hermitian matrix
  :math:`(R^{\dagger} R + \lambda^2 L^{\dagger} L)^{-1}`;
* the marginal likelihood is that of circular complex Gaussian noise and
  prior, :math:`E |e_i|^2 = \sigma^2` (independent real and imaginary parts
  of variance :math:`\sigma^2/2`). It equals the marginal likelihood of the
  equivalent real problem of twice the size, with noise standard deviation
  :math:`\sigma / \sqrt{2}`.

The GCV function is :math:`G(\lambda) = \| y - X x \|^2 / (M - \mathrm{tr}(H))^2`,
with :math:`M` complex data rows.

.. type:: gsl_regls_complex_workspace

   This workspace holds a complex regularized least squares problem.

.. function:: gsl_regls_complex_workspace * gsl_regls_complex_alloc (const size_t N)
              void gsl_regls_complex_free (gsl_regls_complex_workspace * w)

   These functions allocate and free a workspace for :math:`N` complex parameters.

.. function:: int gsl_regls_complex_set_dense (const gsl_matrix_complex * X, const gsl_vector_complex * y, const gsl_vector * weights, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_set_tsqr (const gsl_tsqr_complex_workspace * t, const size_t i, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_select_rhs (const size_t i, gsl_regls_complex_workspace * w)
              size_t gsl_regls_complex_nrhs (const gsl_regls_complex_workspace * w)
              int gsl_regls_complex_set_reduced (const gsl_matrix_complex * R, const gsl_vector_complex * z, const double rho, const size_t M, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_set_L_identity (gsl_regls_complex_workspace * w)
              int gsl_regls_complex_set_L_diag (const gsl_vector * d, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_set_L (const gsl_matrix_complex * L, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_set_prior (const gsl_vector_complex * x0, gsl_regls_complex_workspace * w)

   These functions set up a complex problem, as the corresponding real
   functions. :func:`gsl_regls_complex_set_tsqr` takes the factor of a complex
   TSQR accumulation (:type:`gsl_tsqr_complex_workspace`).

.. function:: int gsl_regls_complex_solve (const double lambda, gsl_vector_complex * x, double * rnorm, double * snorm, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_tsvd (const double tol, gsl_vector_complex * x, double * rnorm, double * snorm, size_t * rank, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_covar (const double lambda, gsl_matrix_complex * C, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_resolution (const double lambda, gsl_matrix_complex * Rm, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_dof (const double lambda, double * dof, gsl_regls_complex_workspace * w)

   These functions compute the regularized and truncated SVD solutions, the
   covariance and resolution matrices and the effective number of
   parameters of a complex problem, as the corresponding real functions.

.. function:: int gsl_regls_complex_lambda_grid (gsl_vector * lambda, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_lcurve (const gsl_vector * lambda, gsl_vector * rnorm, gsl_vector * snorm, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_lcurve_curvature (const gsl_vector * lambda, gsl_vector * kappa, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_lcurve_corner (const gsl_vector * lambda, double * lambda_corner, int * edge, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_gcv_curve (const gsl_vector * lambda, gsl_vector * G, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_gcv_min (const gsl_vector * lambda, double * lambda_min, double * G_min, int * edge, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_ml_curve (const gsl_regls_noise_type noise, const double sigma, const gsl_vector * lambda, gsl_vector * logml, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_ml_max (const gsl_regls_noise_type noise, const double sigma, const gsl_vector * lambda, double * lambda_max, double * logml_max, int * edge, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_discrep (const double delta, const double tau, double * lambda, gsl_regls_complex_workspace * w)

   These functions compute the curves for the choice of :math:`\lambda` and
   their optima for a complex problem, with the conventions above.

.. function:: size_t gsl_regls_complex_nparams (gsl_regls_complex_workspace * w)
              int gsl_regls_complex_svals (gsl_vector * s, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_picard (gsl_vector * beta, gsl_regls_complex_workspace * w)
              int gsl_regls_complex_smax (double * smax, gsl_regls_complex_workspace * w)

   These functions return the diagnostics of a complex problem;
   :func:`gsl_regls_complex_picard` returns the magnitudes :math:`|\beta_i|`.

Examples
========

The following program recovers a signal from blurred, noisy data. The
signal is sampled at :math:`N = 200` points :math:`t_j` of :math:`[0,1]`,
and the :math:`M = 200` data are its convolution with a Gaussian of width
0.03 plus noise of standard deviation :math:`\sigma = 0.01`. The blur
matrix :math:`X` is severely ill-conditioned, so the least squares solution
is dominated by amplified noise. The regularization matrix :math:`L` is the
:math:`(N-2)`-by-:math:`N` second difference operator, which penalizes the
curvature of the solution and leaves straight lines unpenalized (its null
space has dimension 2).

The program chooses :math:`\lambda` by the four methods of this chapter:
the corner of the L-curve, the minimum of the GCV function, the maximum of
the marginal likelihood (with :math:`\sigma` estimated), and the
discrepancy principle with the known noise level
:math:`\delta = \sigma \sqrt{M}` and :math:`\tau = 1`. Its output is

::

  method             lambda  ||y - X x||   rel. error  kernel FWHM
  L-curve        1.9984e+00   1.3868e-01   4.1905e-02   6.0309e-02
  GCV            8.1615e-01   1.3232e-01   4.3078e-02   5.2334e-02
  ML             7.3164e-01   1.3206e-01   4.4679e-02   5.1527e-02
  discrepancy    2.3647e+00   1.4142e-01   4.6184e-02   6.2114e-02
  noise norm tau * delta = 1.4142e-01

The four choices agree to within a factor of about 3, and the errors of
their solutions relative to the true signal differ little: here the
residual norm, and so the solution, changes slowly with :math:`\lambda` near
the optimum. GCV and the marginal likelihood choose less regularization than
the L-curve corner, and the discrepancy principle (with :math:`\tau = 1`
and :math:`\delta = \sigma \sqrt{M}`, which ignores the degrees of
freedom of the fit) slightly more. The curves of each criterion, and the
solutions, are plotted in :numref:`fig_regls`.

.. _fig_regls:

.. figure:: /images/regls.png

   Choice of the regularization parameter for the deblurring example. (a)
   L-curve, (b) its curvature, (c) GCV function, (d) log marginal
   likelihood, (e) residual norm and the noise level :math:`\tau \delta`,
   with the choice of each method marked by a dashed line and the four
   choices marked on each curve; (f) true signal, blurred noisy data and
   the four solutions.

The last column of the output is the width (full width at half maximum)
of the averaging kernel of the solution at :math:`t = 0.5`, row
:math:`t = 0.5` of the resolution matrix :math:`R_m` computed by
:func:`gsl_regls_resolution`: the solution there is approximately the
true signal averaged over a window of this width. More regularization
gives wider kernels. All four are narrower than the blur itself (whose
full width at half maximum is :math:`2.355 \times 0.03 = 0.071`): the
regularized deconvolution recovers detail which the data have blurred.
The resolution matrix at the GCV choice, the averaging kernels, and the
GCV solution with a band of two standard deviations
:math:`2 \sigma \sqrt{C_{ii}}` from :func:`gsl_regls_covar` are plotted in
:numref:`fig_regls2`. The kernels have negative side lobes, so the
solution oscillates slightly around sharp features, and the band is
widest at the ends, where the data constrain the signal least.

.. _fig_regls2:

.. figure:: /images/regls2.png

   Resolution and uncertainty of the deblurring example at the GCV choice
   of :math:`\lambda`. (a) resolution matrix :math:`R_m` (rows are the
   averaging kernels of the parameters); (b) averaging kernels at
   :math:`t = 0.5` for the four choices of :math:`\lambda`; (c) GCV
   solution with a band of :math:`\pm 2` standard deviations, and the
   true signal.

The program is given below.

.. include:: examples/regls.c
   :code:

References
==========

* L. Elden, Algorithms for the regularization of ill-conditioned least
  squares problems, BIT 17, 134-145, 1977.

* P. C. Hansen, Rank-Deficient and Discrete Ill-Posed Problems, SIAM, 1998.

* V. A. Morozov, On the solution of functional equations by the method of
  regularization, Soviet Mathematics Doklady 7, 414-417, 1966.

* G. Wahba, A comparison of GCV and GML for choosing the smoothing parameter
  in the generalized spline smoothing problem, Annals of Statistics 13,
  1378-1402, 1985.
