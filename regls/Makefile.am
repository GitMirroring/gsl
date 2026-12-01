noinst_LTLIBRARIES = libgslregls.la

pkginclude_HEADERS = gsl_regls.h
noinst_HEADERS = common.c commonc.c spectrum.c curve_common.c test_complex.c

AM_CPPFLAGS = -I$(top_srcdir)

libgslregls_la_SOURCES = regls.c curve.c reglsc.c curvec.c

check_PROGRAMS = test
TESTS = $(check_PROGRAMS)

test_SOURCES = test.c
test_LDADD = libgslregls.la ../tsqr/libgsltsqr.la ../deriv/libgslderiv.la ../linalg/libgsllinalg.la ../permutation/libgslpermutation.la ../sort/libgslsort.la ../poly/libgslpoly.la ../statistics/libgslstatistics.la ../blas/libgslblas.la ../cblas/libgslcblas.la ../matrix/libgslmatrix.la ../vector/libgslvector.la ../block/libgslblock.la ../complex/libgslcomplex.la ../rng/libgslrng.la ../ieee-utils/libgslieeeutils.la ../err/libgslerr.la ../test/libgsltest.la ../sys/libgslsys.la ../utils/libutils.la
