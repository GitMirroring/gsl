noinst_LTLIBRARIES = libgsltsqr.la

pkginclude_HEADERS = gsl_tsqr.h

AM_CPPFLAGS = -I$(top_srcdir)

libgsltsqr_la_SOURCES = tsqr.c tsqrc.c

check_PROGRAMS = test
TESTS = $(check_PROGRAMS)

test_SOURCES = test.c

noinst_HEADERS = test_complex.c
test_LDADD = libgsltsqr.la ../linalg/libgsllinalg.la ../permutation/libgslpermutation.la ../blas/libgslblas.la ../cblas/libgslcblas.la ../matrix/libgslmatrix.la ../vector/libgslvector.la ../block/libgslblock.la ../complex/libgslcomplex.la ../rng/libgslrng.la ../ieee-utils/libgslieeeutils.la ../err/libgslerr.la ../test/libgsltest.la ../sys/libgslsys.la ../utils/libutils.la
