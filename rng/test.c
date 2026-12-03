/* rng/test.c
 * 
 * Copyright (C) 1996, 1997, 1998, 1999, 2000, 2007 James Theiler, Brian Gough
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
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_test.h>
#include <gsl/gsl_ieee_utils.h>

void rng_test (const gsl_rng_type * T, unsigned long int seed, unsigned int n,
               unsigned long int result);
void rng_float_test (const gsl_rng_type * T);
void generic_rng_test (const gsl_rng_type * T);
void rng_state_test (const gsl_rng_type * T);
void rng_parallel_state_test (const gsl_rng_type * T);
void rng_read_write_test (const gsl_rng_type * T);
int rng_max_test (gsl_rng * r, unsigned long int *kmax, unsigned long int ran_max) ;
int rng_min_test (gsl_rng * r, unsigned long int *kmin, unsigned long int ran_min, unsigned long int ran_max) ;
int rng_sum_test (gsl_rng * r, double *sigma);
int rng_bin_test (gsl_rng * r, double *sigma);
void rng_seed_test (const gsl_rng_type * T);
void rng_edge_seed_test (const gsl_rng_type * T);
void rng_ranluxpp_swb_test (unsigned long int seed);
void rng_double_test (const gsl_rng_type * T, unsigned long int seed,
                      unsigned int n, double scale, double result);
void rng_seed_reduce_test (const gsl_rng_type * T, unsigned long int s1,
                           unsigned long int s2);

#define N  10000
#define N2 200000

int
main (void)
{
  const gsl_rng_type ** rngs = gsl_rng_types_setup();  /* get all rng types */

  const gsl_rng_type ** r ;

  gsl_ieee_env_setup ();

  gsl_rng_env_setup ();

  /* specific tests of known results for 10000 iterations with seed = 1 */

  rng_test (gsl_rng_rand, 1, 10000, 1910041713);
  rng_test (gsl_rng_randu, 1, 10000, 1623524161);
  rng_test (gsl_rng_cmrg, 1, 10000, 719452880);
  rng_test (gsl_rng_minstd, 1, 10000, 1043618065);
  rng_test (gsl_rng_mrg, 1, 10000, 2064828650);
  rng_test (gsl_rng_taus, 1, 10000, 2733957125UL);
  rng_test (gsl_rng_taus2, 1, 10000, 2733957125UL);
  rng_test (gsl_rng_taus113, 1, 1000, 1925420673UL);
  rng_test (gsl_rng_transputer, 1, 10000, 1244127297UL);
  rng_test (gsl_rng_vax, 1, 10000, 3051034865UL);

  /* Borosh13 test value from PARI: (1812433253^10000)%(2^32) */
  rng_test (gsl_rng_borosh13, 1, 10000, 2513433025UL);

  /* Fishman18 test value from PARI: (62089911^10000)%(2^31-1) */
  rng_test (gsl_rng_fishman18, 1, 10000, 330402013UL);

  /* Fishman2x test value from PARI: 
     ((48271^10000)%(2^31-1) - (40692^10000)%(2^31-249))%(2^31-1) */
  rng_test (gsl_rng_fishman2x, 1, 10000, 540133597UL);

  /* Knuthran2 test value from PARI: 
     { xn1=1; xn2=1; for (n=1,10000, 
            xn = (271828183*xn1 - 314159269*xn2)%(2^31-1);
            xn2=xn1; xn1=xn; print(xn); ) } */
  rng_test (gsl_rng_knuthran2, 1, 10000, 1084477620UL);

  /* Knuthran test value taken from p188 in Knuth Vol 2. 3rd Ed */
  rng_test (gsl_rng_knuthran, 310952, 1009 * 2009 + 1, 461390032);

  /* Knuthran improved test value from Knuth's source */
  rng_test (gsl_rng_knuthran2002, 310952, 1, 708622036);
  rng_test (gsl_rng_knuthran2002, 310952, 2, 1005450560);
  rng_test (gsl_rng_knuthran2002, 310952, 100 * 2009 + 1, 995235265);
  rng_test (gsl_rng_knuthran2002, 310952, 1009 * 2009 + 1, 704987132);

  /* Lecuyer21 test value from PARI: (40692^10000)%(2^31-249) */
  rng_test (gsl_rng_lecuyer21, 1, 10000, 2006618587UL);

  /* Waterman14 test value from PARI: (1566083941^10000)%(2^32) */
  rng_test (gsl_rng_waterman14, 1, 10000, 3776680385UL);

  /* specific tests of known results for 10000 iterations with seed = 6 */

  /* Coveyou test value from PARI:
     x=6; for(n=1,10000,x=(x*(x+1))%(2^32);print(x);) */

  rng_test (gsl_rng_coveyou, 6, 10000, 1416754246UL);

  /* Fishman20 test value from PARI: (6*48271^10000)%(2^31-1) */
  rng_test (gsl_rng_fishman20, 6, 10000, 248127575UL);

  /* FIXME: the ranlux tests below were made by running the fortran code and
     getting the expected value from that. An analytic calculation
     would be preferable. */

  rng_test (gsl_rng_ranlux, 314159265, 10000, 12077992);
  rng_test (gsl_rng_ranlux389, 314159265, 10000, 165942);

  /* RANLUX++: the 10000th number for seed 314159265 (the default) is
     176636690327553 * 2^-48 in CERN ROOT (RanluxppEngine::Rndm); get
     returns its upper 32 bits */

  rng_test (gsl_rng_ranluxpp, 314159265, 10000, 2695261998UL);
  rng_test (gsl_rng_ranluxpp, 0, 10000, 2695261998UL);
  rng_double_test (gsl_rng_ranluxpp, 314159265, 10000, 281474976710656.0,
                   176636690327553.0);
  rng_ranluxpp_swb_test (1);
  rng_ranluxpp_swb_test (314159265);

  /* xoshiro256++: values from the reference implementation
     (xoshiro256plusplus.c seeded with splitmix64.c) */

  rng_test (gsl_rng_xoshiro256pp, 1, 10000, 3325891211UL);
  rng_test (gsl_rng_xoshiro256pp, 0, 10000, 1637742775UL);
  rng_double_test (gsl_rng_xoshiro256pp, 1, 10000, 9007199254740992.0,
                   6974899406336381.0);

  rng_test (gsl_rng_ranlxs0, 1, 10000, 11904320);
  /* 0.709552764892578125 * ldexp(1.0,24) */

  rng_test (gsl_rng_ranlxs1, 1, 10000, 8734328);
  /* 0.520606517791748047 * ldexp(1.0,24) */

  rng_test (gsl_rng_ranlxs2, 1, 10000, 6843140); 
  /* 0.407882928848266602 * ldexp(1.0,24) */

  rng_test (gsl_rng_ranlxd1, 1, 10000, 1998227290UL);
  /* 0.465248546261094020 * ldexp(1.0,32) */

  rng_test (gsl_rng_ranlxd2, 1, 10000, 3949287736UL);
  /* 0.919515205581550532 * ldexp(1.0,32) */

  /* FIXME: the tests below were made by running the original code in
     the ../random directory and getting the expected value from
     that. An analytic calculation would be preferable. */

  rng_test (gsl_rng_slatec, 1, 10000, 45776);
  rng_test (gsl_rng_uni, 1, 10000, 9214);
  rng_test (gsl_rng_uni32, 1, 10000, 1155229825);
  rng_test (gsl_rng_zuf, 1, 10000, 3970);

  /* The tests below were made by running the original code and
     getting the expected value from that. An analytic calculation
     would be preferable. */

  rng_test (gsl_rng_r250, 1, 10000, 1100653588);
  rng_test (gsl_rng_mt19937, 4357, 1000, 1186927261);
  rng_test (gsl_rng_mt19937_1999, 4357, 1000, 1030650439);
  rng_test (gsl_rng_mt19937_1998, 4357, 1000, 1309179303);
  rng_test (gsl_rng_tt800, 0, 10000, 2856609219UL);

  rng_test (gsl_rng_ran0, 0, 10000, 1115320064);
  rng_test (gsl_rng_ran1, 0, 10000, 1491066076);
  rng_test (gsl_rng_ran2, 0, 10000, 1701364455);
  rng_test (gsl_rng_ran3, 0, 10000, 186340785);

  rng_test (gsl_rng_ranmar, 1, 10000, 14428370);

  rng_test (gsl_rng_rand48, 0, 10000, 0xDE095043UL);
  rng_test (gsl_rng_rand48, 1, 10000, 0xEDA54977UL);

  rng_test (gsl_rng_random_glibc2, 0, 10000, 1908609430);
  rng_test (gsl_rng_random8_glibc2, 0, 10000, 1910041713);
  rng_test (gsl_rng_random32_glibc2, 0, 10000, 1587395585);
  rng_test (gsl_rng_random64_glibc2, 0, 10000, 52848624);
  rng_test (gsl_rng_random128_glibc2, 0, 10000, 1908609430);
  rng_test (gsl_rng_random256_glibc2, 0, 10000, 179943260);

  rng_test (gsl_rng_random_bsd, 0, 10000, 1457025928);
  rng_test (gsl_rng_random8_bsd, 0, 10000, 1910041713);
  rng_test (gsl_rng_random32_bsd, 0, 10000, 1663114331);
  rng_test (gsl_rng_random64_bsd, 0, 10000, 864469165);
  rng_test (gsl_rng_random128_bsd, 0, 10000, 1457025928);
  rng_test (gsl_rng_random256_bsd, 0, 10000, 1216357476);

  rng_test (gsl_rng_random_libc5, 0, 10000, 428084942);
  rng_test (gsl_rng_random8_libc5, 0, 10000, 1910041713);
  rng_test (gsl_rng_random32_libc5, 0, 10000, 1967452027);
  rng_test (gsl_rng_random64_libc5, 0, 10000, 2106639801);
  rng_test (gsl_rng_random128_libc5, 0, 10000, 428084942);
  rng_test (gsl_rng_random256_libc5, 0, 10000, 116367984);

  rng_test (gsl_rng_ranf, 0, 10000, 2152890433UL);
  rng_test (gsl_rng_ranf, 2, 10000, 339327233);

  /* Test constant relationship between int and double functions */

  for (r = rngs ; *r != 0; r++)
    rng_float_test (*r);

  /* Test save/restore functions */

  for (r = rngs ; *r != 0; r++)
    rng_state_test (*r);

  for (r = rngs ; *r != 0; r++)
    rng_parallel_state_test (*r);

  for (r = rngs ; *r != 0; r++)
    rng_read_write_test (*r);

  /* generic statistical tests (these are just to make sure that we
     don't get any crazy results back from the generator, i.e. they
     aren't a test of the algorithm, just the implementation) */

  for (r = rngs ; *r != 0; r++)
    generic_rng_test (*r);

  /* seeds near the moduli and multiples of 2^31 and 2^32: these gave
     out-of-range values, constant zero streams, hangs or crashes */

  for (r = rngs ; *r != 0; r++)
    rng_edge_seed_test (*r);

  /* zuf returned 2^24, above its maximum (and gsl_rng_uniform returned
     1.0), within the first 1000 values for this seed */

  {
    gsl_rng *z = gsl_rng_alloc (gsl_rng_zuf);
    unsigned long int v, vmax = 0;
    int i;

    gsl_rng_set (z, 2610978007UL);

    for (i = 0; i < 1000; i++)
      {
        v = gsl_rng_get (z);
        if (v > vmax)
          vmax = v;
      }

    gsl_test (vmax > gsl_rng_max (z), "zuf, maximum value %lu for seed 2610978007",
              vmax);
    gsl_rng_free (z);
  }

  /* documented seed reductions */

  rng_seed_reduce_test (gsl_rng_minstd, 2147483647UL + 5, 5);
  rng_seed_reduce_test (gsl_rng_ran1, 2147483647UL + 5, 5);
  rng_seed_reduce_test (gsl_rng_ranlxs0, 2147483648UL + 5, 5);
  rng_seed_reduce_test (gsl_rng_ranlxs0, 2147483648UL, 0);
  rng_seed_reduce_test (gsl_rng_ranlux, 2147483563UL, 0);
  rng_seed_reduce_test (gsl_rng_randu, 2147483648UL, 0);
  rng_seed_reduce_test (gsl_rng_fishman20, 2147483648UL, 1);
#if ULONG_MAX > 4294967295UL
  rng_seed_reduce_test (gsl_rng_taus, 4294967296UL, 0);
  rng_seed_reduce_test (gsl_rng_tt800, 4294967296UL, 0);
  rng_seed_reduce_test (gsl_rng_mt19937_1998, 4294967296UL, 0);
  rng_seed_reduce_test (gsl_rng_borosh13, 4294967296UL + 5, 5);
#endif

#ifdef TEST_SEEDS
  rng_seed_test (gsl_rng_mt19937);
  rng_seed_test (gsl_rng_ranlxs0);
  rng_seed_test (gsl_rng_ranlxs1);
  rng_seed_test (gsl_rng_ranlxs2);

  rng_seed_test (gsl_rng_ranlxd1);
  rng_seed_test (gsl_rng_ranlxd2);
  rng_seed_test (gsl_rng_ranlux);
  rng_seed_test (gsl_rng_ranlux389);

  rng_seed_test (gsl_rng_cmrg);
  rng_seed_test (gsl_rng_mrg);
  rng_seed_test (gsl_rng_taus);
  rng_seed_test (gsl_rng_taus2);

  rng_seed_test (gsl_rng_gfsr4);
#endif

  exit (gsl_test_summary ());
}


void
rng_test (const gsl_rng_type * T, unsigned long int seed, unsigned int n,
          unsigned long int result)
{
  gsl_rng *r = gsl_rng_alloc (T);
  unsigned int i;
  unsigned long int k = 0;
  int status;

  if (seed != 0)
    {
      gsl_rng_set (r, seed);
    }

  for (i = 0; i < n; i++)
    {
      k = gsl_rng_get (r);
    }

  status = (k != result);
  gsl_test (status, "%s, %u steps (%u observed vs %u expected)",
            gsl_rng_name (r), n, k, result);

  gsl_rng_free (r);
}

void
rng_float_test (const gsl_rng_type * T)
{
  gsl_rng *ri = gsl_rng_alloc (T);
  gsl_rng *rf = gsl_rng_alloc (T);

  double u, c ; 
  unsigned int i;
  unsigned long int k = 0;
  int status = 0 ;

  do 
    {
      k = gsl_rng_get (ri);
      u = gsl_rng_get (rf);
    } 
  while (k == 0) ;

  c = k / u ;
  for (i = 0; i < N2; i++)
    {
      k = gsl_rng_get (ri);
      u = gsl_rng_get (rf);
      if (c*k != u)
        {
          status = 1 ;
          break ;
        }
    }

  gsl_test (status, "%s, ratio of int to double (%g observed vs %g expected)",
            gsl_rng_name (ri), c, k/u);

  gsl_rng_free (ri);
  gsl_rng_free (rf);
}


void
rng_state_test (const gsl_rng_type * T)
{
  unsigned long int test_a[N], test_b[N];

  int i;

  gsl_rng *r = gsl_rng_alloc (T);
  gsl_rng *r_save = gsl_rng_alloc (T);

  for (i = 0; i < N; ++i)
    {
      gsl_rng_get (r);  /* throw away N iterations */
    }

  gsl_rng_memcpy (r_save, r);   /* save the intermediate state */

  for (i = 0; i < N; ++i)
    {
      test_a[i] = gsl_rng_get (r);
    }

  gsl_rng_memcpy (r, r_save);   /* restore the intermediate state */
  gsl_rng_free (r_save);

  for (i = 0; i < N; ++i)
    {
      test_b[i] = gsl_rng_get (r);
    }

  {
    int status = 0;
    for (i = 0; i < N; ++i)
      {
        status |= (test_b[i] != test_a[i]);
      }
    gsl_test (status, "%s, random number state consistency",
              gsl_rng_name (r));
  }

  gsl_rng_free (r);
}


void
rng_parallel_state_test (const gsl_rng_type * T)
{
  unsigned long int test_a[N], test_b[N];
  unsigned long int test_c[N], test_d[N];
  double test_e[N], test_f[N];

  int i;

  gsl_rng *r1 = gsl_rng_alloc (T);
  gsl_rng *r2 = gsl_rng_alloc (T);

  for (i = 0; i < N; ++i)
    {
      gsl_rng_get (r1);         /* throw away N iterations */
    }

  gsl_rng_memcpy (r2, r1);              /* save the intermediate state */

  for (i = 0; i < N; ++i)
    {
      /* check that there is no hidden state intermixed between r1 and r2 */
      test_a[i] = gsl_rng_get (r1);     
      test_b[i] = gsl_rng_get (r2);
      test_c[i] = gsl_rng_uniform_int (r1, 1234);       
      test_d[i] = gsl_rng_uniform_int (r2, 1234);
      test_e[i] = gsl_rng_uniform (r1); 
      test_f[i] = gsl_rng_uniform (r2);
    }

  {
    int status = 0;
    for (i = 0; i < N; ++i)
      {
        status |= (test_b[i] != test_a[i]);
        status |= (test_c[i] != test_d[i]);
        status |= (test_e[i] != test_f[i]);
      }
    gsl_test (status, "%s, parallel random number state consistency",
              gsl_rng_name (r1));
  }

  gsl_rng_free (r1);
  gsl_rng_free (r2);

}

void
rng_read_write_test (const gsl_rng_type * T)
{
  unsigned long int test_a[N], test_b[N];

  int i;

  gsl_rng *r = gsl_rng_alloc (T);

  for (i = 0; i < N; ++i)
    {
      gsl_rng_get (r);  /* throw away N iterations */
    }

  { /* save the state to a binary file */
    FILE *f = fopen("test.dat", "wb"); 
    gsl_rng_fwrite(f, r);
    fclose(f);
  }

  for (i = 0; i < N; ++i)
    {
      test_a[i] = gsl_rng_get (r);
    }

  { /* read the state from a binary file */
    FILE *f = fopen("test.dat", "rb"); 
    gsl_rng_fread(f, r);
    fclose(f);
  }

  for (i = 0; i < N; ++i)
    {
      test_b[i] = gsl_rng_get (r);
    }

  {
    int status = 0;
    for (i = 0; i < N; ++i)
      {
        status |= (test_b[i] != test_a[i]);
      }
    gsl_test (status, "%s, random number generator read and write",
              gsl_rng_name (r));
  }

  gsl_rng_free (r);
}

void
generic_rng_test (const gsl_rng_type * T)
{
  gsl_rng *r = gsl_rng_alloc (T);
  const char *name = gsl_rng_name (r);
  unsigned long int kmax = 0, kmin = 1000;
  double sigma = 0;
  const unsigned long int ran_max = gsl_rng_max (r);
  const unsigned long int ran_min = gsl_rng_min (r);

  int status = rng_max_test (r, &kmax, ran_max);

  gsl_test (status,
            "%s, observed vs theoretical maximum (%lu vs %lu)",
            name, kmax, ran_max);

  status = rng_min_test (r, &kmin, ran_min, ran_max);

  gsl_test (status,
            "%s, observed vs theoretical minimum (%lu vs %lu)",
            name, kmin, ran_min);

  status = rng_sum_test (r, &sigma);

  gsl_test (status,
            "%s, sum test within acceptable sigma (observed %.2g sigma)",
            name, sigma);

  status = rng_bin_test (r, &sigma);

  gsl_test (status,
            "%s, bin test within acceptable chisq (observed %.2g sigma)",
            name, sigma);

  gsl_rng_set (r, 1);   /* set seed to 1 */
  status = rng_max_test (r, &kmax, ran_max);

  gsl_rng_set (r, 1);   /* set seed to 1 */
  status |= rng_min_test (r, &kmin, ran_min, ran_max);

  gsl_rng_set (r, 1);   /* set seed to 1 */
  status |= rng_sum_test (r, &sigma);

  gsl_test (status, "%s, max, min and sum tests for seed=1", name);

  gsl_rng_set (r, 12345);       /* set seed to a "typical" value */
  status = rng_max_test (r, &kmax, ran_max);

  gsl_rng_set (r, 12345);       /* set seed to a "typical" value */
  status |= rng_min_test (r, &kmin, ran_min, ran_max);

  gsl_rng_set (r, 12345);       /* set seed to a "typical" value */
  status |= rng_sum_test (r, &sigma);

  gsl_test (status, "%s, max, min and sum tests for non-default seeds", name);

  gsl_rng_free (r);
}

int
rng_max_test (gsl_rng * r, unsigned long int *kmax, unsigned long int ran_max)
{
  unsigned long int actual_uncovered;
  double expect_uncovered;
  int status;
  unsigned long int max = 0;
  int i;

  for (i = 0; i < N2; ++i)
    {
      unsigned long int k = gsl_rng_get (r);
      if (k > max)
        max = k;
    }

  *kmax = max;

  actual_uncovered = ran_max - max;
  expect_uncovered = (double) ran_max / (double) N2;

  status = (max > ran_max) || (actual_uncovered > 7 * expect_uncovered) ;

  return status;
}

int
rng_min_test (gsl_rng * r, unsigned long int *kmin, 
              unsigned long int ran_min, unsigned long int ran_max)
{
  unsigned long int actual_uncovered;
  double expect_uncovered;
  int status;
  unsigned long int min = 1000000000UL;
  int i;

  for (i = 0; i < N2; ++i)
    {
      unsigned long int k = gsl_rng_get (r);
      if (k < min)
        min = k;
    }

  *kmin = min;

  actual_uncovered = min - ran_min;
  expect_uncovered = (double) ran_max / (double) N2;

  status = (min < ran_min) || (actual_uncovered > 7 * expect_uncovered);

  return status;
}

int
rng_sum_test (gsl_rng * r, double *sigma)
{
  double sum = 0;
  int i, status;

  for (i = 0; i < N2; ++i)
    {
      double x = gsl_rng_uniform (r) - 0.5;
      sum += x;
    }

  sum /= N2;

  /* expect the average to have a variance of 1/(12 n) */

  *sigma = sum * sqrt (12.0 * N2);

  /* more than 3 sigma is an error (increased to 3.1 to avoid false alarms) */
  
  status = (fabs (*sigma) > 3.1 || fabs(*sigma) < 0.003);

  if (status) {
      fprintf(stderr,"sum=%g, sigma=%g\n",sum,*sigma);
  }

  return status;
}

#define BINS 17
#define EXTRA 10
int
rng_bin_test (gsl_rng * r, double *sigma)
{
  int count[BINS+EXTRA];
  double chisq = 0;
  int i, status;

  for (i = 0; i < BINS+EXTRA; i++)
      count[i] = 0 ;


  for (i = 0; i < N2; i++)
    {
      int j = gsl_rng_uniform_int (r, BINS);
      count[j]++ ;
    }

  chisq = 0 ;
  for (i = 0; i < BINS; i++)
    {
      double x = (double)N2/(double)BINS ;
      double d = (count[i] - x) ;
      chisq += (d*d) / x;
    }

  *sigma = sqrt(chisq/BINS) ;

  /* more than 3 sigma is an error */
  
  status = (fabs (*sigma) > 3 || fabs(*sigma) < 0.003);

  for (i = BINS; i < BINS+EXTRA; i++)
    {
      if (count[i] != 0)
        {
          status = 1 ;
          gsl_test (status, 
                    "%s, wrote outside range in bin test "
                    "(%d observed vs %d expected)",
                    gsl_rng_name(r), i, BINS - 1);
        }
    }

  return status;
}

int
rng_sanity_test (gsl_rng * r)
{
  double sum = 0, sigma;
  int i, status = 0;

  for (i = 0; i < N2; ++i)
    {
      double x = gsl_rng_uniform (r);
      sum += x;
      if (x < 0.0 || x > 1.0) {
        fprintf(stderr,"x=%g out of range\n", x);
        return 1;
      }
    }

  sum /= N2;

  /* expect the average to have a variance of 1/(12 n) */

  sigma = (sum - 0.5)* sqrt (12.0 * N2);

  /* more than 5 sigma is an error */
  
  status = (fabs (sigma) > 5 || fabs(sigma) < 0.0001);

  if (status) {
      fprintf(stderr,"sum=%g, sigma=%g\n",sum,sigma);
  }

  return status;
}

void
rng_seed_test (const gsl_rng_type * T)
{
  gsl_rng *r = gsl_rng_alloc (T);
  const char *name = gsl_rng_name (r);
  unsigned long int i;
  int j;
  int status;

  for (i = 0xFFFFFFFFUL ; i > 0; i >>= 1) {
    for (j = 1; j >= -1 ; j--) {
      unsigned long int seed = i + j;
      if (j > 0 && seed < i) continue;
      gsl_rng_set (r, seed);
      status = rng_sanity_test (r);
      if (status) 
        gsl_test (status, "%s, sanity tests for seed = %#lx", name, seed);
    }
  }
}

/* Check that a generator gives values in [min, max] which are not all
   equal, for seeds at the edges of the seed reductions */

void
rng_edge_seed_test (const gsl_rng_type * T)
{
  static const unsigned long int seeds[] = {
    0, 1, 123459876UL, 2147483399UL, 2147483563UL, 2147483646UL,
    2147483647UL, 2147483648UL, 2147483649UL, 4294967126UL, 4294967295UL
#if ULONG_MAX > 4294967295UL
    , 4294967296UL, 4294967297UL, 6442450944UL, 1099511627776UL,
    0x123456789ABCUL, 9223372036854775808UL, 9223372036854775809UL,
    ULONG_MAX
#endif
  };
  gsl_rng *r = gsl_rng_alloc (T);
  const char *name = gsl_rng_name (r);

  /* multiplicative generators modulo 2^31 or 2^32: a seed whose low 30
     bits are zero gives a constant sequence (as in the original
     generators; the documentation asks for odd seeds) */
  int mult2k = (strcmp (name, "randu") == 0 || strcmp (name, "borosh13") == 0
                || strcmp (name, "waterman14") == 0
                || strcmp (name, "transputer") == 0);
  size_t k;

  for (k = 0; k < sizeof (seeds) / sizeof (seeds[0]); k++)
    {
      unsigned long int s = seeds[k], first, v;
      int i, in_range = 1, constant = 1;

      if (strcmp (name, "ran0") == 0 && (s ^ 123459876UL) % 2147483647UL == 0)
        continue;               /* invalid seed for ran0, error handler */

      gsl_rng_set (r, s);
      first = gsl_rng_get (r);
      in_range = (first >= T->min && first <= T->max);

      for (i = 0; i < 1000; i++)
        {
          v = gsl_rng_get (r);
          if (v < T->min || v > T->max)
            in_range = 0;
          if (v != first)
            constant = 0;
        }

      gsl_test (!in_range, "%s, values in range for seed = %lu", name, s);

      if (!(mult2k && (s & 0x3fffffffUL) == 0))
        gsl_test (constant, "%s, values not constant for seed = %lu", name, s);
    }

  gsl_rng_free (r);
}

/* Check that seeds s1 and s2 give the same stream */

void
rng_seed_reduce_test (const gsl_rng_type * T, unsigned long int s1,
                      unsigned long int s2)
{
  gsl_rng *r1 = gsl_rng_alloc (T);
  gsl_rng *r2 = gsl_rng_alloc (T);
  int i, same = 1;

  gsl_rng_set (r1, s1);
  gsl_rng_set (r2, s2);

  for (i = 0; i < 100; i++)
    {
      if (gsl_rng_get (r1) != gsl_rng_get (r2))
        same = 0;
    }

  gsl_test (!same, "%s, seed %lu gives the same stream as seed %lu",
            gsl_rng_name (r1), s1, s2);

  gsl_rng_free (r1);
  gsl_rng_free (r2);
}

/* Check that the n-th value of gsl_rng_uniform times scale is result */

void
rng_double_test (const gsl_rng_type * T, unsigned long int seed,
                 unsigned int n, double scale, double result)
{
  gsl_rng *r = gsl_rng_alloc (T);
  unsigned int i;
  double u = 0.0;

  gsl_rng_set (r, seed);

  for (i = 0; i < n; i++)
    u = gsl_rng_uniform (r);

  gsl_test (u * scale != result,
            "%s, uniform * %g after %u steps (%.0f observed vs %.0f expected)",
            gsl_rng_name (r), scale, n, u * scale, result);

  gsl_rng_free (r);
}

/* RANLUX++ against the definition of RANLUX: each block of 24 numbers of
   24 bits (12 outputs of 48 bits, the earlier number in the low bits)
   must follow from the previous block by 2048 steps of the
   subtract-with-borrow recurrence x_n = x_{n-10} - x_{n-24} - c (mod 2^24)
   (Marsaglia and Zaman 1991, Luscher 1994).  The carry bit is not
   visible in the output, so both values are tried. */

void
rng_ranluxpp_swb_test (unsigned long int seed)
{
  gsl_rng *r = gsl_rng_alloc (gsl_rng_ranluxpp);
  long int prev[24], next[24], x[24 + 2048];
  int block, i, c0, status = 0;

  gsl_rng_set (r, seed);

  for (block = 0; block < 6; block++)
    {
      for (i = 0; i < 12; i++)
        {
          double v = gsl_rng_uniform (r) * 281474976710656.0;    /* 48 bits */
          double hi = floor (v / 16777216.0);

          next[2 * i] = (long int) (v - hi * 16777216.0);
          next[2 * i + 1] = (long int) hi;
        }

      if (block > 0)
        {
          int match = 0;

          for (c0 = 0; c0 <= 1 && !match; c0++)
            {
              int k, c = c0;

              for (k = 0; k < 24; k++)
                x[k] = prev[k];

              for (k = 24; k < 24 + 2048; k++)
                {
                  long int d = x[k - 10] - x[k - 24] - c;

                  c = (d < 0);
                  x[k] = d + (c ? 16777216L : 0);
                }

              match = 1;
              for (k = 0; k < 24; k++)
                {
                  if (x[2048 + k] != next[k])
                    match = 0;
                }
            }

          if (!match)
            status = 1;
        }

      for (i = 0; i < 24; i++)
        prev[i] = next[i];
    }

  gsl_test (status, "ranluxpp, blocks follow by 2048 RANLUX steps, seed %lu",
            seed);

  gsl_rng_free (r);
}
