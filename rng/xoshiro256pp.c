/* rng/xoshiro256pp.c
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

/* Provenance: the xoshiro256++ generator and the SplitMix64 generator
   used for seeding, from the public-domain reference implementations by
   D. Blackman and S. Vigna (xoshiro256plusplus.c, splitmix64.c,
   https://prng.di.unimi.it/), written in C89 with each 64-bit word held
   as two 32-bit halves.  A 2020 patch by R. Urban (bug-gsl) proposed the
   same generator.

   References:
   D. Blackman, S. Vigna, "Scrambled Linear Pseudorandom Number
   Generators", ACM Transactions on Mathematical Software 47, 4 (2021),
   doi:10.1145/3460772 (generator: Fig. 4 and Tables 2-3, A = 17, B = 45,
   R = 23; seeding: Section 5).
   G. L. Steele, D. Lea, C. H. Flood, "Fast Splittable Pseudorandom
   Number Generators", OOPSLA 2014, 453-472 (SplitMix).

   The state is four 64-bit words; the period is 2^256 - 1.  The seed
   initializes a SplitMix64 generator whose first four outputs form the
   state, as recommended by the authors.  gsl_rng_get returns the upper
   32 bits of each 64-bit output and gsl_rng_uniform the upper 53 bits
   times 2^-53. */

#include <config.h>
#include <gsl/gsl_rng.h>

#include "mul32.c"

typedef struct
{
  unsigned long hi[4];          /* upper 32 bits of the state words */
  unsigned long lo[4];          /* lower 32 bits of the state words */
}
xoshiro256pp_state_t;

static unsigned long xoshiro256pp_get (void *vstate);
static double xoshiro256pp_get_double (void *vstate);
static void xoshiro256pp_set (void *vstate, unsigned long int s);
static void next (xoshiro256pp_state_t * state, unsigned long *hi, unsigned long *lo);
static void splitmix64 (unsigned long *xhi, unsigned long *xlo,
                        unsigned long *hi, unsigned long *lo);
static void mul64 (unsigned long ahi, unsigned long alo, unsigned long bhi,
                   unsigned long blo, unsigned long *hi, unsigned long *lo);

static unsigned long
xoshiro256pp_get (void *vstate)
{
  unsigned long hi, lo;

  next ((xoshiro256pp_state_t *) vstate, &hi, &lo);

  return hi;
}

static double
xoshiro256pp_get_double (void *vstate)
{
  unsigned long hi, lo;

  next ((xoshiro256pp_state_t *) vstate, &hi, &lo);

  /* (result >> 11) * 2^-53 */
  return ((double) hi * 2097152.0 + (double) (lo >> 11)) / 9007199254740992.0;
}

static void
xoshiro256pp_set (void *vstate, unsigned long int s)
{
  xoshiro256pp_state_t *state = (xoshiro256pp_state_t *) vstate;
  unsigned long xhi = ((s >> 16) >> 16) & RNG_MASK32;   /* 0 if s has 32 bits */
  unsigned long xlo = s & RNG_MASK32;
  int i;

  /* the first four SplitMix64 outputs are never all zero */
  for (i = 0; i < 4; i++)
    splitmix64 (&xhi, &xlo, &state->hi[i], &state->lo[i]);
}

static const gsl_rng_type xoshiro256pp_type = {
  "xoshiro256pp",               /* name */
  0xffffffffUL,                 /* RAND_MAX */
  0,                            /* RAND_MIN */
  sizeof (xoshiro256pp_state_t),
  &xoshiro256pp_set,
  &xoshiro256pp_get,
  &xoshiro256pp_get_double
};

const gsl_rng_type *gsl_rng_xoshiro256pp = &xoshiro256pp_type;

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/* one step of xoshiro256++, returning the 64-bit output in hi, lo:

     result = rotl(s0 + s3, 23) + s0
     t = s1 << 17
     s2 ^= s0;  s3 ^= s1;  s1 ^= s2;  s0 ^= s3;  s2 ^= t
     s3 = rotl(s3, 45) */

static void
next (xoshiro256pp_state_t * state, unsigned long *hi, unsigned long *lo)
{
  unsigned long *h = state->hi, *l = state->lo;
  unsigned long sh, sl, th, tl;

  /* s0 + s3 */
  sl = (l[0] + l[3]) & RNG_MASK32;
  sh = (h[0] + h[3] + (sl < l[0])) & RNG_MASK32;

  /* rotl(., 23) */
  th = ((sh << 23) | (sl >> 9)) & RNG_MASK32;
  tl = ((sl << 23) | (sh >> 9)) & RNG_MASK32;

  /* + s0 */
  *lo = (tl + l[0]) & RNG_MASK32;
  *hi = (th + h[0] + (*lo < tl)) & RNG_MASK32;

  /* t = s1 << 17 */
  th = ((h[1] << 17) | (l[1] >> 15)) & RNG_MASK32;
  tl = (l[1] << 17) & RNG_MASK32;

  h[2] ^= h[0];
  l[2] ^= l[0];
  h[3] ^= h[1];
  l[3] ^= l[1];
  h[1] ^= h[2];
  l[1] ^= l[2];
  h[0] ^= h[3];
  l[0] ^= l[3];
  h[2] ^= th;
  l[2] ^= tl;

  /* s3 = rotl(s3, 45) = rotl(s3 with halves swapped, 13) */
  sh = ((l[3] << 13) | (h[3] >> 19)) & RNG_MASK32;
  sl = ((h[3] << 13) | (l[3] >> 19)) & RNG_MASK32;
  h[3] = sh;
  l[3] = sl;
}

/* one step of SplitMix64 with state x, output in hi, lo:

     z = (x += 0x9e3779b97f4a7c15)
     z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
     z = (z ^ (z >> 27)) * 0x94d049bb133111eb
     return z ^ (z >> 31) */

static void
splitmix64 (unsigned long *xhi, unsigned long *xlo, unsigned long *hi,
            unsigned long *lo)
{
  unsigned long zh, zl;

  zl = (*xlo + 0x7f4a7c15UL) & RNG_MASK32;
  zh = (*xhi + 0x9e3779b9UL + (zl < *xlo)) & RNG_MASK32;
  *xhi = zh;
  *xlo = zl;

  /* z ^= z >> 30 */
  zl ^= ((zl >> 30) | (zh << 2)) & RNG_MASK32;
  zh ^= zh >> 30;
  mul64 (zh, zl, 0xbf58476dUL, 0x1ce4e5b9UL, &zh, &zl);

  /* z ^= z >> 27 */
  zl ^= ((zl >> 27) | (zh << 5)) & RNG_MASK32;
  zh ^= zh >> 27;
  mul64 (zh, zl, 0x94d049bbUL, 0x133111ebUL, &zh, &zl);

  /* z ^= z >> 31 */
  zl ^= ((zl >> 31) | (zh << 1)) & RNG_MASK32;
  zh ^= zh >> 31;

  *hi = zh;
  *lo = zl;
}

/* (ahi 2^32 + alo) * (bhi 2^32 + blo) mod 2^64 */

static void
mul64 (unsigned long ahi, unsigned long alo, unsigned long bhi,
       unsigned long blo, unsigned long *hi, unsigned long *lo)
{
  unsigned long h;

  *lo = mul32_add (alo, blo, 0, 0, &h);
  *hi = (h + ahi * blo + alo * bhi) & RNG_MASK32;
}
