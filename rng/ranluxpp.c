/* rng/ranluxpp.c
 *
 * Copyright (C) 2020, 2021 Jonas Hahnfeld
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

/* Provenance: C89 port of the RANLUX++ generator contributed to GSL by
   Jonas Hahnfeld (help-gsl, August 2021), which is the C version of the
   implementation in CERN ROOT (math/mathcore/src/ranluxpp).  The
   576-bit arithmetic is rewritten with 32-bit words and an exact
   reduction modulo m; the generated numbers are those of the original.

   References:
   A. Sibidanov, "A revision of the subtract-with-borrow random number
   generators", Computer Physics Communications 221 (2017) 299-303,
   doi:10.1016/j.cpc.2017.09.005.
   J. Hahnfeld, L. Moneta, "A Portable Implementation of RANLUX++",
   vCHEP2021, EPJ Web of Conferences 251 (2021) 03008,
   doi:10.1051/epjconf/202125103008.

   RANLUX is the subtract-with-borrow generator of Marsaglia and Zaman
   with base b = 2^24 and lags r = 24, s = 10.  It is equivalent to the
   linear congruential generator with modulus
   m = b^r - b^s + 1 = 2^576 - 2^240 + 1 and multiplier
   a = m - (m - 1)/b (Sibidanov, eqs. 2-3, after Tezuka, L'Ecuyer and
   Couture 1993).  RANLUX++ advances this LCG by a^2048, i.e. 2048
   RANLUX steps at once (Sibidanov, Table 1), converts the LCG state back
   to the 24 RANLUX numbers of 24 bits and delivers them as 12 numbers of
   48 bits (Hahnfeld and Moneta, Section 2.3).  The 48-bit packing (the
   earlier RANLUX number in the low bits) and the seeding are those of
   the ROOT implementation: seed s starts at the LCG state
   (a^(2048 * 2^96))^s, an instance of Sibidanov's eq. 5 with x0 = 1, so
   the streams of different seeds do not overlap for 2^96 steps
   (12 * 2^96 numbers).

   gsl_rng_get returns the upper 32 bits of each 48-bit number, and
   gsl_rng_uniform returns the 48-bit number times 2^-48, which are the
   numbers of ROOT's RanluxppEngine::Rndm(). */

#include <config.h>
#include <stdlib.h>
#include <gsl/gsl_rng.h>

#include "mul32.c"

#define NLIMB 18                /* 576 bits as 32-bit words, least significant first */
#define NOUT 12                 /* 48-bit numbers per step */

typedef struct
{
  unsigned long x[NLIMB];       /* RANLUX state, 576 bits */
  unsigned int carry;           /* carry bit of the RANLUX state */
  unsigned int pos;             /* index of the next 48-bit number, 0..NOUT */
}
ranluxpp_state_t;

/* a^2048 */
static const unsigned long kA_2048[NLIMB] = {
  0x747aaad9UL, 0xed7faa90UL, 0xaf55c101UL, 0x4cec2c78UL, 0xc48228ecUL, 0xe64dcb31UL,
  0x3bee7cb0UL, 0x6d8a15a1UL, 0xcb78c509UL, 0x20b2ca60UL, 0x662ea36cUL, 0x256c3d3cUL,
  0x07684ed2UL, 0xff74e541UL, 0x0cc8e753UL, 0x492edfccUL, 0xf5b22097UL, 0xb48c187cUL
};

/* a^(2048 * 2^96) mod m, the multiplier between the starting points of
   consecutive seeds */
static const unsigned long kA_seed[NLIMB] = {
  0x2c84c502UL, 0x9f1c6714UL, 0xc4b490e8UL, 0x024d94e3UL, 0x9f0659b6UL, 0xe9d46085UL,
  0x1e8373b1UL, 0xd697d932UL, 0x61142884UL, 0x1164275fUL, 0x1837c737UL, 0xd644d1bdUL,
  0xf0926c6bUL, 0xad4191bcUL, 0xef2c42c0UL, 0x2624a1b9UL, 0xe85222abUL, 0xf671bbceUL
};

static unsigned long ranluxpp_get (void *vstate);
static double ranluxpp_get_double (void *vstate);
static void ranluxpp_set (void *vstate, unsigned long int s);
static void advance (ranluxpp_state_t * state);
static void mulmod (const unsigned long *a, unsigned long *x);
static void powermod (const unsigned long *a, unsigned long *x, unsigned long n);
static void to_lcg (const unsigned long *ranlux, unsigned int c, unsigned long *lcg);
static void to_ranlux (const unsigned long *lcg, unsigned long *ranlux, unsigned int *c);
static void split_336 (const unsigned long *u, unsigned long *hi, unsigned long *lo);
static unsigned long add_to (unsigned long *r, size_t nr, const unsigned long *a,
                             size_t na, size_t offset);
static unsigned long sub_from (unsigned long *r, size_t nr, const unsigned long *a,
                               size_t na);
static void shift_16 (const unsigned long *a, size_t na, unsigned long *r);

static unsigned long
ranluxpp_get (void *vstate)
{
  ranluxpp_state_t *state = (ranluxpp_state_t *) vstate;
  const unsigned int j = 3 * (state->pos / 2);
  unsigned long v;

  /* number k occupies bits 48k .. 48k+47 of the state */
  if (state->pos % 2 == 0)
    v = ((state->x[j + 1] & 0xffffUL) << 16) | (state->x[j] >> 16);
  else
    v = state->x[j + 2];

  if (++state->pos == NOUT)
    advance (state);

  return v;
}

static double
ranluxpp_get_double (void *vstate)
{
  ranluxpp_state_t *state = (ranluxpp_state_t *) vstate;
  const unsigned int j = 3 * (state->pos / 2);
  double v;

  if (state->pos % 2 == 0)
    v = (double) (state->x[j + 1] & 0xffffUL) * 4294967296.0 + (double) state->x[j];
  else
    v = (double) state->x[j + 2] * 65536.0 + (double) (state->x[j + 1] >> 16);

  if (++state->pos == NOUT)
    advance (state);

  return v / 281474976710656.0; /* 2^48 */
}

static void
ranluxpp_set (void *vstate, unsigned long int s)
{
  ranluxpp_state_t *state = (ranluxpp_state_t *) vstate;
  unsigned long lcg[NLIMB];

  if (s == 0)
    s = 314159265;              /* default seed of ROOT's RanluxppEngine */

  powermod (kA_seed, lcg, s);
  to_ranlux (lcg, state->x, &state->carry);
  state->pos = 0;
}

static const gsl_rng_type ranluxpp_type = {
  "ranluxpp",                   /* name */
  0xffffffffUL,                 /* RAND_MAX */
  0,                            /* RAND_MIN */
  sizeof (ranluxpp_state_t),
  &ranluxpp_set,
  &ranluxpp_get,
  &ranluxpp_get_double
};

const gsl_rng_type *gsl_rng_ranluxpp = &ranluxpp_type;

/*********************************************************
 *                 INTERNAL ROUTINES                     *
 *********************************************************/

/* one step of the generator: RANLUX state -> LCG state, multiply by
   a^2048, LCG state -> RANLUX state */

static void
advance (ranluxpp_state_t * state)
{
  unsigned long lcg[NLIMB];

  to_lcg (state->x, state->carry, lcg);
  mulmod (kA_2048, lcg);
  to_ranlux (lcg, state->x, &state->carry);
  state->pos = 0;
}

/* x = a * x mod m, m = 2^576 - 2^240 + 1; the result is the smallest
   nonnegative residue.

   With p = a * x = t0 + 2^576 u, 2^576 = 2^240 - 1 (mod m) gives
   p = t0 - u + 2^240 u.  Writing u = u_lo + 2^336 u_hi (u_hi < 2^240),
   2^240 u = 2^240 u_lo + 2^576 u_hi = 2^240 (u_lo + u_hi) - u_hi, so

     p = t0 + 2^240 (u_lo + u_hi) - (u + u_hi)  (mod m).

   The right side is greater than -2m; 2m is added to make it
   nonnegative, and m subtracted until the result is below m. */

static void
mulmod (const unsigned long *a, unsigned long *x)
{
  static const unsigned long m[NLIMB + 2] = {
    1UL, 0, 0, 0, 0, 0, 0, 0xffff0000UL, RNG_MASK32, RNG_MASK32,
    RNG_MASK32, RNG_MASK32, RNG_MASK32, RNG_MASK32, RNG_MASK32,
    RNG_MASK32, RNG_MASK32, RNG_MASK32, 0, 0
  };
  unsigned long p[2 * NLIMB];   /* a * x */
  unsigned long r[NLIMB + 2];
  unsigned long hi[8], lo[11];
  size_t i, j;

  for (i = 0; i < 2 * NLIMB; i++)
    p[i] = 0;

  for (i = 0; i < NLIMB; i++)
    {
      unsigned long c = 0;

      for (j = 0; j < NLIMB; j++)
        p[i + j] = mul32_add (a[i], x[j], p[i + j], c, &c);

      p[i + NLIMB] = c;
    }

  /* lo = u_lo + u_hi, hi = u_hi */
  split_336 (p + NLIMB, hi, lo);
  add_to (lo, 11, hi, 8, 0);

  /* r = t0 + 2m + 2^240 (u_lo + u_hi) - u - u_hi */
  for (i = 0; i < NLIMB; i++)
    r[i] = p[i];
  r[NLIMB] = r[NLIMB + 1] = 0;

  add_to (r, NLIMB + 2, m, NLIMB + 2, 0);
  add_to (r, NLIMB + 2, m, NLIMB + 2, 0);

  {
    unsigned long s[12];        /* (u_lo + u_hi) * 2^16 */

    shift_16 (lo, 11, s);
    add_to (r, NLIMB + 2, s, 12, 7);    /* 2^240 = 2^(7*32 + 16) */
  }

  sub_from (r, NLIMB + 2, p + NLIMB, NLIMB);
  sub_from (r, NLIMB + 2, hi, 8);

  /* reduce to [0, m) */
  while (1)
    {
      int ge = 1;               /* r >= m ? */

      for (i = NLIMB + 2; i-- > 0;)
        {
          if (r[i] != m[i])
            {
              ge = (r[i] > m[i]);
              break;
            }
        }

      if (!ge)
        break;

      sub_from (r, NLIMB + 2, m, NLIMB + 2);
    }

  for (i = 0; i < NLIMB; i++)
    x[i] = r[i];
}

/* x = a^n mod m (n = 0 gives x = 1) */

static void
powermod (const unsigned long *a, unsigned long *x, unsigned long n)
{
  unsigned long f[NLIMB];
  size_t i;

  for (i = 0; i < NLIMB; i++)
    {
      f[i] = a[i];
      x[i] = 0;
    }
  x[0] = 1;

  while (n)
    {
      if (n & 1)
        mulmod (f, x);

      n >>= 1;

      if (n)
        {
          unsigned long t[NLIMB];

          for (i = 0; i < NLIMB; i++)
            t[i] = f[i];

          mulmod (t, f);
        }
    }
}

/* RANLUX numbers and carry bit c -> LCG state:
   lcg = ranlux - (ranlux >> 336) + c  (mod 2^576) */

static void
to_lcg (const unsigned long *ranlux, unsigned int c, unsigned long *lcg)
{
  unsigned long hi[8], lo[11];
  unsigned long cc[1];
  size_t i;

  for (i = 0; i < NLIMB; i++)
    lcg[i] = ranlux[i];

  split_336 (ranlux, hi, lo);
  sub_from (lcg, NLIMB, hi, 8);

  cc[0] = c;
  add_to (lcg, NLIMB, cc, 1, 0);
}

/* LCG state (< m) -> RANLUX numbers and carry bit.  With
   lcg = l_lo + 2^336 l_hi, the RANLUX numbers are
   lcg + l_hi + cbar (mod 2^576) and the carry bit is the carry out of
   adding cbar (as a 576-bit two's complement number), where
   cbar = floor(r / 2^576), r = 2^240 (l_lo + l_hi) - lcg - l_hi. */

static void
to_ranlux (const unsigned long *lcg, unsigned long *ranlux, unsigned int *c)
{
  unsigned long hi[8], lo[11];
  unsigned long r[NLIMB + 1];
  unsigned long cbar[NLIMB];
  long cb;
  size_t i;

  split_336 (lcg, hi, lo);
  add_to (lo, 11, hi, 8, 0);

  /* r + 4 * 2^576, which is nonnegative */
  for (i = 0; i < NLIMB; i++)
    r[i] = 0;
  r[NLIMB] = 4;

  {
    unsigned long s[12];

    shift_16 (lo, 11, s);
    add_to (r, NLIMB + 1, s, 12, 7);
  }

  sub_from (r, NLIMB + 1, lcg, NLIMB);
  sub_from (r, NLIMB + 1, hi, 8);

  cb = (long) r[NLIMB] - 4;

  /* ranlux = lcg + l_hi (mod 2^576) */
  for (i = 0; i < NLIMB; i++)
    ranlux[i] = lcg[i];
  add_to (ranlux, NLIMB, hi, 8, 0);

  /* add cbar as a 576-bit two's complement number */
  for (i = 0; i < NLIMB; i++)
    cbar[i] = (cb < 0) ? RNG_MASK32 : 0;

  if (cb < 0)
    cbar[0] = (RNG_MASK32 - (unsigned long) (-cb) + 1) & RNG_MASK32;
  else
    cbar[0] = (unsigned long) cb;

  *c = (unsigned int) add_to (ranlux, NLIMB, cbar, NLIMB, 0);
}

/* u (576 bits) = lo + 2^336 hi with hi < 2^240 (8 words) and
   lo < 2^336 (11 words) */

static void
split_336 (const unsigned long *u, unsigned long *hi, unsigned long *lo)
{
  size_t k;

  for (k = 0; k < 8; k++)
    {
      unsigned long next = (k + 11 < NLIMB) ? u[k + 11] : 0;

      hi[k] = ((u[k + 10] >> 16) | (next << 16)) & RNG_MASK32;
    }

  for (k = 0; k < 10; k++)
    lo[k] = u[k];

  lo[10] = u[10] & 0xffffUL;
}

/* r (nr words) += a (na words) * 2^(32 offset), modulo 2^(32 nr); returns
   the carry out */

static unsigned long
add_to (unsigned long *r, size_t nr, const unsigned long *a, size_t na,
        size_t offset)
{
  unsigned long c = 0;
  size_t i;

  for (i = offset; i < nr; i++)
    {
      unsigned long t;

      if (i - offset >= na && c == 0)
        return 0;

      t = (r[i] + c) & RNG_MASK32;
      c = (t < c);

      if (i - offset < na)
        {
          unsigned long u = (t + a[i - offset]) & RNG_MASK32;

          c += (u < t);
          t = u;
        }

      r[i] = t;
    }

  return c;
}

/* r (nr words) -= a (na <= nr words), modulo 2^(32 nr); returns the
   borrow out */

static unsigned long
sub_from (unsigned long *r, size_t nr, const unsigned long *a, size_t na)
{
  unsigned long b = 0;
  size_t i;

  for (i = 0; i < nr; i++)
    {
      const unsigned long ai = (i < na) ? a[i] : 0;
      unsigned long t, b1;

      if (i >= na && b == 0)
        return 0;

      /* r[i] - ai - b with the borrows of both subtractions */
      b1 = (r[i] < ai);
      t = (r[i] - ai) & RNG_MASK32;
      r[i] = (t - b) & RNG_MASK32;
      b = b1 | (t < b);
    }

  return b;
}

/* r (na + 1 words) = a (na words) * 2^16 */

static void
shift_16 (const unsigned long *a, size_t na, unsigned long *r)
{
  size_t k;

  r[0] = (a[0] << 16) & RNG_MASK32;

  for (k = 1; k < na; k++)
    r[k] = ((a[k] << 16) | (a[k - 1] >> 16)) & RNG_MASK32;

  r[na] = a[na - 1] >> 16;
}
