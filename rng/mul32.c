/* rng/mul32.c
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

/* 32 x 32 -> 64 bit multiplication for generators which need 64-bit
   arithmetic, in C89: values of 32 bits are held in unsigned long.  Where
   unsigned long has at least 64 bits the product is computed directly,
   otherwise from 16-bit halves.  Defining RNG_MUL32_PORTABLE selects the
   16-bit version everywhere (used to test it on 64-bit platforms).

   Included by ranluxpp.c and xoshiro256pp.c. */

#include <limits.h>

#define RNG_MASK32 0xffffffffUL

#if (((ULONG_MAX >> 31) >> 31) >= 3) && !defined(RNG_MUL32_PORTABLE)
#define RNG_ULONG64 1
#endif

/* return the low 32 bits of a * b + c + d and store the high 32 bits in
   *hi, for a, b, c, d < 2^32 (the result is at most 2^64 - 1) */

static unsigned long
mul32_add (const unsigned long a, const unsigned long b,
           const unsigned long c, const unsigned long d, unsigned long *hi)
{
#ifdef RNG_ULONG64
  const unsigned long t = a * b + c + d;

  *hi = t >> 32;

  return t & RNG_MASK32;
#else
  const unsigned long a0 = a & 0xffffUL, a1 = a >> 16;
  const unsigned long b0 = b & 0xffffUL, b1 = b >> 16;
  const unsigned long p00 = a0 * b0, p01 = a0 * b1;
  const unsigned long p10 = a1 * b0, p11 = a1 * b1;
  const unsigned long mid = (p01 + p10) & RNG_MASK32;
  unsigned long h = p11 + (mid >> 16) + ((mid < p01) ? 0x10000UL : 0);
  unsigned long l = (p00 + ((mid << 16) & RNG_MASK32)) & RNG_MASK32;
  unsigned long t;

  if (l < p00)
    h++;

  t = (l + c) & RNG_MASK32;
  if (t < l)
    h++;

  l = (t + d) & RNG_MASK32;
  if (l < t)
    h++;

  *hi = h & RNG_MASK32;

  return l;
#endif
}
