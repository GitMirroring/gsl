/* siman/test.c
 * 
 * Copyright (C) 1996, 1997, 1998, 1999, 2000 Mark Galassi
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
#include <string.h>
#include <math.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_test.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_siman.h>
#include <gsl/gsl_ieee_utils.h>
#include <stdio.h>

/* set up parameters for this simulated annealing run */
#define N_TRIES 200             /* how many points do we try before stepping */
#define ITERS_FIXED_T 1000      /* how many iterations for each T? */
#define STEP_SIZE 1.0           /* max step size in random walk */
#define K 1.0                   /* Boltzmann constant */
#define T_INITIAL 0.008         /* initial temperature */
#define MU_T 1.003              /* damping factor for temperature */
#define T_MIN 2.0e-6

gsl_siman_params_t params = {N_TRIES, ITERS_FIXED_T, STEP_SIZE,
                             K, T_INITIAL, MU_T, T_MIN};

double square (double x) ;
double square (double x) { return x * x ; } 

double E1(void *xp);
double M1(void *xp, void *yp);
void S1(const gsl_rng * r, void *xp, double step_size);
void P1(void *xp);

/* now some functions to test in one dimension */
double E1(void *xp)
{
  double x = * ((double *) xp);

  return exp(-square(x-1))*sin(8*x) - exp(-square(x-1000))*0.89;
}

double M1(void *xp, void *yp)
{
  double x = *((double *) xp);
  double y = *((double *) yp);

  return fabs(x - y);
}

void S1(const gsl_rng * r, void *xp, double step_size)
{
  double old_x = *((double *) xp);
  double new_x;

  new_x = gsl_rng_uniform(r)*2*step_size - step_size + old_x;

  memcpy(xp, &new_x, sizeof(new_x));
}

void P1(void *xp)
{
  printf(" %12g ", *((double *) xp));
}

/* variable-size configurations, to test the copy functions */

typedef struct
{
  size_t n;
  double *x;
} vconf;

static int n_live = 0;          /* configurations not yet destroyed */

void *V_construct (void *xp);
void V_copy (void *source, void *dest);
void V_destroy (void *xp);
double V_E (void *xp);
void V_S (const gsl_rng * r, void *xp, double step_size);

void *V_construct (void *xp)
{
  vconf *src = (vconf *) xp;
  vconf *c = (vconf *) malloc (sizeof (vconf));

  c->n = src->n;
  c->x = (double *) malloc (src->n * sizeof (double));
  memcpy (c->x, src->x, src->n * sizeof (double));
  ++n_live;

  return c;
}

void V_copy (void *source, void *dest)
{
  vconf *src = (vconf *) source;
  vconf *dst = (vconf *) dest;

  memcpy (dst->x, src->x, src->n * sizeof (double));
}

void V_destroy (void *xp)
{
  vconf *c = (vconf *) xp;

  free (c->x);
  free (c);
  --n_live;
}

double V_E (void *xp)
{
  return E1 (((vconf *) xp)->x);
}

void V_S (const gsl_rng * r, void *xp, double step_size)
{
  S1 (r, ((vconf *) xp)->x, step_size);
}

/* a function whose minimum is far below the start in units of kT */

double E2 (void *xp);

double E2 (void *xp)
{
  double x = *((double *) xp);

  return x * x;
}

/* record the error code instead of aborting */

static int last_errno = 0;

static void
record_error (const char *reason, const char *file, int line, int gsl_errno)
{
  (void) reason;
  (void) file;
  (void) line;
  last_errno = gsl_errno;
}

/* run gsl_siman_solve with fixed-size double configurations */

static void
solve_double (gsl_rng * r, double *x, gsl_siman_params_t p)
{
  gsl_siman_solve (r, x, E1, S1, M1, NULL, NULL, NULL, NULL,
                   sizeof (double), p);
}

int main(void)
{
  double x_min = 1.36312999455315182 ;
  double x ;

  gsl_rng * r = gsl_rng_alloc (gsl_rng_env_setup()) ;

  gsl_ieee_env_setup ();

  /* The function tested here has multiple mimima. 
     The global minimum is at    x = 1.36312999, (f = -0.87287)
     There is a local minimum at x = 0.60146196, (f = -0.84893) */

  x = -10.0 ;
  gsl_siman_solve(r, &x, E1, S1, M1, NULL, NULL, NULL, NULL,
                  sizeof(double), params);
  gsl_test_rel(x, x_min, 1e-3, "f(x)= exp(-(x-1)^2) sin(8x), x0=-10") ;

  x = +10.0 ;
  gsl_siman_solve(r, &x, E1, S1, M1, NULL, NULL, NULL, NULL,
                  sizeof(double), params);
  gsl_test_rel(x, x_min, 1e-3, "f(x)= exp(-(x-1)^2) sin(8x), x0=10") ;

  /* Start at the false minimum */

  x = +0.6 ; 
  gsl_siman_solve(r, &x, E1, S1, M1, NULL, NULL, NULL, NULL,
                  sizeof(double), params);
  gsl_test_rel(x, x_min, 1e-3, "f(x)= exp(-(x-1)^2) sin(8x), x0=0.6") ;

  x = +0.5 ; 
  gsl_siman_solve(r, &x, E1, S1, M1, NULL, NULL, NULL, NULL,
                  sizeof(double), params);
  gsl_test_rel(x, x_min, 1e-3, "f(x)= exp(-(x-1)^2) sin(8x), x0=0.5") ;

  x = +0.4 ; 
  gsl_siman_solve(r, &x, E1, S1, M1, NULL, NULL, NULL, NULL,
                  sizeof(double), params);
  gsl_test_rel(x, x_min, 1e-3, "f(x)= exp(-(x-1)^2) sin(8x), x0=0.4") ;


  /* Variable-size mode gives the same result as fixed-size mode for
     the same random number sequence, and frees all configurations */

  {
    double xv = -10.0, xf = -10.0;
    vconf v;
    gsl_rng * r1 = gsl_rng_alloc (gsl_rng_default);
    gsl_rng * r2 = gsl_rng_alloc (gsl_rng_default);

    v.n = 1;
    v.x = &xv;
    gsl_siman_solve (r1, &v, V_E, V_S, M1, NULL, V_copy, V_construct,
                     V_destroy, 0, params);
    solve_double (r2, &xf, params);
    gsl_test_rel (xv, x_min, 1e-3, "variable-size mode, x0=-10");
    gsl_test (xv != xf, "variable-size mode matches fixed-size mode");
    gsl_test (n_live != 0, "variable-size mode frees all configurations");

    gsl_rng_free (r1);
    gsl_rng_free (r2);
  }

  /* gsl_siman_solve_many at low temperature: the weights of downhill
     steps of more than 709 kT used to overflow, so no point was ever
     chosen and x stayed at the start */

  {
    gsl_siman_params_t p = {10, 1, 1.0, 1.0, 1e-3, 1.01, 1e-4};

    x = 10.0;
    gsl_siman_solve_many (r, &x, E2, S1, M1, NULL, sizeof (double), p);
    gsl_test (!(fabs (x) < 0.05), "solve_many f(x)=x^2, x0=10, T=1e-3, x=%g", x);

    /* n_tries = 1: the only candidate is the current point */
    p.n_tries = 1;
    x = 10.0;
    gsl_siman_solve_many (r, &x, E2, S1, M1, NULL, sizeof (double), p);
    gsl_test (x != 10.0, "solve_many n_tries=1 keeps x0");
  }

  /* invalid arguments call the error handler and leave x0 unchanged;
     before they crashed (n_tries <= 0, CVE-2024-50610) or looped forever
     (cooling schedule that never reaches t_min) */

  {
    gsl_error_handler_t *old = gsl_set_error_handler (&record_error);
    gsl_siman_params_t p;
    vconf v;
    double x06 = 0.6;

    p = params;
    p.n_tries = 0;
    last_errno = 0;
    x = 10.0;
    gsl_siman_solve_many (r, &x, E2, S1, M1, NULL, sizeof (double), p);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0, "solve_many n_tries=0");

    p.n_tries = -1;
    last_errno = 0;
    gsl_siman_solve_many (r, &x, E2, S1, M1, NULL, sizeof (double), p);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0, "solve_many n_tries=-1");

    p = params;
    last_errno = 0;
    gsl_siman_solve_many (r, &x, E2, S1, NULL, P1, sizeof (double), p);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0,
              "solve_many print_position without distance");

    p = params;
    p.mu_t = 1.0;
    last_errno = 0;
    solve_double (r, &x, p);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0, "solve mu_t=1");

    p.mu_t = 0.5;
    last_errno = 0;
    gsl_siman_solve_many (r, &x, E2, S1, M1, NULL, sizeof (double), p);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0, "solve_many mu_t=0.5");

    p = params;
    p.t_min = 0.0;
    last_errno = 0;
    solve_double (r, &x, p);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0, "solve t_min=0");

    p = params;
    p.t_initial = GSL_NAN;
    last_errno = 0;
    solve_double (r, &x, p);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0, "solve t_initial=NaN");

    last_errno = 0;
    gsl_siman_solve (r, &x, E1, S1, M1, NULL, NULL, NULL, NULL, 0, params);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0,
              "solve element_size=0 without copy functions");

    v.n = 1;
    v.x = &x;
    last_errno = 0;
    gsl_siman_solve (r, &v, V_E, V_S, M1, NULL, V_copy, NULL, V_destroy,
                     0, params);
    gsl_test (last_errno != GSL_EINVAL || x != 10.0,
              "solve copyfunc without copy_constructor");

    /* a schedule that stops after the first temperature is valid for
       any mu_t (one sweep at T = t_initial) */
    p = params;
    p.t_initial = 0.0;
    p.mu_t = 1.0;
    last_errno = 0;
    x = 0.6;
    solve_double (r, &x, p);
    gsl_test (last_errno != 0, "solve single sweep with mu_t=1");
    gsl_test (!(E1 (&x) <= E1 (&x06)), "solve single sweep does not go uphill");

    gsl_set_error_handler (old);
  }

  gsl_rng_free(r);
  exit (gsl_test_summary ());

}



