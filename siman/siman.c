/* siman/siman.c
 * 
 * Copyright (C) 2007 Brian Gough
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
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gsl/gsl_errno.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_siman.h>

static int check_schedule (const gsl_siman_params_t *params);
static double boltzmann (double E, double new_E, double T,
                         const gsl_siman_params_t *params);
static void *alloc_state (void *src, size_t size,
                          gsl_siman_copy_construct_t copy_constructor);
static void free_state (void *x, gsl_siman_destroy_t destructor);
static void copy_state (void *src, void *dst, size_t size,
                        gsl_siman_copy_t copyfunc);

/* implementation of a basic simulated annealing algorithm */

void
gsl_siman_solve (const gsl_rng * r, void *x0_p, gsl_siman_Efunc_t Ef,
                 gsl_siman_step_t take_step,
                 gsl_siman_metric_t distance,
                 gsl_siman_print_t print_position,
                 gsl_siman_copy_t copyfunc,
                 gsl_siman_copy_construct_t copy_constructor,
                 gsl_siman_destroy_t destructor,
                 size_t element_size,
                 gsl_siman_params_t params)
{
  /* configurations are copied with copyfunc if it is given, else with memcpy */
  gsl_siman_copy_construct_t ctor = copyfunc ? copy_constructor : NULL;
  gsl_siman_destroy_t dtor = copyfunc ? destructor : NULL;
  void *x, *new_x, *best_x;
  double E, new_E, best_E;
  double T, T_factor;
  int i;
  unsigned long n_evals = 1, n_iter = 0;

  (void) distance;              /* not used by this algorithm */

  if (copyfunc != NULL && (copy_constructor == NULL || destructor == NULL))
    {
      GSL_ERROR_VOID ("copy_constructor and destructor must be given with copyfunc",
                      GSL_EINVAL);
    }
  else if (copyfunc == NULL && element_size == 0)
    {
      GSL_ERROR_VOID ("element_size must be positive when copyfunc is NULL",
                      GSL_EINVAL);
    }

  if (check_schedule (&params) != GSL_SUCCESS)
    return;

  x = alloc_state (x0_p, element_size, ctor);
  new_x = alloc_state (x0_p, element_size, ctor);
  best_x = alloc_state (x0_p, element_size, ctor);

  if (x == NULL || new_x == NULL || best_x == NULL)
    {
      free_state (x, dtor);
      free_state (new_x, dtor);
      free_state (best_x, dtor);
      GSL_ERROR_VOID ("failed to allocate space for configurations", GSL_ENOMEM);
    }

  E = Ef (x0_p);
  best_E = E;

  T = params.t_initial;
  T_factor = 1.0 / params.mu_t;

  if (print_position)
    {
      printf ("#-iter  #-evals   temperature     position   energy   best_energy\n");
    }

  while (1)
    {
      for (i = 0; i < params.iters_fixed_T; ++i)
        {
          copy_state (x, new_x, element_size, copyfunc);

          take_step (r, new_x, params.step_size);
          new_E = Ef (new_x);
          ++n_evals;

          if (new_E <= best_E)
            {
              copy_state (new_x, best_x, element_size, copyfunc);
              best_E = new_E;
            }

          /* a downhill step is always taken, an uphill step with the
             Boltzmann probability */
          if (new_E < E
              || gsl_rng_uniform (r) < boltzmann (E, new_E, T, &params))
            {
              copy_state (new_x, x, element_size, copyfunc);
              E = new_E;
            }
        }

      if (print_position)
        {
          printf ("%5lu   %7lu  %12g", n_iter, n_evals, T);
          print_position (x);
          printf ("  %12g  %12g\n", E, best_E);
        }

      /* apply the cooling schedule to the temperature */
      T *= T_factor;
      ++n_iter;
      if (T < params.t_min)
        {
          break;
        }
    }

  /* at the end, copy the result onto the initial point, so we pass it
     back to the caller */
  copy_state (best_x, x0_p, element_size, copyfunc);

  free_state (x, dtor);
  free_state (new_x, dtor);
  free_state (best_x, dtor);
}

/* implementation of a simulated annealing algorithm with many tries:
   at each temperature, n_tries - 1 trial points are generated from the
   current point, and the next point is chosen among them and the current
   point with probability proportional to exp(-E/kT) */

void
gsl_siman_solve_many (const gsl_rng * r, void *x0_p, gsl_siman_Efunc_t Ef,
                      gsl_siman_step_t take_step,
                      gsl_siman_metric_t distance,
                      gsl_siman_print_t print_position,
                      size_t element_size,
                      gsl_siman_params_t params)
{
  void *x, *best_x;
  char *new_x;                  /* the n_tries candidates */
  double *energies, *sum_probs;
  double Ex, best_E;            /* energy of the current and of the best point */
  double T, T_factor;
  size_t n;
  int i, n_iter = 0;

  if (element_size == 0)
    {
      GSL_ERROR_VOID ("element_size must be positive", GSL_EINVAL);
    }
  else if (params.n_tries < 1)
    {
      GSL_ERROR_VOID ("n_tries must be at least 1", GSL_EINVAL);
    }
  else if (print_position != NULL && distance == NULL)
    {
      GSL_ERROR_VOID ("distance must be given with print_position", GSL_EINVAL);
    }

  n = (size_t) params.n_tries;

  if (n > ((size_t) -1) / element_size || n > ((size_t) -1) / sizeof (double))
    {
      GSL_ERROR_VOID ("n_tries is too large", GSL_EINVAL);
    }

  if (check_schedule (&params) != GSL_SUCCESS)
    return;

  x = malloc (element_size);
  best_x = malloc (element_size);
  new_x = malloc (n * element_size);
  energies = malloc (n * sizeof (double));
  sum_probs = malloc (n * sizeof (double));

  if (x == NULL || best_x == NULL || new_x == NULL || energies == NULL
      || sum_probs == NULL)
    {
      free (x);
      free (best_x);
      free (new_x);
      free (energies);
      free (sum_probs);
      GSL_ERROR_VOID ("failed to allocate space for configurations", GSL_ENOMEM);
    }

  if (print_position)
    {
      printf ("#-iter    temperature       position");
      printf ("         delta_pos        energy\n");
    }

  memcpy (x, x0_p, element_size);
  memcpy (best_x, x0_p, element_size);
  Ex = Ef (x);
  best_E = Ex;

  T = params.t_initial;
  T_factor = 1.0 / params.mu_t;

  while (1)
    {
      double E_min = GSL_POSINF;
      double u;

      for (i = 0; i < params.n_tries - 1; ++i)
        {
          char *xi = new_x + i * element_size;

          /* center the trial point around x, then pass it to take_step() */
          memcpy (xi, x, element_size);
          take_step (r, xi, params.step_size);
          energies[i] = Ef (xi);

          if (energies[i] < best_E)
            {
              memcpy (best_x, xi, element_size);
              best_E = energies[i];
            }
        }

      /* now add in the current point, so it is a contender */
      memcpy (new_x + (n - 1) * element_size, x, element_size);
      energies[n - 1] = Ex;

      for (i = 0; i < params.n_tries; ++i)
        {
          if (energies[i] < E_min)
            E_min = energies[i];
        }

      /* throw a biased die to choose the next point; the weights are taken
         relative to the lowest energy, so they lie in [0,1] and cannot
         overflow.  If no energy is finite, the current point is kept */
      if (fabs (E_min) <= GSL_DBL_MAX)
        {
          sum_probs[0] = boltzmann (E_min, energies[0], T, &params);
          for (i = 1; i < params.n_tries; ++i)
            {
              sum_probs[i] = sum_probs[i - 1]
                + boltzmann (E_min, energies[i], T, &params);
            }

          u = gsl_rng_uniform (r) * sum_probs[n - 1];

          for (i = 0; i < params.n_tries; ++i)
            {
              if (u < sum_probs[i])
                {
                  memcpy (x, new_x + i * element_size, element_size);
                  Ex = energies[i];
                  break;
                }
            }
        }

      if (print_position)
        {
          printf ("%5d\t%12g\t", n_iter, T);
          print_position (x);
          printf ("\t%12g\t%12g\n", distance (x, x0_p), Ex);
        }

      T *= T_factor;
      ++n_iter;
      if (T < params.t_min)
        {
          break;
        }
    }

  /* now return the best point found via x0_p */
  memcpy (x0_p, best_x, element_size);

  free (x);
  free (best_x);
  free (new_x);
  free (energies);
  free (sum_probs);
}

/***********************************
 *        INTERNAL ROUTINES        *
 ***********************************/

/* The run stops at the first temperature below t_min.  Reject only the
   schedules that never get there (mu_t <= 1, t_min <= 0, or a temperature
   that is not finite), which would loop forever; a schedule that stops
   after the first temperature is allowed whatever mu_t is. */

static int
check_schedule (const gsl_siman_params_t *params)
{
  /* the first temperature tested, computed as in the solvers */
  if (params->t_initial * (1.0 / params->mu_t) < params->t_min)
    {
      return GSL_SUCCESS;
    }
  else if (!(params->mu_t > 1.0) || !(1.0 / params->mu_t < 1.0))
    {
      GSL_ERROR ("mu_t must be greater than 1", GSL_EINVAL);
    }
  else if (!(params->t_min > 0.0))
    {
      GSL_ERROR ("t_min must be positive", GSL_EINVAL);
    }
  else if (!(fabs (params->t_initial) <= GSL_DBL_MAX))
    {
      GSL_ERROR ("t_initial must be finite", GSL_EINVAL);
    }

  return GSL_SUCCESS;
}

/* Boltzmann factor exp(-(new_E - E)/kT); 0 for large uphill steps (to
   avoid underflow) and when the exponent is NaN */

static double
boltzmann (double E, double new_E, double T, const gsl_siman_params_t *params)
{
  double x = -(new_E - E) / (params->k * T);

  return (x >= GSL_LOG_DBL_MIN) ? exp (x) : 0.0;
}

/* return a new copy of the configuration src, or NULL if out of memory */

static void *
alloc_state (void *src, size_t size, gsl_siman_copy_construct_t copy_constructor)
{
  void *x;

  if (copy_constructor)
    return copy_constructor (src);

  x = malloc (size);
  if (x != NULL)
    memcpy (x, src, size);

  return x;
}

static void
free_state (void *x, gsl_siman_destroy_t destructor)
{
  if (x == NULL)
    return;

  if (destructor)
    destructor (x);
  else
    free (x);
}

static void
copy_state (void *src, void *dst, size_t size, gsl_siman_copy_t copyfunc)
{
  if (copyfunc)
    copyfunc (src, dst);
  else
    memcpy (dst, src, size);
}
