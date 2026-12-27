Reproducible metaheuristic selection
====================================

Give ``MhaSelector`` or ``MultiMhaSelector`` a non-negative integer ``seed``.
MAFESE uses it to seed Mealpy and derive seeds for its validation split and
any unset ``random_state`` parameters in the estimator, including pipeline
steps. An explicit estimator ``random_state`` takes precedence. A custom
problem supplied as an instance keeps its own data split.

With ``seed=None``, each fit generates a seed and records it as ``seed_``.
Reuse that value with the same data, optimizer, mode and dependencies to rerun
the fit. ``MultiMhaSelector`` shares the split and estimator seed across all
trials. Each trial has a distinct optimizer stream, shared across optimizers
so comparisons use the same trial seeds. See ``list_seeds`` and
``trial_results_``. With ``save_results=True``, ``best_fitness.csv`` includes
the root seed, trial seed and execution mode.

Execution modes
---------------

* ``single`` updates and evaluates candidates in sequence.
* ``swarm`` evaluates the updated population sequentially.
* ``thread`` and ``process`` evaluate population fitness using threads or
  processes. ``n_workers`` controls the workers when the optimizer supports
  the requested mode.

Mealpy falls back to ``single`` when an optimizer cannot parallelize population
evaluation. Check ``MhaSelector.optimizer.mode`` or the ``mode`` column of
``MultiMhaSelector.trial_results_`` to see which mode ran. Switching from
``single`` to a population-wide update can change the search path.
`See the Mealpy guide <https://mealpy.readthedocs.io/en/latest/pages/general/simple_guide.html>`_.

``MultiMhaSelector.fit(..., n_jobs=2)`` schedules up to two optimizer trials
in separate processes. ``n_jobs=None`` or ``n_jobs=1`` runs trials in sequence.
This setting leaves the optimizer's ``mode`` unchanged. Use one level of
parallelism to keep CPU and memory use predictable.

When using processes from a script, place the fit under
``if __name__ == "__main__":``. Define custom optimizers, problem classes and
transfer functions at module scope so workers can import them. Custom objectives
used with threads should avoid shared mutable state. A time-based stopping rule
can stop at different epochs. Custom code that uses its own randomness needs
to seed it as well.

Compare runs
------------

.. code-block:: python

   from mafese import MultiMhaSelector, get_dataset

   if __name__ == "__main__":
       data = get_dataset("Iris")
       selector = MultiMhaSelector(
           estimator="rf",
           estimator_paras={"n_estimators": 5},
           list_optimizers=("BaseGA", "OriginalWOA"),
           list_optimizer_paras=[{"epoch": 2, "pop_size": 8}] * 2,
           seed=42,
       )
       selector.fit(data.X, data.y, n_trials=2, n_jobs=1, save_results=False)
       sequential = selector.trial_results_.copy()
       selector.fit(data.X, data.y, n_trials=2, n_jobs=2, save_results=False)
       assert sequential.equals(selector.trial_results_)
