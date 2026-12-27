Geometry-Supported Residual Feature Selection
=============================================

.. versionadded:: 1.1.0

``UnsupervisedSelector(method="GSR-FS")`` implements the selection procedure
from Galiatsatos and Galiatsatou (2026).
`Read the GSR-FS paper <https://doi.org/10.3390/a19110966>`_.

GSR-FS represents each numerical feature by squared differences between pairs
of observations after robust scaling. It uses row permutations to assess each
feature's agreement with the other features, then discounts contributions
concentrated in a few observations. During greedy selection, non-negative least
squares lowers the score of candidates whose geometry can be reconstructed
from selected features.

Set ``n_features`` to select an exact count or leave it at ``None`` to use the
max-null permutation cutoff. Automatic selection may produce an empty subset.
``n_permutations`` and ``max_pairs`` control the computation. When the number
of pairs exceeds the budget, the method samples pairs in balanced rounds.
Set ``random_state`` for reproducible sampling and permutations.

The method requires a dense, finite numerical matrix with at least two rows.
It ignores labels. Inspect ``support_values``, ``adjusted_p_values_``,
``null_threshold_`` and ``selection_order_`` after fitting.
``transform`` returns the selected columns in their input order.

.. code-block:: python

   from mafese import UnsupervisedSelector, get_dataset

   data = get_dataset("Iris")
   data.split_train_test(test_size=0.2)

   selector = UnsupervisedSelector(method="GSR-FS", n_features=2, random_state=42)
   X_train = selector.fit_transform(data.X_train)
   X_test = selector.transform(data.X_test)
   print(selector.selection_order_)
