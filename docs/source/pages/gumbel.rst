Gumbel copula upper-tail selection
==================================

.. versionadded:: 1.1.0

``FilterSelector(method="GUMBEL")`` implements Algorithm 1 from
`A copula based supervised filter for feature selection in machine learning
driven diabetes risk prediction (2026) <https://pmc.ncbi.nlm.nih.gov/articles/PMC13077058/>`_.

The selector computes Kendall's tau for each numerical feature against the
binary target. A positive tau gives the score :math:`2 - 2^{1 - \tau}`.
Nonpositive or undefined tau values give zero. Inspect the scores through
``feature_scores_``. If all scores are zero, the fixed feature count still
applies and the selected columns are determined by ties.

The higher ordered label is the positive class. Encode the outcome of interest
as 1 when your original labels have a different order.

.. code-block:: python

   from mafese import FilterSelector, get_dataset

   data = get_dataset("banknote")
   data.y = (data.y == 0).astype(int)
   data.split_train_test(test_size=0.2, stratify=data.y)

   selector = FilterSelector(method="GUMBEL", n_features=2)
   selector.fit(data.X_train, data.y_train)
   print(selector.feature_scores_)
   X_test = selector.transform(data.X_test)
