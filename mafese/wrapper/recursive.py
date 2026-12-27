#!/usr/bin/env python
# Created by "Thieu" at 10:14, 24/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from sklearn.feature_selection import RFE
from mafese.selector import Selector
from mafese.utils import validator
from mafese.utils.estimator import get_recursive_estimator


class RecursiveSelector(Selector):
    """
    Defines a RecursiveSelector class that hold all RecursiveSelector Feature Selection methods for feature selection problems

    Parameters
    ----------
    problem: str, default = "classification"
        The problem you are trying to solve (or type of dataset), "classification" or "regression"

    estimator: str or Estimator instance (from scikit-learn or custom)
        If estimator is str, we are currently support:
            - svm: support vector machine with kernel = 'linear'
            - rf: random forest
            - adaboost: AdaBoost
            - xgb: Gradient Boosting
            - tree: Extra Trees

        If estimator is Estimator instance: you need to make sure it is has a ``fit`` method that provides
        information about feature importance (e.g. `coef_`, `feature_importances_`).

    estimator_paras: None or dict, default = None
        The parameters of the estimator, please see the official document of scikit-learn to selected estimator.
        If None, we use the best parameter for selected estimator

    n_features : int or float, default=3
        The number of features to select. If `None`, half of the features are selected.
        If integer, the parameter is the absolute number of features to select.
        If float between 0 and 1, it is the fraction of features to  select.

    step : int or float, default=1
        If greater than or equal to 1, then ``step`` corresponds to the (integer) number of features to remove at each iteration.
        If within (0.0, 1.0), then ``step`` corresponds to the percentage (rounded down) of features to remove at each iteration.

    verbose : int, default=0
        Controls verbosity of output.

    importance_getter : str or callable, default='auto'
        If 'auto', uses the feature importance either through a `coef_`  or `feature_importances_` attributes of estimator.

        Also accepts a string that specifies an attribute name/path for extracting feature importance (implemented with `attrgetter`).
        For example, give `regressor_.coef_` in case of :class:`~sklearn.compose.TransformedTargetRegressor` or
        `named_steps.clf.feature_importances_` in case of class:`~sklearn.pipeline.Pipeline` with its last step named `clf`.

        If `callable`, overrides the default feature importance getter.
        The callable is passed with the fitted estimator and it should return importance for each feature.

    Examples
    --------
    >>> from mafese import RecursiveSelector, get_dataset
    >>> data = get_dataset("Iris")
    >>> selector = RecursiveSelector(n_features=2, estimator_paras={"n_estimators": 10, "random_state": 42})
    >>> selector.fit_transform(data.X, data.y).shape
    (150, 2)
    """

    SUPPORT = ["svm", "rf", "adaboost", "xgb", "tree"]

    def __init__(self, problem="classification", estimator="rf", estimator_paras=None, n_features=3, step=1, verbose=0, importance_getter="auto"):
        super().__init__(problem)
        self.estimator = self._set_estimator(estimator, estimator_paras)
        self.estimator_paras = estimator_paras
        self.n_features = n_features
        self.step = step
        self.verbose = verbose
        self.importance_getter = importance_getter
        self.selector = RFE(estimator=self.estimator, n_features_to_select=self.n_features,
                            step=self.step, verbose=self.verbose, importance_getter=self.importance_getter)

    def _set_estimator(self, estimator=None, paras=None):
        if type(estimator) is str:
            estimator_name = validator.check_str("estimator", estimator, self.SUPPORT)
            return get_recursive_estimator(self.problem, estimator_name, paras)
        elif (hasattr(estimator, 'fit') and hasattr(estimator, 'predict')) and (callable(estimator.fit) and callable(estimator.predict)):
            return estimator
        else:
            raise NotImplementedError(f"Your estimator needs to implement at least 'fit' and 'predict' functions.")
