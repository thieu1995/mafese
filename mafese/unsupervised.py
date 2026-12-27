#!/usr/bin/env python
# Created by "Thieu" at 22:10, 31/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from scipy.special import logsumexp
from sklearn.utils.validation import check_array
from mafese.selector import Selector
from mafese.utils import validator
from mafese.utils.gsr import select_gsr_features


class UnsupervisedSelector(Selector):
    """
    Defines a UnsupervisedSelector class that hold all Unsupervised learning methods for feature selection problems

    Parameters
    ----------
    problem: str, default = "classification"
        The problem you are trying to solve (or type of dataset), "classification" or "regression"

    method: str, default = "MCL"
        We support:
            - "VAR": Variance Threshold method, remove all features whose variance smaller than a threshold.
            - "MAD": Mean Absolute Difference, remove all features whose mad value smaller than a threshold.
            - "DR": Dispersion Ratio, remove all features whose dr value smaller than a threshold.
            - "MCL": Multicollinearity method, remove features whose Variance Inflation Factor (VIF) value higher than a threshold.
            - "GSR-FS": Geometry-Supported Residual Feature Selection.

    threshold: int or float, default=10
        If method is `VAR`, the threshold should set a small number (i.g, 0.01, 0.1)
        If method is `MAD`, the threshold is depended on MAD values of features
        If method is `DR`, the threshold is depended on DR values of features
        If method is `MCL`, the threshold should set around 10.
        For GSR-FS, the cutoff is estimated from permutations.

    n_features : int or None, default=None
        Number of columns to select. With None, use the method's score threshold
        or GSR-FS's permutation cutoff.

    n_permutations : int, default=200
        Number of row permutations used to calibrate GSR-FS.

    max_pairs : int, default=50000
        Maximum number of sample pairs used by GSR-FS.

    alpha : float, default=0.05
        Upper-tail level for the GSR-FS automatic cutoff.

    random_state : int or None, default=None
        Seed for GSR-FS pair sampling and permutations.

    Attributes
    ----------
    support_values: np.ndarray
        The values of each feature

    selection_order_ : ndarray
        Feature indices in greedy selection order for GSR-FS.

    null_threshold_ : float
        GSR-FS's estimated max-null cutoff.

    adjusted_p_values_ : ndarray
        Permutation-adjusted p-values for the marginal GSR-FS support.

    Examples
    --------
    The following example shows how to retrieve the most informative features in the UnsupervisedSelector FS method

    >>> from mafese import UnsupervisedSelector, get_dataset
    >>> X = get_dataset("Iris").X
    >>> selector = UnsupervisedSelector(method="VAR", n_features=2)
    >>> selector.fit_transform(X).shape
    (150, 2)
    """

    SUPPORT = {
        "VAR": "Variance Threshold",
        "DR": "Dispersion Ratio",
        "MAD": "Mean Absolute Difference",
        "MCL": "Multicollinearity",
        "GSR-FS": "Geometry-Supported Residual Feature Selection",
    }

    def __init__(self, problem="classification", method="MCL", n_features=None, threshold=10, *,
                 n_permutations=200, max_pairs=50000, alpha=0.05, random_state=None):
        super().__init__(problem)
        self.method = self._set_method(method)
        self.n_features = n_features
        self.threshold = threshold
        self.n_permutations = n_permutations
        self.max_pairs = max_pairs
        self.alpha = alpha
        self.random_state = random_state
        self.support_values = None

    def _set_method(self, method=None):
        if type(method) is str:
            return validator.check_str("method", method, list(self.SUPPORT.keys()))
        else:
            raise TypeError(f"Your method needs to be a string.")

    @staticmethod
    def get_var(X):
        """
        Calculate the Variance values of data X
        """
        var = np.var(X, axis=0)
        return var

    @staticmethod
    def get_mcl(X):
        """
        Calculate the Variance Inflation Factor (VIF) values of data X
        """
        centered = X - X.mean(axis=0)
        norms = np.linalg.norm(centered, axis=0)
        standardized = centered / np.where(norms > 0, norms, 1)
        _, singular_values, right_vectors = np.linalg.svd(standardized, full_matrices=False)
        tolerance = np.finfo(float).eps * max(X.shape) * singular_values[0]
        keep = singular_values > tolerance
        vectors = right_vectors[keep]
        # A feature with a component outside the row space is exactly collinear.
        independent = np.isclose(np.sum(vectors ** 2, axis=0), 1.0, rtol=0, atol=1e-12)
        vif = np.sum((vectors / singular_values[keep, None]) ** 2, axis=0)
        return np.where(independent & (norms > 0), np.maximum(vif, 1.0), np.inf)

    @staticmethod
    def get_mad(X):
        """
        Calculate the Mean Absolute Difference values of data X
        """
        mad = np.sum(np.abs(X - np.mean(X, axis=0)), axis=0) / X.shape[0]
        return mad

    @staticmethod
    def get_dr(X):
        """
        Calculate the Dispersion Ratio values of data X
        """
        minimum = X.min(axis=0)
        positive = X + np.where(minimum <= -1, 1 - minimum, 1)
        log_values = np.log(positive)
        log_am = logsumexp(log_values, axis=0) - np.log(X.shape[0])
        return np.exp(log_am - log_values.mean(axis=0))

    def fit(self, X, y=None):
        X = check_array(X, dtype=float)
        if self.method == "GSR-FS":
            order, self.support_values, self.null_threshold_, self.adjusted_p_values_ = select_gsr_features(
                X, self.n_features, self.n_permutations, self.max_pairs, self.alpha, self.random_state
            )
            self.selection_order_ = order
            mask = np.zeros(X.shape[1], dtype=bool)
            mask[order] = True
            return self._set_feature_mask(mask)

        values = getattr(self, f"get_{self.method.lower()}")(X)
        lower_is_better = self.method == "MCL"
        if self.n_features is None:
            mask = values <= self.threshold if lower_is_better else values >= self.threshold
        else:
            count = validator.check_int("n_features", self.n_features, [1, X.shape[1]])
            order = np.argsort(values if lower_is_better else -values, kind="stable")
            mask = np.zeros(X.shape[1], dtype=bool)
            mask[order[:count]] = True
        self.support_values = values
        return self._set_feature_mask(mask)
