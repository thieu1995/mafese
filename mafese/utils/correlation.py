#!/usr/bin/env python
# Created by "Thieu" at 08:38, 25/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

"""
Refs:
1. https://docs.scipy.org/doc/scipy/reference/stats.html#correlation-functions
2. https://scikit-learn.org/stable/api/sklearn.feature_selection.html
"""

from math import ceil
from numbers import Integral, Real
import numpy as np
from sklearn.feature_selection import chi2, f_classif, mutual_info_classif
from sklearn.feature_selection import r_regression, f_regression, mutual_info_regression
from sklearn.metrics import pairwise_distances_chunked
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import check_random_state
from scipy import stats


def chi2_func(X, y):
    return chi2(X, y)[0]


def f_classification_func(X, y):
    return f_classif(X, y)[0]


def f_regression_func(X, y, center=True, force_finite=True):
    return f_regression(X, y, center=center, force_finite=force_finite)[0]


def kendall_func(X, y):
    return np.array([stats.kendalltau(X[:, f], y).correlation for f in range(X.shape[1])])


def spearman_func(X, y):
    return np.array([stats.spearmanr(X[:, f], y).correlation for f in range(X.shape[1])])


def point_func(X, y):
    return np.array([stats.pointbiserialr(X[:, f], y).correlation for f in range(X.shape[1])])


def gumbel_tail_func(X, y):
    """Score positive upper-tail dependence for a binary target.

    The higher ordered class is the positive class. Kendall's tau is
    invariant to the rank transform used to form the copula observations.
    """
    classes, labels = np.unique(y, return_inverse=True)
    if classes.size != 2:
        raise ValueError("GUMBEL requires a binary target with exactly two classes.")
    tau = kendall_func(X, labels)
    positive_tau = np.clip(np.where(np.isnan(tau), 0.0, tau), 0.0, 1.0)
    # Substituting 1 / theta = 1 - tau avoids the singularity at tau == 1.
    return -2 * np.expm1(-np.log(2) * positive_tau)


def select_bests(importance_scores=None, n_features=3):
    """
    Select features according to the k highest scores or percentile of the highest scores.

    Parameters
    ----------
    importance_scores : array-like of shape (n_features,)
        Scores of features.

    n_features : int, float. default=3
        Number of selected features.

        A fraction in (0, 1) is rounded up to a number of features. An integer
        is an absolute count between 1 and the number of input features.

    Returns
    -------
    mask: Number of top features to select.

    """
    scores = np.asarray(importance_scores)
    if isinstance(n_features, Real) and not isinstance(n_features, Integral):
        if not 0 < n_features < 1:
            raise ValueError("A fractional n_features must be in (0, 1).")
        n_features = ceil(n_features * scores.size)
    if isinstance(n_features, bool) or not isinstance(n_features, Integral) or not 1 <= n_features <= scores.size:
        raise ValueError(f"n_features must be an integer in [1, {scores.size}] or a fraction in (0, 1).")
    # Undefined scores are least useful. Positive infinity can be a valid F-score.
    ranked_scores = np.where(np.isnan(scores), -np.inf, scores)
    mask = np.zeros(scores.size, dtype=bool)
    mask[np.argsort(ranked_scores, kind="stable")[-n_features:]] = True
    return mask


def _relief_targets(y, problem, n_bins):
    if problem == "regression":
        if isinstance(n_bins, bool) or not isinstance(n_bins, Integral) or n_bins < 2:
            raise ValueError("n_bins must be an integer of at least 2.")
        edges = np.linspace(y.min(), y.max(), n_bins + 1)[1:-1]
        y = np.digitize(y, edges)
    return np.unique(y, return_inverse=True, return_counts=True)[1:]


def _relief_scores(X, labels, counts, n_neighbors, normalized, per_class):
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, Integral) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer.")
    scores = np.zeros(X.shape[1])
    if counts.size < 2:
        return scores

    start = 0
    for distances in pairwise_distances_chunked(X, metric="manhattan"):
        for row, row_distances in enumerate(distances, start):
            ordered = np.argsort(row_distances, kind="stable")
            ordered = ordered[ordered != row]
            label = labels[row]
            hits = ordered[labels[ordered] == label][:n_neighbors]
            if hits.size:
                scores -= np.abs(X[hits] - X[row]).mean(axis=0)

            if per_class:
                for other in range(counts.size):
                    if other != label:
                        misses = ordered[labels[ordered] == other][:n_neighbors]
                        weight = counts[other] / (len(labels) - counts[label])
                        scores += weight * np.abs(X[misses] - X[row]).mean(axis=0)
            else:
                miss = ordered[labels[ordered] != label][0]
                scores += np.abs(X[miss] - X[row])
        start += len(distances)
    return scores / len(labels) if normalized else scores


def relief_func(X, y, n_neighbors=5, n_bins=10, problem="classification", normalized=True, **kwargs):
    """Score features by the difference between the nearest hit and nearest miss.

    Use every row and scale feature differences by the training feature ranges.
    For regression, use equal-width target bins as classes.
    """
    labels, counts = _relief_targets(y, problem, n_bins)
    return _relief_scores(MinMaxScaler().fit_transform(X), labels, counts, 1, normalized, per_class=False)


def relief_f_func(X, y, n_neighbors=5, n_bins=10, problem="classification", normalized=True, **kwargs):
    """Score features with Relief-F using up to n_neighbors hits and misses per class."""
    labels, counts = _relief_targets(y, problem, n_bins)
    return _relief_scores(MinMaxScaler().fit_transform(X), labels, counts, n_neighbors, normalized, per_class=True)


def vls_relief_f_func(X, y, n_neighbors=5, n_bins=10, problem="classification", normalized=True, random_state=None, **kwargs):
    """Run Relief-F on random feature subsets and retain each feature's maximum score.

    A random partition covers every feature. Additional random subsets give
    features opportunities to be evaluated with different neighbors.
    """
    X = MinMaxScaler().fit_transform(X)
    labels, counts = _relief_targets(y, problem, n_bins)
    n_features = X.shape[1]
    size = ceil(np.sqrt(n_features))
    rng = check_random_state(random_state)
    order = rng.permutation(n_features)
    subsets = [order[start:start + size] for start in range(0, n_features, size)]
    if size < n_features:
        subsets.extend(rng.choice(n_features, size, replace=False) for _ in range(max(0, 10 - len(subsets))))

    scores = np.full(n_features, -np.inf)
    for subset in subsets:
        subset_scores = _relief_scores(X[:, subset], labels, counts, n_neighbors, normalized, per_class=True)
        scores[subset] = np.maximum(scores[subset], subset_scores)
    return scores
