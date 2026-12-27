#!/usr/bin/env python
# Created by "Thieu" at 14:16, 25/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from mafese.filter import FilterSelector
from mafese.utils.correlation import select_bests


def test_FilterSelector_class():
    X = np.random.default_rng(42).random((30, 6))
    y = X[:, 0] > 0.5
    n_features = 3
    feat_selector = FilterSelector(problem="classification", method="ANOVA", n_features=3)
    feat_selector.fit(X, y)
    X_selected = feat_selector.transform(X)
    assert X_selected.shape[1] == n_features
    assert len(feat_selector.selected_feature_indexes) == n_features


def test_filter_ranks_negative_correlation_and_validates_transform():
    y = np.arange(6)
    X = np.column_stack((-y, [1, 0, 1, 0, 1, 0]))
    selector = FilterSelector(problem="regression", method="PEARSON", n_features=1)
    with pytest.raises(NotFittedError):
        selector.transform(X)
    np.testing.assert_array_equal(selector.fit_transform(X.tolist(), y), X[:, [0]])
    with pytest.raises(ValueError, match="2 features"):
        selector.transform(X[:, :1])


def test_filter_excludes_undefined_scores_and_rounds_fraction_up():
    mask = select_bests([np.nan, 0, np.inf, 2], n_features=0.5)
    np.testing.assert_array_equal(mask, [False, False, True, True])


@pytest.mark.parametrize("method", ["RELIEF", "RELIEF-F", "VLS-RELIEF-F"])
def test_relief_family_handles_labels_and_small_classes(method):
    y = np.repeat(["a", "b", "c"], 2)
    X = np.column_stack((np.repeat([0, 10, 20], 2), np.tile([0, 1], 3)))
    selector = FilterSelector(method=method, n_features=1, n_neighbors=5, random_state=8)
    selector.fit(X, y)
    np.testing.assert_array_equal(selector.selected_feature_indexes, [0])
    assert selector.feature_scores_[0] > 0 > selector.feature_scores_[1]
