#!/usr/bin/env python
# Created by "Thieu" at 17:18, 31/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from mafese.embedded.lasso import LassoSelector
from mafese.embedded.tree import TreeSelector


def test_LassoSelector_class():
    X = np.random.default_rng(42).random((100, 6))
    y = np.where(X[:, 0] > 0.5, "high", "low")
    feat_selector = LassoSelector(estimator_paras={"alpha": 0.05})
    X_selected = feat_selector.fit_transform(X, y)
    np.testing.assert_array_equal(feat_selector.selected_feature_indexes, [0])
    np.testing.assert_array_equal(X_selected, X[:, [0]])


def test_logistic_lasso_accepts_three_classes():
    X = np.random.default_rng(12).random((90, 4))
    y = np.digitize(X[:, 0], [1 / 3, 2 / 3])
    selector = LassoSelector(estimator="lr", estimator_paras={"random_state": 3, "max_iter": 1000}).fit(X, y)
    assert 0 in selector.selected_feature_indexes


def test_TreeSelector_class():
    X = np.random.default_rng(13).random((30, 6))
    y = X[:, 0] > 0.5
    feat_selector = TreeSelector(problem="classification", estimator="tree")
    X_selected = feat_selector.fit_transform(X, y)
    assert 0 in feat_selector.selected_feature_indexes
    assert X_selected.shape[1] == len(feat_selector.selected_feature_indexes)
