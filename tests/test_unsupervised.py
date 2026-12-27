#!/usr/bin/env python
# Created by "Thieu" at 09:54, 01/06/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from mafese.unsupervised import UnsupervisedSelector


def test_UnsupervisedSelector_class():
    X = np.random.default_rng(42).random((10, 6))
    n_features = 3
    feat_selector = UnsupervisedSelector(problem="classification", method="MCL", n_features=3)
    feat_selector.fit(X)
    X_selected = feat_selector.transform(X)
    assert X_selected.shape[1] == n_features
    assert len(feat_selector.selected_feature_indexes) == n_features


def test_multicollinearity_handles_dependent_and_constant_columns():
    X = np.array([[0, 0, 0, 1], [1, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]])
    selector = UnsupervisedSelector(method="MCL").fit(X)
    np.testing.assert_array_equal(selector.selected_feature_indexes, [2])
    np.testing.assert_allclose(selector.support_values, [np.inf, np.inf, 1, np.inf])
    selector = UnsupervisedSelector(method="MCL", n_features=1).fit(X[:, [2]])
    np.testing.assert_allclose(selector.support_values, [1])


def test_dispersion_ratio_is_finite_for_long_signed_columns():
    X = np.tile([[-3.0, 25.0], [4.0, 50.0]], (1000, 1))
    selector = UnsupervisedSelector(method="DR", n_features=2).fit(X)
    expected = [4.5 / np.sqrt(8), 38.5 / np.sqrt(26 * 51)]
    np.testing.assert_allclose(selector.support_values, expected)
    np.testing.assert_array_equal(selector.transform(X), X)
