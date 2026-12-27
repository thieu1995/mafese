#!/usr/bin/env python
# Created by "Thieu" at 14:15, 25/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from mafese.wrapper.sequential import SequentialSelector
from mafese.wrapper.recursive import RecursiveSelector
from mafese.wrapper.mha import MhaSelector

np.random.seed(41)


def test_SequentialSelector_class():
    X = np.random.rand(10, 6)
    y = np.random.randint(0, 2, size=10)
    n_features = 3
    feat_selector = SequentialSelector(problem="regression", estimator="knn", n_features=n_features, direction="forward",
                                       scoring="neg_mean_squared_error", cv=2, n_jobs=1)
    X_selected = feat_selector.fit_transform(X, y)
    assert X_selected.shape[1] == n_features
    assert len(feat_selector.selected_feature_indexes) == n_features
    assert feat_selector.selector.scoring == "neg_mean_squared_error"
    assert feat_selector.selector.cv == 2
    assert feat_selector.selector.n_jobs == 1


def test_RecursiveSelector_class():
    X = np.random.rand(10, 6)
    y = np.random.randint(0, 2, size=10)
    n_features = 3
    feat_selector = RecursiveSelector(problem="classification", n_features=3, estimator_paras={"n_estimators": 8})
    X_selected = feat_selector.fit_transform(X, y)
    assert X_selected.shape[1] == n_features
    assert len(feat_selector.selected_feature_indexes) == n_features


def test_MhaSelector_class():
    X = np.random.rand(100, 6)
    y = np.random.randint(0, 2, size=100)
    feat_selector = MhaSelector(problem="classification", obj_name="AS",
                                estimator="knn", estimator_paras=None,
                                optimizer="OriginalWOA", optimizer_paras=None,
                                mode='single', n_workers=None, termination=None, seed=42, verbose=True)
    feat_selector.fit(X, y)
    X_selected = feat_selector.transform(X)
    assert X_selected.shape[1] == len(feat_selector.selected_feature_indexes)
