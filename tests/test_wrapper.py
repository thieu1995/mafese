#!/usr/bin/env python
# Created by "Thieu" at 14:15, 25/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import pytest
from mealpy import GA
from mafese import Data
from mafese.wrapper.sequential import SequentialSelector
from mafese.wrapper.recursive import RecursiveSelector
from mafese.wrapper.mha import MhaSelector, MultiMhaSelector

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
    feat_selector = MhaSelector(optimizer="OriginalWOA", optimizer_paras={"epoch": 2, "pop_size": 8},
                                seed=42, verbose=False)
    X_selected = feat_selector.fit_transform(X, y)
    assert 0 < X_selected.shape[1] == feat_selector.get_best_information()["n_columns"]
    expected_fitness = (0.9 * feat_selector.get_best_information()["obj"]) - (0.1 * X_selected.shape[1] / X.shape[1])
    assert feat_selector.get_best_information()["fit"] == pytest.approx(expected_fitness)
    np.testing.assert_array_equal(feat_selector.fit_transform(X, y), X_selected)


def test_optimizer_instance_keeps_caller_parameters_and_uses_callable_transfer():
    X = np.random.default_rng(42).random((100, 4))
    y = X[:, 0] > 0.5
    optimizer = GA.BaseGA(epoch=2, pop_size=8)
    parameters = {"name": "my-ga", "pop_size": 10}
    selector = MhaSelector(optimizer=optimizer, optimizer_paras=parameters, mode="thread", n_workers=2,
                           seed=42, verbose=False)
    selector.fit(X, y, transfer_func=np.ones_like)
    assert optimizer.get_name() == "my-ga"
    assert parameters == {"name": "my-ga", "pop_size": 10}
    assert selector.selected_feature_indexes.size > 0


def test_multi_mha_transform_defaults_and_optional_csv_files(tmp_path):
    X = np.random.default_rng(42).random((100, 4))
    y = X[:, 0] > 0.5
    output = tmp_path / "output"
    selector = MultiMhaSelector(list_optimizers=["OriginalWOA", "BaseGA"],
                                list_optimizer_paras=[{"epoch": 2, "pop_size": 8, "name": "woa"},
                                                      {"epoch": 1, "pop_size": 8}],
                                seed=42, verbose=False)
    selected = selector.fit_transform(X, y, n_trials=2, n_jobs=1, save_path=output, save_results=False)
    assert not output.exists()
    np.testing.assert_array_equal(selected, selector.transform(X, model="OriginalWOA"))
    np.testing.assert_array_equal(selected, selector.transform(X, all_models=True)["trial1"]["woa"])

    selector.fit(X, y, n_trials=1, n_jobs=2, save_path=output)
    assert (output / "convergence-trial1.csv").is_file()
    assert (output / "solution-trial1.csv").is_file()
    data = Data(X, y)
    data.split_train_test()
    scores = selector.evaluate(data=data, metrics=["AS"])
    assert scores.shape == (2, 4)
    assert (output / "evaluation_results.csv").is_file()
