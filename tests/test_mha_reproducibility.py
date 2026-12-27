import csv
import random

import numpy as np
import pandas as pd
import pytest
from mealpy import TransferBinaryVar
from permetrics.classification import ClassificationMetric
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mafese import Data, FeatureSelectionProblem, MhaSelector, MultiMhaSelector


@pytest.fixture
def samples():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(64, 5))
    y = (X[:, 0] + 0.6 * X[:, 1] + rng.normal(size=64) > 0).astype(int)
    return X, y


@pytest.mark.parametrize("mode", ["single", "swarm", "thread", "process"])
def test_seeded_mha_repeats_with_stochastic_estimator(samples, mode):
    X, y = samples
    selector = MhaSelector(estimator="rf", estimator_paras={"n_estimators": 3, "max_depth": 2},
                           optimizer_paras={"epoch": 2, "pop_size": 8}, mode=mode, n_workers=2,
                           seed=np.int64(19), verbose=False)
    selector.fit(X, y)
    first_mask = selector.selected_feature_masks.copy()
    first_best = selector.get_best_information()
    first_history = selector.optimizer.history.list_global_best_fit.copy()
    first_split = selector.optimizer.problem.data.X_test.copy()
    estimator_seed = selector.optimizer.problem.estimator.random_state

    selector.fit(X, y)
    assert selector.seed_ == 19
    assert selector.optimizer.mode == mode
    assert estimator_seed == selector.optimizer.problem.estimator.random_state
    assert selector.get_best_information() == first_best
    np.testing.assert_array_equal(selector.selected_feature_masks, first_mask)
    np.testing.assert_array_equal(selector.optimizer.history.list_global_best_fit, first_history)
    np.testing.assert_array_equal(selector.optimizer.problem.data.X_test, first_split)


@pytest.mark.parametrize("random_state", [None, 37])
def test_seeded_mha_preserves_explicit_estimator_state(samples, random_state):
    X, y = samples
    forest = RandomForestClassifier(random_state=random_state, n_estimators=3)
    estimator = make_pipeline(StandardScaler(), forest)
    selector = MhaSelector(estimator=estimator, optimizer_paras={"epoch": 2, "pop_size": 8}, seed=9, verbose=False).fit(X, y)
    fitted_template = selector.optimizer.problem.estimator[-1]
    assert fitted_template.random_state is not None
    if random_state is not None:
        assert fitted_template.random_state == random_state
    assert forest.random_state == random_state

    data = Data(X, y)
    data.split_train_test()
    assert selector.evaluate(data=data, metrics=["AS"]) == selector.evaluate(data=data, metrics=["AS"])
    assert not hasattr(forest, "estimators_")


def test_seeded_mha_does_not_change_global_random_state(samples):
    X, y = samples
    py_state = random.getstate()
    numpy_state = np.random.get_state()
    selector = MhaSelector(estimator="tree", optimizer_paras={"epoch": 2, "pop_size": 8}, seed=9, verbose=False).fit(X, y)
    seed_split = selector.optimizer.problem.data.X_test.copy()
    selector.seed = 10
    selector.fit(X, y)
    assert not np.array_equal(selector.optimizer.problem.data.X_test, seed_split)
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert random.getstate() == py_state


def test_custom_problem_keeps_its_split_and_leaves_caller_state_untouched(samples):
    X, y = samples
    data = Data(X, y)
    data.split_train_test(random_state=7)
    forest = RandomForestClassifier(n_estimators=3)
    problem = FeatureSelectionProblem(bounds=TransferBinaryVar(n_vars=X.shape[1], name="my_var", all_zeros=False),
                                      minmax="max", data=data, estimator=forest, metric_class=ClassificationMetric,
                                      obj_name="AS", log_to="None")
    selector = MhaSelector(optimizer_paras={"epoch": 2, "pop_size": 8}, seed=9, verbose=False)
    first = selector.fit_transform(X, y, fs_problem=problem)
    np.testing.assert_array_equal(selector.fit_transform(X, y, fs_problem=problem), first)
    np.testing.assert_array_equal(selector.optimizer.problem.data.X_test, data.X_test)
    assert selector.optimizer.problem.estimator.random_state is not None
    assert problem.seed is None and forest.random_state is None


def test_multi_mha_matches_for_serial_and_parallel_trials(samples, tmp_path):
    X, y = samples
    selector = MultiMhaSelector(estimator="rf", estimator_paras={"n_estimators": 3, "max_depth": 2},
                                list_optimizers=["BaseGA", "OriginalWOA", "OriginalSOS"],
                                list_optimizer_paras=[{"epoch": 2, "pop_size": 8}] * 3,
                                mode="thread", n_workers=2, seed=19, verbose=False)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    selector.fit(X, y, n_trials=2, n_jobs=1, save_path=serial)
    first = selector.transform(X, all_models=True)
    first_summary = selector.trial_results_.copy()
    seeds = selector.list_seeds.copy()

    selector.fit(X, y, n_trials=2, n_jobs=2, save_path=parallel)
    pd.testing.assert_frame_equal(selector.trial_results_, first_summary)
    assert selector.list_seeds == seeds
    assert seeds[0] == 19 and seeds[0] != seeds[1]
    assert {model.get_name(): model.mode for model in selector.list_optimizers} == {
        "BaseGA": "thread", "OriginalWOA": "thread", "OriginalSOS": "single"
    }
    second = selector.transform(X, all_models=True)
    for trial, models in first.items():
        for name, transformed in models.items():
            np.testing.assert_array_equal(second[trial][name], transformed)
    for file in serial.iterdir():
        assert file.read_bytes() == (parallel / file.name).read_bytes()


class CountingProblem(FeatureSelectionProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls = 0

    def obj_func(self, solution):
        self.calls += 1
        columns = np.count_nonzero(self.decode_solution(solution)["my_var"])
        return [self.calls, self.calls, columns]


def test_multi_mha_resets_custom_problem_between_trials(samples):
    X, y = samples
    selector = MultiMhaSelector(list_optimizer_paras=[{"epoch": 2, "pop_size": 8}], seed=19, verbose=False)
    selector.fit(X, y, n_trials=2, save_results=False, fs_problem=CountingProblem)
    assert selector.trial_results_["best_fitness"].nunique() == 1


def test_multi_mha_can_replay_a_generated_seed(samples, tmp_path):
    X, y = samples
    selector = MultiMhaSelector(list_optimizer_paras=[{"epoch": 2, "pop_size": 8}], verbose=False)
    original = selector.fit_transform(X, y, n_trials=2, save_path=tmp_path)
    generated_seed = selector.seed_
    original_seeds = selector.list_seeds.copy()
    with (tmp_path / "best_fitness.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["run_seed"]) for row in rows] == [generated_seed] * 2
    assert [int(row["seed"]) for row in rows] == original_seeds

    replay = MultiMhaSelector(list_optimizer_paras=[{"epoch": 2, "pop_size": 8}], seed=generated_seed, verbose=False)
    np.testing.assert_array_equal(replay.fit_transform(X, y, n_trials=2, save_results=False), original)
    pd.testing.assert_frame_equal(replay.trial_results_, selector.trial_results_)


def test_one_feature_can_be_selected_and_exported(samples, tmp_path):
    X, y = samples
    X = X[:, :1]
    settings = {"epoch": 2, "pop_size": 8}
    selector = MhaSelector(optimizer_paras=settings, seed=19, verbose=False)
    np.testing.assert_array_equal(selector.fit_transform(X, y), X)
    assert selector.get_best_information()["n_columns"] == 1

    multi = MultiMhaSelector(list_optimizer_paras=[settings], seed=19, verbose=False)
    np.testing.assert_array_equal(multi.fit_transform(X, y, n_trials=1, save_path=tmp_path), X)
    assert (tmp_path / "solution-trial1.csv").is_file()


@pytest.mark.parametrize("seed", [True, -1, 0.5])
def test_mha_rejects_invalid_seeds(samples, seed):
    with pytest.raises(ValueError, match="seed must be"):
        MhaSelector(seed=seed).fit(*samples)
