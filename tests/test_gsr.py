import numpy as np
import pytest

from mafese import UnsupervisedSelector
from mafese.utils.gsr import _sample_pairs


@pytest.mark.parametrize("n_samples", [41, 42])
def test_gsr_prefers_distinct_geometries_and_ignores_labels(n_samples):
    rng = np.random.default_rng(42)
    first, second, noise = rng.normal(size=(3, n_samples))
    X = np.column_stack((first, first, second, second + 0.03 * noise, noise, np.ones(n_samples)))
    selector = UnsupervisedSelector(method="GSR-FS", n_features=2, n_permutations=32, max_pairs=170, random_state=8)
    selected = selector.fit_transform(X)
    order = selector.selection_order_.copy()
    scores = selector.support_values.copy()
    np.testing.assert_array_equal(selector.fit_transform(X, rng.permutation(n_samples)), selected)
    np.testing.assert_array_equal(selector.selection_order_, order)
    np.testing.assert_allclose(selector.support_values, scores)
    assert len(set(order) & {0, 1}) == 1
    assert len(set(order) & {2, 3}) == 1
    assert scores[-1] == 0
    assert np.all((selector.adjusted_p_values_ > 0) & (selector.adjusted_p_values_ <= 1))


def test_gsr_automatic_cutoff_can_return_an_empty_subset():
    X = np.ones((12, 3))
    selector = UnsupervisedSelector(method="GSR-FS", n_permutations=16, random_state=1)
    assert selector.fit_transform(X).shape == (12, 0)
    assert selector.null_threshold_ == 0
    np.testing.assert_array_equal(selector.adjusted_p_values_, np.ones(3))


def test_gsr_automatic_cutoff_matches_reference_on_two_correlated_groups():
    first, second, noise = np.random.default_rng(42).normal(size=(3, 41))
    X = np.column_stack((first, first, second, second + 0.03 * noise, noise, np.ones(41)))
    selector = UnsupervisedSelector(method="GSR-FS", n_permutations=32, max_pairs=170, random_state=8).fit(X)
    np.testing.assert_array_equal(selector.selection_order_, [2, 0])
    assert selector.null_threshold_ == pytest.approx(2.148224834974)


def test_gsr_fixed_count_can_retain_every_column_with_a_small_pair_budget():
    X = np.arange(12.0).reshape(4, 3)
    selector = UnsupervisedSelector(method="GSR-FS", n_features=3, max_pairs=1, n_permutations=4, random_state=42)
    np.testing.assert_array_equal(selector.fit_transform(X), X)


@pytest.mark.parametrize("n_samples", [8, 9])
def test_gsr_balanced_pair_sampling_is_nested_and_without_replacement(n_samples):
    a, b = _sample_pairs(n_samples, 12, np.random.default_rng(5))
    left, right = _sample_pairs(n_samples, 20, np.random.default_rng(5))
    np.testing.assert_array_equal(a, left[:12])
    np.testing.assert_array_equal(b, right[:12])
    assert len(set(zip(left, right))) == 20
    assert np.all(left < right)
    participation = np.bincount(np.r_[left, right], minlength=n_samples)
    assert np.ptp(participation) <= 2


@pytest.mark.parametrize("parameters", [{"n_features": 0}, {"n_permutations": 1}, {"max_pairs": 0}, {"alpha": 1}])
def test_gsr_rejects_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        UnsupervisedSelector(method="GSR-FS", **parameters).fit(np.ones((6, 3)))
