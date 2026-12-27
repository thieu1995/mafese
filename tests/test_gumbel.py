import numpy as np
import pytest

from mafese import FilterSelector


def test_gumbel_upper_tail_scores_match_kendall_mapping():
    X = np.array([[0, 0, 1, 7], [0, 1, 1, 7], [1, 2, 0, 7], [1, 3, 0, 7]])
    selector = FilterSelector(method="GUMBEL", n_features=2)
    selected = selector.fit_transform(X, ["low", "low", "positive", "positive"])
    expected = [1, 2 - 2 ** (1 - np.sqrt(2 / 3)), 0, 0]
    np.testing.assert_allclose(selector.feature_scores_, expected, atol=1e-14)
    np.testing.assert_array_equal(selector.selected_feature_indexes, [0, 1])
    np.testing.assert_array_equal(selected, X[:, :2])


@pytest.mark.parametrize("target", [[0, 0, 0], [0, 1, 2]])
def test_gumbel_rejects_nonbinary_targets(target):
    with pytest.raises(ValueError, match="requires a binary target"):
        FilterSelector(method="GUMBEL", n_features=1).fit([[0], [1], [2]], target)
