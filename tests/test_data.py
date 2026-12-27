import numpy as np
import pytest
from sklearn.base import clone

from mafese import Data, DataTransformer, get_dataset


def test_get_dataset_reports_unknown_name_and_loads_bundled_data():
    with pytest.raises(ValueError, match="Unknown dataset.*Iris"):
        get_dataset("missing")
    data = get_dataset("Iris")
    assert data.name == "Iris"
    assert data.X.shape == (150, 4)


def test_non_inplace_split_keeps_data_unchanged():
    data = Data(np.arange(20).reshape(10, 2), np.arange(10))
    X_train, X_test, y_train, y_test = data.split_train_test(train_size=0.9, shuffle=False, inplace=False)
    assert data.X_train is None
    np.testing.assert_array_equal(X_train, data.X[:-1])
    np.testing.assert_array_equal(X_test, data.X[-1:])
    np.testing.assert_array_equal(y_train, data.y[:-1])
    np.testing.assert_array_equal(y_test, data.y[-1:])


def test_scale_preserves_one_sample_and_encodes_one_label():
    scaled, _ = Data.scale([[1, 5, 8]])
    assert scaled.shape == (1, 3)
    labels, _ = Data.encode_label(["one"])
    np.testing.assert_array_equal(labels, [0])


@pytest.mark.parametrize("lmbda", [None, 0, 2])
def test_yeo_johnson_round_trip_for_signed_values(lmbda):
    X = np.array([[-3.5, -0.5], [0.0, 0.5], [1.5, 3.5]])
    transformer = clone(DataTransformer("yeo-johnson", {"lmbda": lmbda}))
    transformed = transformer.fit_transform(X)
    np.testing.assert_allclose(transformer.inverse_transform(transformed), X)
