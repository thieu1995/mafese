#!/usr/bin/env python
# Created by "Thieu" at 23:33, 21/05/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from mafese.utils.encoder import LabelEncoder
from mafese.utils.scaler import DataTransformer


class Data:
    """
    The structure of our supported Data class

    Parameters
    ----------
    X : np.ndarray
        The features of your data

    y : np.ndarray
        The labels of your data
    """

    SUPPORT = {
        "scaler": list(DataTransformer.SUPPORTED_SCALERS.keys())
    }

    def __init__(self, X=None, y=None, name="Unknown"):
        self.X = X
        self.y = y
        self.name = name
        self.X_train, self.y_train, self.X_test, self.y_test = None, None, None, None

    @staticmethod
    def scale(X, scaling_methods=('standard', ), list_dict_paras=None):
        X = np.asarray(X)
        if X.ndim == 1:
            X = np.reshape(X, (-1, 1))
        if X.ndim != 2:
            raise TypeError(f"Invalid X data type. It should be array-like with shape (n samples, m features)")
        scaler = DataTransformer(scaling_methods=scaling_methods, list_dict_paras=list_dict_paras)
        data = scaler.fit_transform(X)
        return data, scaler

    @staticmethod
    def encode_label(y):
        y = np.asarray(y)
        if y.ndim == 2 and 1 in y.shape:
            y = y.ravel()
        if y.ndim != 1:
            raise TypeError(f"Invalid y data type. It should be a vector / array-like with shape (n samples,)")
        scaler = LabelEncoder()
        data = scaler.fit_transform(y)
        return data, scaler

    def split_train_test(self, test_size=None, train_size=None,
                         random_state=41, shuffle=True, stratify=None, inplace=True):
        """
        Split the data using scikit-learn. The default test proportion is 0.2
        when neither size is supplied. With inplace=False, return
        (X_train, X_test, y_train, y_test) without storing the split.
        """
        if test_size is None and train_size is None:
            test_size = 0.2
        split = train_test_split(self.X, self.y, test_size=test_size, train_size=train_size, random_state=random_state,
                                 shuffle=shuffle, stratify=stratify)
        if not inplace:
            return tuple(split)
        self.X_train, self.X_test, self.y_train, self.y_test = split

    def set_train_test(self, X_train=None, y_train=None, X_test=None, y_test=None):
        """
        Function use to set your own X_train, y_train, X_test, y_test in case you don't want to use our split function

        Parameters
        ----------
        X_train : np.ndarray
        y_train : np.ndarray
        X_test : np.ndarray
        y_test : np.ndarray
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        return self


def get_dataset(dataset_name):
    """
    Helper function to retrieve the data

    Parameters
    ----------
    dataset_name : str
        Name of the dataset

    Returns
    -------
    data: Data
        The instance of Data class, that hold X and y variables.

    Raises
    ------
    ValueError
        If the dataset name is unknown. The error lists the available names.
    """
    root = Path(__file__).resolve().parents[1] / "data"
    datasets = {path.stem: path for path in root.glob("*/*.csv")}
    if not isinstance(dataset_name, str) or dataset_name not in datasets:
        raise ValueError(f"Unknown dataset {dataset_name!r}. Available datasets: {', '.join(sorted(datasets))}")
    frame = pd.read_csv(datasets[dataset_name], header=None)
    return Data(frame.iloc[:, :-1].to_numpy(), frame.iloc[:, -1].to_numpy(), name=dataset_name)
