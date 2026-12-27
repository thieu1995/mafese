
<p align="center">
<img style="max-width:100%;" 
src="https://thieu1995.github.io/post/2023-08/mafese-02.png" 
alt="MAFESE"/>
</p>

---

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/mafese)](https://github.com/thieu1995/mafese/releases)
[![Wheel](https://img.shields.io/pypi/wheel/mafese.svg)](https://pypi.org/project/mafese/)
[![PyPI version](https://badge.fury.io/py/mafese.svg)](https://badge.fury.io/py/mafese)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/mafese.svg)
![PyPI - Downloads](https://img.shields.io/pypi/dm/mafese.svg)
[![Downloads](https://static.pepy.tech/badge/mafese)](https://pepy.tech/projects/mafese)
[![Run Tests](https://github.com/thieu1995/mafese/actions/workflows/test.yml/badge.svg)](https://github.com/thieu1995/mafese/actions/workflows/test.yml)
[![Documentation Status](https://app.readthedocs.org/projects/mafese/badge/?version=latest)](https://mafese.readthedocs.io/en/latest/?badge=latest)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-orange)](https://t.me/+fRVCJGuGJg1mNDg1)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.future.2024.06.006-blue)](https://doi.org/10.1016/j.future.2024.06.006)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-yellow.svg)](https://www.gnu.org/licenses/gpl-3.0)


---

**MAFESE (Metaheuristic Algorithms for FEature SElection)** is the **largest open-source Python library** dedicated to 
the feature selection (FS) problem using metaheuristic algorithms. It contains filter, wrapper, embedded, and unsupervised-based methods with modern optimization techniques.
Whether you're tackling classification or regression tasks, MAFESE helps automate and enhance feature selection to improve model performance.

---

## 🔥 Key Features

* **🆓 Free software:** GNU General Public License (GPL) V3 license
* **🔄 Total Wrapper-based (Metaheuristic Algorithms):** > 200 methods
* **📊 Filter methods:** ANOVA, mutual information, correlation and Relief variants
* **🌳 Total Embedded-based (Tree and Lasso):** > 10 methods
* **🔍 Unsupervised methods:** variance, mean absolute deviation, dispersion ratio, VIF and GSR-FS
* **📂 Built-in Datasets:** 54 (47 classification, 7 regression)
* **📈 Total performance metrics:** ≥ 61 (45 regressions and 16 classifications)
* **⚙️ Total objective functions (as fitness functions):** ≥ 61 (45 regressions and 16 classifications)
* **📖 Documentation:** [https://mafese.readthedocs.io/en/latest/](https://mafese.readthedocs.io/en/latest/)
* **🐍 Python versions:** 3.8 and newer, tested through 3.14
* **📦 Dependencies:** `numpy`, `scipy`, `scikit-learn`, `pandas`, `mealpy>=3.1.0`, `permetrics`, `plotly`, `kaleido`


## 🎯 Goals
MAFESE provides all state-of-the-art feature selection (FS) methods:

* 🧠 Unsupervised-based FS

* 🔎 Filter-based FS

* 🌲 Embedded-based FS
  * Regularization (Lasso-based)
  * Tree-based methods

* ⚙️ Wrapper-based FS

  * Sequential-based: forward and backward
  * Recursive-based
  * MHA-based: Metaheuristic Algorithms


## 📝 Citation

Please include these citations if you plan to use this incredible library:

```bibtex
@article{van2024feature,
  title={Feature selection using metaheuristics made easy: Open source MAFESE library in Python},
  author={Van Thieu, Nguyen and Nguyen, Ngoc Hung and Heidari, Ali Asghar},
  journal={Future Generation Computer Systems},
  year={2024},
  publisher={Elsevier},
  doi={10.1016/j.future.2024.06.006},
  url={https://doi.org/10.1016/j.future.2024.06.006},
}

@article{van2023mealpy,
  title={MEALPY: An open-source library for latest meta-heuristic algorithms in Python},
  author={Van Thieu, Nguyen and Mirjalili, Seyedali},
  journal={Journal of Systems Architecture},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.sysarc.2023.102871}
}
```

## Installation

Install the latest release from PyPI:

```bash
$ pip install mafese
```

After installation, check the version:

```bash
$ python
>>> import mafese
>>> mafese.__version__
```


## 🚀 Quick Start

Select two features from the training split, then apply the same selection to the test split.

```python
from mafese import FilterSelector, get_dataset

data = get_dataset("Iris")
data.split_train_test(test_size=0.2, stratify=data.y)

selector = FilterSelector(method="ANOVA", n_features=2)
X_train = selector.fit_transform(data.X_train, data.y_train)
X_test = selector.transform(data.X_test)

print(selector.selected_feature_indexes)
print(X_train.shape, X_test.shape)
print(selector.evaluate(estimator="svm", data=data, metrics=["AS", "PS", "RS"]))
```

To use your own data, replace the dataset call with `Data(X, y)`, where each row of
`X` is an observation and `y` holds the corresponding targets. Fit any preprocessing
on the training split and apply it to the test split.

The selectors below share the same training inputs. `UnsupervisedSelector` uses
only the feature matrix. `MultiMhaSelector` can return every optimizer and trial
with `transform(X, all_models=True)`.

```python
from mafese import (
    LassoSelector, MhaSelector, MultiMhaSelector, RecursiveSelector,
    SequentialSelector, TreeSelector, UnsupervisedSelector,
)

unsupervised = UnsupervisedSelector(method="VAR", n_features=2)
lasso = LassoSelector(estimator="lr")
tree = TreeSelector(estimator="tree")
sequential = SequentialSelector(estimator="knn", n_features=2)
recursive = RecursiveSelector(estimator="rf", n_features=2)
mha = MhaSelector(optimizer="BaseGA", optimizer_paras={"epoch": 5, "pop_size": 10}, seed=42)
multi = MultiMhaSelector(
    list_optimizers=("BaseGA", "OriginalWOA"),
    list_optimizer_paras=[{"epoch": 5, "pop_size": 10}] * 2,
    seed=42,
)
```

For more usage examples, see the [examples directory](https://github.com/thieu1995/mafese/tree/main/examples).

Set `seed` on `MhaSelector` or `MultiMhaSelector` to reproduce the optimizer,
validation split and estimator's unset random states. With `seed=None`, reuse
`selector.seed_` to replay a run. With `MultiMhaSelector`, `n_jobs` controls
parallel trials and `mode` controls how each optimizer evaluates its population.
See the [reproducibility guide](docs/source/pages/reproducibility.rst).

Use `FilterSelector(method="GUMBEL", n_features=2)` to rank features by
positive upper-tail association with a binary target. [Gumbel copula study (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13077058/)

Use `UnsupervisedSelector(method="GSR-FS", n_features=2, random_state=42)`
to select structurally distinct features from unlabelled data. Leave
`n_features=None` to use the permutation cutoff. [GSR-FS study (2026)](https://doi.org/10.3390/a19110966)

Static image export with `MultiMhaSelector` uses Kaleido. With Kaleido 1.x,
install Chrome or Chromium as described in the [Plotly export guide](https://plotly.com/python/static-image-export/).


## ❓ Troubleshooting

1. Where do I find the supported metrics like above ["AS", "PS", "RS"]. What is that?

You can find it here: https://github.com/thieu1995/permetrics or use this 

```python
from mafese import MhaSelector 

print(MhaSelector.SUPPORTED_REGRESSION_METRICS)
print(MhaSelector.SUPPORTED_CLASSIFICATION_METRICS)
```

2. How do I know my Selector support which estimator? which methods?

```python
print(selector.SUPPORT)
```
Or you better read the document from: https://mafese.readthedocs.io/en/latest/

3. How do I split a classification dataset with small classes?

   Use `data.split_train_test(test_size=0.2, stratify=data.y)` when each class has
   enough samples for both splits. If you resample the training data, do it after
   splitting and leave the test data untouched.


## 📞 Community & Support

- 📖 [Official Source Code](https://github.com/thieu1995/mafese)
- 📖 [Official Releases](https://pypi.org/project/mafese/)
- 📖 [Official Docs](https://mafese.readthedocs.io/)
- 💬 [Telegram Chat](https://t.me/+fRVCJGuGJg1mNDg1)
- 🐛 [Report Issues](https://github.com/thieu1995/mafese/issues)
- 🔄 [Changelog](https://github.com/thieu1995/mafese/blob/main/ChangeLog.md)


---

Developed by: [Thieu](mailto:nguyenthieu2102@gmail.com?Subject=Mafese_QUESTIONS) @ 2023
