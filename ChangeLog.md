# 📋 Changelog

## 🚀 1.1.0 · 2026-12-27

This release improves repeatability for metaheuristic feature selection and adds two methods published in 2026. It supports Python 3.8 and newer and requires Mealpy 3.1.0 or a later 3.x release.

### 🧪 New feature selection methods

- **Gumbel upper-tail filter** ranks numerical features by their positive upper-tail association with a binary target. Use `FilterSelector(method="GUMBEL")`. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13077058/)
- **Geometry-Supported Residual Feature Selection (GSR-FS)** uses sample-pair geometry and permutation calibration to select nonredundant features without labels. Use `UnsupervisedSelector(method="GSR-FS")` with a fixed feature count or automatic stopping. [Paper](https://doi.org/10.3390/a19110966)

### 🎲 Reproducibility and parallel trials

- A single seed controls Mealpy, the internal validation split, and unset estimator random states, including nested pipeline steps. Explicit estimator seeds take precedence. `seed_` records the generated seed when `seed=None`.
- `MultiMhaSelector` gives each trial independent optimizer and problem state, with matched trial seeds across optimizers. Trial-level process scheduling now supports work across optimizers. In-memory results and `best_fitness.csv` record the seeds and actual execution mode.
- Fitness evaluation clones estimators so worker threads can evaluate different masks independently. Both MHA selectors now handle one-column input and report the correct feature count.

### 🐛 Fixes and migration notes

- Keep feature masks and column indices in sync after `fit_transform()`. Forward cross-validation and scoring options in `SequentialSelector` and default `RecursiveSelector` to Random Forest.
- Rank signed correlations by magnitude, round feature fractions up, and fix neighbor scoring for the Relief family. Handle singular variance-inflation calculations and signed values in the dispersion ratio and Yeo–Johnson transform.
- Respect `inplace=False` for data splits. `get_dataset()` raises `ValueError` for unknown datasets. `MultiMhaSelector.fit(..., save_results=False)` keeps results in memory and skips CSV output.
- The internal split now follows the MHA selector seed. Feature subsets and scores from earlier versions may differ even when the optimizer seed is the same.

### 🛠️ Compatibility, packaging and documentation

- Test Python 3.8 through 3.14 and build the Sphinx documentation in GitHub Actions. Update package builds, image exports, runnable examples, notebooks and reference links.
- Ship all 54 datasets in the wheel and source distribution.

## Version 1.0.0

+ Update requirements `mealpy` from `2.5.4` to `3.0.2` and `permetrics` from `1.4.2` to `2.0.0`
+ Update citation and manifest
+ Update `validator` module with broader types.
+ Update `scaler` module.
+ Update `encoder` module with `ObjectiveScaler` class.
+ Update `MhaSelector` with different parameters order and different parameter names.
+ Update `MultiMhaSelector` with different parameters order and different parameter names.
+ Update `fit()` method in `MhaSelector` and `MultiMhaSelector`.
+ Update Github action workflows, documentation, examples, and tests.

---------------------------------------------------------------------

## Version 0.2.0

+ Add scaler module
+ Add DataTransformer class, that can handle the feature scaling for data
+ Set up a strict requirement for mealpy version 2.5.4

---------------------------------------------------------------------

## Version 0.1.9

+ Add more Optimizers in MhaSelector and MultiMhaSelector 
+ Add more Regression and Classification objectives for fitness function
+ Add more Regression and Classification metrics for evaluate() function 
+ Update logo and documents
+ Add more examples

---------------------------------------------------------------------

## Version 0.1.8

+ Fix bug load data from library.


---------------------------------------------------------------------

## Version 0.1.7

+ Remove some unknown datasets
+ Fix bug name in Kendall and Spearman functions of FilterSelector 
+ Add Relief-based family to FilterSelector 
  + Relief Original 
  + Relief-F 
  + VLS-Relief-F: Very Large Scale ReliefF 
+ Remove rtf transfer function in MhaSelector
+ Update save results file of MultiMhaSelector's evaluate() function.
+ Update examples for some Selector class

---------------------------------------------------------------------

## Version 0.1.6

+ Rename some public functions to private functions
+ Add MultiMhaSelector class
+ Add Matplotlib library and support visualization for MultiMhaSelector class
+ Add dependency plotly>=5.10.0 and kaleido >=0.2.1
+ Update examples for some Selector class
+ Replace evaluator module by evaluate method in Selector class.

---------------------------------------------------------------------

## Version 0.1.5

+ Add more regression and classification datasets
+ Update documents, examples, test
+ Remove matplotlib dependency

---------------------------------------------------------------------

## Version 0.1.4

+ Add Unsupervised-based methods:
  - "VAR": Variance Threshold method
  - "MAD": Mean Absolute Difference
  - "DR": Dispersion Ratio
  - "MCL": Multicollinearity method based on Variance Inflation Factor (VIF) value
+ Update documents, examples, test
+ Remove matplotlib dependency

---------------------------------------------------------------------


## Version 0.1.3

+ Relocate regression and classification datasets
+ Add Embedded Feature Selection:
  + Regularization methods (lasso-based)
  + Tree-based methods
+ Update documents, examples, test

---------------------------------------------------------------------


## Version 0.1.2

+ Add transfer utility
+ Add mealpy_util wrapper
+ Add MhaSelector class that holds all Metaheuristic Algorithm for Feature Selector
+ Add examples, tests, docs for MhaSelector class 
+ Update Data class 

---------------------------------------------------------------------

## Version 0.1.1

+ Add Github Action
+ Add citation
+ Add tests
+ Add docs
+ Rename classes:
  + Sequential to SequentialSelector
  + Recursive to RecursiveSelector
  + Filter to FilterSelector

---------------------------------------------------------------------

## Version 0.1.0 (First version)

+ Add project, Selector class, utils module.
+ Add wrapper module:
  + sequential-based
  + recursive-based
+ Add filter-based module.
+ Add examples
+ Add infors (ChangeLog.md, MANIFEST.in, LICENSE, README.md, requirements.txt)

