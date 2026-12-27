#!/usr/bin/env python
# Created by "Thieu" at 16:22, 25/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from numbers import Integral
import numpy as np
import pandas as pd
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
from functools import partial
import concurrent.futures as parallel
from mealpy import TransferBinaryVar, get_optimizer_by_class, get_all_optimizers, Optimizer
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_X_y
from mafese.selector import Selector
from mafese.utils import validator
from mafese.utils.estimator import get_general_estimator
from mafese.utils.mealpy_util import FeatureSelectionProblem, _decode_feature_mask
from mafese.utils.data_loader import Data
from mafese.utils.evaluator import get_metrics, get_all_regression_metrics, get_all_classification_metrics
from permetrics.regression import RegressionMetric
from permetrics.classification import ClassificationMetric
import plotly.express as px


def _seeded_estimator(estimator, random_state):
    estimator = clone(estimator, safe=False)
    if callable(getattr(estimator, "get_params", None)) and callable(getattr(estimator, "set_params", None)):
        states = {name: random_state for name, value in estimator.get_params(deep=True).items()
                  if value is None and name.split("__")[-1] == "random_state"}
        if states:
            estimator.set_params(**states)
    return estimator


class _MetaheuristicSelector(Selector):
    SUPPORT = {
        "estimator": Selector.SUPPORTED_ESTIMATORS,
        "transfer_func": TransferBinaryVar.SUPPORTED_TF_FUNCS,
        "regression_objective": get_all_regression_metrics(),
        "classification_objective": get_all_classification_metrics(),
        "optimizer": list(get_all_optimizers(verbose=False)),
    }

    def _set_estimator(self, estimator, paras):
        if isinstance(estimator, str):
            name = validator.check_str("estimator", estimator, self.SUPPORT["estimator"])
            return get_general_estimator(self.problem, name, paras)
        if callable(getattr(estimator, "fit", None)) and callable(getattr(estimator, "predict", None)):
            return estimator
        raise NotImplementedError("Your estimator needs to implement 'fit' and 'predict'.")

    @staticmethod
    def _set_optimizer(optimizer, optimizer_paras):
        parameters = dict(optimizer_paras) if isinstance(optimizer_paras, dict) else {}
        if isinstance(optimizer, str):
            optimizer_class = get_optimizer_by_class(optimizer)
            if optimizer_class is None:
                raise ValueError(f"Unknown Mealpy optimizer {optimizer!r}.")
            return optimizer_class(**{"epoch": 100, "pop_size": 30, **parameters})
        if isinstance(optimizer, Optimizer):
            name = parameters.pop("name", None)
            optimizer.set_parameters(parameters)
            if name is not None:
                optimizer.name = name
            return optimizer
        raise TypeError("optimizer must be a Mealpy optimizer name or instance.")

    def _run_seed(self):
        if self.seed is None:
            return np.random.SeedSequence().entropy
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer or None.")
        return int(self.seed)

    def _evaluation_estimator(self, estimator, estimator_paras):
        template = super()._evaluation_estimator(estimator, estimator_paras)
        if not hasattr(self, "seed_"):
            return template
        estimator_seed = int(np.random.SeedSequence(self.seed_).generate_state(2)[1])
        return _seeded_estimator(template, estimator_seed)

    def _make_problem(self, X, y, test_size, fit_weights, transfer_func, fs_problem, seed):
        objectives = self.SUPPORT[f"{self.problem}_objective"]
        if self.problem == "classification":
            average = "micro" if np.unique(y).size == 2 else "weighted"
            self.obj_paras = {"average": average}
            metric_class = ClassificationMetric
            default_metric = "AS"
        else:
            self.obj_paras = {}
            metric_class = RegressionMetric
            default_metric = "MSE"
        self.obj_name = default_metric if self.obj_name is None else validator.check_str("obj_name", self.obj_name, objectives)
        minmax = objectives[self.obj_name]

        split_seed, estimator_seed = map(int, np.random.SeedSequence(seed).generate_state(2))
        if isinstance(fs_problem, FeatureSelectionProblem):
            problem = deepcopy(fs_problem)
            if problem.estimator is not None:
                problem.estimator = _seeded_estimator(problem.estimator, estimator_seed)
            return problem
        factory = FeatureSelectionProblem if fs_problem is None else fs_problem
        if not callable(factory):
            raise TypeError("fs_problem must be a FeatureSelectionProblem or a callable that creates one.")
        data = Data(X, y)
        data.split_train_test(test_size=test_size, random_state=split_seed)
        estimator = _seeded_estimator(self.estimator, estimator_seed)
        name = "vstf_01" if callable(transfer_func) else transfer_func
        bounds = TransferBinaryVar(n_vars=X.shape[1], tf_func=name, all_zeros=False, name="my_var")
        if callable(transfer_func):
            bounds.tf_func = transfer_func
        return factory(bounds=bounds, minmax=minmax, data=data, estimator=estimator,
                       metric_class=metric_class, obj_name=self.obj_name, obj_paras=self.obj_paras,
                       fit_weights=fit_weights, fit_sign=-1 if minmax == "max" else 1,
                       log_to="console" if self.verbose else "None")


class MhaSelector(_MetaheuristicSelector):
    """
    Defines a MhaSelector class that hold all Metaheuristic-based Feature Selection methods for feature selection problems

    Parameters
    ----------
    problem: str, default = "classification"
        The problem you are trying to solve (or type of dataset), "classification" or "regression"

    obj_name : None or str, default=None
        The name of objective for the problem, also depend on the problem is classification and regression.

        - If problem is classification, `None` will be replaced by AS (Accuracy score).
        - If problem is regression, `None` will be replaced by MSE (Mean squared error).

    estimator: str or Estimator instance (from scikit-learn or custom)
        If estimator is str, we are currently support:
            - knn: k-nearest neighbors
            - svm: support vector machine
            - rf: random forest
            - adaboost: AdaBoost
            - xgb: Gradient Boosting
            - tree: Extra Trees
            - ann: Artificial Neural Network (Multi-Layer Perceptron)

        If estimator is Estimator instance: you need to make sure that it has `fit` and `predict` methods

    estimator_paras: None or dict, default = None
        The parameters of the estimator, please see the official document of scikit-learn to selected estimator.
        If None, we use the default parameter for selected estimator

    optimizer : str or instance of Optimizer class (from Mealpy library), default = "BaseGA"
        The Metaheuristic Algorithm that use to solve the feature selection problem.
        Current supported list, please check it here: https://github.com/thieu1995/mealpy.
        If a custom optimizer is passed, make sure it is an instance of `Optimizer` class.

    optimizer_paras : None or dict of parameter, default=None
        The parameter for the `optimizer` object.
        If `None`, the default parameters of optimizer is used (defined in https://github.com/thieu1995/mealpy.)
        For a named optimizer, `epoch` defaults to 100 and `pop_size` defaults to 30.

    mode : str, default = 'single'
        The mode used in Optimizer belongs to Mealpy library. Parallel: 'process', 'thread'; Sequential: 'swarm', 'single'.

            - 'process': The parallel mode with multiple cores run the tasks
            - 'thread': The parallel mode with multiple threads run the tasks
            - 'swarm': The sequential mode that no effect on updating phase of other agents
            - 'single': The sequential mode that effect on updating phase of other agents, default

    n_workers : int or None, default = None
        The number of workers (cores or threads) used in Optimizer (effect only on parallel mode)

    termination : dict or None, default = None
        The termination dictionary or an instance of Termination class. It is for Optimizer belongs to Mealpy library.

    verbose : bool, default=True
        Use detailed console logs when true or Mealpy's progress bar when false.

    seed : int or None
        Non-negative seed for Mealpy, the validation split and unset estimator
        random states. With None, a new seed is drawn and recorded as ``seed_``.

    Examples
    --------
    >>> from mafese import MhaSelector, get_dataset
    >>> data = get_dataset("Iris")
    >>> selector = MhaSelector(optimizer_paras={"epoch": 2, "pop_size": 8}, seed=42, verbose=False)
    >>> selected = selector.fit_transform(data.X, data.y)
    >>> selected.shape[1] == selector.get_best_information()["n_columns"]
    True
    """

    def __init__(self, problem="classification", obj_name=None,
                 estimator="knn", estimator_paras=None,
                 optimizer="BaseGA", optimizer_paras=None,
                 mode='single', n_workers=None, termination=None,
                 seed=None, verbose=True):
        super().__init__(problem)
        self.obj_name = obj_name
        self.estimator = estimator
        self.estimator_paras = estimator_paras
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.seed = seed
        self.verbose = verbose

    def fit(self, X, y=None, test_size=0.2, fit_weights=(0.9, 0.1), transfer_func="vstf_01", fs_problem=None):
        """
        Fit the MhaSelector to the data, performing feature selection based on the specified parameters.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        test_size : float, default=0.2
        fit_weights : tuple, default=(0.9, 0.1)
        transfer_func : str or callable, default="vstf_01"
        fs_problem : None, callable, or FeatureSelectionProblem, default=None
            A custom problem instance supplies its own split. A factory receives
            the split and estimator prepared by this selector.
        """
        X, y = check_X_y(X, y, dtype=float, accept_sparse="csr", y_numeric=self.problem == "regression")
        seed = self._run_seed()
        self.estimator = self._set_estimator(self.estimator, self.estimator_paras)
        optimizer = self._set_optimizer(self.optimizer, self.optimizer_paras)
        problem = self._make_problem(X, y, test_size, fit_weights, transfer_func, fs_problem, seed)
        best = optimizer.solve(problem, mode=self.mode, n_workers=self.n_workers,
                               termination=self.termination, seed=seed)
        mask = _decode_feature_mask(optimizer.problem, best.solution)
        self.optimizer = optimizer
        self.seed_ = seed
        return self._set_feature_mask(mask)

    def fit_transform(self, X, y=None, test_size=0.2, fit_weights=(0.9, 0.1), transfer_func="vstf_01", fs_problem=None):
        """ Fit the MhaSelector to the data and transform it by selecting the features."""
        self.fit(X, y, test_size, fit_weights, transfer_func, fs_problem)
        return self.transform(X)

    def get_best_information(self):
        """Get the best information from the optimizer after fitting."""
        if not len(self.selected_feature_masks):
            raise NotFittedError("Call fit before requesting the best solution.")
        return {
            "fit": self.optimizer.g_best.target.objectives[0],
            "obj": self.optimizer.g_best.target.objectives[1],
            "n_columns": int(self.optimizer.g_best.target.objectives[2])
        }


class MultiMhaSelector(_MetaheuristicSelector):
    """
    A class for Multi Metaheuristic-based Feature Selection (MultiMhaSelector) methods.

    Attributes
    ----------
    obj_name : str or None
        The name of the objective metric for the problem. Defaults to "AS" for classification and "MSE" for regression.

    estimator : str or object
        The machine learning model used for feature selection. Can be a string or an object with `fit` and `predict` methods.

    estimator_paras : dict or None
        Parameters for the estimator. If None, default parameters are used.

    list_optimizers : list or tuple
        A list of metaheuristic algorithms used for optimization.

    list_optimizer_paras : list or None
        A list of dictionaries containing parameters for each optimizer. If None, default parameters are used.

    mode : str
        The mode of optimization. Options: 'single', 'swarm', 'process', 'thread'.

    n_workers : int or None
        Number of workers for parallel optimization. Only applicable for parallel modes.

    termination : dict or None
        Termination criteria for the optimization process.

    seed : int or None
        Non-negative root seed for the split, unset estimator random states and
        all optimizer trials. With None, a new seed is drawn. The fitted
        ``seed_`` and ``list_seeds`` record the root and trial seeds.

    verbose : bool, default=True
        Use detailed console logs when true or Mealpy's progress bar when false.

    Examples
    --------
    >>> from mafese import MultiMhaSelector, get_dataset
    >>> data = get_dataset("Iris")
    >>> selector = MultiMhaSelector(list_optimizers=["BaseGA", "OriginalWOA"],
    ...                             list_optimizer_paras=[{"epoch": 2, "pop_size": 8}] * 2,
    ...                             seed=42, verbose=False)
    >>> _ = selector.fit(data.X, data.y, n_trials=1, save_results=False)
    >>> sorted(selector.transform(data.X, all_models=True)["trial1"])
    ['BaseGA', 'OriginalWOA']
    """
    def __init__(self, problem="classification", obj_name=None, estimator="knn", estimator_paras=None,
                 list_optimizers=("BaseGA",), list_optimizer_paras=None,
                 mode='single', n_workers=None, termination=None, seed=None, verbose=True):
        super().__init__(problem)
        self.obj_name = obj_name
        self.estimator = estimator
        self.estimator_paras = estimator_paras
        self.list_optimizers = list_optimizers
        self.list_optimizer_paras = list_optimizer_paras
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.seed = seed
        self.verbose = verbose
        self.list_optimizer_names = None
        self.list_optimizer_classes = list_optimizers

    def _set_optimizers(self, list_optimizers, list_paras):
        if not isinstance(list_optimizers, (list, tuple)) or not list_optimizers:
            raise ValueError("list_optimizers must be a non-empty list or tuple.")
        if list_paras is None:
            list_paras = [None] * len(list_optimizers)
        if not isinstance(list_paras, (list, tuple)) or len(list_paras) != len(list_optimizers):
            raise ValueError("Supply one parameter dictionary per optimizer.")
        optimizers = [self._set_optimizer(deepcopy(spec), parameters) for spec, parameters in zip(list_optimizers, list_paras)]
        names = [optimizer.get_name() for optimizer in optimizers]
        if len(set(names)) != len(names):
            raise ValueError("Optimizer names must be unique. Pass a different name for each optimizer.")
        return optimizers, names

    @staticmethod
    def _run_trial(task, *, problem, mode, n_workers, termination, n_trials):
        trial, template, seed = task
        model = deepcopy(template)
        fitted_problem = deepcopy(problem)
        best = model.solve(fitted_problem, mode=mode, n_workers=n_workers, termination=deepcopy(termination), seed=seed)
        result = {"model": model.get_name(), "trial": trial, "best_fitness": best.target.fitness,
                  "seed": seed, "mode": model.mode}
        mask = _decode_feature_mask(model.problem, best.solution)
        history = model.history.list_global_best_fit
        return result, mask, best.target.objectives, history, model if trial == n_trials else None

    def fit(self, X, y=None, test_size=0.2, n_trials=2, n_jobs=None,
            fit_weights=(0.9, 0.1), transfer_func="vstf_01",
            save_path="history", save_results=True, fs_problem=None):
        """
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples,)
            The target values.

        test_size : float, default=0.2
            The proportion of the dataset to include in the test split. Must be between 0.0 and 1.0.

        n_trials : int, default=2
            Number of trials per optimizer. Every optimizer uses the same seed
            for a given trial, and each trial starts from an independent state.

        n_jobs : int or None, default=None
            Number of processes used to schedule optimizer trials. None or at
            most one runs trials sequentially. ``mode`` controls execution
            inside each optimizer.

        fit_weights : list, tuple or np.ndarray, default = (0.9, 0.1)
            The first weight is for objective value and the second weight is for the number of features

        transfer_func : str or callable function, default="vstf_01"
            The transfer function used to convert solution from float to integer. Current supported list:
                - v-shape transfer function: "vstf_01", "vstf_02", "vstf_03", "vstf_04"
                - s-shape transfer function: "sstf_01", "sstf_02", "sstf_03", "sstf_04"

            A callable must return an array-like of transfer probabilities.

        save_path : str or Path, default="history"
            Directory for the CSV files.

        save_results : bool, default=True
            Write solution, best-fitness and convergence CSV files. The
            best-fitness file includes the root seed, trial seed and actual mode.

        fs_problem : None, callable, or FeatureSelectionProblem, default=None
            A custom problem instance supplies its own split. A factory receives
            the split and estimator prepared by this selector.
        """
        if isinstance(n_trials, bool) or not isinstance(n_trials, Integral) or not 1 <= n_trials <= 100000:
            raise ValueError("n_trials must be an integer in [1, 100000].")
        n_trials = int(n_trials)
        if n_jobs is not None and (isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral)):
            raise ValueError("n_jobs must be an integer or None.")

        X, y = check_X_y(X, y, dtype=float, accept_sparse="csr", y_numeric=self.problem == "regression")
        seed = self._run_seed()
        self.estimator = self._set_estimator(self.estimator, self.estimator_paras)
        optimizers, names = self._set_optimizers(self.list_optimizer_classes, self.list_optimizer_paras)
        problem = self._make_problem(X, y, test_size, fit_weights, transfer_func, fs_problem, seed)
        seeds = [seed]
        trial_stream = np.random.SeedSequence(seed).spawn(2)[1]
        seeds.extend(int(child.generate_state(1, dtype=np.uint64)[0]) for child in trial_stream.spawn(n_trials - 1))

        best_fitness = []
        fitted = {}
        solutions = {f"trial{trial}": {} for trial in range(1, n_trials + 1)}
        masks = {trial: {} for trial in solutions}
        indexes = {trial: {} for trial in solutions}
        positions = {trial: {} for trial in solutions}
        convergence = {trial: {} for trial in solutions}
        tasks = ((trial, model, trial_seed) for model in optimizers for trial, trial_seed in enumerate(seeds, start=1))
        run = partial(self._run_trial, problem=problem, mode=self.mode, n_workers=self.n_workers,
                      termination=self.termination, n_trials=n_trials)
        workers = min(n_jobs, len(optimizers) * n_trials) if n_jobs is not None and n_jobs > 1 else 1
        with (parallel.ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as executor:
            results = executor.map(run, tasks) if executor is not None else map(run, tasks)
            for result, mask, objectives, history, model in results:
                name = result["model"]
                label = f"trial{result['trial']}"
                solutions[label][name] = np.asarray(mask, dtype=int)
                masks[label][name] = solutions[label][name].astype(bool)
                indexes[label][name] = np.flatnonzero(masks[label][name])
                best_fitness.append({**result, "run_seed": seed})
                if model is not None:
                    fitted[name] = model
                if save_results:
                    positions[label][name] = np.concatenate((mask, objectives))
                    convergence[label][name] = pd.Series(history)
                if self.verbose:
                    print(f"Optimizer {name}, {label}, best fitness {result['best_fitness']}")

        trial_results = pd.DataFrame(best_fitness)
        if save_results:
            output = Path(save_path)
            output.mkdir(parents=True, exist_ok=True)
            trial_results.to_csv(output / "best_fitness.csv", index=False)
            columns = [f"x{i}" for i in range(1, X.shape[1] + 1)] + ["fitness", "objective", "n_features"]
            for trial in solutions:
                positions_frame = pd.DataFrame.from_dict(positions[trial], orient="index", columns=columns)
                positions_frame.to_csv(output / f"solution-{trial}.csv", index_label="Model")
                pd.DataFrame(convergence[trial]).to_csv(output / f"convergence-{trial}.csv", index=False)

        self.n_trials = n_trials
        self.n_features_in_ = X.shape[1]
        self.seed_ = seed
        self.list_seeds = seeds
        self.list_optimizers = [fitted[name] for name in names]
        self.list_optimizer_names = names
        self.trial_results_ = trial_results
        self.list_selected_feature_solutions = solutions
        self.list_selected_feature_masks = masks
        self.list_selected_feature_indexes = indexes
        self.save_path = save_path
        self.save_results = save_results
        return self

    def export_boxplot_figures(self, xlabel="Model", ylabel="Global best fitness value",
                               title="Boxplot of comparison models", show_legend=True, show_mean_only=False, exts=(".png", ".pdf")):
        """
        Export boxplot figures of the best fitness values for each model across trials.

        Parameters
        ----------
        xlabel : str, default="Model"
        ylabel : str, default="Global best fitness value"
        title : str, default="Boxplot of comparison models"
        show_legend : bool, default=True
        show_mean_only : bool, default=False
        exts : tuple, default=(".png", ".pdf")
        """
        if xlabel is None:
            xlabel = ""
        if ylabel is None:
            ylabel = ""
        if title is None:
            title = ""
        boxmean = True if show_mean_only else "sd"
        if not self.save_results:
            raise ValueError("You didn't set save_results parameter to True when you call fit() function.")
        df = pd.read_csv(f"{self.save_path}/best_fitness.csv")
        fig = px.box(df, x="model", y="best_fitness", color="model", labels={"model": xlabel, "best_fitness": ylabel})
        fig.update_traces(boxmean=boxmean) # boxmean=True if want to show mean only
        fig.update_layout(margin=dict(l=20, r=20, t=30, b=20), showlegend=show_legend,
            title={'text': title, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'})
        for idx, ext in enumerate(exts):
            fig.write_image(f"{self.save_path}/boxplot{ext}")

    def export_convergence_figures(self, xlabel="Epoch", ylabel="Fitness value",
                               title="Convergence chart of comparison models", exts=(".png", ".pdf")):
        """
        Export convergence figures for each trial and model.

        Parameters
        ----------
        xlabel : str, default="Epoch"
        ylabel : str, default="Fitness value"
        title : str, default="Convergence chart of comparison models"
        exts : tuple, default=(".png", ".pdf")
        """
        if xlabel is None:
            xlabel = ""
        if ylabel is None:
            ylabel = ""
        if title is None:
            title = ""
        if not self.save_results:
            raise ValueError("You didn't set save_results parameter to True when you call fit() function.")
        for trial in range(1, self.n_trials+1):
            df = pd.read_csv(f"{self.save_path}/convergence-trial{trial}.csv")
            df = df.reset_index()
            # Melt the DataFrame to convert it from wide to long format
            df_long = pd.melt(df, id_vars='index', var_name='Column', value_name='Value')
            # Define the line chart using Plotly Express
            fig = px.line(df_long, x='index', y='Value', color='Column', labels={'index': xlabel, 'Value': ylabel, 'Column': 'Model'})
            fig.update_layout(margin=dict(l=20, r=20, t=30, b=20), showlegend=True,
                title={'text': title, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'})
            for idx, ext in enumerate(exts):
                fig.write_image(f"{self.save_path}/convergence-trial{trial}{ext}")

    def transform(self, X, trial=1, model=None, all_models=False):
        """Select columns for one trial and model or return a dictionary of all results.

        When model is omitted, use the first configured optimizer. A model can
        be identified by its optimizer class name or its custom run name.
        """
        if not hasattr(self, "list_selected_feature_indexes"):
            raise NotFittedError("Call fit before transforming data with MultiMhaSelector.")
        if not hasattr(self, "n_features_in_"):
            self.n_features_in_ = len(next(iter(self.list_selected_feature_masks["trial1"].values())))
        if all_models:
            return {trial_name: {name: self._transform_columns(X, indexes) for name, indexes in models.items()}
                    for trial_name, models in self.list_selected_feature_indexes.items()}
        if not isinstance(trial, Integral) or not 1 <= trial <= self.n_trials:
            raise ValueError(f"trial must be an integer in [1, {self.n_trials}].")
        models = self.list_selected_feature_indexes[f"trial{trial}"]
        if model is None:
            model = self.list_optimizer_names[0]
        if not isinstance(model, str):
            raise ValueError("model must be an optimizer name.")
        if model not in models:
            aliases = {spec: name for spec, name in zip(self.list_optimizer_classes, self.list_optimizer_names)
                       if isinstance(spec, str)}
            model = aliases.get(model, model)
        if model not in models:
            raise ValueError(f"Optimizer {model!r} has no results for trial {trial}.")
        return self._transform_columns(X, models[model])

    def fit_transform(self, X, y=None, test_size=0.2, n_trials=2, n_jobs=None,
                      fit_weights=(0.9, 0.1), transfer_func="vstf_01",
                      save_path="history", save_results=True, fs_problem=None):
        """ Fit the MultiMhaSelector to the data and transform it by selecting the features."""
        self.fit(X, y, test_size, n_trials, n_jobs, fit_weights,
                 transfer_func, save_path, save_results, fs_problem)
        return self.transform(X)

    def evaluate(self, estimator=None, estimator_paras=None, data=None, metrics=None, save_path=None, verbose=False):
        """
        Evaluate the new dataset. We will re-train the estimator with training set
        and return the metrics of both training and testing set

        Parameters
        ----------
        estimator : str or Estimator instance (from scikit-learn or custom)
            If estimator is str, we are currently support:
                - knn: k-nearest neighbors
                - svm: support vector machine
                - rf: random forest
                - adaboost: AdaBoost
                - xgb: Gradient Boosting
                - tree: Extra Trees
                - ann: Artificial Neural Network (Multi-Layer Perceptron)

            If estimator is Estimator instance: you need to make sure that it has `fit` and `predict` methods

        estimator_paras: None or dict, default = None
            The parameters of the estimator, please see the official document of scikit-learn to selected estimator.
            If None, we use the default parameter for selected estimator

        data : Data, an instance of Data class. It must have training and testing set

        metrics : tuple, list, default = None
            Depend on the regression or classification you are trying to tackle. The supported metrics can be found at:
            https://github.com/thieu1995/permetrics

        save_path : str or Path, default=None
            Where to save the evaluation CSV. Defaults to the fit output directory.

        verbose : bool, default=False
            Print the results to console or not.

        Returns
        -------
        pandas.DataFrame
            Training and testing metrics for each optimizer and trial.
        """

        template = self._evaluation_estimator(estimator, estimator_paras)
        if (metrics is None) or (type(metrics) not in (tuple, list)):
            raise ValueError("You need to pass a tuple/list of performance metrics. See the supported metrics at https://github.com/thieu1995/permetrics")
        if isinstance(data, Data):
            list_results = []
            dict_X_train = self.transform(data.X_train, all_models=True)
            dict_X_test = self.transform(data.X_test, all_models=True)
            for trial_, model_ in dict_X_train.items():
                for name_, X_train_selected in model_.items():
                    est_ = clone(template, safe=False)
                    est_.fit(X_train_selected, data.y_train)
                    y_train_pred = est_.predict(X_train_selected)
                    y_test_pred = est_.predict(dict_X_test[trial_][name_])
                    train_result = get_metrics(self.problem, data.y_train, y_train_pred, metrics=metrics, testcase="train")
                    test_result = get_metrics(self.problem, data.y_test, y_test_pred, metrics=metrics, testcase="test")
                    list_results.append({"model": name_, "trial": trial_, **train_result, **test_result})
            if verbose:
                print(list_results)
            df = pd.DataFrame(list_results)
            output = Path(self.save_path if save_path is None else save_path)
            output.mkdir(parents=True, exist_ok=True)
            df.to_csv(output / "evaluation_results.csv", index_label="Index")
            return df
        else:
            raise ValueError("'data' should be an instance of Data class.")
