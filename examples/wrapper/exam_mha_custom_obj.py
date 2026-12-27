#!/usr/bin/env python
# Created by "Thieu" at 15:35, 01/06/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from sklearn.base import clone

from mafese import FeatureSelectionProblem, MhaSelector, get_dataset


class NegativePredictiveValueProblem(FeatureSelectionProblem):
    def obj_func(self, solution):
        selected = np.flatnonzero(self.decode_solution(solution)["my_var"])
        estimator = clone(self.estimator, safe=False)
        estimator.fit(self.data.X_train[:, selected], self.data.y_train)
        predicted = estimator.predict(self.data.X_test[:, selected])
        evaluator = self.metric_class(self.data.y_test, predicted)
        objective = evaluator.get_metric_by_name("NPV", paras=self.obj_paras)["NPV"]
        fitness = self.fit_weights[0] * objective + self.fit_weights[1] * self.fit_sign * (selected.size / self.n_dims)
        return [fitness, objective, selected.size]


if __name__ == "__main__":
    data = get_dataset("aniso")
    data.split_train_test(test_size=0.2, random_state=42, stratify=data.y)
    selector = MhaSelector(obj_name="NPV", estimator="svm", optimizer_paras={"epoch": 2, "pop_size": 8},
                           mode="process", n_workers=2, seed=42, verbose=False)
    selector.fit(data.X_train, data.y_train, fs_problem=NegativePredictiveValueProblem)
    print(selector.seed_, selector.optimizer.mode, selector.get_best_information())
    print(selector.selected_feature_indexes, selector.transform(data.X_test).shape)
    print(selector.evaluate(data=data, metrics=["AS", "PS", "RS"]))
