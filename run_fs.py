#!/usr/bin/env python
# Created by "Thieu" at 08:57, 26/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mafese import get_dataset, MhaSelector
from sklearn.svm import SVC


data = get_dataset("ecoli")
data.split_train_test(test_size=0.2, random_state=2)
print(data.X_train.shape, data.X_test.shape)

feat_selector = MhaSelector(problem="classification", obj_name="AS",
                            estimator="knn", estimator_paras=None,
                            optimizer="OriginalTLO", optimizer_paras={"epoch": 50, "pop_size": 30},
                            mode='single', n_workers=None, termination=None, seed=None, verbose=True)
feat_selector.fit(data.X_train, data.y_train, fit_weights=(0.9, 0.1))
X_selected = feat_selector.transform(data.X_train)
print(feat_selector.get_best_information())
print(f"Original dataset: {data.X_train.shape}")
print(f"Selected dataset: {X_selected.shape}")

print(feat_selector.selected_feature_masks)
print(feat_selector.selected_feature_solution)
print(feat_selector.selected_feature_indexes)

results = feat_selector.evaluate(estimator=SVC(), data=data, metrics=["AS", "PS", "RS"])
print(results)
