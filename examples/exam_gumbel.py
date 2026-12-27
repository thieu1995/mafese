from mafese import FilterSelector, get_dataset


if __name__ == "__main__":
    data = get_dataset("banknote")
    data.y = (data.y == 0).astype(int)
    data.split_train_test(test_size=0.2, stratify=data.y)

    selector = FilterSelector(method="GUMBEL", n_features=2).fit(data.X_train, data.y_train)
    print(selector.selected_feature_indexes)
    print(selector.feature_scores_)
    print(selector.transform(data.X_test).shape)
