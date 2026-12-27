from mafese import UnsupervisedSelector, get_dataset


if __name__ == "__main__":
    data = get_dataset("Iris")
    data.split_train_test(test_size=0.2)

    selector = UnsupervisedSelector(method="GSR-FS", n_features=2, random_state=42).fit(data.X_train)
    print(selector.selection_order_)
    print(selector.support_values)
    print(selector.transform(data.X_test).shape)
