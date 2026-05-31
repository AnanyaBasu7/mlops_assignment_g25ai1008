from sklearn.kernel_ridge import KernelRidge

from misc import load_data, split_data, train_model, evaluate_model


def main():
    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    model = KernelRidge()

    trained_model = train_model(model, X_train, y_train)

    mse = evaluate_model(trained_model, X_test, y_test)

    print("KernelRidge Test MSE:", mse)


if __name__ == "__main__":
    main()