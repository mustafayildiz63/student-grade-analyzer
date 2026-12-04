import numpy as np
from data import load_data
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def z_score(X, mean, std):
    std_safe = np.where(std == 0, 1.0, std)
    return (X - mean) / std_safe


def minimax(X, col_min, col_max):
    mm_safe = np.where((col_max - col_min) == 0, 1.0, (col_max - col_min))
    return (X - col_min) / mm_safe


def prepare_raw_model_data():
    data = load_data()
    X = data[["G1", "studytime", "failures"]].to_numpy()
    y = data["G3"].to_numpy()
    rng = np.random.default_rng(42)
    shuffled_indices = rng.permutation(len(X))
    split_idx = int(len(X) * 0.8)
    train_indices = shuffled_indices[:split_idx]
    val_indices = shuffled_indices[split_idx:]
    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    return X_train, X_val, y_train, y_val


def prepare_model_data():
    X_train, X_val, y_train, y_val = prepare_raw_model_data()
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    X_train_scaled = z_score(X_train, mean, std)
    X_val_scaled = z_score(X_val, mean, std)

    assert np.allclose(X_train_scaled.mean(axis=0), 0.0)
    assert np.allclose(X_train_scaled.std(axis=0), 1.0)
    return X_train_scaled, X_val_scaled, y_train, y_val


def predict(X, w, b):
    return X @ w + b


def train(X, y, learning_rate, n_steps):
    w = np.zeros(X.shape[1], dtype=float)
    b = 0.0
    y_pred = predict(X, w, b)
    errors = y_pred - y
    mse = np.mean(errors**2)
    loss_history = [mse]

    for _ in range(1, n_steps + 1):
        dw = (2 / len(X)) * X.T @ errors
        db = (2 / len(X)) * np.sum(errors)
        w = w - learning_rate * dw
        b = b - learning_rate * db
        y_pred = predict(X, w, b)
        errors = y_pred - y
        mse = np.mean(errors**2)
        loss_history.append(mse)
    return w, b, loss_history


def main():
    X_train, X_val, y_train, y_val = prepare_raw_model_data()

    baseline = DummyRegressor(strategy="median")
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", LinearRegression()),
    ])
    ridge_pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {"ridge__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}

    grid_search = GridSearchCV(
        estimator=ridge_pipeline,
        param_grid=param_grid,
        cv=kf,
        scoring="neg_mean_absolute_error",
    )
    grid_search.fit(X_train, y_train)

    best_ridge = grid_search.best_estimator_
    best_alpha = grid_search.best_params_["ridge__alpha"]
    best_idx = grid_search.best_index_

    ridge_cv_mae_mean = -grid_search.cv_results_["mean_test_score"][best_idx]
    ridge_cv_mae_std = grid_search.cv_results_["std_test_score"][best_idx]

    grid_search_pred = best_ridge.predict(X_val)
    ridge_val_mae = mean_absolute_error(y_val, grid_search_pred)
    ridge_val_rmse = root_mean_squared_error(y_val, grid_search_pred)

    models = {
        "DummyRegressor": baseline,
        "LinearRegression": pipeline,
    }

    summary_rows = []
    for model_name, model in models.items():
        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            cv=kf,
            scoring="neg_mean_absolute_error",
        )
        cv_maes = -cv_results["test_score"]

        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)
        val_rmse = root_mean_squared_error(y_val, val_pred)

        summary_rows.append({
            "Model": model_name,
            "Alpha": "-",
            "CV_MAE": f"{np.mean(cv_maes):.4f} ± {np.std(cv_maes):.4f}",
            "Val_MAE": f"{val_mae:.4f}",
            "Val_RMSE": f"{val_rmse:.4f}",
        })

    summary_rows.append({
        "Model": "Ridge",
        "Alpha": str(best_alpha),
        "CV_MAE": f"{ridge_cv_mae_mean:.4f} ± {ridge_cv_mae_std:.4f}",
        "Val_MAE": f"{ridge_val_mae:.4f}",
        "Val_RMSE": f"{ridge_val_rmse:.4f}",
    })

    header = (
        f"{'Model':<18} | {'Alpha':<8} | {'CV MAE mean ± std':<22} | "
        f"{'Validation MAE':<15} | {'Validation RMSE':<15}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    for row in summary_rows:
        print(
            f"{row['Model']:<18} | {row['Alpha']:<8} | {row['CV_MAE']:<22} | "
            f"{row['Val_MAE']:<15} | {row['Val_RMSE']:<15}"
        )

    print("=" * len(header))


if __name__ == "__main__":
    main()
