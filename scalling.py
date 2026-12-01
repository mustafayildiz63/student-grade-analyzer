import numpy as np
from sklearn.model_selection import cross_val_score, cross_validate
from data import load_data
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error , mean_squared_error , root_mean_squared_error)
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import KFold , cross_validate 
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor

def z_score(X , mean ,std):
    std_safe=np.where(std==0,1.0,std)
    return (X-mean)/std_safe

def minimax(X,col_min,col_max):

    mm_safe = np.where((col_max-col_min)==0, 1.0, (col_max-col_min))

    return (X-col_min)/mm_safe

def prepare_raw_model_data():
    data=load_data()
    X=data[["G1","studytime","failures"]].to_numpy()
    y=data["G3"].to_numpy()

    rng = np.random.default_rng(42)

    shuffled_indices=rng.permutation(len(X))

    split_idx = int(len(X)*0.8)

    train_indices = shuffled_indices[:split_idx]

    val_indices = shuffled_indices[split_idx:]

    X_train, y_train = X[train_indices], y[train_indices]
    X_val  , y_val = X[val_indices], y[val_indices] 

    return X_train, X_val, y_train,  y_val 

def prepare_model_data():


    X_train, X_val, y_train, y_val = prepare_raw_model_data()

 
    mean = X_train.mean(axis=0 , keepdims=True)
    std = X_train.std(axis=0 , keepdims=True)

    X_train_scaled = z_score(X_train, mean, std)

    X_val_scaled = z_score(X_val,mean,std)

    # Z-skoru sonrası her eğitim sütununda ortalama ≈ 0, standart sapma ≈ 1
    assert np.allclose(X_train_scaled.mean(axis=0), 0.0)
    assert np.allclose(X_train_scaled.std(axis=0), 1.0)

    return X_train_scaled , X_val_scaled , y_train , y_val



def predict(X , w , b ):

    return X @ w + b



def train(X, y, learning_rate, n_steps):
    w=np.zeros(X.shape[1],dtype=float)
    b=0.0
    y_pred = predict(X, w, b)
    errors = y_pred - y
    mse=np.mean((errors)**2)
    loss_history = [mse]

    for _ in range(1, n_steps + 1):

        dw =  (2/len(X)) * X.T @ errors
        db = (2 / len(X)) * np.sum(errors)

        w = w - learning_rate*dw 
        b = b - learning_rate*db

        y_pred=predict(X, w, b)

        errors=y_pred - y

        mse=np.mean((errors)**2)
        loss_history.append(mse)
    print(loss_history[0])
    print(loss_history[-1])


    return w , b , loss_history

def main():

    X_train_scaled, X_val_scaled, y_train, y_val = prepare_model_data()

    
    w, b, loss_history = train(X_train_scaled, y_train, 0.05, 500)

    y_val_pred = predict(X_val_scaled, w, b)

    rmse = np.sqrt(np.mean((y_val_pred - y_val)**2))
    mae = np.mean(np.abs((y_val_pred - y_val)))

    print("\n" + "="*20 + "We scaled data with numpy and measure errors with numpy" + "="*20)
    print(f"RMSE numpy: {rmse}")
    print(f"MAE numpy: {mae}")

    model = LinearRegression()
    model.fit(X_train_scaled,y_train)


    pred = model.predict(X_val_scaled)

    MSE = mean_squared_error(y_pred=pred, y_true=y_val)
    RMSE = root_mean_squared_error(y_pred=pred, y_true=y_val)
    MAE = mean_absolute_error(y_pred=pred, y_true=y_val)

    print("\n" + "="*20 + "Just LinearRegression we scaled data with numpy " + "="*20)

    print(f"MSE model : {MSE}")
    print(f"RMSE model : {RMSE}")
    print(f"MAE model : {MAE}")



    X_train, X_val, y_train, y_val = prepare_raw_model_data() 

    baseline =DummyRegressor(strategy="median")


    pipeline = Pipeline([
        ("scale",StandardScaler()),
        ("model",LinearRegression())
    ])

    pipeline.fit(X_train,y_train)

    pipe_pred = pipeline.predict(X_val)
    MSE = mean_squared_error(y_pred=pipe_pred, y_true=y_val)
    RMSE = root_mean_squared_error(y_pred=pipe_pred, y_true=y_val)
    MAE = mean_absolute_error(y_pred=pipe_pred, y_true=y_val)

    print("\n" + "="*20 +"We use Standart Scaler to scale raw data and We use pipeline" + "="*20)
    print(f"pipe_pred shape : {pipe_pred.shape}")
    print(f"MSE model(scaled) : {MSE}")
    print(f"RMSE model(scaled) : {RMSE}")
    print(f"MAE model(scaled) : {MAE}")


    models = {
        "Dummy baseline":baseline,
        "LinearRegression": pipeline
              }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mae_scores = {}

    print("\n" + "=" * 20 + f" 5-fold cross-validation MAE ({len(X_train)} training students) " + "=" * 20)

    for model_name, model in models.items():
        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            cv=kf,
            scoring=["neg_mean_absolute_error"],
            return_train_score=True
        )
        mae_scores[model_name] = -cv_results["test_neg_mean_absolute_error"]

    dummy_maes = mae_scores["Dummy baseline"]
    lr_maes = mae_scores["LinearRegression"]

    print(f"{'Fold':<8} | {'Dummy baseline':<16} | {'LinearRegression':<18}")
    print("-" * 48)
    for i, (d_mae, lr_mae) in enumerate(zip(dummy_maes, lr_maes), start=1):
        print(f"Fold {i:<3} | {d_mae:<16.4f} | {lr_mae:<18.4f}")

    print("-" * 48)
    print(f"{'Mean':<8} | {dummy_maes.mean():<16.4f} | {lr_maes.mean():<18.4f}")
    print(f"{'Std':<8} | {dummy_maes.std():<16.4f} | {lr_maes.std():<18.4f}")
    print("-" * 48)

    lr_wins = np.sum(lr_maes < dummy_maes)
    print(f"LinearRegression daha düşük MAE elde ettiği kat sayısı: {lr_wins} / {len(lr_maes)}")








    
if __name__ == "__main__":
    main()  