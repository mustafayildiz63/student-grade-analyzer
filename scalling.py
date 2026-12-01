import numpy as np
from data import load_data
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error , mean_squared_error , root_mean_squared_error)
def z_score(X , mean ,std):
    std_safe=np.where(std==0,1.0,std)
    return (X-mean)/std_safe

def minimax(X,col_min,col_max):

    mm_safe = np.where((col_max-col_min)==0, 1.0, (col_max-col_min))

    return (X-col_min)/mm_safe


def prepare_model_data():
        
    data = load_data()
    X = data[["G1","studytime","failures"]].to_numpy()
    y=data["G3"].to_numpy()
    
    rng = np.random.default_rng(42)

    shuffled_indices=rng.permutation(len(X))

    split_idx = int(len(X)*0.8)

    train_indices = shuffled_indices[:split_idx]

    val_indices = shuffled_indices[split_idx:]

    X_train, y_train = X[train_indices], y[train_indices]
    X_val  , y_val = X[val_indices], y[val_indices]  


 
    mean = X_train.mean(axis=0 , keepdims=True)
    std = X_train.std(axis=0 , keepdims=True)

    X_train_scaled = z_score(X_train, mean, std)

    X_val_scaled = z_score(X_val,mean,std)

    # Z-skoru sonrası her eğitim sütununda ortalama ≈ 0, standart sapma ≈ 1
    assert np.allclose(X_train_scaled.mean(axis=0), 0.0)
    assert np.allclose(X_train_scaled.std(axis=0), 1.0)
    assert  (y == 0).sum() == 38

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

    for i in range(1, n_steps + 1):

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

    X_train, X_val, y_train, y_val = prepare_model_data()

    
    w, b, loss_history = train(X_train, y_train, 0.05, 500)

    y_val_pred = predict(X_val, w, b)

    rmse = np.sqrt(np.mean((y_val_pred - y_val)**2))
    mae = np.mean(np.abs((y_val_pred - y_val)))

    print(f"RMSE numpy: {rmse}")
    print(f"MAE numpy: {mae}")

    model = LinearRegression()
    model.fit(X_train,y_train)

    pred = model.predict(X_val)

    MSE = mean_squared_error(y_pred=pred, y_true=y_val)
    RMSE = root_mean_squared_error(y_pred=pred, y_true=y_val)
    MAE = mean_absolute_error(y_pred=pred, y_true=y_val)


    print(f"MSE model : {MSE}")
    print(f"RMSE model : {RMSE}")
    print(f"MAE model : {MAE}")









    
if __name__ == "__main__":
    main()  