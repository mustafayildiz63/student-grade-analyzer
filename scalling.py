import numpy as np
from data import load_data

def z_score(X , mean ,std):
    std_safe=np.where(std==0,1.0,std)
    return (X-mean)/std_safe

def minimax(X,col_min,col_max):
    """min = X.min(axis=0,keepdims=True)
    max = X.max(axis=0,keepdims=True)"""

    mm_safe = np.where((col_max-col_min)==0, 1.0, (col_max-col_min))

    return (X-col_min)/mm_safe
    

def main():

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


    min = X_train.min(axis=0 , keepdims=True)
    max = X_train.max(axis=0 , keepdims=True)
    mean = X_train.mean(axis=0 , keepdims=True)
    std = X_train.std(axis=0 , keepdims=True)



    z_result_train = z_score(X_train,mean,std)
    print(z_result_train.shape)

    minimax_result_train= minimax(X_train,min,max)
    print(minimax_result_train.shape)

    z_result_val = z_score(X_val,mean,std)
    print(z_result_val.shape)

    minimax_result_val= minimax(X_val,min,max)
    print(minimax_result_val.shape)


    # Z-skoru sonrası her eğitim sütununda ortalama ≈ 0, standart sapma ≈ 1
    assert np.allclose(z_result_train.mean(axis=0), 0.0)
    assert np.allclose(z_result_train.std(axis=0), 1.0)

    # Min-maks sonrası her eğitim sütununda minimum ≈ 0, maksimum ≈ 1
    assert np.allclose(minimax_result_train.min(axis=0), 0.0)
    assert np.allclose(minimax_result_train.max(axis=0), 1.0)

    assert  (y == 0).sum() == 38








if __name__ == "__main__":
    main()  