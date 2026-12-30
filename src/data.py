import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def scale_splits(
    x_train: pd.DataFrame,
    x_cv: pd.DataFrame,
    x_test: pd.DataFrame,
    scaler: StandardScaler | None = None,
    missing_value: float = -999.0,
):
    mask_train = x_train.apply(lambda col: np.isclose(col, missing_value))
    mask_cv = x_cv.apply(lambda col: np.isclose(col, missing_value))
    mask_test = x_test.apply(lambda col: np.isclose(col, missing_value))

    train_tmp = x_train.where(~mask_train, np.nan)
    cv_tmp = x_cv.where(~mask_cv, np.nan)
    test_tmp = x_test.where(~mask_test, np.nan)

    if scaler is None:
        scaler = StandardScaler()

    scaler.fit(train_tmp)

    x_train_scaled = pd.DataFrame(
        scaler.transform(train_tmp),
        index=x_train.index,
        columns=x_train.columns,
    ).where(~mask_train, missing_value)

    x_cv_scaled = pd.DataFrame(
        scaler.transform(cv_tmp),
        index=x_cv.index,
        columns=x_cv.columns,
    ).where(~mask_cv, missing_value)

    x_test_scaled = pd.DataFrame(
        scaler.transform(test_tmp),
        index=x_test.index,
        columns=x_test.columns,
    ).where(~mask_test, missing_value)

    return x_train_scaled, x_cv_scaled, x_test_scaled, scaler

def normalize_weights(y, w, total_s, total_b):
    current_s = w[y == 1].sum()
    current_b = w[y == 0].sum()
    
    if current_s <= 0 or current_b <= 0:
        raise ValueError("signal or background weight sum must be positive")
    
    w[y == 1] *= total_s / current_s
    w[y == 0] *= total_b / current_b
    
    return w

def split_dataset(df):
    drop_cols = ['EventId', 'Label', 'KaggleSet', 'Weight', 'KaggleWeight']
    X = df.drop(columns = drop_cols, errors = 'ignore')
    X = X.select_dtypes(include = [np.number])
    
    Y = np.asarray(df['Label'].map({'s':1, 'b':0}), dtype = np.int64)
    
    W = np.asarray(df['Weight'], dtype = np.float64)
    
    x_train, x_temp, y_train, y_temp, w_train, w_temp = train_test_split(
        X, Y, W, test_size = 0.2, random_state = 42, shuffle = True, stratify = Y)
    x_cv, x_test, y_cv, y_test, w_cv, w_test = train_test_split(
        x_temp, y_temp, w_temp, test_size = 0.5, random_state = 42, shuffle = True, stratify = y_temp)
    
    total_s = W[Y == 1].sum()
    total_b = W[Y == 0].sum()
    
    w_train = normalize_weights(y_train, w_train, total_s, total_b)
    w_cv = normalize_weights(y_cv, w_cv, total_s, total_b)
    w_test = normalize_weights(y_test, w_test, total_s, total_b)
    
    if not np.isclose(w_train[y_train == 1].sum(), total_s, rtol=1e-6):
        raise RuntimeError("sum of w_train signal is not equal to total_s")
    if not np.isclose(w_cv[y_cv == 1].sum(), total_s, rtol=1e-6):
        raise RuntimeError("sum of w_cv signal is not equal to total_s")
    if not np.isclose(w_test[y_test == 1].sum(), total_s, rtol=1e-6):
        raise RuntimeError("sum of w_test signal is not equal to total_s")
    
    if not np.isclose(w_train[y_train == 0].sum(), total_b, rtol=1e-6):
        raise RuntimeError("sum of w_train background is not equal to total_b")
    if not np.isclose(w_cv[y_cv == 0].sum(), total_b, rtol=1e-6):
        raise RuntimeError("sum of w_cv background is not equal to total_b")
    if not np.isclose(w_test[y_test == 0].sum(), total_b, rtol=1e-6):
        raise RuntimeError("sum of w_test background is not equal to total_b")
    
    return x_train, x_cv, x_test, y_train, y_cv, y_test, w_train, w_cv, w_test