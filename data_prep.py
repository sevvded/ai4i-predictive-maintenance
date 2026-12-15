import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42  # fixed random seed so the split is identical every run

NUMERIC_COLS = ["Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]


def load_and_split(path="data/ai4i2020.csv"):
    """Load the data, preprocess it, and return train/val/test sets."""
    df = pd.read_csv(path)

    # First, drop columns. Only keep the 6 inputs and the target.
    # UDI, Product ID and TWF/HDF/PWF/OSF/RNF are not selected.
    # This is to prevent leakage.
    y = df["Machine failure"]
    X = df[["Type"] + NUMERIC_COLS] # x is sensor inputs

    # Then, encode Type: one text column and three 0/1 columns
    # This replaces "type" with type_h, type_l, type_m
    X = pd.get_dummies(X, columns=["Type"], dtype=int)

    # Do a stratified split: 70% train, 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)

    # Scale numeric columns. The scaler learns mean/std from TRAIN only,
    # then the same numbers are applied to validation and test.
    X_train, X_val, X_test = X_train.copy(), X_val.copy(), X_test.copy()
    scaler = StandardScaler()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_val[NUMERIC_COLS] = scaler.transform(X_val[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])
    # StandardScaler computes each column's mean and standard deviation from the training set only
    # Then applies those same numbers to validation and test


    return X_train, X_val, X_test, y_train, y_val, y_test