import math
import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, recall_score, f1_score

def load():
    df = pd.read_csv("ai4i2020.csv")
    
    return df    

def eda():
    df = load()
    #print(df.tail())
    df = df.dropna()
    fail = df['Machine failure'] == 1
    print(f"total rows = {len(df)}\nMachine failure = {fail.sum()}")
    # how many of each failure type
    print(df[['TWF','HDF','PWF','OSF','RNF']].sum())
    print(df['Type'].value_counts())


    


def clean():
    features = [
        "Type",
        "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]
    # TWF, HDF, PWF, OSF, RNF left out, they give away the answer

    target = "Machine failure"

    df = load()
    df = df.dropna()

    df["Type"] = df["Type"].map({"L": 0, "M": 1, "H": 2})

    X = df[features]
    y = df[target]

    # 70% train, 10% val, 20% test
    np.random.seed(42)
    index = np.random.permutation(len(df))

    train_end = int(len(df) * 0.7)
    val_end = int(len(df) * 0.8)

    train_index = index[:train_end]
    val_index = index[train_end:val_end]
    test_index = index[val_end:]

    X_train = X.iloc[train_index]
    X_val = X.iloc[val_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_val = y.iloc[val_index]
    y_test = y.iloc[test_index]

    #print(df.isna().sum())
    #print(len(df))
    #print(df.head())
    return X_train,y_train,X_val,y_val,X_test,y_test, features, target

def p_value():
    X_train,y_train,X_val,y_val,X_test,y_test,features,target = clean()

    for f in features:
        if f == "Type":
            # chi squared
            actual = X_train.groupby([X_train[f], y_train]).size().unstack(fill_value=0).to_numpy()
            row_total = actual.sum(axis = 1)
            col_total = actual.sum(axis = 0)
            # E = row total * col total / N
            expected = np.outer(row_total, col_total) / len(X_train)
            chi = ((actual - expected) ** 2 / expected).sum()
            # df = 2 so p = e^(-chi/2)
            p = np.exp(-chi / 2)
        else:
            # Mann-Whitney
            n1 = (y_train == 1).sum()
            n0 = (y_train == 0).sum()
            # rank every row, smallest = 1
            ranks = X_train[f].rank()
            # U = R1 - n1(n1 + 1) / 2
            U = ranks[y_train == 1].sum() - n1 * (n1 + 1) / 2
            # what U would be if the feature didnt matter
            mn = n1 * n0 / 2
            std = np.sqrt(n1 * n0 * (n1 + n0 + 1) / 12)
            z = (U - mn) / std
            # two sided p from the normal curve
            p = math.erfc(abs(z) / np.sqrt(2))
        print(f"{f} p = {p:.3g}")
