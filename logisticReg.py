import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
from preprocess import clean

def logreg(lr):
    X_train,y_train,X_val,y_val,X_test,y_test,features,target = clean()
    model = LogisticRegression(C = lr,random_state = 42, class_weight = 'balanced')

    mn_train = X_train[features].mean()
    std_train = X_train[features].std()
    #print(X_train.head())
    # normalize with z-score
    X_train = (X_train[features] - mn_train) / std_train
    X_val = (X_val[features] - mn_train) / std_train
    X_test = (X_test[features] - mn_train) / std_train

    model.fit(X_train,y_train)

    y_val_pred = model.predict(X_val)

    val_acc = accuracy_score(y_val, y_val_pred)
    val_recall = recall_score(y_val, y_val_pred, zero_division=0)
    val_f1 = f1_score(y_val, y_val_pred, zero_division=0)

    print(f"Validation accuracy = {val_acc:.4f}")
    print(f"Validation recall = {val_recall:.4f}")
    print(f"Validation F1 = {val_f1:.4f}")

    y_test_pred = model.predict(X_test)

    test_acc = accuracy_score(y_test, y_test_pred)
    test_recall = recall_score(y_test, y_test_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, zero_division=0)

    print(f"Testing accuracy = {test_acc:.4f}")
    print(f"Testing recall = {test_recall:.4f}")
    print(f"Testing F1 = {test_f1:.4f}")

    print(f"\n{confusion_matrix(y_test,y_test_pred)}")

