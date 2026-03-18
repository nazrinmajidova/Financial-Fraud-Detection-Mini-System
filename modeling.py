import pandas as pd
from sklearn.ensemble import IsolationForest

def train_isolation_forest(X, contamination=0.005, random_state=42):
    model = IsolationForest(n_estimators=100, contamination=contamination, random_state=random_state)
    model.fit(X)
    return model

def predict_anomalies(model, X):
    y_pred = model.predict(X)
    return pd.Series(y_pred).map({1:0, -1:1})