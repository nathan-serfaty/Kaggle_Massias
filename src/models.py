"""
Model (push 4): LightGBM without class weights, averaged over 5 random seeds.

Pushes 2 and 3 trained LightGBM with balanced class weights (each churner counted
about 20 times) and averaged it with XGBoost as percentiles. Without class weights:
  - LightGBM ranks held-out users slightly better (see train_predict.py), and adding
    XGBoost no longer helps;
  - the output is a churn probability: on held-out users the mean predicted
    probability matches the observed churn rate. The choice of the threshold
    (train_predict.py) relies on this.
"""
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

NON_FEATURES = ["target", "snapshot"]
GENDERS = ["F", "M", "U"]
N_JOBS = os.cpu_count()

LGBM_PARAMS = dict(n_estimators=600, learning_rate=0.015, num_leaves=15, min_child_samples=400,
                   subsample=0.86, subsample_freq=1, colsample_bytree=0.7, reg_lambda=3.37,
                   verbose=-1, n_jobs=N_JOBS)
SEEDS = 5


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


class ChurnModel:
    """LightGBM averaged over SEEDS random seeds; predict_proba gives P(cancel within 10 days)."""

    def __init__(self, seeds=SEEDS):
        self.seeds = seeds

    def _x(self, X):
        X = X[self.features].copy()
        X["gender"] = pd.Categorical(X["gender"].astype(str), categories=GENDERS)   # native categorical
        return X

    def fit(self, X, y):
        self.features = feature_columns(X)
        Xm = self._x(X)
        self.models = [lgb.LGBMClassifier(**LGBM_PARAMS, random_state=s).fit(Xm, y) for s in range(self.seeds)]
        return self

    def predict_proba(self, X):
        Xm = self._x(X)
        return np.mean([m.predict_proba(Xm)[:, 1] for m in self.models], axis=0)
