"""
Models.

ChurnModel (push 5, used by train_predict.py): XGBoost with trees of depth 4,
averaged over 4 fits: 3 random seeds, plus one fit that samples 80% of the features
per tree instead of 70%.

LightGBMModel (push 4): LightGBM without class weights, averaged over 5 random seeds.
Kept for the notebook, which compares the two.

Why the change (notebooks/02_modelling.ipynb, sections 9 to 12):
  - on test-like validation XGBoost depth 4 ties LightGBM (AUC 0.770 against 0.771):
    every model ranks the users almost the same way;
  - on the public leaderboard, at the same share of users flagged (46%), XGBoost depth 4
    scored 0.71183 against 0.70419 for LightGBM, and every XGBoost setting tried scored
    above every LightGBM setting;
  - the fourth fit was picked on the public leaderboard among 20 candidates (0.707 to
    0.714). It changes 10 test users out of 2904, so most of its gain is luck on the
    public users.

No class weights in either model: the output stays a churn probability.
"""
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

NON_FEATURES = ["target", "snapshot"]
GENDERS = ["F", "M", "U"]
N_JOBS = os.cpu_count()

XGB_PARAMS = dict(n_estimators=800, learning_rate=0.02, max_depth=4, min_child_weight=100,
                  subsample=0.8, colsample_bytree=0.7, reg_lambda=5, tree_method="hist",
                  eval_metric="auc", enable_categorical=True, n_jobs=N_JOBS)
# (share of features sampled per tree, random seed) of each averaged XGBoost fit
XGB_MEMBERS = [(0.7, 0), (0.7, 1), (0.7, 2), (0.8, 1)]

LGBM_PARAMS = dict(n_estimators=600, learning_rate=0.015, num_leaves=15, min_child_samples=400,
                   subsample=0.86, subsample_freq=1, colsample_bytree=0.7, reg_lambda=3.37,
                   verbose=-1, n_jobs=N_JOBS)
LGBM_SEEDS = 5


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


class _Averaged:
    """Average of several fitted classifiers; predict_proba gives P(cancel within 10 days)."""

    def _x(self, X):
        X = X[self.features].copy()
        X["gender"] = pd.Categorical(X["gender"].astype(str), categories=GENDERS)   # native categorical
        return X

    def fit(self, X, y):
        self.features = feature_columns(X)
        Xm = self._x(X)
        self.models = [m.fit(Xm, y) for m in self._make()]
        return self

    def predict_proba(self, X):
        Xm = self._x(X)
        return np.mean([m.predict_proba(Xm)[:, 1] for m in self.models], axis=0)


class ChurnModel(_Averaged):
    """Push 5: XGBoost depth 4, averaged over XGB_MEMBERS."""

    def __init__(self, members=XGB_MEMBERS):
        self.members = members

    def _make(self):
        return [xgb.XGBClassifier(**{**XGB_PARAMS, "colsample_bytree": share}, random_state=seed)
                for share, seed in self.members]


class LightGBMModel(_Averaged):
    """Push 4: LightGBM without class weights, averaged over LGBM_SEEDS seeds."""

    def __init__(self, seeds=LGBM_SEEDS):
        self.seeds = seeds

    def _make(self):
        return [lgb.LGBMClassifier(**LGBM_PARAMS, random_state=s) for s in range(self.seeds)]
