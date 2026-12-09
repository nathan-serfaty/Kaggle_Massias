"""
Models: two gradient-boosting libraries, each averaged over several random seeds.

  - LightGBM, trained much longer than in push 1: 2000 trees at a learning rate
    of 0.005 (push 1: 400 trees at 0.019), smaller trees and stronger
    regularisation (a leaf needs at least 400 snapshot rows);
  - XGBoost, 800 trees of depth 5.

Held-out results (validation by user in train_predict.py):
LightGBM alone and this ensemble reach the same AUC (about 0.77) and the
ensemble is slightly better in balanced accuracy; averaging two libraries and
several seeds also makes the predictions less dependent on one random draw.

The two probabilities are not on the same scale (LightGBM is trained with
balanced class weights, XGBoost is not), so they are combined as percentiles
within a reference population: a score of 0.7 means "riskier than 70% of the
reference users". By default the reference is the set being scored.
"""
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

NON_FEATURES = ["target", "snapshot"]
GENDERS = ["F", "M", "U"]
N_JOBS = os.cpu_count()

LGBM_PARAMS = dict(n_estimators=2000, learning_rate=0.005, num_leaves=15, min_child_samples=400,
                   subsample=0.86, subsample_freq=1, colsample_bytree=0.35, reg_lambda=3.37,
                   class_weight="balanced", verbose=-1, n_jobs=N_JOBS)
XGB_PARAMS = dict(n_estimators=800, learning_rate=0.02, max_depth=5, min_child_weight=20,
                  subsample=0.8, colsample_bytree=0.5, reg_lambda=5, tree_method="hist",
                  enable_categorical=True, n_jobs=N_JOBS)
LGBM_SEEDS = 5
XGB_SEEDS = 3


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def blend(parts, reference=None):
    """Mean percentile of each model's probability within the reference.

    parts: array (n_models, n_rows). reference: same layout, or None to use `parts`.
    """
    reference = parts if reference is None else reference
    pct = [np.searchsorted(np.sort(r), p, side="right") / len(r) for p, r in zip(parts, reference)]
    return np.mean(pct, axis=0)


class ChurnEnsemble:
    """LightGBM (LGBM_SEEDS seeds) + XGBoost (XGB_SEEDS seeds)."""

    def __init__(self, lgbm_seeds=LGBM_SEEDS, xgb_seeds=XGB_SEEDS):
        self.lgbm_seeds, self.xgb_seeds = lgbm_seeds, xgb_seeds
        self.reference = None

    def _x(self, X):
        X = X[self.features].copy()
        X["gender"] = pd.Categorical(X["gender"].astype(str), categories=GENDERS)   # native categorical
        return X

    def fit(self, X, y):
        self.features = feature_columns(X)
        Xm = self._x(X)
        self.lgbms = [lgb.LGBMClassifier(**LGBM_PARAMS, random_state=s).fit(Xm, y)
                      for s in range(self.lgbm_seeds)]
        self.xgbs = [xgb.XGBClassifier(**XGB_PARAMS, random_state=s).fit(Xm, y)
                     for s in range(self.xgb_seeds)]
        return self

    def predict_parts(self, X):
        """Probability given by each library (mean over its seeds): array (2, n_rows)."""
        Xm = self._x(X)
        p_lgbm = np.mean([m.predict_proba(Xm)[:, 1] for m in self.lgbms], axis=0)
        p_xgb = np.mean([m.predict_proba(Xm)[:, 1] for m in self.xgbs], axis=0)
        return np.vstack([p_lgbm, p_xgb])

    def set_reference(self, X_ref):
        """Fix the population that scores are expressed against."""
        self.reference = self.predict_parts(X_ref)
        return self

    def score(self, X):
        """Churn score in [0, 1], higher = more likely to cancel (not a probability)."""
        return blend(self.predict_parts(X), self.reference)
