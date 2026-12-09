"""
Models: a scikit-learn baseline (logistic regression) and LightGBM,
combined in a simple average of probabilities.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CAT = ["gender"]
NON_FEATURES = ["target", "snapshot"]

# Found with RandomizedSearchCV (20 draws x 5 folds grouped by user, scoring = ROC AUC)
LGBM_PARAMS = dict(n_estimators=400, learning_rate=0.019, num_leaves=19, min_child_samples=124,
                   subsample=0.86, subsample_freq=1, colsample_bytree=0.45, reg_lambda=3.37,
                   class_weight="balanced", verbose=-1, n_jobs=2)
N_SEEDS = 5


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def make_logreg(num_cols):
    """Baseline: log1p + scaling on counts (heavy-tailed), one-hot on gender."""
    pre = ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT),
    ])
    # class_weight="balanced": both classes weigh the same, like the balanced accuracy
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))])


class ChurnEnsemble:
    """0.5 x (LightGBM averaged over N_SEEDS seeds) + 0.5 x logistic regression."""

    def fit(self, X, y):
        self.features = feature_columns(X)
        self.num = [c for c in self.features if c not in CAT]
        self.cats = X["gender"].astype(str).astype("category").cat.categories
        Xl = self._lgb_input(X)
        self.lgbms = [lgb.LGBMClassifier(**LGBM_PARAMS, random_state=s).fit(Xl, y) for s in range(N_SEEDS)]
        self.logreg = make_logreg(self.num).fit(self._lr_input(X), y)
        return self

    def _lgb_input(self, X):
        X = X[self.features].copy()
        X["gender"] = pd.Categorical(X["gender"].astype(str), categories=self.cats)   # native categorical
        return X

    def _lr_input(self, X):
        return X[self.features].assign(gender=X["gender"].astype(str))

    def predict_proba(self, X):
        p_lgb = np.mean([m.predict_proba(self._lgb_input(X))[:, 1] for m in self.lgbms], axis=0)
        p_lr = self.logreg.predict_proba(self._lr_input(X))[:, 1]
        return 0.5 * p_lgb + 0.5 * p_lr


def best_threshold(y, p):
    """Threshold maximising the balanced accuracy on out-of-fold predictions."""
    grid = np.quantile(p, np.linspace(0.01, 0.99, 197))
    scores = [balanced_accuracy_score(y, p >= t) for t in grid]
    i = int(np.argmax(scores))
    return grid[i], scores[i]
