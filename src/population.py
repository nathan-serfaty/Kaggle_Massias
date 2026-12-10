"""
Test users versus train users (push 4).

The test users are not a random sample of the train users still subscribed on
20 Nov: they are more active (more songs, sessions and risk pages per day). A
classifier tells the two groups apart (adversarial validation), and the same
classifier gives, for any user, how much more likely their features are among test
users than among train users: the density ratio p_test(x) / p_train(x).

Weighting held-out users by this ratio makes them look like the test users, so the
validation measures what the leaderboard measures.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from models import GENDERS, feature_columns

PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.5, verbose=-1)
N_FOLDS = 5


def _x(X, features):
    X = X[features].copy()
    X["gender"] = pd.Categorical(X["gender"].astype(str), categories=GENDERS)
    return X


def _folds(reference, X_test, seed=1):
    users = reference.index.unique().to_numpy()
    np.random.RandomState(seed).shuffle(users)
    fold_of_user = pd.Series(np.arange(len(users)) % N_FOLDS, index=users)
    return fold_of_user, np.random.RandomState(seed + 1).randint(0, N_FOLDS, len(X_test))


def adversarial_auc(reference, X_test):
    """Out-of-fold AUC of a classifier 'test user or train user?' (0.5 = same population)."""
    features = feature_columns(reference)
    fold_of_user, test_fold = _folds(reference, X_test)
    ref_fold = fold_of_user.reindex(reference.index).to_numpy()
    X = pd.concat([_x(reference, features), _x(X_test, features)])
    y = np.r_[np.zeros(len(reference)), np.ones(len(X_test))]
    fold = np.r_[ref_fold, test_fold]
    p = np.zeros(len(y))
    for k in range(N_FOLDS):
        clf = lgb.LGBMClassifier(**PARAMS, random_state=k).fit(X[fold != k], y[fold != k])
        p[fold == k] = clf.predict_proba(X[fold == k])[:, 1]
    return roc_auc_score(y, p)


def test_likeness(rows, reference, X_test):
    """Density ratio p_test(x) / p_reference(x) for snapshot rows of train users.

    Cross-fitted by user: the classifier that weights a user's rows never saw that
    user's features on 20 Nov. Clipped at the 99.5th percentile.
    """
    features = feature_columns(reference)
    fold_of_user, test_fold = _folds(reference, X_test)
    ref_fold = fold_of_user.reindex(reference.index).to_numpy()
    row_fold = fold_of_user.reindex(rows.index).fillna(0).to_numpy()
    Xr = _x(rows, features)
    w = np.zeros(len(rows))
    for k in range(N_FOLDS):
        X = pd.concat([_x(reference[ref_fold != k], features), _x(X_test[test_fold != k], features)])
        y = np.r_[np.zeros((ref_fold != k).sum()), np.ones((test_fold != k).sum())]
        clf = lgb.LGBMClassifier(**PARAMS, random_state=k).fit(X, y)
        m = row_fold == k
        p = np.clip(clf.predict_proba(Xr[m])[:, 1], 1e-3, 1 - 1e-3)
        w[m] = p / (1 - p) * (1 - y.mean()) / y.mean()
    return np.clip(w, 0, np.quantile(w, 0.995))


def weighted_balanced_accuracy(y, score, w, share):
    """Balanced accuracy when flagging the riskiest `share` of the (weighted) users."""
    order = np.argsort(-score, kind="stable")
    flag = np.zeros(len(score), bool)
    flag[order[np.cumsum(w[order]) / w.sum() <= share]] = True
    tpr = (w * y * flag).sum() / (w * y).sum()
    tnr = (w * (1 - y) * ~flag).sum() / (w * (1 - y)).sum()
    return 0.5 * (tpr + tnr)
