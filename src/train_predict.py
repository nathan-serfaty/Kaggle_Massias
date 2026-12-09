"""
End-to-end script (push 2): build the daily snapshots, validate, train,
predict the test set and write the Kaggle submission.

Usage:
    python src/train_predict.py                     # data in ./data, writes submissions/submission.csv
    CHURN_DATA=/path/to/data python src/train_predict.py
    CHURN_OUT=/path/to/folder python src/train_predict.py  # folder for submission.csv
    python src/train_predict.py --skip-validation   # train + predict only
    python src/train_predict.py --test-share 0.40   # flag another share of the test users
    python src/train_predict.py --derived           # flag the share given by the score threshold (step 3)

Runtime: about 13 minutes on a 10-core laptop, validation included.

How many users to flag (the metric is balanced accuracy, so this matters as much as the model):
  1. validation gives the share of users that maximises balanced accuracy on held-out
     users (32%);
  2. this share is turned into a SCORE threshold on a reference population: the train
     users still subscribed on 20 Nov, described at the same date as the test users
     (same history length);
  3. the threshold is applied as is to the test users. They are more active than the
     train users (more songs and more risk pages per day), so they score higher and the
     same threshold flags more of them;
  4. the validated optimum is flat (28-32% flag almost the same balanced accuracy) and,
     depending on where in it we stand, step 3 flags 45 to 50% of the test users. We
     flag TEST_SHARE = 47%, the middle of this range, which is also the best share found
     on the public leaderboard with the push 1 model (30% -> 0.661, 47% -> 0.688,
     60% -> 0.666). The first push 2 submission used step 3 directly (49.8% flagged,
     public score 0.68872).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from dataset import CUTOFF, SNAPSHOT_DATES, alive_at, make_training_set
from features import build_features, load_events
from models import ChurnEnsemble, blend

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CHURN_DATA", ROOT / "data")).expanduser()
OUT = Path(os.environ.get("CHURN_OUT", ROOT / "submissions")).expanduser()

EVAL_DATES = ["2018-10-27", "2018-11-03", "2018-11-10"]
N_FOLDS = 5
SHARES = np.round(np.arange(0.15, 0.605, 0.01), 2)
# Best share found by validate() (used with --skip-validation)
SHARE_VALIDATED = 0.32
# Share of test users predicted as churners (see step 4 above)
TEST_SHARE = 0.47


def validate(train):
    """Held-out users, 5 folds -> share of users to flag.

    The folds split USERS: a user is never in training and evaluation at the same
    time, in any snapshot. Every other user stays in training, including those who
    cancelled before the evaluation date, exactly like the final model (push 1 left
    them out, which underestimated the model: AUC 0.739 instead of about 0.767).
    Scored on three snapshots; the last one (10 Nov) ends on 20 Nov like the test.
    """
    ev = train[train["snapshot"].isin(pd.to_datetime(EVAL_DATES))]
    users = ev.index.unique().to_numpy()
    np.random.RandomState(0).shuffle(users)
    fold_of_user = pd.Series(np.arange(len(users)) % N_FOLDS, index=users)
    row_fold = fold_of_user.reindex(ev.index).to_numpy()
    parts = np.zeros((2, len(ev)))
    for k in range(N_FOLDS):
        held = fold_of_user.index[fold_of_user == k]
        fit_rows = train[~train.index.isin(held)]
        model = ChurnEnsemble().fit(fit_rows, fit_rows["target"])
        parts[:, row_fold == k] = model.predict_parts(ev[row_fold == k])
        print(f"  fold {k + 1}/{N_FOLDS} done", flush=True)

    curves = []
    for d in EVAL_DATES:
        m = (ev["snapshot"] == pd.Timestamp(d)).to_numpy()
        y = ev["target"].to_numpy()[m]
        s = blend(parts[:, m])                      # percentiles within the snapshot
        curve = np.array([balanced_accuracy_score(y, s >= np.quantile(s, 1 - q)) for q in SHARES])
        curves.append(curve)
        print(f"held-out snapshot {d}: {m.sum()} users, churn rate {y.mean():.3f}, "
              f"AUC = {roc_auc_score(y, s):.4f} (LightGBM {roc_auc_score(y, parts[0, m]):.4f}, "
              f"XGBoost {roc_auc_score(y, parts[1, m]):.4f}), "
              f"best BA = {curve.max():.4f} when flagging {SHARES[curve.argmax()]:.0%}")
    mean_curve = np.mean(curves, axis=0)
    print("mean held-out BA by share flagged: " + "  ".join(
        f"{q:.0%} {b:.4f}" for q, b in zip(SHARES, mean_curve) if round(q * 100) % 5 == 0))
    best = float(SHARES[mean_curve.argmax()])
    print(f"-> best share: {best:.0%} (mean held-out BA {mean_curve.max():.4f})")
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--test-share", type=float, default=TEST_SHARE,
                        help="share of the test users predicted as churners")
    parser.add_argument("--derived", action="store_true",
                        help="use the score threshold from validation instead of a fixed share")
    args = parser.parse_args()
    t0 = time.time()

    train_events = load_events(DATA / "train.parquet")
    train = make_training_set(train_events)
    # Reference population for the threshold: train users still subscribed at the test
    # cutoff, described exactly like the test users (same date, same history length)
    reference = alive_at(train_events, CUTOFF)
    del train_events
    print(f"training set: {len(train)} rows ({len(SNAPSHOT_DATES)} daily snapshots, "
          f"{train.index.nunique()} users), churn rate {train['target'].mean():.3f}  "
          f"[{time.time() - t0:.0f}s]", flush=True)

    share = SHARE_VALIDATED if args.skip_validation else validate(train)
    print(f"validation done [{time.time() - t0:.0f}s]", flush=True)

    model = ChurnEnsemble().fit(train, train["target"])
    model.set_reference(reference)
    X_test = build_features(load_events(DATA / "test.parquet"), CUTOFF)
    print(f"final model trained, test features built [{time.time() - t0:.0f}s]", flush=True)

    sample = pd.read_csv(DATA / "example_submission.csv")
    # Test ids with no logged-in activity (one pseudo user holding all logged-out events) -> lowest risk
    score = pd.Series(model.score(X_test), index=X_test.index).reindex(sample["id"].astype(str)).fillna(0).to_numpy()
    derived = np.quantile(model.score(reference), 1 - share)
    print(f"score threshold of the riskiest {share:.0%} of the {len(reference)} reference users "
          f"-> flags {(score >= derived).mean():.1%} of the test users")
    threshold = derived if args.derived else np.quantile(score, 1 - args.test_share)
    sub = pd.DataFrame({"id": sample["id"], "target": (score >= threshold).astype(int)})
    assert len(sub) == len(sample) and sub["target"].isin([0, 1]).all()
    OUT.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT / "submission.csv", index=False)
    print(f"wrote {OUT / 'submission.csv'}: {sub['target'].mean():.1%} of test users predicted to churn  "
          f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
