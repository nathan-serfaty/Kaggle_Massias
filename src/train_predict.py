"""
End-to-end script (push 4): build the daily snapshots, validate, train,
predict the test set and write the Kaggle submission.

Usage:
    python src/train_predict.py                     # data in ./data, writes submissions/submission.csv
    CHURN_DATA=/path/to/data python src/train_predict.py
    CHURN_OUT=/path/to/folder python src/train_predict.py  # folder for submission.csv
    python src/train_predict.py --skip-validation   # train + predict only
    python src/train_predict.py --test-share 0.47   # flag another share of the test users

Runtime: about 8 minutes on a 10-core laptop, validation included.

What changes from push 3 (details in notebooks/02_modelling.ipynb):
  1. The test users are not like the train users still subscribed on 20 Nov: a
     classifier tells the two groups apart (AUC 0.62), the test users are more active
     and the model expects more of them to cancel (6.3% of them, against 4.1% of the
     train users). Validation now reweights held-out users so that they look like
     the test users (population.py).
  2. LightGBM without class weights (models.py), trained on 34 daily snapshots from
     8 Oct: test-like held-out AUC 0.771, against 0.769 with the class weights of push 3.
  3. How many users to flag. For balanced accuracy the best rule is to flag a user when
     their churn probability is above the churn rate of the population scored. Push 3
     transferred a score threshold from the train users, which assumes the same churn
     rate in both groups, and flagged 47%. With the higher churn rate of the test users:
       - the rule above, applied to the test users' probabilities, flags 34% of them;
       - test-like validation peaks at 36% (balanced accuracy 0.704), within 0.005 of
         it from 30 to 45%;
     we flag TEST_SHARE = 40%, slightly above both, because on the public leaderboard
     larger shares did well (47%: 0.69889 for push 3, 30% and 60%: 0.661 and 0.666 with
     the push 1 model).
  4. Public leaderboard: 0.69888, a tie with push 3 (validation expected push 3 lower;
     it was a bit lucky on the public half of the test users).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dataset import CUTOFF, SNAPSHOT_DATES, alive_at, make_training_set
from features import build_features, load_events
from models import ChurnModel
from population import adversarial_auc, test_likeness, weighted_balanced_accuracy

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CHURN_DATA", ROOT / "data")).expanduser()
OUT = Path(os.environ.get("CHURN_OUT", ROOT / "submissions")).expanduser()

EVAL_DATES = ["2018-10-27", "2018-11-03", "2018-11-10"]
N_FOLDS = 5
SHARES = np.round(np.arange(0.25, 0.605, 0.01), 2)
# Share of test users predicted as churners (see point 3 above)
TEST_SHARE = 0.40


def validate(train, reference, X_test):
    """Held-out users, 5 folds, weighted to look like the test users.

    The folds split USERS: a user is never in training and evaluation at the same
    time, in any snapshot. Every other user stays in training, including those who
    cancelled before the evaluation date, exactly like the final model.
    Scored on three snapshots; the last one (10 Nov) ends on 20 Nov like the test.
    """
    ev = train[train["snapshot"].isin(pd.to_datetime(EVAL_DATES))]
    w = test_likeness(ev, reference, X_test)
    users = ev.index.unique().to_numpy()
    np.random.RandomState(0).shuffle(users)
    fold_of_user = pd.Series(np.arange(len(users)) % N_FOLDS, index=users)
    row_fold = fold_of_user.reindex(ev.index).to_numpy()
    p = np.zeros(len(ev))
    for k in range(N_FOLDS):
        held = fold_of_user.index[fold_of_user == k]
        fit_rows = train[~train.index.isin(held)]
        p[row_fold == k] = ChurnModel().fit(fit_rows, fit_rows["target"]).predict_proba(ev[row_fold == k])
        print(f"  fold {k + 1}/{N_FOLDS} done", flush=True)

    curves = []
    for d in EVAL_DATES:
        m = (ev["snapshot"] == pd.Timestamp(d)).to_numpy()
        y, s, wm = ev["target"].to_numpy()[m], p[m], w[m]
        curve = np.array([weighted_balanced_accuracy(y, s, wm, q) for q in SHARES])
        curves.append(curve)
        print(f"held-out snapshot {d}: {m.sum()} users | churn rate {y.mean():.3f}, predicted {s.mean():.3f} | "
              f"test-like: churn rate {np.average(y, weights=wm):.3f}, predicted {np.average(s, weights=wm):.3f}, "
              f"AUC {roc_auc_score(y, s, sample_weight=wm):.4f}, best BA {curve.max():.4f} "
              f"when flagging {SHARES[curve.argmax()]:.0%}")
    mean_curve = np.mean(curves, axis=0)
    print("mean test-like held-out BA by share flagged: " + "  ".join(
        f"{q:.0%} {b:.4f}" for q, b in zip(SHARES, mean_curve) if round(q * 100) % 5 == 0 or q == TEST_SHARE))
    print(f"-> best share: {SHARES[mean_curve.argmax()]:.0%} (BA {mean_curve.max():.4f}); "
          f"TEST_SHARE {TEST_SHARE:.0%}: BA {mean_curve[np.argmin(abs(SHARES - TEST_SHARE))]:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--test-share", type=float, default=TEST_SHARE,
                        help="share of the test users predicted as churners")
    args = parser.parse_args()
    t0 = time.time()

    train_events = load_events(DATA / "train.parquet")
    train = make_training_set(train_events)
    # Train users still subscribed at the test cutoff, described exactly like the test users
    reference = alive_at(train_events, CUTOFF)
    del train_events
    X_test = build_features(load_events(DATA / "test.parquet"), CUTOFF)
    print(f"training set: {len(train)} rows ({len(SNAPSHOT_DATES)} daily snapshots, "
          f"{train.index.nunique()} users), churn rate {train['target'].mean():.3f}  "
          f"[{time.time() - t0:.0f}s]", flush=True)
    print(f"test users vs train users still subscribed on 20 Nov: adversarial AUC "
          f"{adversarial_auc(reference, X_test):.3f} (0.5 = same population)", flush=True)

    if not args.skip_validation:
        validate(train, reference, X_test)
        print(f"validation done [{time.time() - t0:.0f}s]", flush=True)

    model = ChurnModel().fit(train, train["target"])
    p_ref = model.predict_proba(reference)
    sample = pd.read_csv(DATA / "example_submission.csv")
    # Test ids with no logged-in activity (one pseudo user holding all logged-out events) -> lowest risk
    p = pd.Series(model.predict_proba(X_test), index=X_test.index).reindex(sample["id"].astype(str)).fillna(0).to_numpy()
    print(f"final model trained [{time.time() - t0:.0f}s]\n"
          f"expected churn rate: test users {p.mean():.3f}, train users still subscribed {p_ref.mean():.3f}\n"
          f"test users whose churn probability is above the test churn rate: {(p > p.mean()).mean():.1%}")

    threshold = np.quantile(p, 1 - args.test_share)
    sub = pd.DataFrame({"id": sample["id"], "target": (p >= threshold).astype(int)})
    assert len(sub) == len(sample) and sub["target"].isin([0, 1]).all()
    OUT.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT / "submission.csv", index=False)
    print(f"wrote {OUT / 'submission.csv'}: {sub['target'].mean():.1%} of test users predicted to churn  "
          f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
