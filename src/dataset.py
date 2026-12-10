"""
Training set construction.

Task (as defined by the course): for each test user, predict whether they cancel
in the 10 days that follow the cutoff of 2018-11-20.

The train logs only tell us who cancelled BEFORE 2018-11-20, so we reproduce the
task inside the training period with snapshots: at a date T we compute features
from events before T, keep users still subscribed at T, and label them 1 if they
cancel in [T, T + 10 days).

Push 2: one snapshot per day instead of one per week. Each user appears in many
snapshots, so the model sees many more (correlated) examples and every day of the
week; validation must therefore split by user.

Push 4: the snapshots start on 8 Oct (one week of history) instead of 15 Oct: 34
snapshots instead of 27. The early October cancellations become positive examples,
and held-out AUC improves slightly (+0.001, see train_predict.py).
"""
import pandas as pd
from joblib import Parallel, delayed

from features import build_features, churn_dates

HORIZON_DAYS = 10
CUTOFF = pd.Timestamp("2018-11-20 00:00:01")   # just after the last logged event
# Daily snapshots. The first one keeps one week of history; the last one (10 Nov) ends exactly at the cutoff.
SNAPSHOT_DATES = [d.strftime("%Y-%m-%d") for d in pd.date_range("2018-10-08", "2018-11-10", freq="D")]


def alive_at(events, date, cancel=None):
    """Features at `date` of the users still subscribed at that date (no label)."""
    T = pd.Timestamp(date)
    cancel = churn_dates(events) if cancel is None else cancel
    S = build_features(events, T)
    return S.loc[~S.index.isin(cancel[cancel < T].index)].copy()


def make_snapshot(events, cancel, date, horizon=HORIZON_DAYS):
    """Features at `date` + label 'cancels within `horizon` days'."""
    T = pd.Timestamp(date)
    S = alive_at(events, T, cancel)
    c = cancel.reindex(S.index)                                  # cancellation date or NaT
    S["target"] = ((c >= T) & (c < T + pd.Timedelta(days=horizon))).astype(int)
    S["snapshot"] = T
    return S


def make_training_set(events, dates=SNAPSHOT_DATES, horizon=HORIZON_DAYS, n_jobs=5):
    """Stack the snapshots (built in parallel). A user appears once per snapshot."""
    cancel = churn_dates(events)
    parts = Parallel(n_jobs=n_jobs)(delayed(make_snapshot)(events, cancel, d, horizon) for d in dates)
    return pd.concat(parts)
