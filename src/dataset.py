"""
Training set construction.

Task (as defined by the course): for each test user, predict whether they cancel
in the 10 days that follow the cutoff of 2018-11-20.

The train logs only tell us who cancelled BEFORE 2018-11-20, so we reproduce the
task inside the training period with snapshots: at a date T we compute features
from events before T, keep users still subscribed at T, and label them 1 if they
cancel in [T, T + 10 days).
"""
import pandas as pd

from features import build_features, churn_dates

HORIZON_DAYS = 10
CUTOFF = pd.Timestamp("2018-11-20 00:00:01")   # just after the last logged event
# Snapshot dates: weekly, the last one ends exactly at the cutoff (10 Nov + 10 days)
SNAPSHOT_DATES = ["2018-10-13", "2018-10-20", "2018-10-27", "2018-11-03", "2018-11-10"]


def make_snapshot(events, cancel, date, horizon=HORIZON_DAYS):
    """Features at `date` + label 'cancels within `horizon` days'."""
    T = pd.Timestamp(date)
    S = build_features(events, T)
    S = S.loc[~S.index.isin(cancel[cancel < T].index)].copy()   # still subscribed at T
    c = cancel.reindex(S.index)                                  # cancellation date or NaT
    S["target"] = ((c >= T) & (c < T + pd.Timedelta(days=horizon))).astype(int)
    S["snapshot"] = T
    return S


def make_training_set(events, dates=SNAPSHOT_DATES, horizon=HORIZON_DAYS):
    """Stack the snapshots. A user appears once per snapshot (validate with GroupKFold)."""
    cancel = churn_dates(events)
    return pd.concat([make_snapshot(events, cancel, d, horizon) for d in dates])
