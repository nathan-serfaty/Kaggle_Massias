"""
Feature engineering: turn the raw event log (one row per user action)
into a table with one row per user.

Anti-leakage rule: we only use events strictly BEFORE a cutoff date, and
never the cancellation pages. The same function is applied to the training
snapshots and to the test set, so features are computed identically.

What changed since v1 (push 1):
  - only logged-in events: the test log groups every logged-out / guest event
    under a single pseudo user, which does not exist in the train log;
  - no raw cumulative counts: a snapshot taken on 15 Oct has two weeks of history
    while the test set has seven, so totals are not comparable between them.
    Every volume is a rate per observed day or a rate over a fixed recent window;
  - churn-risk features. In the logs, "Cancel" only ever follows four pages
    (Downgrade, Roll Advert, Settings, Thumbs Down), with a probability that is
    the same for everyone and stable over time, but depends on the level
    (free / paid). The expected number of cancellations per day of a user is
    therefore sum(visits of these pages x probability): we estimate it over the
    whole history, over recent windows and since the last level change;
  - sessions: gaps between sessions, time since the last one relative to the usual gap;
  - daily activity over the last two weeks: trend (slope) and regularity;
  - level history: upgrades / downgrades, time spent at the current level.
"""
import numpy as np
import pandas as pd

# Columns we need (present in both train.parquet and test.parquet)
COLS = ["userId", "time", "page", "sessionId", "level", "length",
        "registration", "gender", "itemInSession", "auth"]

# Pages that reveal the target: excluded from all features
CHURN_PAGES = ["Cancel", "Cancellation Confirmation"]

# Pages whose frequency we count
PAGES = ["NextSong", "Thumbs Up", "Thumbs Down", "Add to Playlist", "Add Friend",
         "Roll Advert", "Home", "Logout", "Help", "Error", "Settings",
         "Save Settings", "About", "Downgrade", "Upgrade",
         "Submit Downgrade", "Submit Upgrade"]

# P(next page = "Cancel" | current page, level), measured on the training logs
# (01_eda / 02_modelling: identical across weeks and across tenure buckets)
CANCEL_PROBA = {("Downgrade", "paid"): 0.0144, ("Downgrade", "free"): 0.0144,
                ("Roll Advert", "free"): 0.0036, ("Roll Advert", "paid"): 0.0211,
                ("Settings", "free"): 0.0080, ("Settings", "paid"): 0.0067,
                ("Thumbs Down", "free"): 0.0048, ("Thumbs Down", "paid"): 0.0022}
RISK_PAGES = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down"]

WINDOWS = (3, 7, 14, 21)          # recent windows, in days
LOGS_START = pd.Timestamp("2018-10-01")


def load_events(path, columns=COLS):
    """Load a parquet log (logged-in events only) with compact dtypes, sorted by time."""
    df = pd.read_parquet(path, columns=columns)
    df = df.loc[df["auth"].isin(["Logged In", "Cancelled"])].drop(columns="auth")
    # Repeated strings -> category (about 10x less memory)
    for c in ["userId", "page", "level", "gender"]:
        df[c] = df[c].astype("category")
    df["length"] = df["length"].astype("float32")
    df["sessionId"] = df["sessionId"].astype("int32")
    df["itemInSession"] = df["itemInSession"].astype("int32")
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    # Per-event churn-risk weight: P(Cancel follows), 0 for pages that cannot lead to it
    proba = pd.Series(CANCEL_PROBA)
    key = pd.MultiIndex.from_arrays([df["page"].astype(str), df["level"].astype(str)])
    df["risk"] = proba.reindex(key).fillna(0).to_numpy(dtype="float32")
    df["is_song"] = (df["page"] == "NextSong").astype("int8")
    return df


def churn_dates(events):
    """Date of 'Cancellation Confirmation' for each churner (Series indexed by userId)."""
    cc = events.loc[events["page"] == "Cancellation Confirmation"]
    d = cc.groupby("userId", observed=True)["time"].min()
    d.index = d.index.astype(str)
    return d


def _slug(page):
    return page.lower().replace(" ", "_")


def build_features(events, cutoff):
    """One row per user, computed from events before `cutoff`."""
    cutoff = pd.Timestamp(cutoff)
    ev = events.loc[(events["time"] < cutoff) & ~events["page"].isin(CHURN_PAGES)]
    uid = ev["userId"]
    g = ev.groupby(uid, observed=True)
    max_days = (cutoff - LOGS_START).total_seconds() / 86400
    f = {}                                          # column name -> Series indexed by user

    def by_user(s, fill=0):
        return s.reindex(idx, fill_value=fill)

    def days_before(ts):
        return (cutoff - ts).dt.total_seconds() / 86400

    # --- Observation window -----------------------------------------------------------
    first, last, reg = g["time"].min(), g["time"].max(), g["registration"].first()
    idx = first.index
    start = reg.clip(lower=LOGS_START)               # observed from max(start of logs, registration)
    obs = days_before(start).clip(lower=1)
    f["tenure_days"] = days_before(reg)
    f["days_since_last"] = days_before(last)
    f["first_delay_days"] = ((first - start).dt.total_seconds() / 86400).clip(lower=0)
    f["active_span_ratio"] = (days_before(first) - days_before(last)) / obs
    n_days = ev["time"].dt.floor("D").groupby(uid, observed=True).nunique()
    f["active_day_ratio"] = n_days / obs

    # --- Whole-history rates (per observed day) and ratios per song --------------------
    n_events, songs = g.size(), g["is_song"].sum()
    s1 = songs.clip(lower=1)
    f["events_per_day"] = n_events / obs
    f["songs_per_day"] = songs / obs
    f["listen_hours_per_day"] = g["length"].sum() / 3600 / obs
    f["songs_per_active_day"] = songs / n_days
    f["non_song_share"] = 1 - songs / n_events
    counts = (ev.groupby([uid, "page"], observed=True).size()
                .unstack(fill_value=0).reindex(columns=PAGES, fill_value=0).reindex(idx, fill_value=0))
    for p in PAGES[1:]:
        f["per_day_" + _slug(p)] = counts[p] / obs
        f["per_song_" + _slug(p)] = counts[p] / s1
    f["thumbs_ratio"] = (counts["Thumbs Up"] + 1) / (counts["Thumbs Down"] + 1)

    # --- Churn risk: expected number of Cancel transitions ------------------------------
    risk = g["risk"].sum()
    f["risk_per_day"] = risk / obs
    f["risk_per_active_day"] = risk / n_days
    f["risk_per_song"] = risk / s1

    # --- Recent windows -----------------------------------------------------------------
    for w in WINDOWS:
        rec = ev.loc[ev["time"] >= cutoff - pd.Timedelta(days=w)]
        ru = rec["userId"]
        rg = rec.groupby(ru, observed=True)
        span = np.minimum(w, obs)
        f[f"songs_per_day_{w}d"] = by_user(rg["is_song"].sum()) / span
        f[f"events_per_day_{w}d"] = by_user(rg.size()) / span
        f[f"risk_per_day_{w}d"] = by_user(rg["risk"].sum()) / span
        f[f"active_days_{w}d"] = by_user(rec["time"].dt.floor("D").groupby(ru, observed=True).nunique()) / span
        f[f"sessions_per_day_{w}d"] = by_user(rg["sessionId"].nunique()) / span
        # > 1: more active than usual; < 1: activity is dropping
        f[f"trend_songs_{w}d"] = f[f"songs_per_day_{w}d"] / (f["songs_per_day"] + 1e-3)
        f[f"trend_risk_{w}d"] = f[f"risk_per_day_{w}d"] / (f["risk_per_day"] + 1e-5)
        if w in (7, 14):
            for p in RISK_PAGES:
                c = (rec["page"] == p).groupby(ru, observed=True).sum()
                f[f"{_slug(p)}_per_day_{w}d"] = by_user(c) / span

    # --- Daily songs over the last 14 days: slope and regularity ------------------------
    last14 = ev.loc[ev["time"] >= cutoff - pd.Timedelta(days=14)]
    day_k = ((cutoff - last14["time"]).dt.total_seconds() // 86400).astype(int).clip(0, 13)
    daily = (last14["is_song"].groupby([last14["userId"], day_k], observed=True).sum()
             .unstack(fill_value=0).reindex(columns=range(14), fill_value=0).reindex(idx, fill_value=0))
    x = -np.arange(14, dtype=float)                 # column k = k days before the cutoff
    xc = x - x.mean()
    f["songs_slope_14d"] = pd.Series((daily.to_numpy() @ xc) / (xc @ xc), index=idx) / (f["songs_per_day"] + 1)
    f["songs_cv_14d"] = daily.std(axis=1) / (daily.mean(axis=1) + 1)

    # --- Sessions: length, gaps between sessions -------------------------------------------
    s = (ev.groupby([uid, ev["sessionId"]], observed=True)["time"].agg(["min", "max", "size"])
           .reset_index().sort_values(["userId", "min"]))
    s["hours"] = (s["max"] - s["min"]).dt.total_seconds() / 3600
    s["gap_h"] = (s["min"] - s.groupby("userId", observed=True)["max"].shift(1)).dt.total_seconds() / 3600
    sg = s.groupby("userId", observed=True)
    n_sessions = sg.size().reindex(idx)
    f["sessions_per_day"] = n_sessions / obs
    f["session_events_mean"] = sg["size"].mean().reindex(idx)
    f["session_hours_mean"] = sg["hours"].mean().reindex(idx)
    f["gap_h_mean"] = sg["gap_h"].mean().reindex(idx)
    f["gap_h_median"] = sg["gap_h"].median().reindex(idx)
    f["gap_h_std"] = sg["gap_h"].std().reindex(idx)
    f["gap_h_last"] = sg["gap_h"].last().reindex(idx)
    # time since the last activity, in "usual gaps" (> 1: the user is late)
    f["overdue_ratio"] = (f["days_since_last"] * 24) / (f["gap_h_mean"].fillna(obs * 24) + 1)
    f["last_session_rel"] = sg["size"].last().reindex(idx) / f["session_events_mean"]
    f["risk_per_session"] = risk / n_sessions

    # --- Level (events are sorted, so .last() is the most recent value) -------------------
    last_rows = g[["level", "gender"]].last()
    f["is_paid"] = (last_rows["level"].astype(str) == "paid").astype(int)
    f["paid_share"] = (ev["level"] == "paid").groupby(uid, observed=True).mean()
    f["n_level_changes_per_day"] = (counts["Submit Upgrade"] + counts["Submit Downgrade"]) / obs
    sub = ev.loc[ev["page"].isin(["Submit Upgrade", "Submit Downgrade"])]
    last_change = sub.groupby(sub["userId"], observed=True)["time"].max().reindex(idx)
    f["days_since_level_change"] = days_before(last_change).fillna(f["tenure_days"])

    # --- Rates since the last level change (the risk pages depend on the level) -----------
    level_start = last_change.fillna(start).clip(lower=start)
    days_at_level = days_before(level_start).clip(lower=1)
    at_level = ev.loc[ev["time"].to_numpy() >= level_start.reindex(uid).to_numpy()]
    lg = at_level.groupby(at_level["userId"], observed=True)
    f["days_at_level"] = days_at_level
    f["risk_per_day_level"] = by_user(lg["risk"].sum()) / days_at_level
    f["songs_per_day_level"] = by_user(lg["is_song"].sum()) / days_at_level
    f["risk_per_song_level"] = f["risk_per_day_level"] / (f["songs_per_day_level"] + 1)

    # --- Days since the last visit of "signal" pages (max_days if never) ------------------
    for p in ["Downgrade", "Settings", "Help", "Thumbs Down", "Roll Advert", "Error", "Upgrade"]:
        e = ev.loc[ev["page"] == p]
        last_p = e.groupby(e["userId"], observed=True)["time"].max()
        f[f"days_since_{_slug(p)}"] = days_before(last_p).reindex(idx).fillna(max_days)

    out = pd.DataFrame(f, index=idx)
    out["gender"] = last_rows["gender"].astype(str).replace("nan", "U")
    out.index = out.index.astype(str)
    out.index.name = "userId"
    return out.replace([np.inf, -np.inf], np.nan)
