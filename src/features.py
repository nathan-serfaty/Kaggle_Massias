"""
Feature engineering: turn the raw event log (one row per user action)
into a table with one row per user.

Anti-leakage rule: we only use events strictly BEFORE a cutoff date, and
never the cancellation pages. The same function is applied to the training
snapshots and to the test set, so features are computed identically.
"""
import pandas as pd

# Columns we need (present in both train.parquet and test.parquet)
COLS = ["userId", "time", "page", "sessionId", "level", "length",
        "registration", "gender", "itemInSession"]

# Pages that reveal the target: excluded from all features
CHURN_PAGES = ["Cancel", "Cancellation Confirmation"]

# Pages whose frequency we count
PAGES = ["NextSong", "Thumbs Up", "Thumbs Down", "Add to Playlist", "Add Friend",
         "Roll Advert", "Home", "Logout", "Help", "Error", "Settings",
         "Save Settings", "About", "Downgrade", "Upgrade",
         "Submit Downgrade", "Submit Upgrade"]

LOGS_START = pd.Timestamp("2018-10-01")


def load_events(path, columns=COLS):
    """Load a parquet log with compact dtypes, sorted by time."""
    df = pd.read_parquet(path, columns=columns)
    # Repeated strings -> category (about 10x less memory)
    for c in ["userId", "page", "level", "gender"]:
        df[c] = df[c].astype("category")
    df["length"] = df["length"].astype("float32")
    df["sessionId"] = df["sessionId"].astype("int32")
    df["itemInSession"] = df["itemInSession"].astype("int32")
    # Sorting once makes "last event" = groupby().last()
    return df.sort_values("time", kind="stable").reset_index(drop=True)


def churn_dates(events):
    """Date of 'Cancellation Confirmation' for each churner (Series indexed by userId)."""
    cc = events.loc[events["page"] == "Cancellation Confirmation"]
    d = cc.groupby("userId", observed=True)["time"].min()
    d.index = d.index.astype(str)
    return d


def _slug(page):
    return page.lower().replace(" ", "_")


def build_features(events, cutoff):
    """One row per user, computed from events before `cutoff`.

    Feature families:
      - volume: events, sessions, active days, listening hours;
      - page counts, normalised per observed day and per song played;
      - recency and trend: days since last activity / last visit of key pages,
        activity in the last 3, 7 and 14 days relative to the user's average;
      - sessions: mean length, last session relative to the mean;
      - profile: tenure, paid/free level, gender.
    """
    cutoff = pd.Timestamp(cutoff)
    ev = events.loc[(events["time"] < cutoff) & ~events["page"].isin(CHURN_PAGES)]
    g = ev.groupby("userId", observed=True)
    max_days = (cutoff - LOGS_START).total_seconds() / 86400

    # --- Volume ---------------------------------------------------------------
    f = pd.DataFrame({
        "n_events": g.size(),
        "n_sessions": g["sessionId"].nunique(),
        "first": g["time"].min(),
        "last": g["time"].max(),
        "registration": g["registration"].first(),
        "listen_hours": g["length"].sum() / 3600,
        "max_item_in_session": g["itemInSession"].max(),
    })
    f["n_active_days"] = ev.assign(d=ev["time"].dt.floor("D")).groupby("userId", observed=True)["d"].nunique()

    # Observed window: from max(start of logs, registration) to the cutoff
    start = f["registration"].clip(lower=LOGS_START)
    f["obs_days"] = ((cutoff - start).dt.total_seconds() / 86400).clip(lower=1)
    f["tenure_days"] = (cutoff - f["registration"]).dt.total_seconds() / 86400
    f["days_since_last"] = (cutoff - f["last"]).dt.total_seconds() / 86400
    f["days_since_first"] = (cutoff - f["first"]).dt.total_seconds() / 86400
    f["active_span_days"] = f["days_since_first"] - f["days_since_last"]

    # --- Page counts, per day and per song ---------------------------------------
    counts = (ev.groupby(["userId", "page"], observed=True).size()
                .unstack(fill_value=0).reindex(columns=PAGES, fill_value=0))
    counts.columns = ["n_" + _slug(p) for p in PAGES]
    f = f.join(counts).fillna({c: 0 for c in counts.columns})

    songs = f["n_nextsong"].clip(lower=1)
    for p in PAGES:
        c = "n_" + _slug(p)
        f[c.replace("n_", "per_day_")] = f[c] / f["obs_days"]
        if p != "NextSong":
            f[c.replace("n_", "per_song_")] = f[c] / songs

    f["events_per_day"] = f["n_events"] / f["obs_days"]
    f["sessions_per_day"] = f["n_sessions"] / f["obs_days"]
    f["active_day_ratio"] = f["n_active_days"] / f["obs_days"]
    f["songs_per_session"] = f["n_nextsong"] / f["n_sessions"]
    f["thumbs_ratio"] = (f["n_thumbs_up"] + 1) / (f["n_thumbs_down"] + 1)

    # --- Recent activity and trend --------------------------------------------
    for w in (7, 14):
        recent = ev.loc[ev["time"] >= cutoff - pd.Timedelta(days=w)]
        rg = recent.groupby("userId", observed=True)
        f[f"events_last{w}d"] = rg.size().reindex(f.index, fill_value=0)
        f[f"songs_last{w}d"] = (recent["page"] == "NextSong").groupby(recent["userId"], observed=True).sum().reindex(f.index, fill_value=0)
        f[f"sessions_last{w}d"] = rg["sessionId"].nunique().reindex(f.index, fill_value=0)
        # > 1: more active than usual; < 1: activity is dropping
        f[f"trend_songs_{w}d"] = (f[f"songs_last{w}d"] / w) / (f["n_nextsong"] / f["obs_days"] + 1e-3)
        f[f"downgrade_last{w}d"] = (recent["page"] == "Downgrade").groupby(recent["userId"], observed=True).sum().reindex(f.index, fill_value=0)
        f[f"thumbsdown_last{w}d"] = (recent["page"] == "Thumbs Down").groupby(recent["userId"], observed=True).sum().reindex(f.index, fill_value=0)

    # --- Profile (events are sorted, so .last() is the most recent value) ------
    last_rows = g[["level", "gender"]].last()
    f["is_paid"] = (last_rows["level"].astype(str).reindex(f.index) == "paid").astype(int)
    f["paid_share"] = (ev["level"] == "paid").groupby(ev["userId"], observed=True).mean().reindex(f.index)
    f["gender"] = last_rows["gender"].astype(str).reindex(f.index).replace("nan", "U")

    # --- Days since the last visit of "signal" pages (max_days if never) --------
    for p in ["Downgrade", "Settings", "Help", "Thumbs Down", "Roll Advert", "Error", "Upgrade"]:
        last_p = ev.loc[ev["page"] == p].groupby("userId", observed=True)["time"].max()
        f[f"days_since_{_slug(p)}"] = ((cutoff - last_p).dt.total_seconds() / 86400).reindex(f.index).fillna(max_days)

    # --- Very recent activity (last 3 days) --------------------------------------
    recent3 = ev.loc[ev["time"] >= cutoff - pd.Timedelta(days=3)]
    f["songs_last3d"] = (recent3["page"] == "NextSong").groupby(recent3["userId"], observed=True).sum().reindex(f.index, fill_value=0)
    f["trend_songs_3d"] = (f["songs_last3d"] / 3) / (f["n_nextsong"] / f["obs_days"] + 1e-3)
    f["share_events_last7d"] = f["events_last7d"] / f["n_events"]

    # --- Sessions: mean length, last session relative to the mean ---------------
    s = ev.groupby(["userId", "sessionId"], observed=True)["time"].agg(["min", "max", "size"])
    s["hours"] = (s["max"] - s["min"]).dt.total_seconds() / 3600
    sg = s.groupby(level=0, observed=True)
    f["session_hours_mean"] = sg["hours"].mean().reindex(f.index)
    f["session_events_mean"] = sg["size"].mean().reindex(f.index)
    last_sess = s.sort_values("max").groupby(level=0, observed=True).tail(1).droplevel(1)
    f["last_session_rel"] = (last_sess["size"].reindex(f.index) / f["session_events_mean"]).fillna(0)

    f.index = f.index.astype(str)
    f.index.name = "userId"
    return f.drop(columns=["first", "last", "registration"])
