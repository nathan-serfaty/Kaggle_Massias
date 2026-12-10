"""
Figures for the report, written to report/figures/.

  fig1_behaviour.png      page use of churners vs retained users (train logs)
  fig2_importance.png     most useful features of the final model
  fig3_threshold.png      predicted churn probability, train vs test users, and the shares flagged
  fig4_share_flagged.png  share of users flagged: test-like validation vs public leaderboard

Usage:
    python src/make_figures.py          # about 7 minutes (runs the test-like validation)
    CHURN_DATA=/path/to/data python src/make_figures.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import CUTOFF, alive_at, make_training_set
from features import build_features, churn_dates, load_events
from models import ChurnModel
from train_predict import SHARES, TEST_SHARE, validate

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CHURN_DATA", ROOT / "data")).expanduser()
LOG = ROOT / "submissions" / "leaderboard_log.csv"
OUT = ROOT / "report" / "figures"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 10, "savefig.dpi": 200})


def fig_behaviour(events, cancel):
    """Median page use per 100 songs, churners vs retained users."""
    pages = ["Downgrade", "Roll Advert", "Thumbs Down", "Thumbs Up", "Add Friend", "Add to Playlist"]
    songs = events.loc[events.page == "NextSong"].groupby("userId", observed=True).size()
    songs.index = songs.index.astype(str)
    cnt = (events.loc[events.page.isin(pages)].groupby(["userId", "page"], observed=True).size()
           .unstack(fill_value=0)[pages])
    cnt.index = cnt.index.astype(str)
    rates = cnt.reindex(songs.index, fill_value=0).div(songs.clip(lower=1), axis=0) * 100
    churned = rates.index.isin(cancel.index)
    med = pd.DataFrame({"retained": rates[~churned].median(), "churned": rates[churned].median()})

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    y = np.arange(len(pages)); h = 0.38
    ax.barh(y - h / 2, med["retained"], height=h - 0.04, color=BLUE, label=f"retained (n = {(~churned).sum():,})")
    ax.barh(y + h / 2, med["churned"], height=h - 0.04, color=ORANGE, label=f"churned (n = {churned.sum():,})")
    ax.set_yticks(y, pages); ax.invert_yaxis()
    ax.set_xlabel("median per 100 songs played")
    ax.set_title("Churners visit Downgrade more and see more adverts and thumbs down")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig1_behaviour.png"); plt.close(fig)


def fig_importance(model):
    """Top 10 features of the final model by share of total gain, averaged over its XGBoost fits."""
    gains = [pd.Series(m.get_booster().get_score(importance_type="total_gain")).reindex(model.features, fill_value=0)
             for m in model.models]
    imp = pd.concat([g / g.sum() for g in gains], axis=1).mean(axis=1) * 100
    top = imp.sort_values().tail(10)

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.barh(top.index, top.values, color=BLUE)
    ax.set_xlabel("share of total gain (%)")
    ax.set_title("Most useful features (final model, XGBoost)")
    fig.tight_layout(); fig.savefig(OUT / "fig2_importance.png"); plt.close(fig)


def fig_threshold(model, reference, X_test):
    """Predicted churn probability of the reference users (train, still subscribed on 20 Nov)
    and of the test users, with the churn rate of each group and the share submitted."""
    p_ref, p_test = model.predict_proba(reference), model.predict_proba(X_test)
    bins = np.logspace(-3, 0, 46)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.hist(p_ref, bins=bins, density=True, alpha=0.55, color=BLUE, label=f"train users still subscribed (n = {len(p_ref):,})")
    ax.hist(p_test, bins=bins, density=True, alpha=0.55, color=ORANGE, label=f"test users (n = {len(p_test):,})")
    top = ax.get_ylim()[1]
    box = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1)
    cut = np.quantile(p_test, 1 - TEST_SHARE)
    lines = [(p_ref.mean(), BLUE, "--", 0.9,
              f"train churn rate {p_ref.mean():.1%}\n-> flags {(p_test > p_ref.mean()).mean():.0%} of test users"),
             (p_test.mean(), ORANGE, "--", 0.62,
              f"test churn rate {p_test.mean():.1%}\n-> flags {(p_test > p_test.mean()).mean():.0%} of test users"),
             (cut, GREY, ":", 0.36, f"submitted: {TEST_SHARE:.0%} of test users\n(public leaderboard)")]
    for x, color, style, height, text in lines:
        ax.axvline(x, color=color, linestyle=style)
        ax.annotate(text, (x, top * height), xytext=(4, 0), textcoords="offset points", fontsize=8, color=color,
                    va="center", bbox=box)
    ax.set_xscale("log")
    ax.set_xlabel("predicted probability of cancelling within 10 days")
    ax.set_title("Test users cancel more often: the threshold must be higher")
    ax.legend(loc="upper left", fontsize=8, facecolor="white", edgecolor="none", framealpha=0.85)
    fig.tight_layout(); fig.savefig(OUT / "fig3_threshold.png"); plt.close(fig)


def fig_share_flagged(val_curve):
    """Share of users flagged: test-like validation (final model) and public leaderboard."""
    log = pd.read_csv(LOG)
    lgbm = log[(log["step"] == "1 share flagged, push 4 model") | log["model"].str.startswith("push 4:")]
    xgb_d4 = log[(log["step"] == "3 XGBoost depth 4") & (log["model"] == "XGBoost depth 4, seeds 0-2")]
    final = log[log["model"].str.endswith("(push 5)")].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.8), sharex=True)
    best = SHARES[val_curve.argmax()]
    ax1.plot(SHARES * 100, val_curve, color=ORANGE, linewidth=2)
    ax1.axvline(best * 100, color=GREY, linestyle="--")
    ax1.annotate(f"best {best:.0%}", (best * 100, val_curve.min()), xytext=(3, 0), textcoords="offset points",
                 fontsize=8, color=GREY)
    ax1.set_xlabel("share of users flagged (%)")
    ax1.set_ylabel("balanced accuracy")
    ax1.set_title("Test-like validation (final model)")

    for df, color, name in [(lgbm, BLUE, "LightGBM (push 4)"), (xgb_d4, ORANGE, "XGBoost depth 4, 3 seeds")]:
        df = df.sort_values("share_pct")
        ax2.plot(df["share_pct"], df["public_score"], "o-", color=color, markersize=3, label=name)
    ax2.plot(final["share_pct"], final["public_score"], "*", color=ORANGE, markersize=10,
             label=f"push 5, 4 fits: {final['public_score']:.5f}")
    ax2.axvline(TEST_SHARE * 100, color=GREY, linestyle=":")
    ax2.set_xlabel("share of users flagged (%)")
    ax2.set_ylabel("public score")
    ax2.set_title("Public leaderboard")
    ax2.legend(frameon=False, fontsize=7, loc="lower left")
    ax2.set_xlim(SHARES.min() * 100, SHARES.max() * 100)
    fig.tight_layout(); fig.savefig(OUT / "fig4_share_flagged.png"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events = load_events(DATA / "train.parquet")
    fig_behaviour(events, churn_dates(events))
    train = make_training_set(events)
    reference = alive_at(events, CUTOFF)
    X_test = build_features(load_events(DATA / "test.parquet"), CUTOFF)
    fig_share_flagged(validate(train, reference, X_test))
    model = ChurnModel().fit(train, train["target"])
    fig_importance(model)
    fig_threshold(model, reference, X_test)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
