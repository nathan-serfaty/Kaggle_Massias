# Churn Prediction 26/27

Course project for **Python for Data Science (APM_51460_EP), École polytechnique**: Kaggle competition
*Churn Prediction 26/27*.

**Task.** From the activity logs of a music streaming service (1 October – 20 November 2018), predict for each
of the 2,904 test users whether they will cancel their subscription (visit the page "Cancellation Confirmation")
in the **10 days following the cutoff of 2018-11-20**. Submissions are 0/1 labels scored with the
**balanced accuracy**.

## Approach

1. **One row per user.** `src/features.py` aggregates the event log into 110 features, using only events
   before a cutoff date and never the cancellation pages. Every volume is a rate (per observed day, per song,
   over recent windows), because users are observed over histories of different lengths. "Cancel" is only
   reached from four pages (Downgrade, Roll Advert, Settings, Thumbs Down) with a fixed probability that
   depends on the level, so the expected number of cancellations per day is computed for each user.
2. **Snapshots.** The train logs only show cancellations before 20 November, so `src/dataset.py` reproduces
   the task inside the training period: at each day T from 8 October to 10 November (34 snapshots) it
   computes features before T and labels the users who cancel in [T, T + 10 days).
3. **Test users are different.** The test users are more active than the train users still subscribed on
   20 November: a classifier tells the two groups apart (AUC 0.62) and the final model expects 6.5% of the
   test users to cancel, against 4.2% of the train users. `src/population.py` weights held-out users by the
   density ratio p_test(x) / p_train(x), so that validation measures what the leaderboard measures.
4. **Validation.** Users are split in 5 folds; held-out users are scored at three snapshots (27 October,
   3 November, 10 November), weighted to look like the test users; every other user stays in training, as in
   the final model.
5. **Model.** `src/models.py`: XGBoost with trees of depth 4, averaged over 4 fits (3 random seeds, plus one fit
   that samples 80% of the features per tree instead of 70%). No class weights: the output is a churn
   probability. The LightGBM of push 4 is kept in the same file for comparison.
6. **How many users to flag.** For balanced accuracy, the best rule is to flag a user when their churn
   probability is above the churn rate of the population scored: 35% of the test users. Test-like validation
   agrees (best share 37%, flat between 35 and 40%). The public leaderboard, however, peaks at 46% for the
   push 4 LightGBM and for XGBoost, and between 44 and 46% for the other models submitted. The final submission
   flags 46%; the final selection below covers both cases.

## Results

Held-out users, 5 folds split by user, mean of the three evaluation snapshots (notebook, section 9):

| model | test-like AUC | best share | test-like balanced accuracy at best share / 40% / 46% |
|---|---|---|---|
| LightGBM without class weights (push 4) | 0.771 | 36% | 0.704 / 0.700 / 0.695 |
| **XGBoost depth 4, 4 fits (push 5)** | **0.770** | **37%** | **0.702 / 0.701 / 0.693** |

LightGBM with the balanced class weights of pushes 2 and 3 reaches a test-like AUC of 0.769. A wider search
(44 other LightGBM settings, other XGBoost settings, CatBoost, 14- and 20-day label horizons, training with the
test-likeness weights or only on users active after the snapshot, extra hazard features, blends) does not beat
these models: since a cancellation is a random draw at each visit of the four risk pages, the ranking of users is
close to its limit, and the share of users flagged matters as much as the model.

Public leaderboard (51% of the test set, about 1,480 users of whom we expect about 95 churners).
`submissions/leaderboard_log.csv` lists all 105 submissions; the main ones:

| submission | share flagged | public score |
|---|---|---|
| push 1 model (LightGBM + logistic regression) | 30% / 47% / 60% | 0.661 / 0.688 / 0.666 |
| push 2 (LightGBM + XGBoost, daily snapshots) | 49.8% | 0.68872 |
| push 3 (same model) | 47% | 0.69889 |
| push 4 (LightGBM without class weights) | 40% | 0.69888 |
| push 4 model | 46% | 0.70419 |
| XGBoost depth 4, 3 seeds | 46% | 0.71183 |
| **push 5 (XGBoost depth 4, 4 fits)** | **46%** | **0.71361** |

One churner found or missed moves the public score by about 0.005. Refitting the same XGBoost with other random
seeds gives 0.704 to 0.711, so the differences between our best files are mostly noise. The fourth fit of push 5
was picked on the public leaderboard and changes only 10 test users compared with the three seeds.

## Final selection

The final ranking uses the other 49% of the test users, and Kaggle keeps the better of the two submissions
selected. Validation (35-40%) and the public leaderboard (46%) disagree on the share of users to flag, so we
selected one submission of each:

- **push 5**, XGBoost, 46% of the test users: public 0.71361, chosen with the public leaderboard;
- **push 4**, LightGBM, 40% of the test users: public 0.69888, chosen with test-like validation.

`report/figures/fig4_share_flagged.png` shows the disagreement: test-like validation on the left, public
leaderboard on the right.

## Repository structure

```
data/                     Kaggle files (not versioned, see data/README.md)
src/features.py           events -> one row per user
src/dataset.py            daily 10-day snapshots
src/models.py             XGBoost depth 4, 4 fits (final); LightGBM, 5 seeds (push 4)
src/population.py         test users vs train users: adversarial AUC, density-ratio weights
src/train_predict.py      end-to-end: validate, train, predict, write the submission
src/make_figures.py       figures of the report
notebooks/01_eda.ipynb    exploratory data analysis
notebooks/02_modelling.ipynb  snapshots, test users, validation, models, share flagged, public leaderboard
report/figures/           figures of the report
submissions/submission.csv       final submission (push 5)
submissions/leaderboard_log.csv  every submission with its public score
```

## How to run

```bash
pip install -r requirements.txt
# put train.parquet, test.parquet and example_submission.csv in data/
python src/train_predict.py        # about 6 minutes, writes submissions/submission.csv
python src/make_figures.py         # about 7 minutes, writes report/figures/
```

`src/train_predict.py` writes exactly the push 5 submission. The push 4 submission is written by the same script
at the commit "Push 4" of this repository. The notebooks are run from the `notebooks/` folder.

## Use of AI tools

An AI assistant (Claude, by Anthropic) was used during this project, as allowed by the course. Its use is
described in the report.
