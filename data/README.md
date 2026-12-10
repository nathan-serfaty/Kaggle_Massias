# Data

The Kaggle files are not versioned (large files, licensed CC BY-NC-SA). Download them from the
competition page *Churn Prediction 26/27* and put them in this folder:

```
data/train.parquet
data/test.parquet
data/example_submission.csv
```

Another folder can be used with the `CHURN_DATA` environment variable:
`CHURN_DATA=/path/to/data python src/train_predict.py`.
