# Predicting Student Health (Kaggle Playground S6E7)

**Task:** classify a student as fit, at-risk or unhealthy (balanced accuracy).
**Data:** 690,088 training rows, 295,753 test rows.
**Competition result:** 1,388th of 3,356 (top 42%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e7) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-student-health-kaggle-playground-s6e7) | [Notebook in this repo](predicting-student-health-kaggle-playground-s6e7.ipynb)

## Key finding

Three columns decide the label, and a quarter of the rows miss at least one of them.

- **Unhealthy:** less than 6 hours of sleep and high stress.
- **Fit:** at least 7 hours of sleep, low stress and an active lifestyle.
- **At-risk:** everyone else.

This rule matches 99.2% of the labels when all three values are filled in.

![Share of unhealthy and fit students by sleep and stress](i/sleep_stress.png)

## Results

| Approach | OOF balanced accuracy |
|---|---|
| Rule, a missing value counts as at-risk | 0.8174 |
| Rule with estimated missing values, no label model | 0.9458 |
| LightGBM on raw columns | 0.9503 |
| LightGBM + hand-made features from my competition notebook | 0.9500 |
| LightGBM + rule features | 0.9502 |
| **Blend of LightGBM and XGBoost** | **0.950** |

**Late submission of this notebook:** private 0.95030, public 0.95017. My competition entry scored 0.94975 on the private test set. The rank above comes from that entry, not from this rework.

## How good is it really?

- With all three values the model reaches 0.972. A missing sleep or stress value costs about 0.08.
- The model finds 96% of the unhealthy students. When nothing is missing, 95% of its alerts are right. When the sleep value is missing, only about a third are.
- Collecting the missing sleep and stress values would help more than any better model.

![Balanced accuracy by missing column](i/missing_cost.png)

## What I learned

- Let a tiny decision tree describe the data before training a large model.
- When a score stops improving, split it by data quality. One overall number does not show where the loss comes from.
- Keep extra data out of the validation score. My competition notebook reported 0.9529 because it also counted 50,000 rows from another dataset.
- The rule describes how this synthetic dataset was labelled. It is not medical advice.

![Leaderboard](i/lb.png)