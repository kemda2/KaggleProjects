# Predicting Heart Disease (Kaggle Playground S6E2)

**Task:** predict the probability that a patient has heart disease (ROC AUC).
**Data:** 630,000 training rows, 270,000 test rows.
**Competition result:** 1,043rd of 4,371 (top 24%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e2) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-heart-disease-kaggle-playground-s6e2) | [Notebook in this repo](predicting-heart-disease-kaggle-playground-s6e2.ipynb)

## Key finding

A logistic regression that one-hot encodes every value scored higher than the boosted-tree models I used in the competition. Most of the signal is additive, so deep trees and hand-made features did not help.

![AUC by tree depth](img/tree_depth.png)

![Heart disease rate by category](img/category_rates.png)

## Results

| Approach | OOF AUC |
|---|---|
| Logistic regression, integer codes | 0.95049 |
| Original LightGBM + XGBoost + CatBoost blend | 0.95529 |
| Logistic regression, one-hot everything | 0.95540 |
| **Final blend with shallow trees** | **0.95561** |

**Late submission of this notebook:** private 0.95525. My competition entry scored 0.95514 on the private test set. The rank above comes from that entry, not from this rework.

The improvement holds on unseen data, but it is smaller than cross-validation suggested (+0.00011 instead of +0.00032).

![Leaderboard](img/KaggleLeaderboard.png)