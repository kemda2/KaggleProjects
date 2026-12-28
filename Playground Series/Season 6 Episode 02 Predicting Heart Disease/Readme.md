# S6E2 Predicting Heart Disease

Binary classification on 630,000 synthetic patient records, scored by ROC AUC.
**Competition rank: 1,043 / 4,371 (top 24%).**

**[Open the full notebook](s6e2%20heart%20disease%20solution.ipynb)** · [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-heart-disease-kaggle-playground-s6e2)

## Key finding

A logistic regression that one-hot encodes every value scored higher than the boosted-tree models I used in the competition. Most of the signal is additive, so deep trees and hand-made features did not help.

| Approach | Out-of-fold AUC |
|---|---|
| Logistic regression, integer codes | 0.95049 |
| Original LightGBM + XGBoost + CatBoost blend | 0.95529 |
| Logistic regression, one-hot everything | 0.95540 |
| **Final blend with shallow trees** | **0.95561** |

![AUC by tree depth](img/tree_depth.png)

![Heart disease rate by category](img/category_rates.png)

## Check on the real test set

| Submission | Private AUC |
|---|---|
| My competition entry (rank 1,043) | 0.95514 |
| **Final blend, late submission** | **0.95525** |

The improvement holds on unseen data, but it is smaller than cross-validation suggested (+0.00011 instead of +0.00032).

The notebook is a re-analysis written after the competition closed. The rank comes from my earlier submission.

[Competition page](https://www.kaggle.com/competitions/playground-series-s6e2) · [Leaderboard screenshot](img/KaggleLeaderboard.png)