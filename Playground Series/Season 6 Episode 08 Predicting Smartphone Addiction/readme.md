# Predicting Phone Addiction: Kaggle Playground S6E8

**Task:** predict the probability that a person is addicted to their smartphone (ROC AUC).
**Data:** 691,369 training rows, 296,302 test rows.
**Competition result:** 840th of 3,532 (top 24%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e8) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-phone-addiction-kaggle-playground-s6e8) | [Notebook in this repo](predicting-phone-addiction-kaggle-playground-s6e8.ipynb)

## Key finding

Below six hours a day, the question is not how long but what for.

- If social media takes less than a quarter of the screen time, 5% are addicted. If it takes at least half, 68% are.
- From nine hours a day the share no longer matters: almost everyone is addicted.

![Addiction rate by screen time and share of social media](i/social_share.png)

## Results

| Step | OOF AUC |
|---|---|
| LightGBM on raw columns | 0.9626 |
| + shares of screen time | 0.9637 |
| + filled gaps | 0.9642 |
| + addiction rate and count per exact value | 0.9683 |
| Slower LightGBM | 0.9687 |
| **Blend of LightGBM, XGBoost and a neural network** | **0.969** |

**Late submission of this notebook:** private 0.96997, public 0.97030. My competition entry scored 0.96960 on the private test set. The rank above comes from that entry, not from this rework.

## A trace of the data generator

The number of notifications shows no trend, but single values differ wildly: 80 notifications a day come with a rate of 12%, other values with more than 90%. This brings most of the gain from feature engineering, but it would be worthless on real people.

![Addiction rate per exact number of notifications](i/exact_values.png)

## How good is it really?

- The overall AUC flatters the model. Among people below six hours a day it is 0.910.
- With three or more time values missing, the AUC falls from 0.975 to 0.924.
- The predicted probabilities match the actual rates.

![AUC by group and calibration](i/where.png)

## What I learned

- Ask what the time is used for, not only how much there is.
- Look for rules between columns. Daily screen time is never shorter than social media, gaming and work together, which helps to fill gaps.
- Check whether a number behaves like a quantity at all. Two of the columns do not.
- Report the score for the hard cases next to the overall score.

![Leaderboard](i/lb.png)