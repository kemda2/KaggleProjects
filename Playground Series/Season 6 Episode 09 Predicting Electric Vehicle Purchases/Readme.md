# Predicting EV Purchases: Kaggle Playground S6E9

**Task:** predict the probability that a person will buy an electric vehicle (ROC AUC).
**Data:** 668,665 training rows, 286,571 test rows.
**Competition result:** none. I did not take part during the competition. This is a late submission.

[Competition](https://www.kaggle.com/competitions/playground-series-s6e9) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-ev-purchases-kaggle-playground-s6e9) | [Notebook in this repo](predicting-ev-purchases-kaggle-playground-s6e9.ipynb)

## Key finding

Without a subsidy, even the most concerned people rarely buy.

- Among people with the highest environmental concern, 69% buy with a subsidy and only 2.5% without.
- On the scale of log-odds, the effects of subsidy, concern and income simply add up. No interaction features were needed.

![Share of buyers by column, and by concern and subsidy](i/who_buys.png)

## Results

| Step | OOF AUC |
|---|---|
| LightGBM on raw columns | 0.9420 |
| + buyer rate per exact income, commute and age | 0.9454 |
| + buyer rate per group of income digits | 0.9459 |
| + how often each value occurs | 0.9460 |
| **Blend of LightGBM, XGBoost and a neural network** | **0.946** |

**Late submission of this notebook:** private 0.94526. First place in the competition scored 0.94602.

## A trace of the data generator

The last three digits of an income should say nothing about a person. Here they do: for 36% of the endings, the share of buyers differs from people of a similar income by more than chance allows. 5% would be normal. This helps in the competition, but it would be worthless on real people.

![Share of buyers by the last three digits of the income](i/income_digits.png)

## How good is it really?

- The overall AUC flatters the model. Among people with a subsidy and the same level of concern, it is about 0.76.
- Without the traces of the generator, the overall AUC is 0.942. That is the number I would expect on real data.
- The predicted probabilities match the actual rates.

![AUC by group and calibration](i/where.png)

## What I learned

- Look at log-odds before building interaction features.
- Test columns that should not matter. The digits of the income led me to the largest gain.
- Compare a simple model with a strong one on the same information. I expected a logistic regression to win, but LightGBM was 0.001 better.
- Report the score within the group that decides next to the overall score.