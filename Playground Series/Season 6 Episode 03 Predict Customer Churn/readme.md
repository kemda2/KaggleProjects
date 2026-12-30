# Predicting Customer Churn (Kaggle Playground S6E3)

**Task:** predict the probability that a telecom customer leaves (ROC AUC).
**Data:** 594,194 training rows, 254,655 test rows.
**Competition result:** 1,040th of 4,143 (top 26%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e3) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-customer-churn-kaggle-playground-s6e3) | [Notebook in this repo](predicting-customer-churn-kaggle-playground-s6e3.ipynb)

## Key finding

`TotalCharges` looks like a number but behaves like a hidden group label. Customers with exactly 740.30 leave at 73%, those with exactly 1110.05 at 0.4%, and the pattern repeats in independent halves of the data (r = 0.94).

![Churn rate by exact value](i/exact_values.png)

## Results

| Step | OOF AUC |
|---|---|
| Logistic regression | 0.90793 |
| LightGBM on raw columns | 0.91631 |
| + 10 hand-made features | 0.91629 |
| + `TotalCharges` encoded by exact value | 0.91787 |
| Blend of LightGBM, XGBoost and CatBoost | **0.91829** |

**Late submission of this notebook:** private 0.91708, public 0.91599. The best public score among my earlier notebooks was 0.91411. The rank above comes from my original entry, not from this rework.

![Gain per feature set](i/feature_gains.png)

## What it means for a retention team

Contacting the 20% of customers with the highest predicted risk reaches 64% of all churners.

## What I learned

- Check exact values, not only bins and averages.
- Target encoding must be cross-fitted. The naive version dropped AUC to 0.892.
- Hand-made ratios and risk scores added nothing to boosted trees.
- The `TotalCharges` signal is probably an artifact of the synthetic data. I would not use it in a real billing system.

![Leaderboard](i/Leaderboard.png)