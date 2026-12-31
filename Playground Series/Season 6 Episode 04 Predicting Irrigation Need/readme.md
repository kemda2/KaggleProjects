# Predicting Irrigation Need (Kaggle Playground S6E4)

**Task:** predict whether a field needs Low, Medium or High irrigation (balanced accuracy).
**Data:** 630,000 training rows, 270,000 test rows.
**Competition result:** 942nd of 4,316 (top 22%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e4) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-irrigation-need-kaggle-playground-s6e4) | [Notebook in this repo](predicting-irrigation-need-kaggle-playground-s6e4.ipynb)

## Key finding

The labels follow a hidden points score. Six yes/no questions reproduce 98.4% of them without any model.

| Question | Points |
|---|---|
| Soil moisture below 25 | +2 |
| Rainfall below 300 mm | +2 |
| Flowering or vegetative stage | +2 |
| Temperature above 30 °C | +1 |
| Wind above 10 km/h | +1 |
| Mulching used | −1 |

Up to 2 points means Low, 3 to 5 Medium, 6 or more High.

![Classes by points score](im/rule_score.png)

## Results

| Step | OOF balanced accuracy |
|---|---|
| Rule only, no model | 0.96097 |
| LightGBM on raw columns | 0.97101 |
| + 5 hand-made features | 0.97066 |
| + the rule | 0.97294 |
| + exact values, target-encoded | 0.97923 |
| Blend of LightGBM and XGBoost | **0.97950** |

**Late submission of this notebook:** private 0.97915, public 0.97934. My competition entry scored 0.97294 on the private test set. The rank above comes from that entry, not from this rework.

![Gain per feature set](im/feature_gains.png)

## What I learned

- Look for steps at round numbers before tuning anything. A CatBoost model tuned with 50 Optuna trials scored 0.96116, about the same as the rule.
- The rule's errors gather on certain exact rainfall values. Encoding those values gave the largest gain.
- Match the decision to the metric: dividing probabilities by class shares added 0.011 without retraining.
- A perfect score is a warning. One of my notebooks reached 1.00000 because the target had leaked into the features.
- The labels come from a formula, so the score does not show how well real irrigation needs can be predicted.

![Leaderboard](im/lb.png)