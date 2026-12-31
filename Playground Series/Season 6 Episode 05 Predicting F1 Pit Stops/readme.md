# Predicting F1 Pit Stops (Kaggle Playground S6E5)

**Task:** predict the probability that a driver pits on the next lap (ROC AUC).
**Data:** 439,140 training rows, 188,165 test rows.
**Competition result:** 1,169th of 3,023 (top 39%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e5) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-f1-pit-stops-kaggle-playground-s6e5) | [Notebook in this repo](predicting-f1-pit-stops-kaggle-playground-s6e5.ipynb)

## Key finding

Rows that contradict themselves are the most informative ones.

- In the first stint, tyre age should equal the lap number. When it does, drivers pit on 3% of laps. When the tyre is older than the race itself, they pit on 42%.
- Lap number divided by `RaceProgress` should give the race length. Spa has 44 laps, but the 2024 rows imply 78. Only the 2023 season is consistent.

![Pit rate in the first stint](im/tyre_age_gap.png)

## Results

| Step | OOF AUC |
|---|---|
| Original XGBoost, 100 Optuna trials | 0.94963 |
| LightGBM on raw columns | 0.94914 |
| + hand-made features | 0.94863 |
| + implied race length and tyre age gap | 0.95079 |
| + pit rate per race | 0.95142 |
| Larger LightGBM | 0.95208 |
| **Blend of LightGBM and XGBoost** | **0.952** |

**Late submission of this notebook:** private 0.95193, public 0.95163. My competition entry scored 0.94968 on the private test set. The rank above comes from that entry, not from this rework.

![Gain per feature set](im/feature_gains.png)

## How good is it really?

- Drivers pit on 1% of laps in the 2023 rows and on 27-30% in the other seasons. Telling 2023 apart is easy and lifts the score. Without 2023 the AUC is 0.928.
- Flagging the 10% of laps with the highest risk is correct in 88% of the cases and catches 44% of all stops.

## What I learned

- Check whether columns agree with each other before building ratios. Two consistency features added more than 100 Optuna trials.
- Study patterns without the group that behaves differently. The 2023 season first looked like an effect of race length.
- Rows that look like consecutive laps are not linked. When the next lap shows a pit stop, the target is 1 in only 18% of the cases.
- These signals are probably traces of the synthetic generator and would not help a real pit wall.

![Leaderboard](im/lb.png)