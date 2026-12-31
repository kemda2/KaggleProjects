# Road Accident Risk: Kaggle Playground S5E10

**Task:** predict the accident risk of a road, a number between 0 and 1 (RMSE, lower is better).
**Data:** 517,754 training rows, 172,585 test rows, 12 columns.
**Competition result:** 900th of 4,083 (top 22%).

[Competition](https://www.kaggle.com/competitions/playground-series-s5e10) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/road-accident-risk-kaggle-playground-s5e10) | [Notebook in this repo](road-accident-risk-kaggle-playground-s5e10.ipynb)

## Key finding

Five simple terms explain 88% of the variance. I wrote them down after looking at the charts, without training a model:

```
risk = 0.3 × curvature
     + 0.2 × night
     + 0.2 × (speed limit 60 or more)
     + 0.1 × (fog or rain)
     + 0.1 × (3 or more accidents)
```

![Actual risk against the risk according to the formula](i/formula.png)

## How the formula showed up

- The effects are jumps, not slopes. Speed limits of 25, 35 and 45 have the same risk, then it jumps at 60. The same happens from 2 to 3 accidents.
- Seven of the twelve columns do nothing, among them road signs, the number of lanes and the road type.
- A linear regression gives weights close to round numbers. 1,000 roads are enough to find them.

![Average risk by column, speed limit and reported accidents](i/signals.png)

## Results

| Step | RMSE in cross-validation |
|---|---|
| Average risk for every road | 0.1664 |
| **Formula with five terms, nothing fitted** | **0.0586** |
| LightGBM, 12 columns | 0.0561 |
| + count of the curvature value and formula as starting point | 0.0560 |
| **Blend with a neural network** | **0.0559** |

| | Private score |
|---|---|
| My competition entry | 0.05580 |
| **This notebook** (late submission) | **0.05571** |
| First place | 0.05563 |

The rank above comes from the entry, not from this rework.

## How close is this to the limit?

- Roads that are identical in all twelve columns still differ in risk by 0.057. No model can predict that part.
- On most roads the models barely change the formula. The typical correction is 0.009.
- They do help on roads with four or more accidents. There the error falls from 0.10 to 0.14 for the formula to about 0.065 for the blend. These are only 0.5% of the roads.

![Error of each step, and error by number of reported accidents](i/limit.png)

## What I learned

- Look at the average per value before training anything. Flat levels and jumps gave the formula away.
- Measure the noise early. Identical rows show how much a better model can win at most.
- Look at the error per group. The total score hides where a model is useful.
- This risk was computed, not observed. The notebook shows how to find a hidden rule in data, not which real roads are dangerous.