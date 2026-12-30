# Airline Satisfaction: Kaggle Playground S6E10

**Task:** predict the probability that a passenger is satisfied with the flight (ROC AUC).
**Data:** 699,635 training rows, 299,844 test rows.
**Competition result:** 1,463rd of 3,735 (top 40%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e10) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/airline-satisfaction-kaggle-playground-s6e10) | [Notebook in this repo](airline-satisfaction-kaggle-playground-s6e10.ipynb)

## Key finding

On personal trips, comfort does not count. Wifi does.

- About 10% of the passengers on personal trips are satisfied, whatever they think of seat, food or cleanliness.
- With a wifi rating of 1 to 3 only 4% are satisfied, with a 5 it is 91%.
- Loyal business travellers judge the flight itself: entertainment, cleanliness, seat and service.

![Which ratings matter to which passengers](i/who_cares.png)

## Results

| Step | OOF AUC |
|---|---|
| LightGBM on raw columns | 0.9590 |
| + effect of the exact flight distance | 0.9603 |
| + average passenger per distance | 0.9604 |
| Slower LightGBM | 0.9605 |
| **Blend of LightGBM, XGBoost and a neural network** | **0.961** |

| | Columns | Extra data | Private score |
|---|---|---|---|
| My competition entry | 457 | 130,000 rows | **0.96143** |
| This notebook (late submission) | 44 | none | 0.96125 |

The rework is slightly behind my entry, with a tenth of the columns, no parameter search and no extra data. The rank above comes from the entry, not from this rework.

## The distance works like the name of a route

At a flight distance of 1,426, 76% are satisfied. At 1,428 it is 32%. Most of this comes from different passengers on the two routes, but a part remains even after comparing similar passengers.

![Satisfaction per exact distance, compared with similar passengers](i/distances.png)

## How good is it really?

- The overall AUC flatters the model. Within personal trips it is 0.833.
- After a wifi rating of 5 there is little left to predict: 95% are satisfied, and the AUC falls to 0.702.
- The predicted probabilities match the actual rates.

![AUC by group and calibration](i/where.png)

## What I learned

- Split the passengers into groups before looking at the ratings. The main pattern is invisible in the averages.
- More columns are not a better model. 44 come within 0.0002 of 457.
- A rating of 0 is not the worst rating. It seems to mean "not used" or "not answered".
- The ratings come from the same survey as the satisfaction. They explain it, but they do not predict it before the flight.

![Leaderboard](i/lb.png)