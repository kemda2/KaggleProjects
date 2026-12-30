# Predicting Card Fraud: Kaggle Playground S6E11

**Task:** predict the probability that a card payment is fraud (ROC AUC).
**Data:** 699,960 training rows, 299,984 test rows, 1.67% fraud.
**Competition result:** 1,308th of 3,769 (top 35%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e11) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-card-fraud-kaggle-playground-s6e11) | [Notebook in this repo](predicting-card-fraud-kaggle-playground-s6e11.ipynb)

## Key finding

One warning sign means little, four mean fraud.

- I counted nine simple signs, such as a foreign payment, a wrong CVV or no authentication.
- Without any sign 0.2% of the payments are fraud, with two signs 7%, with four 75%.
- Up to four signs, each one multiplies the odds of fraud by about 6.

![Fraud rate by number of warning signs](i/warning_signs.png)

## Results

| Step | OOF AUC |
|---|---|
| Counting warning signs, no model | 0.8794 |
| LightGBM on raw columns, large trees | 0.9463 |
| LightGBM on raw columns, trees with 3 leaves | 0.9471 |
| + fraud rate per exact value | 0.9484 |
| + fraud rate per digit group | 0.9500 |
| + counts and category pairs | 0.9503 |
| **Blend with a neural network** | **0.9506** |

| | Mean fold AUC | Private score |
|---|---|---|
| My competition entry | 0.95034 | **0.94779** |
| This notebook (late submission) | **0.95067** | 0.94766 |

The small gain in cross-validation did not carry over to the test set, so I call it a draw. The rank above comes from the entry, not from this rework.

## Which signs matter?

- An IP address from another country is the strongest single sign: 16.5% fraud against 1.4% without it.
- The merchant risk score, the velocity score and the customer age matter too.
- The account balance and the distance from home tell almost nothing.

![Fraud rate by warning sign and by numeric column](i/signals.png)

## How useful is it?

- Checking the 1% most suspicious payments finds 40% of all frauds. Two of three checks are a hit.
- Checking 5% finds 73%. Counting signs finds about 51% with the same effort.
- The weak spot is fraud without any warning sign. The AUC is 0.859 there, against 0.907 with two or more signs.
- The predicted probabilities match the actual fraud rates.

![Frauds found per share of payments checked, and calibration](i/alerts.png)

## What I learned

- Count simple signs before training a model. The count showed that the signs add up, and that very small trees fit this problem.
- With 1.67% fraud, accuracy is useless. "How many frauds do we find per check?" is the better question.
- A gain of 0.0003 in cross-validation is not a reliable gain.
- Part of the score comes from traces of the data generator, such as fraud rates of single ages and decimals. I would not use those on real payments.

![Leaderboard](i/lb.png)