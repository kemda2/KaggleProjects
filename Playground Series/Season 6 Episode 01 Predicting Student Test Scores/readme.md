# Student Test Scores: Kaggle Playground S6E1

**Task:** predict the exam score of a student (RMSE, lower is better).
**Data:** 630,000 training rows, 270,000 test rows, 11 columns.
**Test score:** 8.61732 private (late submission, first place 8.57273). I did not take part in the competition.

[Competition](https://www.kaggle.com/competitions/playground-series-s6e1) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/student-test-scores-kaggle-playground-s6e1) | [Notebook in this repo](student-test-scores-kaggle-playground-s6e1.ipynb)

## Key finding

The score is a simple sum: every column adds its points, no matter what the other columns say. So everything has a price in study hours. Good instead of poor sleep is worth as much as 96 minutes of study.

![What each change is worth in minutes of study](i/prices.png)

- One hour of study brings 5.8 points.
- How well a student sleeps matters more than how long. One more hour of sleep is worth only 14 minutes of study.
- Age, gender, course, internet access and the difficulty of the exam change almost nothing.

## Two decimals that should not matter

Students with 5.28 study hours score 3.5 points above the formula, those with 5.27 and 5.29 hours about 1 point below it. The same values are off in two random halves of the data (correlation 0.91), so this is not chance. It is a trace of the program that generated the data.

![Actual score minus formula for every value between 5 and 6 study hours](i/exact_values.png)

## Results

| Step | RMSE in cross-validation |
|---|---|
| Average score for every student | 18.917 |
| **Formula: the points of all columns added up** | **8.883** |
| LightGBM, 11 columns | 8.764 |
| + formula as starting point | 8.742 |
| + average per exact value | 8.676 |
| + digits and counts, slower | 8.651 |
| **Blend with a neural network** | **8.616** |

**Late submission of this notebook:** private 8.61732, public 8.57925. Cross-validation and the private test set agree to within 0.001.

![RMSE of each step, and error by expected score](i/limit.png)

## How good is it really?

- All the machine learning lowers the error of the formula by only 3%.
- Most of that gain comes from the odd values of the data generator. On real students I would not expect the full gain.
- Half of the predictions are off by less than 5.7 points, but one in ten is off by more than 14.

## What I learned

- Translate effects into something people know. "9.2 points" says little, "an hour and a half of study" is clear at once.
- Check whether neighbouring values behave alike. Most of the gain came from there.
- Look for limits in the target. 2.5% of the students have exactly 100 points, so a straight line is not quite right.
- These numbers describe synthetic data. They are not advice, and they do not show that better sleep causes better scores.

![Leaderboard](i/lb.png)