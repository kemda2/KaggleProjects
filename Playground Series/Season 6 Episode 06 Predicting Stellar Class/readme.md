# Predicting Stellar Class (Kaggle Playground S6E6)

**Task:** classify a sky object as galaxy, quasar (QSO) or star (balanced accuracy).
**Data:** 577,347 training rows, 247,435 test rows.
**Competition result:** 553rd of 2,817 (top 20%).

[Competition](https://www.kaggle.com/competitions/playground-series-s6e6) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/predicting-stellar-class-kaggle-playground-s6e6) | [Notebook in this repo](predicting-stellar-class-kaggle-playground-s6e6.ipynb)

## Key finding

Where the telescope pointed says a lot about what it saw.

- The class shares differ between squares of one degree six times as much as chance would allow. The map shows the scan strips of the Sloan Digital Sky Survey, not the universe.
- The strips are thin. Between -2 and -1 degrees of `delta`, the share of galaxies runs from 8% to 94%. A tree model with 255 bins per column can hardly see this.

![Share of quasars and stars per square degree](i/sky_map.png)

![Share of galaxies per tenth of a degree](i/strips.png)

## Results

| Step | OOF balanced accuracy |
|---|---|
| LightGBM without sky position | 0.9508 |
| LightGBM on raw columns | 0.9654 |
| + class shares per square degree | 0.9682 |
| + class shares of thin sky strips | 0.9686 |
| + statistics per square and colours | 0.9696 |
| Slower LightGBM | 0.9699 |
| **Blend of LightGBM, XGBoost and a neural network** | **0.970** |

**Late submission of this notebook:** private 0.97044, public 0.97095. My competition entry scored 0.96962 on the private test set. The rank above comes from that entry, not from this rework.

## How good is it really?

- About 8% of the rows between a redshift of 0.01 and 0.2 are wrong, where stars and galaxies overlap. Above a redshift of 2 the model is almost perfect.
- The sky position predicts what the survey decided to observe, not what an object is. A model for a new telescope would have to work without it, at about 0.951.

## What I learned

- Draw a map when the data has coordinates. Two columns that looked irrelevant were worth 0.015.
- Ask at which scale a column matters. `delta` needed a resolution about 40 times finer than the model could see by itself.
- Check columns for hidden labels. All 3,373 training rows with a redshift of exactly 0.0001 are quasars.
- For balanced accuracy, dividing the probabilities by the class shares works as well as a search for class weights.

![Leaderboard](i/lb.png)