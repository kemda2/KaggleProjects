# Kaggle Projects

I take tabular competitions apart: what is in the data, which model fits it, and what did not work. Each project has a full notebook with outputs, a short README with the main finding, and a score on the real test set.

## Playground Series, Season 6 (2026)

| Project | Main finding | Metric | Private score | Rank in the competition |
|---|---|---|---|---|
| [S6E2 Heart Disease](Playground%20Series/Season%206%20Episode%2002%20Predicting%20Heart%20Disease) | A logistic regression beats the boosted trees | ROC AUC | 0.95525 | 1,043 of 4,371 |
| [S6E3 Customer Churn](Playground%20Series/Season%206%20Episode%2003%20Predict%20Customer%20Churn) | The total charge is a hidden group label, not an amount | ROC AUC | 0.91708 | 1,040 of 4,143 |
| [S6E4 Irrigation Need](Playground%20Series/Season%206%20Episode%2004%20Predicting%20Irrigation%20Need) | Six yes/no questions reproduce 98.4% of the labels | Balanced accuracy | 0.97915 | 942 of 4,316 |
| [S6E5 F1 Pit Stops](Playground%20Series/Season%206%20Episode%2005%20Predicting%20F1%20Pit%20Stops) | Rows that contradict themselves say the most | ROC AUC | 0.95193 | 1,169 of 3,023 |
| [S6E6 Stellar Class](Playground%20Series/Season%206%20Episode%2006%20Predicting%20Stellar%20Class) | Where the telescope pointed says a lot about what it saw | Balanced accuracy | 0.97044 | 553 of 2,817 |
| [S6E7 Student Health](Playground%20Series/Season%206%20Episode%2007%20Predicting%20Student%20Health%20Risk) | Three columns decide the label, and a quarter of the rows miss one | Balanced accuracy | 0.95030 | 1,388 of 3,356 |
| [S6E8 Phone Addiction](Playground%20Series/Season%206%20Episode%2008%20Predicting%20Smartphone%20Addiction) | Below six hours a day, it matters what the phone is used for | ROC AUC | 0.96997 | 840 of 3,532 |
| [S6E9 EV Purchases](Playground%20Series/Season%206%20Episode%2009%20Predicting%20Electric%20Vehicle%20Purchases) | Without a subsidy, even the most concerned people rarely buy | ROC AUC | 0.94526 | did not take part |
| [S6E10 Airline Satisfaction](Playground%20Series/Season%206%20Episode%2010%20Predicting%20Airline%20Satisfaction) | On personal trips, comfort does not count, wifi does | ROC AUC | 0.96125 | 1,463 of 3,735 |
| [S6E11 Card Fraud](Playground%20Series/Season%206%20Episode%2011%20Predicting%20Credit%20Card%20Fraud) | One warning sign means little, four mean fraud | ROC AUC | 0.94766 | 1,308 of 3,769 |

The private scores are late submissions of the notebooks in this repository, which I reworked after each competition had ended. The ranks come from my original entries.

S6E12 (Employee Attrition) is in progress.

## Other competitions

| Project | Main finding | Metric | Test score |
|---|---|---|---|
| [Mercedes Test Bench](Mercedes-Benz%20Greener%20Manufacturing) | Three yes/no questions predict the test time almost as well as machine learning | R² | 0.54695 |
| [Road Accident Risk (S5E10)](Playground%20Series/Season%205%20Episode%2010%20Predicting%20Road%20Accident%20Risk) | Five simple terms explain 88% of the variance | RMSE | 0.05571 |
| [Titanic](Titanic) | Women and boys on the same ticket lived or died together | Accuracy | 0.79904 |

The Mercedes and Road Accident scores are private scores of late submissions. I did not take part in the Mercedes competition in 2017. In Road Accident Risk my original entry ranked 900th of 4,083.

## How I work

- **Same yardstick for every model:** 5-fold cross-validation, compared fold by fold.
- **Explore first:** every chart ends in a finding and a decision.
- **Honest numbers:** each notebook shows where the model is weak and what did not work.

**Tools:** Python, pandas, scikit-learn, LightGBM, XGBoost, CatBoost, PyTorch, matplotlib

[Kaggle profile](https://www.kaggle.com/kemalmusabdayioglu)