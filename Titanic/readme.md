# Titanic: Families Shared One Fate

**Task:** predict who survived the sinking of the Titanic (accuracy).
**Data:** 891 passengers with a known outcome, 418 without.
**Test score:** 0.79904 (334 of 418 passengers correct).

[Competition](https://www.kaggle.com/competitions/titanic) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/titanic-families-shared-one-fate) | [Notebook in this repo](titanic-families-shared-one-fate.ipynb)

## Key finding

Women and boys on the same ticket lived or died together.

- If all other women and boys on the ticket died, 0 of 50 survived.
- If all others survived, 105 of 106 did.
- Men did not share this fate. Even when all women and boys on his ticket survived, only 28% of the men did.

![Survival of women and boys by the fate of the others on their ticket](i/one_fate.png)

## The question behind it

In first and second class more than 90% of the women survived, in third class only half. Sex and class cannot tell which half. The ticket can.

![Survival by sex and class](i/sex_class.png)

## Results

I turned the finding into two rules and compared them with four machine learning models.

1. Women survive, men die.
2. A woman or boy takes the fate of the other women and boys in the group, if they all died or all survived.

| Approach | Cross-validation | Test |
|---|---|---|
| Rule 1 | 78.7% | 0.76555 |
| Best model without the fate of the family (random forest) | 83.3% | not submitted |
| **Rules 1 and 2** | **84.1%** | **0.79904** |
| Best model with the fate of the family (support vector machine) | 84.5% | not submitted |

- The lead of the best model could be chance, so I submitted the two rules. Everyone can check them by hand.
- On the test set rule 2 changed 16 predictions: 15 for the better, one for the worse.
- The test score is lower than in cross-validation. Rule 1 alone already loses 2 points there, and rule 2 reaches fewer passengers.

![Two rules against four models](i/rules_vs_models.png)

## Where do the rules fail?

- 61% of the errors are men. The rules let every man die, but 35% of the first class men survived.
- 23% are third class women without a known group.

## What I learned

- Ask who belongs together before building features for single passengers.
- The information matters more than the algorithm. The fate of the family helps every model.
- With 418 test passengers the score can move by more than three points by chance. One passenger is 0.24 points.
- Rule 2 uses the outcome of relatives. It explains the disaster afterwards, but nobody could have used it before the sinking.

Lists with the names of all survivors are public, so perfect scores on the leaderboard mean little. I used only the competition files.