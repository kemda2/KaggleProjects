# Mercedes Test Bench: Four Families of Cars

**Task:** predict how many seconds a car spends on the test bench from its options (R², higher is better).
**Data:** 4,209 cars with a known time, 4,209 without, 376 anonymous columns. Real data from Daimler.
**Test score:** 0.54695 private (late submission, first place 0.55550).

[Competition](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing) | [Kaggle notebook](https://www.kaggle.com/code/kemalmusabdayioglu/mercedes-test-bench-four-families-of-cars) | [Notebook in this repo](mercedes-test-bench-four-families-of-cars.ipynb)

## Key findings

**1. There are four families of cars.** The 47 codes in column X0 fall into four levels of about 77, 91, 102 and 111 seconds. Three yes/no options are enough to find the family.

![Median test time per code in column X0](i/families.png)

**2. The options do not explain the long tests.** One car in 15 takes more than 15 seconds longer than usual for its family. A model cannot tell from the options which cars these will be (AUC 0.54, where 0.5 is guessing).

![Distribution of the test time in each family](i/tails.png)

Every family has a sharp start and a long tail. In quality work this points to the process rather than the product: repeated tests, waiting time, the test bench or the operator. The data has no columns for these, so this is a hypothesis.

## Results

| Approach | R² in cross-validation |
|---|---|
| **Three questions, one average time per family** | **0.561** |
| Decision tree with 3 levels | 0.562 |
| LightGBM on all options | 0.565 |
| **Blend of LightGBM and random forest on top of the families** | **0.571** |

![R² of the three questions and the models](i/models.png)

Machine learning adds 0.01 to the three questions. The gain is small but larger than chance.

## Comparison with the winner

- The [first place](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/writeups/gmobaz-1st-place-solution) found the same structure in another way. His strongest feature, the pair X314 and X315, separates families A and B from C and D in 99.9% of the cars.
- His ideas did not improve my model in cross-validation (+0.0001). I could not find the reason for the gap of 0.009 on the test set.

## How much of a score is luck?

- Cars with exactly the same options still differ with a standard deviation of 8 seconds.
- On test sets of the real size the same blend scores anywhere between 0.50 and 0.63.
- A single car that took 265 seconds changes the R² by 0.03.

The test score of 0.547 is lower than the 0.571 from cross-validation, but well inside this range.

## What I would tell the test engineers

1. The options set the planned time. Four families are enough for scheduling the bench.
2. The long tests are not a matter of options. Record the reason for every test that runs more than 15 seconds over.
3. Then a second look at the data can show which causes are worth fixing.