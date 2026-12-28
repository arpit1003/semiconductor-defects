# Semiconductor defects

Can sensor readings from a chip factory predict which items will fail? This project uses the public SECOM dataset (1,567 items, 590 sensor columns, 104 failures) and compares three ways of evaluating the same model.

![Failures found, effect of leakage and failure rate over time](results.png)

## Results

All rows use the same model settings:

| Evaluation | AUC |
|---|---:|
| Random cross-validation, sensors chosen on all data (wrong) | 0.72 |
| Random cross-validation, sensors chosen within each fold | 0.69 |
| **Trained on the first 70% of production, tested on the last 30%** | **0.58** (95% interval 0.46 to 0.69) |

An AUC of 0.5 is guessing and 1.0 is perfect. The result on later production is not clearly better than guessing. Inspecting the 20% of items with the highest scores would have found 23% of failures (95% interval 8% to 42%), against 20% for random inspection.

- **Leakage:** choosing sensors before splitting the data lets the model see the test labels. With randomly shuffled labels, where nothing can be learned, the wrong method still scores 0.61 and the correct one 0.50.
- **Time:** the failure rate fell from 10 to 23% in the first six weeks to below 6% in most later ones. Random cross-validation mixes these periods, while a factory has to predict the future. With only 26 test failures, part of the gap between 0.69 and 0.58 could be chance.

## Method

- **Model:** logistic regression with balanced classes and an L2 penalty, fitted with L-BFGS using the analytical gradient.
- **Preparation:** sensors with more than half their values missing or no variation are dropped. Gaps are filled with medians, and values are standardised and limited to ±5 standard deviations. All of this is learned from training data only.
- **Sensor selection:** the sensors with the largest absolute Welch t statistic between failed and good items.
- **Settings:** 10 sensors and penalty 0.01, chosen from 15 combinations inside the training period, always validating on later items.
- **Uncertainty:** bootstrap over the test items, keeping the number of failures fixed.
- **Cross-validation:** five stratified folds, 20 random repeats.

## Assumptions and limitations

- The bootstrap treats items as independent. Items made close together may be related, which would make the true intervals wider.
- The split at 70% is one choice, and the test period has only 26 failures.
- The sensors are anonymous, which rules out using engineering knowledge.
- Only a linear model was tried.

## Run it

```bash
pip install -r requirements.txt
python run.py            # under a minute
python -m pytest
```

Tested with Python 3.14. The tests cover the metrics, the gradient at the solution, preprocessing on training data only, and the leakage effect on pure noise.

## Data and license

Data: McCann, M. and Johnston, A. (2008), [SECOM](https://archive.ics.uci.edu/dataset/179/secom), UCI Machine Learning Repository, [doi:10.24432/C54305](https://doi.org/10.24432/C54305), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files are unchanged.

Code: [Apache 2.0](LICENSE)
