# Semiconductor defects

Can sensor readings from a chip factory predict which items will fail? This project uses the public SECOM dataset: 1,567 items, 590 sensor columns and only 104 failures.

**Short answer: not reliably with this model.** A standard evaluation looks promising, but most of that disappears when the model is tested on later production.

![Failures found, effect of leakage and failure rate over time](results.png)

## Results

| Evaluation | AUC |
|---|---:|
| Random cross-validation, sensors chosen on all data (wrong) | 0.74 |
| Random cross-validation, done correctly | 0.70 |
| **Trained on the first 70%, tested on the last 30%** | **0.58** (95% interval 0.46 to 0.69) |

An AUC of 0.5 is guessing and 1.0 is perfect. On later production, inspecting the 20% of items with the highest scores would have found 23% of failures (95% interval 8% to 42%). Random inspection finds about 20%.

### Why the scores differ

- **Leakage:** choosing sensors before splitting the data lets the model see the test labels. With randomly shuffled labels, where nothing can be learned, the wrong method still scores 0.65. The correct one scores 0.50.
- **Time:** the failure rate fell from over 20% in some early weeks to under 5% in most later ones. Random cross-validation mixes these periods, while a real factory has to predict the future.

## Method

- **Model:** logistic regression with an L2 penalty and balanced classes, written with NumPy and SciPy.
- **Preparation:** sensors with more than half their values missing or no variation are dropped. Gaps are filled with medians. All of this is learned from training data only.
- **Selection:** the number of sensors (10) and the penalty (0.01) were chosen on the training period, always validating on later items.
- **Test:** the last 30% of production was scored once with those settings.
- **Cross-validation comparison:** 20 random repeats with fixed settings (20 sensors, penalty 0.1), so its scores show the effect of the evaluation method and are not from the identical model.

## Limitations

- The test period has only 26 failures, so the intervals are wide.
- The sensors are anonymous, which rules out using engineering knowledge.
- Only a linear model was tried. Other models might do better, but would need the same test on later production.

## Run it

```bash
pip install -r requirements.txt
python run.py      # about 30 seconds
python -m pytest
```

Tested with Python 3.14 and SciPy.

## Data and license

Data: McCann, M. and Johnston, A. (2008), [SECOM](https://archive.ics.uci.edu/dataset/179/secom), UCI Machine Learning Repository, [doi:10.24432/C54305](https://doi.org/10.24432/C54305), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files are unchanged.

Code: [Apache 2.0](LICENSE)
