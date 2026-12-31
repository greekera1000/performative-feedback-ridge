# When does performative feedback stop helping ridge regression?

This repository tests a claim from *Optimal Regularization for Performative Learning* (Cyffers et al., ICML 2026; [arXiv:2510.12249](https://arxiv.org/abs/2510.12249)) on real data, and proposes a formula that predicts when the claim holds.

**The paper's claim.** When a model's predictions change the data it is retrained on ("performative" feedback), the paper shows that in the over-parameterized regime (more features than samples) positive feedback can *improve* the error of an optimally tuned ridge model. Their theory covers small feedback, and their real-data experiments never have more features than samples.

**The question here.** Does that benefit survive strong feedback and real feature structure, and can we predict when it turns into harm?

## Main findings

1. **Strong feedback reverses the benefit, even in the paper's own model.** In the isotropic version of their model (400 features, 200 samples per round, noise 0.2), positive feedback helps up to about `b = 0.2` and hurts beyond about `b = 0.27`. At noise 0.7 it keeps helping up to `b = 0.9`. ([`their_model_results.csv`](results/their_model_results.csv))
2. **"More features than samples" is not enough on real data.** Across 14 real datasets from the PMLB benchmark, all with twice as many features as samples per round, feedback clearly hurt 5 datasets at `b = 0.2` and 7 at `b = 0.9`.
3. **A formula using feature overlap, signal and noise predicts which datasets are helped or hurt.** Where the measured effect is clear (over 3 standard errors), it gets the direction right in **115 of 116 cases**, with nothing fitted to the measurements. Simpler rules do worse: "more features than samples, so feedback helps" is right about half the time, and counting independent features is right about three quarters of the time. ([`formula_vs_14_datasets.csv`](results/formula_vs_14_datasets.csv))
4. **The formula also predicts the sample size where feedback flips from helpful to harmful.** On 581,012 rows of forest cover data it predicted 1,373 and 258 samples for `b = 0.3` and `b = 0.6`, against 1,382 and 267 measured.

## Setup

- **Model:** ridge regression, retrained for 20 to 50 rounds, with a fresh sample each round.
- **Feedback (simulated):** after each round, the next labels are `y + b × (current model's prediction)`. No public dataset records real reactions to a model, so the paper also simulates feedback.
- **Scoring:** error on held-out rows with the original labels, using the best ridge penalty for each feedback strength. The penalty is chosen on half the repeats and scored on the other half.
- **Data:** real features and labels from scikit-learn datasets (diabetes, breast cancer, California housing, forest cover) and 14 PMLB datasets chosen by a rule fixed before any results: at least 1,000 rows and 30 to 250 features, leaving out artificial data and repeated sources.

## The formula

[`predict_flip.py`](scripts/predict_flip.py) gives the test error after endless retraining, from each dataset's feature covariance spectrum, signal and noise:

1. A small sample acts like an extra penalty, giving an effective penalty `T`.
2. The model learns a share `h = s / (s + T)` of each feature direction.
3. With feedback `b`, the average model settles at `r = h·θ / (1 − b·h)`.
4. Sampling noise is also fed back through the loop and amplified.
5. Error = noise + systematic error + sampling noise.

The flip in one line: with 100 equal features, 50 samples and `b = 0.6`, `h = 0.5` and `r = 0.5 / (1 − 0.3) ≈ 0.71`, closer to the ideal 1, so feedback helps. With 100 or more samples, `h = 1` and `r = 1 / 0.4 = 2.5`, so feedback overshoots and hurts.

## Results

### Flip point on large real data (`big_data_test.py`)

| Dataset | `b` | Formula | Measured |
|---|---|---|---|
| Forest cover (581,012 rows, 65 features) | 0.1 | no flip up to 3,000 | above 4,096 |
| | 0.3 | 1,373 | 1,382 |
| | 0.6 | 258 | 267 |
| | 0.9 | 106 | 76 |
| California housing (20,640 rows, 44 features) | 0.1 | 238 | 363 |
| | 0.3 | 80 | 104 |
| | 0.6 | 45 | 35 |
| | 0.9 | 31 | 19 |

With degree-3 feature products (164 features), the housing predictions were 1.8 to 3.2 times too high, so heavy-tailed features are part of where the formula struggles. The script as committed uses degree 3; change `features(h.data, 3)` to `2` to reproduce the table above.

### 14 PMLB datasets (`many_datasets_test.py`)

| Verdict | Count | Datasets |
|---|---|---|
| Only hurts | 5 | kddcup, clean2, mfeat_factors, satellite image, texture |
| Fades (benefit shrinks by `b = 0.9`) | 4 | dna, chess, spambase, 201_pol |
| Keeps helping | 3 | splice, coil2000, connect_4 (tiny effects) |
| Reverses | 2 | music origin, optdigits |

### Earlier tests

- [`feedback_results.csv`](results/feedback_results.csv): strong feedback needs a much larger penalty, and keeping the no-feedback penalty can ruin the model (breast cancer error 4.52 at `b = 0.9`).
- [`crossover_results.csv`](results/crossover_results.csv): the stronger the feedback, the smaller the sample size at which it turns harmful.
- [`flip_points.csv`](results/flip_points.csv): formula against measured flip points on diabetes and breast cancer, with 95% bootstrap intervals.

## Limitations

- **No proof.** The formula uses standard high-dimensional approximations and is checked numerically only.
- **Sizes are approximate.** Over half of the predicted error changes fall outside the measurement's error bars; spam and chess are the weakest.
- **116 is not 116 independent tests.** It is 14 datasets, each at nine feedback strengths.
- **The formula sees the full dataset.** With only a few samples, overlap, signal and noise would have to be estimated.
- **Feedback is simulated**, and applied to every feature, while the paper applies it to some.
- **The paper's theory already allows correlated features.** What is new here is strong feedback and tests on real over-parameterized data.

## Run it

```
pip install numpy scipy scikit-learn
cd scripts
python predict_flip.py          # formula only, a few seconds
python feedback_test.py         # diabetes and breast cancer
python crossover_test.py        # sample-size sweep
python their_model_test.py      # the paper's isotropic model
python big_data_test.py         # downloads California housing and forest cover
python many_datasets_test.py    # downloads 14 PMLB datasets, 10+ minutes
python explain_14.py            # formula against the 14 datasets
```

`explain_14.py` reads `many_datasets_results.csv`, which `many_datasets_test.py` writes. The tables in `results/` come from these scripts; `formula_vs_14_datasets.csv` is rounded to 4 decimals.

## Files

| Script | What it does |
|---|---|
| `predict_flip.py` | The formula, and predicted flip points for two built-in datasets |
| `feedback_test.py` | Best penalty under feedback on two real datasets |
| `crossover_test.py` | Where feedback flips as sample size grows |
| `their_model_test.py` | Simulation and formula in the paper's isotropic model |
| `big_data_test.py` | Flip points on California housing and forest cover |
| `many_datasets_test.py` | 14 PMLB datasets, no formula |
| `explain_14.py` | Formula predictions for the 14 datasets |
