# When does performative feedback stop helping ridge regression?

This repository tests a claim from *Optimal Regularization for Performative Learning* (Cyffers et al., ICML 2026; [arXiv:2510.12249](https://arxiv.org/abs/2510.12249)) on real data, and extends their small-feedback formula to strong feedback, to predict when the benefit turns into harm.

![Measured effect of feedback on 14 datasets, with both formulas](figures/formula_vs_14_datasets.png)

*Dots: measured change in error, with 95% intervals. Solid line: the formula in this repository. Dashed line: the paper's small-feedback formula.*

**The paper's claim.** When a model's predictions change the data it is retrained on ("performative" feedback), the paper shows that in the over-parameterized regime (more features than samples) positive feedback can *improve* the error of an optimally tuned ridge model. Their theory covers small feedback, and their linear real-data experiments never have more features than samples.

**The question here.** Does that benefit survive strong feedback and real feature structure, and can we predict when it turns into harm?

## Main findings

1. **Strong feedback reverses the benefit, even in the paper's own model.** In the isotropic version of their model (400 features, 200 samples per round, noise 0.2), positive feedback helps up to about `b = 0.2` and hurts beyond about `b = 0.27`. At noise 0.7 it keeps helping up to `b = 0.9`. ([`their_model_results.csv`](results/their_model_results.csv), [figure](figures/their_model_figure.png))
2. **"More features than samples" is not enough on real data.** Across 14 real datasets from the PMLB benchmark, all with twice as many features as samples per round, feedback clearly hurt 5 datasets at `b = 0.2` and 7 at `b = 0.9`. ([`many_datasets_results.csv`](results/many_datasets_results.csv))
3. **Removing the small-feedback approximation predicts which datasets are hurt.** Where the measured effect is clear (over 3 standard errors), the formula here gets the direction right in **115 of 116 cases**, with nothing fitted to the measurements. The paper's first-order formula (Theorem 5.1, equation 14) gets 65 of 116, because it predicts a benefit in every case. This is not a failure of their theorem, which is only meant for small feedback; the two formulas agree as `b` goes to 0. ([`compare_with_paper_results.csv`](results/compare_with_paper_results.csv))
4. **The formula also predicts the sample size where feedback flips from helpful to harmful.** On 581,012 rows of forest cover data it predicted 1,373 and 258 samples for `b = 0.3` and `b = 0.6`, against 1,382 and 267 measured. ([figure for smaller datasets](figures/flip_prediction.png))

## Setup

- **Model:** ridge regression, retrained for 20 to 50 rounds, with a new random sample each round.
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

For small `b` this has the same value and slope as equation (14) of the paper, when the feedback is the same on every feature. The effective penalty `T` is their `τ`. The difference is that nothing here is expanded in `b`, and the loop is followed to its fixed point instead of two rounds.

The flip in one line: with 100 equal features, 50 samples and `b = 0.6`, `h = 0.5` and `r = 0.5 / (1 − 0.3) ≈ 0.71`, closer to the ideal 1, so feedback helps. With 100 or more samples, `h = 1` and `r = 1 / 0.4 = 2.5`, so feedback overshoots and hurts.

## Results

### This formula against the paper's small-feedback formula (`compare_with_paper.py`)

Helps/hurts right, out of the cases where the measured effect is clear:

| `b` | Clear cases | Paper, first order | This formula |
|---|---|---|---|
| 0.1 | 12 | 9 | 11 |
| 0.2 | 13 | 8 | 13 |
| 0.3 | 13 | 8 | 13 |
| 0.4 | 14 | 8 | 14 |
| 0.5 | 14 | 8 | 14 |
| 0.6 | 13 | 7 | 13 |
| 0.7 | 13 | 7 | 13 |
| 0.8 | 13 | 6 | 13 |
| 0.9 | 11 | 4 | 11 |
| **All** | **116** | **65** | **115** |
| Median size of the miss | | 0.0273 | 0.0033 |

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
- **Small datasets reuse rows.** Each round draws at random from one pool, so on diabetes and breast cancer large samples contain many of the same people.
- **Feedback is simulated**, and applied to every feature, while the paper applies it to some.
- **The paper's theory already allows correlated features.** What is added here is strong feedback and tests on real over-parameterized data.

## Run it

```
pip install -r requirements.txt
cd scripts
python predict_flip.py          # formula only, a few seconds
python feedback_test.py         # diabetes and breast cancer
python crossover_test.py        # sample-size sweep
python their_model_test.py      # the paper's isotropic model
python big_data_test.py         # downloads California housing and forest cover
python many_datasets_test.py    # downloads 14 PMLB datasets, 10+ minutes
python explain_14.py            # formula against the 14 datasets
python compare_with_paper.py    # this formula against the paper's, on the 14 datasets
python flip_points_test.py      # flip points with intervals, a few minutes
```

Scripts write their results next to themselves or in the current folder; the copies in `results/` are the ones quoted here. `explain_14.py` and `compare_with_paper.py` read `many_datasets_results.csv`, so run `many_datasets_test.py` first.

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
| `compare_with_paper.py` | This formula against the paper's equation (14) on the 14 datasets |
| `flip_points_test.py` | Predicted and measured flip points with bootstrap intervals |

## Author and AI use

By [greekera1000](https://github.com/greekera1000). The code, the formula and this text were developed with the help of an AI assistant (Claude). Released under the [MIT License](LICENSE).
