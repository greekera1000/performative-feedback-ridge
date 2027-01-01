# When does performative feedback stop helping ridge regression?

This repository tests a claim from *Optimal Regularization for Performative Learning* (Cyffers et al., ICML 2026; [arXiv:2510.12249](https://arxiv.org/abs/2510.12249)) on real data, and asks what happens when the feedback is strong. The benefit can turn into harm. The paper does not discuss this, but a lemma in its own appendix already implies it.

![Measured effect of feedback on 14 datasets, with three formulas](figures/formula_vs_14_datasets.png)

*Dots: measured change in error, with 95% intervals. Dashed: the paper's small-feedback formula (equation 14). Dotted: its two-round appendix formula (equation 36). Solid: the same recursion followed to its fixed point, used here.*

**The paper's claim.** When a model's predictions change the data it is retrained on ("performative" feedback), the paper shows that in the over-parameterized regime (more features than samples) positive feedback can *improve* the error of an optimally tuned ridge model. Their theory covers small feedback, and their linear real-data experiments never have more features than samples.

**The question here.** Does that benefit survive strong feedback and real feature structure, and can we predict when it turns into harm?

## Main findings

1. **Strong feedback reverses the benefit, even in the paper's own model.** In the isotropic version of their model (400 features, 200 samples per round, noise 0.2), positive feedback helps up to about `b = 0.2` and hurts beyond about `b = 0.27`. At noise 0.7 it keeps helping up to `b = 0.9`. ([`their_model_results.csv`](results/their_model_results.csv), [figure](figures/their_model_figure.png))
2. **"More features than samples" is not enough on real data.** Across 14 real datasets from the PMLB benchmark, all with twice as many features as samples per round, feedback clearly hurt 5 datasets at `b = 0.2` and 7 at `b = 0.9`. ([`many_datasets_results.csv`](results/many_datasets_results.csv))
3. **The paper's appendix already implies the reversal.** Lemma C.2 (equation 36) holds for feedback of any size after two rounds of retraining; the paper then keeps only its small-feedback part. Evaluated at larger `b` in the isotropic model with noise 0.2, equation 36 has feedback starting to hurt at `b = 0.30`. Following the same recursion to its fixed point gives `b = 0.27`. ([`rounds_test.py`](scripts/rounds_test.py))
4. **These formulas predict which real datasets are hurt.** Where the measured effect is clear (over 3 standard errors), the direction is right in 65 of 116 cases for the small-feedback formula, 112 for two rounds, and 115 for the fixed point, with nothing fitted to the measurements. The fixed point matters mainly for the size of the harm: at `b = 0.9`, two rounds gives about 50% to 85% of the measured harm on six of the seven hurt datasets, and misses it on the seventh. ([`compare_with_paper_results.csv`](results/compare_with_paper_results.csv))
5. **The fixed-point formula also predicts the sample size where feedback flips from helpful to harmful.** On 581,012 rows of forest cover data it predicted 1,373 and 258 samples for `b = 0.3` and `b = 0.6`, against 1,382 and 267 measured. ([figure for smaller datasets](figures/flip_prediction.png))

## Setup

- **Model:** ridge regression, retrained for 20 to 50 rounds, with a new random sample each round.
- **Feedback (simulated):** after each round, the next labels are `y + b × (current model's prediction)`. No public dataset records real reactions to a model, so the paper also simulates feedback.
- **Scoring:** error on held-out rows with the original labels, using the best ridge penalty for each feedback strength. The penalty is chosen on half the repeats and scored on the other half.
- **Data:** real features and labels from scikit-learn datasets (diabetes, breast cancer, California housing, forest cover) and 14 PMLB datasets chosen by a rule fixed before any results: at least 1,000 rows and 30 to 250 features, leaving out artificial data and repeated sources.

## Datasets

These are the datasets behind the results.

### Main test: 14 datasets from PMLB

From the [PMLB benchmark collection](https://github.com/EpistasisLab/pmlb), chosen by the rule above before any results were seen:

| Dataset | What it is |
|---|---|
| `201_pol` | Telecom (Pol) |
| `294_satellite_image` | Satellite images |
| `4544_GeographicalOriginalofMusic` | Music origin |
| `chess` | Chess positions |
| `clean2` | Musk molecules |
| `coil2000` | Insurance customers |
| `connect_4` | Connect-4 positions |
| `dna` | DNA sequences |
| `kddcup` | Network attacks |
| `mfeat_factors` | Handwritten digit shapes |
| `optdigits` | Handwritten digit images |
| `spambase` | Spam email |
| `splice` | Gene splicing |
| `texture` | Image texture |

### Other tests: 5 datasets from scikit-learn

From the [scikit-learn datasets](https://scikit-learn.org/stable/datasets.html):

- **California housing:** 20,640 rows, used for the flip point on large data
- **Forest cover:** 581,012 rows, used for the flip point on large data
- **Diabetes:** used in the first feedback, sample-size and flip-point tests
- **Breast cancer:** used in the first feedback, sample-size and flip-point tests
- **Digits:** trial run of the 14-dataset script only

## The formula

[`predict_flip.py`](scripts/predict_flip.py) gives the test error after endless retraining, from each dataset's feature covariance spectrum, signal and noise:

1. A small sample acts like an extra penalty, giving an effective penalty `T`.
2. The model learns a share `h = s / (s + T)` of each feature direction.
3. With feedback `b`, the average model settles at `r = h·θ / (1 − b·h)`.
4. Sampling noise is also fed back through the loop and amplified.
5. Error = noise + systematic error + sampling noise.

This is the paper's own recursion, not a new one. Stopped after two rounds from a zero model it equals equation 36 (checked numerically in `rounds_test.py`), and for small `b` it has the same value and slope as equation 14. The effective penalty `T` is their `τ`. What is added is following the loop until it settles.

## Results

### Three formulas against the 14 datasets (`compare_with_paper.py`)

Helps/hurts right, out of the cases where the measured effect is clear:

| `b` | Clear cases | Paper, small feedback (eq. 14) | Paper, two rounds (eq. 36) | Fixed point (here) |
|---|---|---|---|---|
| 0.1 | 12 | 9 | 11 | 11 |
| 0.2 | 13 | 8 | 12 | 13 |
| 0.3 | 13 | 8 | 13 | 13 |
| 0.4 | 14 | 8 | 14 | 14 |
| 0.5 | 14 | 8 | 14 | 14 |
| 0.6 | 13 | 7 | 13 | 13 |
| 0.7 | 13 | 7 | 13 | 13 |
| 0.8 | 13 | 6 | 12 | 13 |
| 0.9 | 11 | 4 | 10 | 11 |
| **All** | **116** | **65** | **112** | **115** |
| Median size of the miss, all datasets | | 0.0273 | 0.0056 | 0.0033 |
| Same, 7 hurt datasets, `b` of 0.5 and above | | 0.1548 | 0.0323 | 0.0099 |
| Same, other 7 datasets | | 0.0032 | 0.0006 | 0.0013 |

Equation 14 is only meant for small feedback, so its score at large `b` is not a failure of the paper's theorem. On the datasets that are not hurt, two rounds is slightly closer than the fixed point.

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

- **No proof for the fixed point.** The paper proves the two-round version (Lemma C.2, under its assumptions). The fixed-point version is checked numerically only.
- **Sizes are approximate.** Over half of the predicted error changes fall outside the measurement's error bars; spam and chess are the weakest.
- **116 is not 116 independent tests.** It is 14 datasets, each at nine feedback strengths.
- **The formula sees the full dataset.** With only a few samples, overlap, signal and noise would have to be estimated.
- **Small datasets reuse rows.** Each round draws at random from one pool, so on diabetes and breast cancer large samples contain many of the same people.
- **Feedback is simulated**, and applied to every feature, while the paper applies it to some.
- **The paper's theory already allows correlated features.** What is added here is the reversal at strong feedback, the fixed point, and tests on real over-parameterized data.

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
python compare_with_paper.py    # three formulas on the 14 datasets
python rounds_test.py           # checks equation 36 and where it reverses, a few seconds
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
| `compare_with_paper.py` | The paper's equations 14 and 36, and the fixed point, on the 14 datasets |
| `rounds_test.py` | Checks the recursion against equation 36 and finds the reversal by number of rounds |
| `flip_points_test.py` | Predicted and measured flip points with bootstrap intervals |

## Author and AI use

By [greekera1000](https://github.com/greekera1000). The code, the formula work and this text were developed with the help of an AI assistant (Claude). Released under the [MIT License](LICENSE).
