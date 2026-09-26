# Telco Customer Churn Prediction

Predicting which telecommunications subscribers are about to leave — and turning that
prediction into a retention plan the business can act on.

Customer churn (the loss of customers to competitors) is one of the largest cost centres
in telecoms. Acquiring a new subscriber is commonly cited at roughly **5x** the cost of
retaining an existing one, so even a modest reduction in churn has a large financial
effect. This project analyses 7,043 historical customer records, builds and compares two
classification models, and converts the strongest statistical signals into concrete
retention recommendations.

> **Try it:** open [`index.html`](index.html) — a self-contained interactive
> dashboard. No server, no install, no network connection required. It is also
> published at **https://abdulbasit-ogunrinu.github.io/Telco-Customer-Churn/**

---

## Table of contents

- [Key findings](#key-findings)
- [The dashboard](#the-dashboard)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Feature importance](#feature-importance)
- [Business recommendations](#business-recommendations)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Reproducibility notes](#reproducibility-notes)
- [Limitations and next steps](#limitations-and-next-steps)
- [Tech stack](#tech-stack)

---

## Key findings

| # | Finding | Evidence |
|---|---------|----------|
| 1 | **Contract length and tenure are the two dominant levers, and they are effectively tied.** Month-to-month customers churn at **42.7%** versus **2.9%** on two-year contracts — a ~15x difference. | EDA, LR coefficients −1.351 / −1.356 |
| 2 | **Churn risk is heavily front-loaded.** 53.3% of customers in their first six months churn, falling to **6.6%** past five years. | EDA tenure bands |
| 3 | **Fibre-optic customers churn at 41.9% vs 19.0% for DSL** — the effect survives controlling for tenure and spend. | EDA, LR coefficient +1.122 |
| 4 | **Electronic-check payers churn at 45.3%** vs ~15–17% for card and bank transfer. | EDA, LR coefficient +0.386 |
| 5 | **Longer tenure and higher spend protect against churn** in the linear model, but the forest ranks spend as the top *predictor* — tenure and bill size are largely proxies for how long and how much a customer has already paid. | Both models |
| 6 | **Optimising the decision threshold matters more than the model choice.** Both models have near-identical ROC-AUC (0.835 / 0.820) but very different operating points. | Results tables |

The practical conclusion: *the model is a means to an end*. Ranking customers by churn
probability is only useful once you decide what probability is worth acting on — which is
why the dashboard includes a live threshold simulator.

---

## The dashboard

`index.html` is a single self-contained file (~4.4 MB, Plotly bundled inline) generated
by `build_dashboard.py`. **Every number and chart on it is recomputed from the CSV at build
time — nothing is hard-coded**, so it can never drift from the data.

The file is named `index.html` because GitHub Pages only serves `index.html` from a site
root — a pushed `dashboard.html` renders nowhere, since GitHub shows it as source code and
raw URLs serve it as plain text.

**To view it:** double-click the file, or open it directly in any browser.

Sections:

| Section | Contents |
|---|---|
| **Overview** | 8 KPI tiles: customer counts, churn rate, revenue, average tenure, best AUC, churners caught |
| **Data quality** | The cleaning funnel — raw rows in, modelled rows out, and why |
| **EDA** | Churn donut, tenure and monthly-charge histograms by churn status, correlation heatmap, churn rate by tenure band |
| **Churn drivers** | Churn rate by contract, internet service, payment method and dependents |
| **Model performance** | Grouped metric comparison across all four model variants, ROC curves, precision/recall vs threshold, confusion matrices, full metrics table |
| **Threshold simulator** | Interactive slider that re-scores the held-out customers at any probability cut-off and shows the resulting confusion matrix, campaign size and revenue at risk |
| **Feature importance** | LR coefficients (diverging, shows *direction*) and RF importances (shows *ranking*) |
| **Recommendations** | Each driver mapped to a specific retention play |

The threshold simulator is the most useful part for a business conversation: it turns
"our recall is 73.5%" into "at this cut-off you would contact *N* customers, protect *$X*
of annual revenue, and spend offers on *$Y* of it aimed at people who were going to stay
anyway."

**To rebuild it:**

```bash
python build_dashboard.py
```

```
[1/5] Loading WA_Fn-UseC_-Telco-Customer-Churn.csv ...
      7,043 raw -> 7,032 usable
[2/5] Encoding features ...
      feature matrix (7032, 30) | train (5625, 30) / test (1407, 30)
      scaler fitted on train split only (no held-out leakage)
[3/5] Training models ...
      selecting thresholds from 5-fold out-of-fold CV on the training split ...
      Logistic Regression    baseline AUC 0.8361 | optimised F1 0.6132 @ thr 0.575 (OOF)
      Random Forest          baseline AUC 0.8172 | optimised F1 0.6109 @ thr 0.417 (OOF)
[4/5] Building charts ...
[5/5] Writing dashboard ...
      -> C:\...\index.html  (4.4 MB, self-contained)
      16 charts, all matched to a placeholder
```

Custom paths:

```bash
python build_dashboard.py --data path/to/dataset.csv --out reports/churn-dashboard.html
```

---

## Dataset

| | |
|---|---|
| **Name** | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| **Source** | [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample dataset) |
| **Rows** | 7,043 raw → **7,032** after cleaning |
| **Columns** | 21 → **30** model features after encoding |
| **Target** | `Churn` (`Yes` / `No`) — **26.6% positive** |
| **Split** | 80/20, stratified, `random_state=42` (5,625 train / 1,407 test) |

### Feature groups

- **Demographics** — `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- **Account** — `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`
- **Services** — `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- **Spend** — `MonthlyCharges`, `TotalCharges`
- **Identifier** — `customerID` (dropped; unique key, no signal)

---

## Methodology

### 1. Load and inspect

Load the CSV, check dtypes, count nulls per column, and enumerate the cardinality of every
categorical column. `TotalCharges` arrives as a **string** dtype, not a float — a classic
silent-bug in this dataset.

### 2. Clean

| Step | Detail |
|---|---|
| Coerce `TotalCharges` | `pd.to_numeric(..., errors='coerce')` — surfaces 11 blank values hidden inside the string column |
| Drop unusable rows | Those 11 customers all have `tenure = 0`: they cancelled before the first bill was ever issued, so there is no spend history to impute. **Dropped, not imputed** — a median fill would invent a value for a customer with no billing history. |
| Drop `customerID` | Unique per row, carries no predictive signal |
| Encode target | `Churn` → `{Yes: 1, No: 0}` |
| Strip whitespace | All text columns |

**Result: 7,043 → 7,032 rows, 21 → 20 columns.**

### 3. Encode and scale

- **One-hot encode** all categoricals with `drop_first=True` (avoids collinearity against the intercept) → 30 features
- **Standardise** `tenure`, `MonthlyCharges`, `TotalCharges` with `StandardScaler`

Order matters, and it is the difference between an honest evaluation and a flattering one:

1. One-hot encoding happens **before** the split. This is safe — it derives only the category
   vocabulary, never the target.
2. The **split happens next** (80/20, stratified).
3. The **scaler is fitted on the training rows only**, then applied to both splits.

Fitting the scaler on the full dataset would let the 1,407 held-out customers influence the
mean and standard deviation the model is calibrated against. The effect here is tiny
(baseline AUC moves 0.8360 → 0.8361), but it is real leakage and it is now closed.

### 4. Explore

Churn distribution · tenure distribution · monthly-charge distribution · contract mix vs
churn · numeric correlation matrix · per-segment churn rates.

### 5. Model

Two deliberately contrasting classifiers:

| Model | Why |
|---|---|
| **Logistic Regression** | Interpretable baseline. Coefficients tell you *which way* each feature pushes churn risk, which is what a retention team actually needs in order to justify an intervention. |
| **Random Forest** | Captures non-linear relationships and interactions, and provides an independent importance ranking to cross-check the linear model. |

### 6. Evaluate

Accuracy, precision, recall, F1, ROC-AUC, confusion matrices, classification reports, ROC
curves, and precision/recall-vs-threshold curves.

### 7. Optimise

Baseline models optimise log-loss, which on 73/27 imbalanced data is a poor proxy for the
business objective. Two corrections:

1. **Class-weight balancing** (`class_weight='balanced'`) — makes the optimiser care about
   the minority churn class.
2. **Threshold optimisation** — sweep the decision threshold and pick the value that
   maximises F1, trading precision against recall explicitly instead of leaving it at an
   arbitrary 0.5.

The threshold is chosen by **5-fold stratified out-of-fold cross-validation on the training
split** (`cross_val_predict`), never on the test set. Tuning it on the test set would bias
every reported number upward, because the operating point would have been fitted to the very
labels it is then scored against. The cost of doing it honestly is visible: the out-of-fold
threshold lands at **0.575** for LR rather than the 0.661 that test-set tuning produces, and
test F1 comes in at **0.613** instead of the 0.627 a test-fitted threshold would have
reported. The lower number is the one to believe.

| Model | Out-of-fold F1 at chosen threshold | Test F1 at that threshold | Generalisation gap |
|---|---:|---:|---:|
| Logistic Regression | 0.638 | 0.613 | −0.025 |
| Random Forest | 0.619 | 0.611 | −0.008 |

> AUC is deliberately left at 0.5 for the baseline rather than tuned: it measures *ranking*
> quality and is threshold-independent, so shifting the cut-off does not change it (it differs
> from the balanced variant only via the class weighting). F1 at the chosen operating point is
> the number that gets optimised.

### 8. Explain

Rank and report the top 10 drivers for both models, and reconcile the two views.

---

## Results

All figures below are held-out test-set results (n = 1,407, of which 374 actually churned),
produced by `build_dashboard.py` and reproduced live on the dashboard.

### Baseline models (estimator's own default decision)

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold | 0.5 | 0.5 |
| Accuracy | 0.8045 | 0.7868 |
| Precision | 0.6505 | 0.6225 |
| Recall | 0.5722 | 0.5027 |
| F1 | 0.6088 | 0.5562 |
| **ROC-AUC** | **0.8361** | **0.8172** |

### Optimised models (`class_weight='balanced'` + out-of-fold tuned threshold)

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold | 0.575 | 0.417 |
| Accuracy | 0.7534 | 0.7456 |
| Precision | 0.5258 | 0.5147 |
| Recall | 0.7353 | 0.7513 |
| F1 | 0.6132 | 0.6109 |
| ROC-AUC | 0.8353 | 0.8204 |

### Confusion matrices (test set)

| | Pred: stay | Pred: churn |
|---|---:|---:|
| **LR baseline** — Actual: stayed | 918 correctly kept | 115 loyal customers flagged |
| **LR baseline** — Actual: churned | 160 churners missed | 214 churners caught |
| **LR optimised** — Actual: stayed | 785 correctly kept | 248 loyal customers flagged |
| **LR optimised** — Actual: churned | 99 churners missed | 275 churners caught |
| **RF baseline** — Actual: stayed | 919 correctly kept | 114 loyal customers flagged |
| **RF baseline** — Actual: churned | 186 churners missed | 188 churners caught |
| **RF optimised** — Actual: stayed | 768 correctly kept | 265 loyal customers flagged |
| **RF optimised** — Actual: churned | 93 churners missed | 281 churners caught |

### Reading the results

- **Recall rises, accuracy falls — and that is the point.** The optimised LR catches **29%
  more churners** than its baseline (275 vs 214) and the optimised RF **49% more** (281 vs
  188), at the cost of accuracy. In this domain a missed churner is a permanently lost
  customer, while a false positive is a discount to someone who was going to stay anyway.
  The trade is strongly worth making.
- **AUC is essentially unchanged** (0.836 → 0.835), confirming that balancing moved the
  operating point rather than improving the underlying ranking.
- **The two models rank customers similarly** (AUC within 0.02) but sit at different
  operating points: the forest reaches marginally higher recall (0.751 vs 0.735) at the cost
  of more false positives (265 vs 248) and worse precision (0.515 vs 0.526).
- **Logistic Regression is preferred for deployment.** It matches the forest on the metric
  that matters (ranking quality), delivers better precision and F1 at a comparable recall,
  and its coefficients can be read directly by the retention team — which matters when
  someone has to justify why a customer was targeted.
- **Both optimised models now contact a majority of the book** (523 and 546 of 1,407, ~37–39%).
  That is the honest consequence of tuning for recall on a threshold derived from training
  data: it is more aggressive than the 0.5 default. If the campaign budget cannot absorb
  ~500 contacts per scoring run, raise the threshold in the dashboard simulator and read off
  the resulting recall/precision directly.
- **Random Forest is a reasonable secondary model** for experimental use where maximum
  recall is the priority and extra false positives are affordable.

---

## Feature importance

### Logistic Regression — top 10 standardised coefficients

| Feature | Coefficient | Direction |
|---|---:|---|
| `tenure` | −1.3558 | reduces churn |
| `Contract_Two year` | −1.3512 | reduces churn |
| `InternetService_Fiber optic` | +1.1217 | increases churn |
| `Contract_One year` | −0.7435 | reduces churn |
| `TotalCharges` | +0.6418 | increases churn |
| `PhoneService_Yes` | −0.5229 | reduces churn |
| `MonthlyCharges` | −0.4452 | reduces churn |
| `PaymentMethod_Electronic check` | +0.3863 | increases churn |
| `StreamingTV_Yes` | +0.3749 | increases churn |
| `OnlineSecurity_Yes` | −0.3708 | reduces churn |

### Random Forest — top 10 Gini importances

| Feature | Importance |
|---|---:|
| `TotalCharges` | 0.1943 |
| `tenure` | 0.1685 |
| `MonthlyCharges` | 0.1680 |
| `InternetService_Fiber optic` | 0.0389 |
| `PaymentMethod_Electronic check` | 0.0379 |
| `Contract_Two year` | 0.0319 |
| `gender_Male` | 0.0289 |
| `OnlineSecurity_Yes` | 0.0273 |
| `PaperlessBilling_Yes` | 0.0256 |
| `Partner_Yes` | 0.0233 |

### Reconciling the two views

Both models independently surface **tenure, contract type, spend, internet service and
payment method** as the dominant drivers — strong mutual corroboration.

They differ in what they can tell you:

- **Logistic Regression gives direction.** A negative `Contract_Two year` coefficient means
  a two-year contract *reduces* churn risk. That is directly actionable.
- **Random Forest gives ranking without sign.** `TotalCharges` ranks first, but an
  importance score cannot tell you whether high spend means *risk* or simply that
  long-tenured, high-value customers churn least.
- **The top two linear coefficients are too close to rank confidently.** `tenure` (−1.356)
  and `Contract_Two year` (−1.351) differ by 0.005, which is well inside the noise of a
  1,407-row test set. Treat them as a joint finding — *duration and commitment predict
  loyalty* — rather than declaring one the single strongest lever.
- **Do not over-read the linear model's signs on spend.** `MonthlyCharges` carries a
  *negative* coefficient while `TotalCharges` is positive. This is collinearity, not a
  discovery that spending more reduces churn: `TotalCharges` is close to
  `tenure x MonthlyCharges`, so the two split the same underlying signal and their individual
  signs are unstable. `gender_Male` appearing in the RF top 10 at 0.0289 is the same story —
  a weak, likely incidental split rather than a real driver.

**Net reading:** short contracts, short tenure, high bills, fibre service and electronic
payments correlate with churn. Long tenure, multi-year contracts and add-on services such as
online security correlate with staying.

---

## Business recommendations

| Driver | Finding | Action |
|---|---|---|
| **Contract type** | Month-to-month churns at 42.7% vs 2.9% on two-year; one of the two strongest coefficients in the model | Offer loyalty discounts for annual commitment; make the upgrade path obvious at the point month-to-month customers are most likely to leave |
| **Tenure** | Risk peaks in the first 6 months (53.3%) and decays steadily with tenure | Front-load intervention: onboarding, first-bill reassurance and early service checks in the first 180 days |
| **Internet service** | Fibre-optic churns at 41.9% vs 19.0% for DSL, independent of tenure and spend | Audit fibre service quality and satisfaction — this segment looks under-served, not price-sensitive |
| **Payment method** | Electronic check churns at 45.3% vs ~15% for card/bank transfer; the most manual of the four methods | Make auto-pay the path of least resistance at signup and at billing |
| **Monthly spend** | Higher bills correlate with higher churn — customers are price-sensitive at the top of the tariff range | Introduce tiered pricing or loyalty rewards for high-value, high-risk accounts |
| **Model deployment** | Optimised Logistic Regression gives near-equal AUC with full interpretability | Score the customer base monthly; push the top decile to the CRM for proactive retention outreach |

**Suggested next step:** run the high-risk segment against a small, well-designed
retention offer and measure realised churn against the control group. The dashboard's
threshold simulator makes the expected value of that campaign explicit before it is spent.

---

## Project structure

```
Telco-Customer-Churn/
├── README.md                              # this file
├── notebook.ipynb                         # full analysis: EDA, modelling, evaluation
├── build_dashboard.py                     # regenerates index.html from the CSV
├── index.html                             # generated — self-contained dashboard (GitHub Pages root)
├── requirements.txt
├── .nojekyll                              # tells GitHub Pages to publish files as-is
└── WA_Fn-UseC_-Telco-Customer-Churn.csv    # source data
```

### Publishing to GitHub Pages

`index.html` is committed to the repository, so the dashboard is published with no build
step — there is no CI workflow that can fail. After pushing, enable it once in the repo
settings:

**Settings → Pages → Build and deployment → Source: _Deploy from a branch_ →
branch `main`, folder `/ (root)`**

The site then appears at `https://abdulbasit-ogunrinu.github.io/Telco-Customer-Churn/`
within a minute or two.

To publish an updated dashboard, regenerate it and commit the result:

```bash
python build_dashboard.py
git add index.html
git commit -m "Rebuild dashboard"
git push
```

---

## Getting started

### Requirements

Python 3.10+ (developed on 3.14).

```bash
pip install -r requirements.txt
```

### Rebuild the dashboard

```bash
python build_dashboard.py
```

Then open `index.html`.

### Run the analysis interactively

```bash
jupyter lab
```

Open `notebook.ipynb` and run all cells. The notebook is self-contained — it reads the CSV
from the same directory and needs no other files.

---

## Reproducibility notes

Everything is seeded with `random_state=42`, the split is stratified, and threshold
selection uses a seeded `StratifiedKFold`, so the dashboard reproduces exactly on a fixed
environment.

Note that the notebook and the dashboard now report **slightly different numbers**, by
design. The notebook fits its scaler before the split and tunes the threshold on the test
set; the dashboard does neither. The dashboard is the correct one, and the differences are
the price of the two leakage fixes:

| | Notebook | Dashboard | Why |
|---|---|---|---|
| LR baseline AUC | 0.8360 | 0.8361 | scaler refit on train only |
| RF baseline AUC | 0.8178 | 0.8172 | scaler refit on train only |
| LR optimised threshold | 0.661 | 0.575 | chosen out-of-fold, not on test |
| LR optimised F1 | 0.627 | 0.613 | honest threshold generalises slightly worse |

If you need the notebook's figures to match the dashboard exactly, apply the same two changes
to it: move `scaler.fit_transform` after `train_test_split`, and derive the threshold from
`cross_val_predict` instead of `precision_recall_curve(y_test, ...)`.

Two implementation details, so the dashboard and the notebook cannot disagree with each
other:

- **The F1-optimal threshold is rounded to 3 decimal places** before evaluation, and the
  threshold simulator starts from that same value. This costs a fraction of a percent of F1
  but guarantees that the confusion matrices, the metrics tables and the interactive
  simulator all describe the *same* operating point. An inconsistency between a written
  number and a live one is a worse problem than a 0.2% difference in F1.
- **Baseline predictions come from `model.predict()`**, not from re-thresholding
  `predict_proba()`. These differ for a handful of customers whose probability is *exactly*
  0.5: scikit-learn's `predict` resolves that tie toward "stayed" (`argmax`), whereas
  `proba >= 0.5` resolves it toward "churn". Using the estimator's own `predict` keeps the
  baseline row correct.
- **Test-set predictions are stored at full precision** in the dashboard so the browser
  reproduces the build-time metrics to within 5e-07.

---

## Limitations and next steps

**What is now handled correctly:**

- The `StandardScaler` is fitted on the training split only — no held-out rows influence the
  model's calibration.
- The decision threshold is selected by 5-fold out-of-fold cross-validation on the training
  split, so no test label influences the operating point that is then reported on it.

**Remaining limitations of this analysis:**

1. **No hyperparameter search.** The `GridSearchCV` block in the notebook is present but
   commented out; both models use default hyperparameters. The thresholds were tuned, the
   models themselves were not.
2. **A single train/test split for the reported metrics.** Threshold *selection* is
   cross-validated, but the final test metrics come from one 80/20 split. With 374 test
   churners, a ±0.05 swing in recall between splits would not be surprising. Quote the
   out-of-fold F1 (0.638 / 0.619) alongside the test figures, or wrap the whole fit in an
   outer `cross_val_score`, before presenting these numbers externally.
3. **No calibration.** Predicted probabilities are not reliability-checked, yet the threshold
   simulator treats them as comparable scores. `CalibratedClassifierCV` would make a
   probability of 0.6 mean the same thing for both models.
4. **Correlation is not causation.** Every recommendation above is a hypothesis to test, not
   a proven lever. Fibre-optic churn may be a proxy for region, network age or marketing
   channel rather than a service-quality problem.
5. **No cost model.** Revenue figures in the simulator are `MonthlyCharges x 12` and assume a
   successful retention offer is worth one year of revenue. They exclude contact costs,
   discount cost and the margin structure. The operating point should ultimately be chosen by
   expected profit, not F1.
6. **One dataset, one snapshot.** There is no time dimension, so nothing here tests whether
   the relationships are stable or whether a model trained now stays valid.

**Next steps:**

- Run the `GridSearchCV` block and compare against the defaults.
- Add an outer cross-validation loop so the reported metrics carry an uncertainty estimate.
- Calibrate probabilities (`CalibratedClassifierCV`) so scores are commercially meaningful.
- Choose the operating point by expected profit instead of F1, once a cost per contact and a
  retention-offer success rate are known.
- Add interaction terms (contract x tenure, internet service x charges) — the forest's
  importance profile suggests they matter.
- Validate the fibre-optic finding against regional and network-age data before acting.
- A/B test a retention offer against the flagged segment, with a holdout control.

---

## Tech stack

| Area | Tool |
|---|---|
| Data handling | `pandas` 3.0, `numpy` 2.5 |
| Visualisation (analysis) | `matplotlib`, `seaborn` |
| Visualisation (dashboard) | `plotly` 7.0, embedded inline |
| Modelling | `scikit-learn` 1.9 — `LogisticRegression`, `RandomForestClassifier` |
| Evaluation | `sklearn.metrics` — accuracy, precision, recall, F1, ROC-AUC, PR curves |
| Environment | Jupyter Notebook / JupyterLab |

---

## Credits

- **Dataset:** [Blastchar — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
  (Kaggle). The Telco Customer Churn dataset is a well-known sample dataset originally
  published by IBM.
- **Dashboard charts:** [Plotly.js](https://plotly.com/javascript/), embedded and bundled
  under the MIT license.
