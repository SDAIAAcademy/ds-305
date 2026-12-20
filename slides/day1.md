---
course: "Uncertainty, Interpretability and Model Validation"
code: "DS-305"
version: "2027.4.1"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-305/slides/day1.html"
---

# Uncertainty, Interpretability and Model Validation

## Day 1: Can the probabilities be trusted

Read the package as a validator, score and repair its probabilities, benchmark it against a scorecard that gives reasons, and check the repair in every group

#### [day1#title] Can the probabilities be trusted

*SDAIA Academy · Uncertainty, Interpretability and Model Validation*

Day 1: Read the package as a validator, score and repair its probabilities, benchmark it against a scorecard that gives reasons, and check the repair in every group

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-305

#### [day1#four-days-one-validation] Four days of evidence, then a decision you defend

*The course at a glance*

- **Day 1 · Probabilities.** Can the lender read them as rates, for everyone?
- **Day 2 · Intervals.** How wrong can a prediction be, and how long does the evidence hold?
- **Day 3 · Explanations.** What drives a prediction, and when does the reason mislead?
- **Day 4 · Decide.** Which findings count, and is the model fit for use?

> **Day 5 · Capstone.** An independent validation of another package, defended before a panel.

#### [day1#evidence-not-opinion] A validator's job is evidence, and every number is rerun

*How this course works*

- **Rows nobody trained on.** Every claim is checked on rows the developers never saw.
- **Conditions, named.** Every method holds under conditions. The report names them.
- **A decision at the end.** Fit, fit with conditions, or not fit.

> **AI policy.** AI off for the entry and exit checks and for your first reading of a diagram or a results table. In labs an AI tutor may explain, not write code or findings. In the capstone anything goes, defended live.

#### [day1#lender-and-package] A lender hands you its credit model package to validate

*One case study all week*

The credit analytics team of a fictional community microfinance lender (the case organisation) built **the credit model package**. You are the independent model risk team.

- **Three models.** The probability of default (a loan not repaid), a grade (on time, late, default) and the riyals lost if a loan defaults.
- **50,000 applications.** From 2023 and 2024. The developers trained on 30,000. Yours: 10,000 calib rows, to fit any repair, and 10,000 holdout rows, only to judge.
- **A later batch.** 10,000 applications from early 2025, with outcomes. Something in it changed.

#### [day1#setup-and-reference-state] Open the notebooks in Colab, or run them locally with uv

*Lab environment*

- **Colab:** open a notebook from the course page.
- **Locally:** these commands, then `00_setup_check.ipynb`.
- Every lab starts from a **supplied reference state**.

```bash
# file: terminal (local option)
git clone https://github.com/SDAIAAcademy/ds-305
cd ds-305/labs
uv sync
uv run jupyter lab
```

#### [day1#agenda] Can the probabilities be trusted

*Today*

- **Session 1 · What a validator needs**: Validation is evidence of three kinds, and each claim in a model card is supported, unsupported or untestable
- **Session 2 · Proper scores and recalibration maps**: Score the probabilities against the base rate, read them in bins, then fit and choose a repair map
- **Session 3 · Scorecards when reasons must be given**: Where reasons are owed to applicants, a scorecard is compared with the boosted model on the same rows before one is recommended
- **Session 4 · Calibration by subgroup**: The repaired probabilities are checked again by region and by age band, each rate with its interval

#### [day1#course-map] The course at a glance

*Uncertainty, Interpretability and Model Validation*

#### [day1#course-assumes] What this course assumes

*Before we start*

- A boosted model adds up many small decision trees, each correcting the ones before it.
- AUC is the chance that a random defaulter scores higher than a random non-defaulter; 0.5 is guessing.
- A model is calibrated when, of the applicants it gives 10%, about 10% default.
- A logistic regression adds up weighted features to predict the log-odds of an outcome, ln(p / (1 − p)).

More depth: AE-201 and DS-301.

### Session 1: What a validator needs

#### [day1#s1] What a validator needs

*Session 1*

- Name the three kinds of evidence an independent validation must produce
- Separate a claim the data can test from one it cannot
- Recompute a headline metric on rows the developers never saw

Course map: Day 1 of 4, session 1 of 4

#### [day1#three-kinds-of-evidence] A validation answers three questions, not one

*What validation must show*

- **Conceptual soundness.** Is the design fit for the purpose: the target, the data, the features, the training choices?
- **Outcome analysis.** Does it perform on rows it never saw, overall and in every group?
- **Monitoring.** Will anyone notice when it stops working: which metric, which threshold, who acts?

#### [day1#independent-means-other-rows] Independent means other people, other rows and other questions

*Who validates*

|  | The developers | The validator |
| --- | --- | --- |
| Question | Does my model work? | Where does it stop working, and for whom? |
| Rows | Their training and test split | Rows they never touched: calib and holdout |
| Output | A model and a card | Rated findings, conditions of use, a decision |

> **What goes wrong.** A validator who retrains the model has become a second developer.

#### [day1#claims-evidence-verdicts] Every claim gets one of three verdicts

*Reading the claims*

The model card is the developers' own document: what the model is for and what they claim.

- **Supported.** The package's evidence, or your recomputation, backs the claim as written.
- **Unsupported.** The evidence contradicts the claim, or is missing. Silence is not support.
- **Untestable.** No data you have, or could have today, can test it as written. Rewrite it as a test.

#### [day1#package-six-claims] The package's card makes six claims

*The package you received*

1. It discriminates well: **AUC 0.864** on a held-out sample of 4,000 applications.
2. Its probabilities are well calibrated and can be read as default rates.
3. It uses no gender, age or location information.
4. Performance is consistent across all customer groups.
5. It will remain accurate for the next three years.
6. The reasons shown to officers are the causes of an applicant's risk.

> **Also in the package.** `metadata.json` (what they did) and `evidence.json` (what they measured).

#### [day1#headline-auc-rows] The card says 0.864. What do your holdout rows say?

*One recomputation*

| Item | Value |
| --- | --- |
| Claimed in the card | 0.864 |
| On the holdout | 0.755 |

- The developers held out 4,000 rows, measured, then **retrained on all rows** and shipped that model.
- The shipped model has learned from those 4,000 rows: its 0.864 is an in-sample number.

| Item | Value |
| --- | --- |
| On the training rows | 0.858 |

#### [day1#guarantees-assumptions] Every guarantee this week holds under a condition you must state

*Reading a guarantee*

| Evidence | What it promises | The condition |
| --- | --- | --- |
| A holdout score | Performance on new applicants | They look like the holdout |
| Repaired probabilities | Right on average | New applicants look like the calib rows |
| An interval around a prediction | Holds the truth 90% of the time | New rows are drawn like the calib rows |
| An explanation | What the model does | Read as the model's behaviour, not as a cause |

#### [day1#credit-data-personal] Validation data is applicants' personal data, even in a model risk team

*Responsible use*

- Income, loans and missed payments of named people fall under the **Personal Data Protection Law**.
- A validator needs outcomes and predictions, not names: ask the data protection officer for the minimum.
- Age band, gender and region are needed to audit the model and must not leak into it.

#### [day1#check-supported-claim] Which verdict does claim 4 get?

*Checkpoint*

**Question:** The package's card says "performance is consistent across all customer groups". The evidence file has an overall AUC and no subgroup results. You have not yet computed anything by group. What is the verdict today?

- A. Supported, since no gap has been found
- B. Unsupported, since the package has no evidence for it
- C. Untestable, since groups were not measured
- D. No verdict until Lab 1.4's subgroup tables exist

#### [day1#lab-1-1] Six claims, three verdicts

Lab 1.1 · 25 min

Read the package's model card, metadata and evidence, recompute the claimed AUC on the validator's held-out rows, and mark each of six claims supported, unsupported or untestable with the evidence that decides it.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_1_mark_six_model.ipynb)

- [ ] Open the package: card, metadata, evidence (5 min)
- [ ] Recompute the AUC on the holdout (6 min)
- [ ] Compare mean prediction with the default rate (4 min)
- [ ] Mark the six claims with their evidence (7 min)
- [ ] Rewrite one untestable claim as a test (3 min)
- [ ] ✱ Stretch: Find out on which rows the developers measured their AUC, and say why it is higher

### Session 2: Proper scores and recalibration maps

#### [day1#s2] Proper scores and recalibration maps

*Session 2*

- Score probabilities with the Brier score and log loss against the base-rate forecast
- Read reliability bins and the Brier decomposition, and trace what they show to its cause in the metadata
- Choose between a Platt and an isotonic map and state what no map can repair

Course map: Day 1 of 4, session 2 of 4

#### [day1#proper-scores] A proper score is best, on average, only when the forecaster says what they believe

*Scoring a probability*

- One loan defaulted. Model A had said 0.51, model B 0.99.
- Accuracy at 0.5 gives both the same mark. It is not proper.
- The Brier score is the mean squared gap between forecast and outcome (0 is best, 1 worst). It is proper.
- Log loss is proper too; it punishes a confident miss without limit.

```python
def brier(y, p):
    return np.mean((p - y) ** 2)
```

```python
def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p)
                    + (1 - y) * np.log(1 - p))
```

#### [day1#beaten-by-base-rate] Can the package beat a forecast that knows nothing?

*The simplest honest forecast*

The base-rate forecast gives every applicant the default rate of the calib rows, about 10%.

| Forecast on the holdout | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| The package, as shipped | 0.755 | 0.199 | 0.586 |
| Everyone gets the base rate | 0.500 | 0.090 | 0.324 |

> **What goes wrong.** Reporting AUC alone. The model that ranks better is the worse probability by both proper scores.

#### [day1#reliability-diagram-bins] Reliability bins compare predicted with observed, a tenth of the applicants at a time

*Seeing where it goes wrong*

| Bin (1,000 each) | Predicted | Observed |
| --- | --- | --- |
| Lowest | 0.076 | 0.020 |
| Fourth | 0.262 | 0.042 |
| Seventh | 0.484 | 0.108 |
| Highest | 0.854 | 0.314 |

- Every bin defaults far less often than predicted.
- Expected calibration error (ECE), the mean gap over the bins: **0.30**. A summary, not a proper score.

#### [day1#brier-decomposition] The package's 0.199 splits into three parts

*What the Brier score is made of*

Brier = reliability + uncertainty − resolution

| Item | Value |
| --- | --- |
| Reliability: how far the levels are off | 0.117 |
| Uncertainty: the base rate alone | 0.089 |
| Resolution: what separating applicants wins back | 0.008 |

> **Read the Brier decomposition.** Wrong levels cost far more than the ranking earns. A repair can remove most of the first part; no model changes the second.

#### [day1#rebalancing-inflates] One line in the metadata explains it

*Why every bin is so high*

"non-defaults dropped at random to a 50/50 sample"

1. **1 · Rebalance** Half the training rows now default
2. **2 · Train** The model learns the odds of a world with 50% defaults
3. **3 · Apply** About 10% default: every probability is inflated

> **A quick check.** Rescaling the odds to the true base rate takes Brier from 0.199 to 0.082.

#### [day1#platt-and-isotonic] A recalibration map turns each score into a probability that fits the outcomes

*Two ways to repair the level*

| Fitted on calib, judged on the holdout | Brier | Log loss | ECE | AUC |
| --- | --- | --- | --- | --- |
| Raw package | 0.199 | 0.586 | 0.304 | 0.755 |
| Platt scaling: logistic regression on the score's log-odds, two parameters | 0.081 | 0.284 | 0.011 | 0.755 |
| Isotonic regression: any steps that never go down | 0.081 | 0.287 | 0.012 | 0.754 |

- On only 500 calib rows, isotonic's log loss is 0.306, Platt's 0.286.
- Choose Platt: as good, steadier, and it keeps the AUC exactly.

#### [day1#what-no-map-repairs] What a map of the score repairs, and what it cannot

*After the repair*

- It repairs the **average** relation between score and outcome: the 50/50 inflation.
- It cannot improve the ranking.
- It cannot fix a group whose risk differs at the **same score**.
- It holds while new applicants resemble the calib rows; Day 2 asks how long.

#### [day1#check-proper-score] Which number shows that the probabilities are too high?

*Checkpoint*

**Question:** Another team's model has holdout AUC 0.78 and accuracy 90% at 0.5. Its mean predicted default probability is 0.31; the default rate is 0.09. Which result shows the probabilities cannot be read as rates?

- A. The AUC of 0.78, high for a credit model
- B. The accuracy of 90%
- C. The training loss reported by the developers
- D. Reliability bins and a Brier score against the base rate

#### [day1#lab-1-2] Proper scores and a recalibration map

Lab 1.2 · 25 min

Score the package against the base-rate forecast with the Brier score and log loss, read its reliability bins and Brier decomposition, find the 50/50 training sample in the metadata, then fit Platt and isotonic maps on the calib rows and choose one on the holdout.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_2_compute_brier_score.ipynb)

- [ ] Write the Brier score and log loss (4 min)
- [ ] Score the package against the base-rate forecast (4 min)
- [ ] Reliability bins, the decomposition and the cause (6 min)
- [ ] Fit Platt and isotonic maps on the calib rows (6 min)
- [ ] Choose a map and name what it cannot repair (5 min)
- [ ] ✱ Stretch: Fit both maps on only 500 calib rows and compare them again

### Session 3: Scorecards when reasons must be given

#### [day1#s3] Scorecards when reasons must be given

*Session 3*

- Build a points scorecard from binned, monotone characteristics, with 20 points to double the odds
- Read an applicant's reasons straight from the points
- Compare the scorecard with a boosted model on the same held-out rows with a paired interval, and recommend one

Course map: Day 1 of 4, session 3 of 4

#### [day1#reasons-must-be-given] A declined applicant is owed a reason the lender can defend

*When the applicant must be told why*

- **The package.** 300 boosted trees and a map. Its reasons have to be estimated afterwards.
- **A points scorecard.** A scorecard uses a few characteristics, a few bins each, and points that add up. The points lost are the reasons.

> **The validator's question.** Does the boosted model earn its opacity on these rows?

#### [day1#monotone-attributes] Four characteristics, cut so the default rate is monotone: it moves one way

*First, cut the bins*

| Characteristic | Bins and their default rate, calib rows |
| --- | --- |
| Instalment share of inflow | below 20%: 4.6% · 20 to 35%: 11.2% · 35% or more: 26.6% |
| Declared income to inflow | up to 1.3: 6.6% · above 1.3: 18.7% |
| Prior missed payments | none: 8.2% · one or more: 13.1% |
| Years in business | 0 to 2: 14.0% · 3 to 8: 8.6% · 9 or more: 5.7% |

> **What goes wrong.** Bins that go up and down: read as a reason, more debt helped.

#### [day1#points-double-odds] A logistic regression on the bins, scaled so 20 points double the odds

*Then, coefficients to points*

```python
# file: Lab 1.3 · step 3
factor = 20 / np.log(2)      # about 28.9
worst = t.groupby("characteristic").beta.transform("max")
t["points"] = (factor * (worst - t.beta)).round()
```

| Bin | Points |
| --- | --- |
| Instalment share below 20% | 57 |
| Declared to inflow up to 1.3 | 34 |
| Nine or more years in business | 33 |
| No prior missed payment | 19 |

The riskiest bin of each characteristic scores 0. Base points 461; scores run from 461 to 604.

40 points apart means four times the odds of repaying, at any score.

#### [day1#reasons-from-points] The reasons are the points the applicant lost

*Last, read the reasons*

| One holdout applicant | Points | Lost |
| --- | --- | --- |
| Instalment share 20 to 35% | 29 | 28 |
| Declared to inflow up to 1.3 | 34 | 0 |
| No prior missed payment | 19 | 0 |
| 3 to 8 years in business | 18 | 15 |

- Score 461 + 100 = 561. Reasons: instalment share, then years in business.
- Nothing is estimated afterwards: the same applicant always gets the same reasons.

#### [day1#scorecard-vs-boosted] What does the boosted model gain on the same 10,000 rows?

*Same rows, two models*

| Holdout | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| The package, boosted, after the Platt map | 0.755 | 0.081 | 0.284 |
| Scorecard, four characteristics | 0.752 | 0.081 | 0.284 |

> **Recap.** A bootstrap redraws the rows many times; the middle 95% of the results is a 95% interval.

Each redraw scores both models, a paired interval: package minus scorecard **+0.003**, from **-0.009 to +0.015**.

> **The decision.** The interval contains zero and reasons must be given: the scorecard is the defensible choice for this product.

#### [day1#what-a-scorecard-costs] A scorecard trades detail and upkeep for reasons anyone can check

*What the scorecard costs*

- **Detail.** 33 distinct scores on the holdout, so many ties; no combined effects unless someone builds them.
- **Upkeep.** Bins cut by hand, revisited when the population moves.
- **What it buys.** Exact reasons, a short validation, and a model cheap enough to rebuild often.

#### [day1#check-scorecard] Which recommendation does the evidence support?

*Checkpoint*

**Question:** A boosted model has holdout AUC 0.781, a four-characteristic scorecard 0.774; the paired 95% interval for the difference is -0.004 to +0.018. Declined applicants must be told their reasons. What do you recommend?

- A. The boosted model: its AUC is 0.007 higher
- B. The scorecard: the gap is within noise and its reasons are exact
- C. Compare the two separate AUC intervals first
- D. The boosted model, with reasons computed afterwards

#### [day1#lab-1-3] A points scorecard against the package model

Lab 1.3 · 25 min

Bin four characteristics, fit a logistic regression on the calib rows, turn it into points, read reasons from them, and compare with the repaired package on the holdout with a paired interval.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_3_build_points_scorecard.ipynb)

- [ ] Bin four characteristics and check each is monotone (5 min)
- [ ] Fit the logistic regression on the bins (4 min)
- [ ] Turn the coefficients into points (6 min)
- [ ] Read two reasons straight from the points (4 min)
- [ ] Compare with the package on the same rows, with a paired interval (6 min)
- [ ] ✱ Stretch: Add business type as a fifth characteristic and see whether the gap moves

### Session 4: Calibration by subgroup

#### [day1#s4] Calibration by subgroup

*Session 4*

- Break calibration down by a grouping column with an interval for each group
- Name the worst group and the evidence that it is not chance
- Say why a map of the score cannot repair a group the model cannot see

Course map: Day 1 of 4, session 4 of 4

#### [day1#calibrated-on-average] Repaired on average. Is it right for every group?

*One average, many groups*

- After Platt, mean predicted 0.090 against 0.099 observed on the holdout.
- Region and age band are **not features** of the package, by design.
- If risk differs between them at the same score, the average hides it.

- **Why it matters at the lender.** An under-predicted group gets loans priced below its risk; an over-predicted one is declined too often. Both harm people.

#### [day1#calibration-by-region] Which region defaults more often than the model predicts?

*Five regions*

| Region | n | Predicted | Observed | 95% interval |
| --- | --- | --- | --- | --- |
| Central | 3,448 | 8.9% | 9.8% | 8.9 to 10.9 |
| Western | 2,707 | 8.9% | 9.8% | 8.8 to 11.0 |
| Eastern | 1,951 | 9.2% | 9.0% | 7.8 to 10.4 |
| Southern | 1,386 | 9.2% | 9.7% | 8.2 to 11.3 |
| Northern | 508 | 8.7% | 15.4% | 12.5 to 18.8 |

A Wilson interval is a 95% interval for a proportion that stays sound in small groups.

A finding is a prediction outside the interval: the North, under-predicted by 6.7 points.

#### [day1#calibration-by-age] The model already gives the young a higher risk. Is it enough?

*Two age bands*

| Item | Value |
| --- | --- |
| 35-44 · predicted | 8.2% |
| 35-44 · observed | 8.4% |
| 18-24 · predicted | 12.7% |
| 18-24 · observed | 17.5% |

18-24: 1,201 applicants, interval 15.4% to 19.7%, prediction outside. The other bands sit inside theirs.

#### [day1#report-gap-not-fix] Report the gap, its interval and its likely cause; leave the fix to the owners

*What the validator writes*

- **The finding.** Northern applicants: 15.4% observed against 8.7% predicted, interval 12.5 to 18.8.
- **The likely cause.** Region is excluded and the North is 5% of the data: the model never learned it.
- **The options.** A condition of use, a group-aware calibration, more data: the owners' policy choice.

#### [day1#check-group-gap] Which gap is a finding?

*Checkpoint*

**Question:** After recalibration, the Southern region shows 9.2% predicted and 9.7% observed (interval 8.2 to 11.3). The Northern region shows 8.7% predicted and 15.4% observed (interval 12.5 to 18.8). What do you report?

- A. Neither: the model was recalibrated
- B. Both, as under-predicted regions
- C. The Northern gap, with its interval
- D. Neither: the Northern group is too small

#### [day1#lab-1-4] Calibration by region and age band

Lab 1.4 · 25 min

Break the recalibrated probabilities down by region and age band, put a 95% interval on each observed rate, and name the worst group: the young applicants and the small Northern region, which the model cannot see.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_4_break_calibration_down.ipynb)

- [ ] Write the calibration table by group (7 min)
- [ ] Add a 95% interval to each observed rate (5 min)
- [ ] Run it for region and age band (4 min)
- [ ] Plot predicted against observed per group (5 min)
- [ ] Name the worst group and why (4 min)
- [ ] ✱ Stretch: Run the same table for gender and channel and say which gap you would report

#### [day1#wrap-up] What today showed about the package's probabilities

*Day 1 · three things to keep*

- **Claims need rows.** The 0.864 was in-sample. On the holdout, 0.755.
- **Ranking is not risk.** Probabilities four times too high, repaired by Platt: Brier 0.199 to 0.081. A scorecard matches the package within noise.
- **Average is not every group.** The North and the 18 to 24 band stay under-predicted after the repair.

#### [day1#next] Day 2: intervals, and how long evidence holds

*Tomorrow*

- A single predicted loss is silent about its error.
- Intervals around predictions, the condition they rest on, and how fast a model's evidence ages.
