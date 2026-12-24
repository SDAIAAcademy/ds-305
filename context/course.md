---
course: "Uncertainty, Interpretability and Model Validation"
code: "DS-305"
version: "2027.6.1"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-305/"
---

# Uncertainty, Interpretability and Model Validation

Produce the evidence an independent validator needs: calibrated probabilities, intervals with guarantees, honest explanations and a fit-for-use decision

Participants produce the evidence an independent validator needs about a trained model: whether its probabilities can be trusted, how wide its errors are, how long its evidence holds, what drives its predictions, where it stops working and whom it fails. For a fictional community microfinance lender (the case organisation), they repair calibration, benchmark the model against a points scorecard that gives reasons, wrap models in conformal intervals and prediction sets, test coverage by subgroup, measure decay and choose a retraining cadence by cost, show where explanations mislead, tabulate subgroup error and score the package against a published checklist. Coverage under distribution shift is DS-404; fairness mitigation and documentation are DS-309.

- **Audience:** Practitioners. Analysts and data scientists who have completed the level 200 set or can show equivalent work: an analysis or model they built, validated and can explain.
- **Prerequisites:** AE-201 Machine Learning Foundations and Model Evaluation; DS-301 Regression and Generalised Linear Modelling; Trains and cross-validates a gradient-boosted classifier
- **Case study:** A fictional community microfinance lender: The lender's credit analytics team hands its credit model package (a default model, a three-grade model and a loss model) to the model risk team for independent validation. Participants are that team: on 50,000 synthetic applications, a held-out set, a later batch from 2025 and the record of the version before, they test the package's claims, repair calibration, benchmark it against a scorecard, wrap the models in conformal intervals and prediction sets, measure how long the evidence holds, test what the explanations say and how stable they are, find the seeded cause of a decline, and decide whether the package is fit for use and under which conditions. All data is synthetic and generated with a fixed seed.

## Outcomes

- LO1 (Applied): Measure calibration with proper scores, reliability bins and the Brier decomposition, choose and apply a recalibration map, and report its effect by subgroup, given a trained default classifier and a held-out set
- LO2 (Applied): Implement conformal intervals and prediction sets and test their coverage overall, by subgroup and over the model's life, given a loss-amount regression and a three-grade risk classifier
- LO3 (Applied): Apply permutation, accumulated-local-effect and Shapley-value explanations, test their stability across refits and state what they cannot say about causes, given a boosted model with two correlated income features
- LO4 (Performance): Diagnose why a model degrades over time from slice metrics, calibration and coverage by period and changed explanations, and set a retraining cadence and a monitoring trigger by expected cost, given a later batch with a seeded cause and a predecessor's two-year record
- LO5 (Performance): Audit a model package for conceptual soundness, outcome performance and monitoring readiness and decide whether it is fit for use, given another team's model, documentation and data, with a reporting checklist and the national bias guide
- LO6 (Applied): Build a points scorecard with reason codes and compare it with a boosted model on the same held-out rows with a paired interval, and recommend one where reasons must be given to applicants, given binned monotone characteristics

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

> **AI policy.** AI off for your first reading of a diagram or a results table. In labs an AI tutor may explain, not write code or findings. In the capstone anything goes, defended live.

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

## Day 2: Intervals, and how long evidence holds

Wrap the loss model and the grade model in conformal intervals and prediction sets, test the guarantee by group, then measure how fast a model's evidence decays and choose a retraining cadence

#### [day2#title] Intervals, and how long evidence holds

*SDAIA Academy · Uncertainty, Interpretability and Model Validation*

Day 2: Wrap the loss model and the grade model in conformal intervals and prediction sets, test the guarantee by group, then measure how fast a model's evidence decays and choose a retraining cadence

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-305

#### [day2#agenda] Intervals, and how long evidence holds

*Today*

- **Session 1 · Conformal intervals**: Split conformal prediction turns any regression into intervals with 90% coverage, as long as one condition holds
- **Session 2 · Prediction sets**: For the three risk grades, conformal prediction returns a set of grades, and the size of the set is the uncertainty
- **Session 3 · Coverage by group**: The 90% is an average over everyone: a group can sit far below it, and a group-conditional variant repairs that
- **Session 4 · Decay and retraining cadence**: Ranking, level and coverage are followed as a model ages; how often to retrain is a cost decision

#### [day2#review-day1] Which statement about the package after Platt scaling is right?

*Review of Day 1*

**Question:** Platt scaling was fitted on the calib rows. On the holdout, the Brier score fell from 0.199 to 0.081 and the mean prediction is 9.0% against 9.9% observed. Which statement holds?

- A. The AUC rose with the Brier score
- B. Every region is now calibrated, since the map was fitted on all of them
- C. The ranking is unchanged and the average is repaired
- D. The developers' model was retrained

### Session 1: Conformal intervals

#### [day2#s1] Conformal intervals

*Session 1*

- Compute the split conformal threshold with its finite-sample correction
- Wrap a fitted regression in intervals and check coverage on new rows
- State the one assumption the guarantee rests on

Course map: Day 2 of 4, session 1 of 4

#### [day2#point-prediction-silent] The loss model says 12,000 riyals. How much should finance set aside?

*The problem*

- The package's loss model predicts the riyals lost **if** a loan defaults.
- Finance provisions on it; collections plan on it.
- A single number is silent about its error: 12,000 could mean 11,000 to 13,000 or 2,000 to 30,000.

- **What the validator adds.** An interval around every prediction that holds the real loss 90% of the time. The share of real losses inside is its coverage.

#### [day2#split-conformal-steps] Let the model's past errors set the width

*The method, in three steps*

1. **1 · Score** On calib defaults, the error `|loss - prediction|`
2. **2 · Threshold** The `ceil((n+1)(1-α))`-th smallest error; α = 0.1 for 90%
3. **3 · Interval** `prediction ± q`, clipped at zero

> This is split conformal prediction: the model is used as delivered, with no retraining.

#### [day2#finite-sample-correction] Why n + 1, and not n?

*The rank in the code*

```python
# file: Lab 2.1 · step 2
def conformal_quantile(scores, alpha=0.1):
    s = np.sort(scores)
    k = ceil((len(s) + 1) * (1 - alpha))
    if k > len(s):
        return inf          # too few rows
    return s[k - 1]
```

- The new loan counts too: its error is equally likely to fall at any of the **n + 1** ranks.
- So it falls at or below rank k with chance k / (n + 1): at least 90%, not about 90%.
- With 8 calib rows, 90% needs a ninth: the interval is infinite. Honest, and a warning about small groups.

#### [day2#exchangeability] "Equally likely at any rank" is true only under one condition

*The one assumption*

- Exchangeable: the calib rows and the new row could be shuffled and nobody could tell. Independent draws from one population are.
- No assumption on the model, the shape of the errors or the features.

> **What goes wrong.** Quoting "90% guaranteed" after the population moved: a new product, a new region, a shift in incomes.

#### [day2#loss-interval-result] What does 90% cost in riyals?

*The loss model's intervals*

993 holdout defaults, with a median loss of 10,520 riyals.

- **8,134** threshold q in riyals, from 895 calib defaults
- **15,667** mean interval width in riyals
- **91.0%** coverage on the holdout, target 90%

> **Same answer from a library.** MAPIE's `SplitConformalRegressor` with `prefit=True` returns the same half-width, 8,134.

#### [day2#coverage-over-splits] Split the rows again, 100 times: 91% each time?

*What the 90% promises*

- **0.867 to 0.935** the range of coverage over 100 random calib and test splits
- **0.900** the mean over those splits

- "This loan has a 90% chance to fall in its interval" is not the promise.
- The promise is marginal: an average **over** loans and calib draws.

#### [day2#check-conformal-promise] What does the 90% interval promise?

*Checkpoint*

**Question:** Split conformal on 895 calib defaults gives the package's loss model intervals of plus or minus 8,134 riyals. A provisioning analyst asks what the "90%" means. What do you tell her?

- A. Each loan has a 90% chance of a loss inside its own interval
- B. Nine in ten losses fall inside, whoever applies to the lender next year
- C. The loss model is now 90% accurate
- D. Over new loans like the calib loans, at least 90% fall inside

#### [day2#lab-2-1] Loss intervals with 90% coverage

Lab 2.1 · 25 min

Wrap the package's loss model in split conformal intervals from the calib defaults, check 90% coverage and width on the holdout defaults, and confirm the same numbers with MAPIE.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_1_wrap_loss_regression.ipynb)

- [ ] Score the calib defaults: absolute residuals (4 min)
- [ ] Write the conformal threshold (6 min)
- [ ] Intervals for the holdout defaults (4 min)
- [ ] Coverage and mean width (5 min)
- [ ] The same with MAPIE (6 min)
- [ ] ✱ Stretch: Repeat over 100 random calib and test splits and plot the coverage you get

### Session 2: Prediction sets

#### [day2#s2] Prediction sets

*Session 2*

- Build LAC prediction sets from calibrated scores
- Build adaptive (APS) sets and compare their sizes
- Read a set of size one, two or three as a decision

Course map: Day 2 of 4, session 2 of 4

#### [day2#top-grade-hides] An officer who sees only the top grade cannot see the model's doubt

*Classification*

- The package's grade model gives three probabilities: on time (A), late but repaid (B), default (C).
- The top grade is right for **74.4%** of holdout applicants.
- For some it is a near-certainty; for others three grades are close. The top grade looks the same.

- **A prediction set.** A prediction set holds the grades the model cannot rule out, so that 90% of sets contain the true grade. Its size is the doubt.

#### [day2#lac-sets] LAC keeps every grade whose probability clears one bar

*The simplest sets*

```python
# file: Lab 2.2 · step 1
score = 1 - P_cal[i, true_grade]     # calib rows
q = conformal_quantile(score, 0.1)    # 0.834
in_set = P_hold >= 1 - q              # 0.166
```

- Score: one minus the probability of the true grade.
- A grade enters the set if its probability is at least **0.166**. Try 0.70, 0.20, 0.10.
- That applicant's set is {A, B}.
- Smallest sets on average; a set can be empty.

#### [day2#aps-sets] Adaptive prediction sets (APS) add grades until their total passes q

*A second way to build sets*

1. **Sort** grades, most likely first
2. **Accumulate** add the next grade's probability
3. **Stop** when the total passes q (with a random share of the last grade)

- Unsure applicants, whose probabilities are spread, get larger sets.
- The random share makes coverage exact rather than too high.

#### [day2#set-results] What does following the doubt cost?

*LAC and APS, same applicants*

| Method | Coverage | Mean size | Size 1 | Size 2 | Size 3 |
| --- | --- | --- | --- | --- | --- |
| LAC | 89.2% | 1.56 | 56.7% | 30.6% | 12.7% |
| APS | 90.3% | 1.67 | 43.1% | 46.4% | 10.5% |

Both cover about 90%; APS gives up 14 points of one-grade sets. Neither leaves an empty set on this holdout.

#### [day2#coverage-by-true-grade] For which true grade do the sets fail?

*The same 90%, split by true grade*

Coverage by true grade, LAC / APS

| Item | Value |
| --- | --- |
| A · on time | 99.8% / 99.4% |
| B · late | 70.7% / 79.6% |
| C · default | 44.9% / 43.0% |

More than half the defaulters are missed. The 90% is reached by over-covering the 72% who pay on time.

#### [day2#set-size-as-doubt] 1,046 applicants have all three grades in their set. How many default?

*Reading set size*

- **8.2%** default rate of everyone else on the holdout
- **24.8%** default rate of the 1,046 (10.5%) with the set {A, B, C}

- **A use for the set.** A set of three grades could send an application to a branch credit officer instead of an automatic decision. Day 4 returns to this.

#### [day2#check-set-size] What does a set of size one tell the officer?

*Checkpoint*

**Question:** An applicant's 90% APS set is {A}. The officer asks whether the model is certain this applicant will repay on time. What is the right answer?

- A. No: across applicants, about one in ten sets misses the true grade
- B. Yes: only one grade could be the true one
- C. Yes, with exactly 90% probability for this applicant
- D. No: a set of one means the model failed to find enough grades to include

#### [day2#lab-2-2] Sets for three risk grades

Lab 2.2 · 25 min

Build LAC and adaptive prediction sets for grades A, B and C from the grade model, check 90% coverage on the holdout, and measure how set sizes differ by method and by true grade.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_2_build_prediction_sets.ipynb)

- [ ] Write the LAC score and its sets (7 min)
- [ ] Coverage and set sizes (4 min)
- [ ] Adaptive sets (APS) from the helper (5 min)
- [ ] Coverage and size by true grade (5 min)
- [ ] Which applicants get all three grades (4 min)
- [ ] ✱ Stretch: Make sets at 80% and 95% and plot the mean set size against the level

### Session 3: Coverage by group

#### [day2#s3] Coverage by group

*Session 3*

- Measure coverage and width by subgroup
- Explain why marginal coverage says nothing about a group
- Apply group-conditional (Mondrian) conformal and read its cost in width

Course map: Day 2 of 4, session 3 of 4

#### [day2#marginal-not-conditional] An average of 90% promises nothing about one group

*Two kinds of coverage*

- **Marginal** coverage, over all loans: 90%. This is what split conformal guarantees.
- Conditional coverage, within a group such as a region or a loan size: not guaranteed.
- One width for all is too wide for loans whose losses vary little and too narrow for those that vary a lot.

- **The question at the lender.** The chief credit officer provisions by loan size and needs the intervals to hold in each size, not on average.

#### [day2#coverage-by-loan-size] Which loan size falls short of 90%?

*One threshold for all*

| Loan size (SAR) | Holdout defaults | Coverage | Mean width (SAR) |
| --- | --- | --- | --- |
| Small, up to 10,000 | 79 | 100% | 12,286 |
| Medium, 10,000 to 25,000 | 532 | 100% | 15,737 |
| Large, above 25,000 | 382 | 76.7% | 16,268 |

By region, the Northern region is lowest: 87.2% on 78 defaults, too few to call it a finding on its own.

#### [day2#group-conditional-conformal] One threshold per group gives each group its own guarantee

*The repair*

```python
# file: Lab 2.3 · step 2
def group_thresholds(s, groups, alpha=0.1):
    return {g: conformal_quantile(
                   s[groups == g], alpha)
            for g in sorted(set(groups))}
```

- Called group-conditional or Mondrian conformal.
- Thresholds in riyals: large 13,256, medium 4,332, small 1,536.
- Each group needs enough calib rows: small loans have 79 defaults, so 79 scores.

#### [day2#who-pays-in-width] Overall coverage was 91.0%. What does the repair do to it?

*The cost of the repair*

| Loan size | Coverage before | after | Width before | after |
| --- | --- | --- | --- | --- |
| Large | 76.7% | 90.6% | 16,268 | 26,422 |
| Medium | 100% | 92.5% | 15,737 | 8,665 |
| Small | 100% | 86.1% | 12,286 | 3,072 |

Overall it stays at 91.2%: the repair moves coverage to where it was missing. Small loans' 86.1% is on 79 defaults, within chance of 90%.

#### [day2#coverage-finding] A coverage finding names the group, the number and the cost of the repair

*What the report says*

> **Finding.** The loss intervals cover 91% of defaults overall but only 77% of loans above 25,000 SAR (382 holdout defaults).

> **Recommendation.** One threshold per loan-size band restores 91% for large loans, with intervals 1.6 times wider. Recompute when the loan mix changes.

#### [day2#check-group-coverage] Why did one threshold under-cover large loans?

*Checkpoint*

**Question:** Split conformal with one threshold reaches 91% coverage overall on the package's loss intervals, 77% on large loans and 100% on medium and small loans. What explains it?

- A. The conformal threshold was computed wrongly
- B. Losses on large loans vary more, and one width averages over groups
- C. Large loans are too rare in the calib rows
- D. The loss model under-predicts large losses, so their intervals sit too low

#### [day2#lab-2-3] Coverage by group, then per group

Lab 2.3 · 25 min

Measure the loss intervals' coverage by loan size and region, find the large loans near 77%, then compute one threshold per loan-size band and show every band back near 90% with wider intervals where they are needed.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_3_measure_subgroup_coverage.ipynb)

- [ ] Coverage and width by loan size and region (6 min)
- [ ] Write group-conditional thresholds (7 min)
- [ ] Coverage by group again (5 min)
- [ ] Width by group: who pays for the repair (4 min)
- [ ] Write one finding for the report (3 min)
- [ ] ✱ Stretch: Scale the residuals by the predicted loss and compare with the group-conditional repair

### Session 4: Decay and retraining cadence

#### [day2#s4] Decay and retraining cadence

*Session 4*

- Measure AUC, level (mean predicted against observed rate) and interval coverage by the model's age
- Tell what recalibration fixes from what only retraining fixes
- Choose a retraining cadence by expected cost in SAR and write a monitoring trigger with its action

Course map: Day 2 of 4, session 4 of 4

#### [day2#evidence-shelf-life] Every number this week was measured on 2023 and 2024; how long will it stay true?

*How long the evidence holds*

- The lender's loan book also holds **version 1.0** of the package, the version before.
- Trained on 2019 to mid-2020, calibrated on late 2020, then used for 2021 and 2022. Never retrained.
- The recipe is in the metadata: rebuild 1.0 on its own months and replay its two years.

- **One known change.** October 2021: instalments move from cash at the branch to automatic deductions on a fixed date.

#### [day2#decay-by-quarter] Ranking, level, interval: which one slips?

*Version 1.0, quarter by quarter*

| Quarter | AUC | Predicted | Observed | Loss interval coverage |
| --- | --- | --- | --- | --- |
| 2021 Q1 (age 6 to 8 months) | 0.764 | 8.8% | 8.4% | 89.7% |
| 2021 Q3 | 0.757 | 9.0% | 10.1% | 89.4% |
| 2021 Q4 (the change) | 0.704 | 8.7% | 9.5% | 92.0% |
| 2022 Q2 | 0.691 | 8.7% | 10.0% | 89.2% |
| 2022 Q4 | 0.684 | 8.9% | 10.6% | 87.7% |

Decay is a model's loss of performance with age. One measure staying green says nothing about the others.

#### [day2#recalibrate-or-retrain] Two repairs for an aged model: what does each one move?

*A new map, or a new model*

Scored on all of 2022; observed default rate 10.2%

| Version 1.0 | AUC | Mean predicted |
| --- | --- | --- |
| As validated | 0.692 | 8.8% |
| Platt map refitted on 2021 Q4 | 0.692 | 9.5% |
| Retrained on the 12 months of 2021 | 0.710 | · |
| Retrained on October to December 2021 | 0.727 | · |

Recalibration fixes the level, cheaply, with no new model to validate. Only a new model fixes the ranking.

#### [day2#replay-cadences] Replaying four schedules over 2021 and 2022

*How often to rebuild*

A retraining cadence is how often the model is rebuilt and validated again.

| Schedule | Retrains | Mean monthly AUC | Losses on approved loans (SAR) |
| --- | --- | --- | --- |
| Never | 0 | 0.718 | 22,292,400 |
| Yearly | 1 | 0.727 | 22,092,010 |
| Half-yearly | 3 | 0.734 | 21,271,130 |
| Quarterly | 7 | 0.734 | 20,941,770 |

Each month the model in use approves the 80% it ranks safest. Outcomes are assumed known at once, which flatters retraining.

#### [day2#cadence-by-cost] One cycle costs 150,000 SAR. Which schedule is cheapest?

*Price the cycles*

A cycle is one retraining with its independent validation.

| Schedule | Losses (SAR) | Cycles × 150,000 | Total (SAR) |
| --- | --- | --- | --- |
| Never | 22,292,400 | 0 | 22,292,400 |
| Yearly | 22,092,010 | 150,000 | 22,242,010 |
| Half-yearly | 21,271,130 | 450,000 | 21,721,130 |
| Quarterly | 20,941,770 | 1,050,000 | 21,991,770 |

Half-yearly. Four more cycles save 329,360 SAR, so quarterly pays only below about 82,000 SAR a cycle, the break-even.

#### [day2#validation-time-limits] Two delays decide how often retraining is worth it

*What bounds the cadence*

- **Validation time.** Six weeks per boosted model: a quarterly cycle keeps one in validation half the time. Day 1's scorecard validates faster, so its break-even is easier to reach.
- **Outcome delay.** With outcomes six months late, most retrains learn only the old world. No schedule then saves more than its cycles cost.

#### [day2#trigger-and-action] A monitoring rule names its trigger and its action

*From evidence to a rule*

| Trigger | Action |
| --- | --- |
| Any change to products, collections or data feeds | Revalidate on the first matured months after it |
| Matured-quarter AUC more than 0.03 below the validation AUC | Retrain, on rows after any change, and validate before use |
| Predicted rate outside the observed rate's 95% interval | Refit the map on the latest matured quarter |
| None of these, six months since the last cycle | The scheduled half-yearly retrain |

Matured: the loans' outcomes are known.

#### [day2#check-cadence] Which cadence has the lowest expected cost?

*Checkpoint*

**Question:** A replay of two years shows quarterly retraining (8 cycles) saving 1,200,000 SAR in losses against never retraining, and half-yearly (4 cycles) saving 900,000 SAR. One retrain and validation costs 60,000 SAR. Which do you recommend?

- A. Quarterly: it saves 720,000 SAR net, against 660,000
- B. Half-yearly, because it needs half as many cycles
- C. Quarterly, because it saves 300,000 SAR more in losses
- D. Never, because each retrain adds a model to validate

#### [day2#lab-2-4] Decay and a retraining cadence

Lab 2.4 · 25 min

Rebuild the package's version 1.0 from its recipe and replay its two years of use through a collections change: decay by quarter, recalibrating against retraining, four retraining schedules costed in SAR, and the rule that triggers each action.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_4_replay_decay_cadence.ipynb)

- [ ] Decay by quarter: AUC, level and coverage (6 min)
- [ ] Recalibrate or retrain: what each fixes (5 min)
- [ ] Replay four retraining schedules (4 min)
- [ ] Choose a cadence by expected cost in SAR (6 min)
- [ ] Write the monitoring rule: trigger and action (4 min)
- [ ] ✱ Stretch: Replay the schedules with outcomes known six months late

#### [day2#wrap-up] What today showed about the package's intervals and their shelf life

*Day 2 · three things to keep*

- **The guarantee is marginal.** 91% overall; 77% for large loans; defaulters' grade covered 45% of the time.
- **Groups need their own threshold.** Per-band thresholds restore 91% for large loans, at 1.6 times the width.
- **Evidence has a shelf life.** Version 1.0 lost 0.05 of AUC in one quarter. Retrain half-yearly; revalidate on any change.

#### [day2#next] Day 3: what drives the predictions

*Tomorrow*

- Officers see three reasons with every application. Can they be trusted?
- Three ways to explain a model, tried on two income features that move together.

## Day 3: What drives the predictions

Explain the default model three ways, test how stable each explanation is, and find where explanations mislead

#### [day3#title] What drives the predictions

*SDAIA Academy · Uncertainty, Interpretability and Model Validation*

Day 3: Explain the default model three ways, test how stable each explanation is, and find where explanations mislead

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-305

#### [day3#agenda] What drives the predictions

*Today*

- **Session 1 · Permutation importance**: Permutation importance measures what the model loses without a feature; with correlated features it measures something else, and it never says what changing a feature would do
- **Session 2 · Effect plots**: Partial dependence averages over combinations that never occur; accumulated local effects stay inside the data
- **Session 3 · Shapley values**: Shapley values split one prediction among the features, add up exactly, and can change when the model is refitted
- **Session 4 · When explanations mislead**: A feature correlated with a protected attribute takes its attribution, and the reason shown to an applicant then names a proxy

#### [day3#review-day2] Which statement about the loss intervals is supported?

*Review of Day 2*

**Question:** The package's loss intervals cover 91% of holdout defaults and 77% of defaults on loans above 25,000 SAR. Version 1.0's intervals stayed near 90% for two years while its AUC fell from 0.76 to 0.68.

- A. Every loan's interval holds 90% of the time
- B. Coverage holds overall, not for large loans, and says nothing about ranking
- C. The loss model must be retrained before any of its intervals can be used
- D. Coverage held for two years, so the default model needs no retraining

### Session 1: Permutation importance

#### [day3#s1] Permutation importance

*Session 1*

- Compute permutation importance on held-out rows with repeats and report its spread
- Permute correlated features together and explain the difference
- Say why importance is not a causal lever on an applicant's risk

Course map: Day 3 of 4, session 1 of 4

#### [day3#three-explanation-questions] Each explanation method answers a different question

*Explanations*

| Session | Its question | What it does |
| --- | --- | --- |
| 1 | How much worse does the model do without this feature? | Scrambles one column |
| 2 | How does the prediction change as this feature changes? | Moves one feature and watches |
| 3 | How much did each feature move this one prediction? | Splits one prediction among the features |

> **None of them asks** what causes default. All three describe the model, on data that may have features moving together.

#### [day3#permutation-idea] Shuffle one column on the holdout and measure how much worse the predictions get

*Doing without one feature*

```python
# file: Lab 3.1 · step 1
def rise_one(df, col, rng):
    d = df.copy()
    d[col] = d[col].to_numpy()[rng.permutation(len(d))]
    return log_loss(y, predict(d)) - base
```

- The rise in log loss is the feature's permutation importance. Base: 0.284, the package after Platt.
- On the **holdout**: what matters for new applicants, not memorised noise.
- One shuffle is one draw: repeat and report the spread. A small fall is chance.

#### [day3#importance-with-spread] Which features does the package lean on?

*Ten features, ten repeats each*

| Item | Value |
| --- | --- |
| bank_inflow | 0.068 |
| declared_income | 0.046 |
| term_months | 0.033 |
| loan_amount | 0.025 |
| prior_missed | 0.009 |
| household_size, channel | range includes 0 |

#### [day3#shuffle-creates-impossible] Two incomes move together. What does shuffling one of them do?

*The income pair*

- 98% of real applicants in the holdout declare between 0.72 and 2.36 times their bank inflow.
- After the shuffle, a row may declare 20,000 against an inflow of 4,000. Nobody does.
- The model reads that as overstatement and predicts high risk: importance measures its reaction to fiction.

- **0.84** correlation of log declared income and log bank inflow
- **36%** of rows outside the real declared-to-inflow range after shuffling declared income

> **Recap.** Correlation runs from -1 to 1; near 1, two features rise together.

#### [day3#grouped-permutation] Shuffle both incomes together: does the loss rise more, or less?

*One shuffle for the pair*

| Shuffled | Rise in log loss | Range over 10 repeats |
| --- | --- | --- |
| bank_inflow alone | 0.068 | 0.064 to 0.072 |
| declared_income alone | 0.046 | 0.043 to 0.050 |
| Both, same permutation | 0.034 | 0.030 to 0.037 |

> **For the report.** Give features that travel together one grouped importance. Do not rank them against each other.

#### [day3#what-importance-may-say] Importance is not a causal lever: something you change to change defaults

*Writing it up*

- **Supported.** The package's holdout log loss depends most on the two income features, then on term and loan size.
- **Not supported.** "Bank inflow matters more than declared income", or "raise inflow and defaults fall".

> **The lever test.** An applicant parks 5,000 SAR in their account the month before applying. The package's score falls, because inflow rose. Their ability to repay does not change: the model moved, the risk did not.

#### [day3#check-permutation] What do the two single-income importances tell you?

*Checkpoint*

**Question:** Shuffled alone, bank inflow raises the log loss by 0.068 and declared income by 0.046. Shuffled together, by 0.034. The two correlate at 0.84. Which reading is right?

- A. Bank inflow is the more important of the two
- B. Income accounts for 0.114 of the log loss
- C. Income matters; the single numbers measure reactions to impossible pairs
- D. Together they matter little, so income can be dropped from the next version

#### [day3#lab-3-1] Importance and its spread

Lab 3.1 · 25 min

Write permutation importance on the holdout with ten repeats, report the spread, then permute the two correlated income features together and see the pair matter less than either one shuffled alone.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_1_compute_permutation_importance.ipynb)

- [ ] Write permutation importance for one feature (7 min)
- [ ] All features, ten repeats, with spread (5 min)
- [ ] Plot the importances with their range (4 min)
- [ ] Permute the two incomes together (5 min)
- [ ] Write what the table may and may not say (4 min)
- [ ] ✱ Stretch: Use the Brier score in place of log loss and see whether the order changes

### Session 2: Effect plots

#### [day3#s2] Effect plots

*Session 2*

- Compute a partial dependence curve and individual curves
- Compute accumulated local effects for the same feature
- Show where the two disagree and which one to report

Course map: Day 3 of 4, session 2 of 4

#### [day3#partial-dependence-idea] Partial dependence (PD) sets everyone's value to the same number and averages

*One value for everyone*

```python
# file: Lab 3.2 · step 1
for v in grid:
    d = sample.copy()
    d["declared_income"] = v      # everyone
    pd_curve.append(predict(d).mean())
```

- Answers: what if every applicant had declared **v**, all else unchanged?
- Fine when the feature is independent of the others.
- With bank inflow fixed, a high **v** means overstatement for most applicants.

#### [day3#ale-idea] Accumulated local effects (ALE) move each applicant only a little, inside their own bin

*Small, local moves*

1. **1 · Bin** Cut declared income at the grid values
2. **2 · Nudge** Move only that bin's applicants from its lower to its upper edge
3. **3 · Accumulate** Add the mean changes from left to right, centre at zero

Every prediction is for a nearby, realistic applicant: their bank inflow already matches an income in that bin.

#### [day3#pd-ale-disagree] Declared income, drawn by both methods

*The same feature, twice*

| Declared income (SAR), six of ten grid values | 4,310 | 7,290 | 9,070 | 11,650 | 13,880 | 18,930 |
| --- | --- | --- | --- | --- | --- | --- |
| PD, centred at zero | -0.036 | -0.055 | -0.033 | 0.035 | 0.073 | 0.133 |
| ALE, centred at zero | -0.032 | -0.032 | -0.026 | 0.012 | 0.047 | 0.080 |
| PD rows outside the data | 75% | 29% | 17% | 17% | 27% | 53% |

From 9,070 to 18,930 riyals PD rises by 0.166 and ALE by 0.106, in predicted default probability: 1.6 times as much.

#### [day3#counting-impossible-rows] Count the rows a curve was built from that no real applicant resembles

*Making the disagreement checkable*

- In the 4,000 sampled applicants, declared income is 0.72 to 2.34 times bank inflow (1st to 99th percentile).
- At 18,930 riyals, **53%** of PD rows lie outside that range; at 4,310, **75%**.
- A curve point built mostly from such rows describes the model's behaviour on fiction.

> **A habit for any effect plot.** Report, under the plot, the share of evaluated rows outside the data.

#### [day3#ice-curves] An ICE curve is one applicant's partial dependence; PD is their average

*Behind the average*

**37 of 50** applicants whose predicted risk moves more than 10 points across the grid

- The curves are not parallel: how much a declared income moves risk depends on the applicant's own bank inflow.
- That is an interaction: a single curve misdescribes many applicants.

#### [day3#which-curve-report] One curve goes in the report. Which one, and with what caption?

*What the report shows*

> **ALE, and say what PD would have claimed.** Among realistic applicants, predicted risk changes little with declared income below about 9,000 riyals and rises above it, by 0.11 between 9,070 and 18,930 riyals. PD shows 1.6 times that rise: at the top, 53% of its rows pair a high declared income with a bank inflow no real applicant has.

> **Neither is causal.** ALE does not say what would happen if an applicant earned more.

#### [day3#check-effect-plots] Why does partial dependence overstate the rise?

*Checkpoint*

**Question:** PD for declared income rises 1.6 times as much as ALE between 9,000 and 19,000 riyals. Declared income and bank inflow correlate at 0.84, and overstating income is a risk signal in the model. What explains the gap?

- A. PD pairs high declared incomes with inflows real applicants do not have
- B. ALE uses too few applicants in each bin, so its curve is flattened by noise
- C. The model overreacts to declared income
- D. PD is not centred and ALE is

#### [day3#lab-3-2] Partial dependence against local effects

Lab 3.2 · 25 min

Draw partial dependence and accumulated local effects for declared income, find where they disagree, and trace the disagreement to applicants whose declared income is set far from their bank inflow.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_2_show_where_partial.ipynb)

- [ ] Write partial dependence for declared income (6 min)
- [ ] Accumulated local effects from the helper (4 min)
- [ ] Plot both, centred (5 min)
- [ ] Count the impossible rows partial dependence used (6 min)
- [ ] Say which curve goes in the report (4 min)
- [ ] ✱ Stretch: Draw individual conditional expectation curves for 50 applicants and find the ones that bend

### Session 3: Shapley values

#### [day3#s3] Shapley values

*Session 3*

- Compute exact tree Shapley values and check that they add up
- Read the top reasons for one applicant
- Measure whether the reasons survive five refits

Course map: Day 3 of 4, session 3 of 4

#### [day3#shapley-accounting] Shapley values split one prediction exactly among the features

*Sharing out one prediction*

- Each feature's value is its average contribution over all orders of adding features.
- They **add up**: the base value (the model's average raw score) plus the features' values equals this applicant's raw score.
- For trees they are computed exactly and fast (TreeSHAP).

```python
# file: Lab 3.3 · step 1
v = model.predict(X10, pred_contrib=True)
# columns: one per feature, then the base
raw = model.predict(X10, raw_score=True)
np.allclose(v.sum(axis=1), raw)   # True
```

#### [day3#reasons-to-officers] Officers see the three features that pushed risk up most

*How the lender uses them*

| Applicant | Reasons shown |
| --- | --- |
| M008832 | bank_inflow, prior_loans, channel |
| M004026 | bank_inflow, prior_missed, years_in_business |
| M027921 | declared_income, channel, business_type |
| M046515 | term_months, years_in_business, channel |

> **The question.** Would the same applicant get the same reasons from a model the developers could equally have shipped?

#### [day3#refits-equally-shippable] Train again with the developers' own recipe and see whether the reasons survive

*A test for reasons*

1. **Recipe** From metadata.json: rebalance to 50/50, 300 trees
2. **Five refits** Bootstrap samples of the training rows, seeds 1 to 5
3. **Stability panel** Top reason per applicant per refit

Each refit is a model the developers could have shipped: same data source, same recipe, different random draws.

#### [day3#stability-panel] Ten applicants, five refits: who keeps the same top reason?

*The stability panel*

| Applicant | Refit 1 | Refit 2 | Refit 3 | Refit 4 | Refit 5 |
| --- | --- | --- | --- | --- | --- |
| M008832 | bank_inflow | bank_inflow | bank_inflow | bank_inflow | bank_inflow |
| Seven others | the same top reason in all five refits |  |  |  |  |
| M004026 | bank_inflow | prior_missed | bank_inflow | prior_missed | bank_inflow |
| M008361 | loan_amount | years_in_business | loan_amount | loan_amount | years_in_business |

All three reasons stay the same in all five refits for only 1 of the 10 applicants.

#### [day3#incomes-trade-credit] Why does a reason move between refits?

*One applicant, five refits*

- **3.35** widest range of one income feature's value for one applicant, in log-odds
- **1.70** widest range of the two incomes' sum

- The model needs both incomes; how it splits the credit between them is partly chance.
- "Your bank inflow" and "your declared income" are one reason told two ways: show them as "income".

#### [day3#reason-display-rule] Show a reason only when it survives refits

*From the panel to a rule*

- **Why it matters.** An applicant told a reason that flips with a refit has been given an accident of training, not an explanation.
- **Proposed rule.** Show a reason when it is the top reason in at least four of five refits; group correlated features into one reason; otherwise say the model has no stable main reason.

#### [day3#check-shapley] What does "the values add up" guarantee?

*Checkpoint*

**Question:** For every applicant, the base value plus the Shapley values of the ten features equals the model's raw score exactly. A colleague says this proves the reasons shown to officers are reliable. What do you answer?

- A. Yes: an exact decomposition cannot change
- B. Complete accounting for this model, not survival across a refit
- C. Yes: each value is the feature's causal effect
- D. No: Shapley values stop adding up once two features are strongly correlated

#### [day3#lab-3-3] Ten applicants, five refits

Lab 3.3 · 25 min

Explain ten applicants with LightGBM's exact tree Shapley values, check they add up to the prediction, then refit the model five times on bootstrap samples and build a stability panel of each applicant's top reason.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_3_explain_ten_applicants.ipynb)

- [ ] Shapley values for ten applicants (5 min)
- [ ] Check that they add up (4 min)
- [ ] Refit five times with the developers' recipe (6 min)
- [ ] The stability panel: top reason per refit (6 min)
- [ ] Mark the explanations you would not show (4 min)
- [ ] ✱ Stretch: Measure the spread of the declared-income and bank-inflow values across the refits

### Session 4: When explanations mislead

#### [day3#s4] When explanations mislead

*Session 4*

- Show how a correlated proxy moves attributions
- Tell a proxy from a cause with the data you have
- Write a caution that a validator can attach to the explanations

Course map: Day 3 of 4, session 4 of 4

#### [day3#wallet-proposal] The developers propose one more feature for version 2.2

*A change request*

- **Wallet months:** how long the applicant has used a mobile wallet.
- Holdout AUC: 0.757 without, 0.761 with.
- Age, a protected attribute (a decision should not turn on it), stays excluded from the model.

- **The validator's question.** What does the new feature carry, and who will be told it is their reason?

#### [day3#what-a-proxy-is] A proxy is a permitted feature that carries an excluded one

*A permitted feature*

- Wallet months correlates with age band at **-0.44**: median 43 months for 18 to 24, 12 for 55 and over.
- Age is related to default in these data, so the model learns to use what wallet months carries of it.
- "Uses no age" stays true as written and becomes misleading in effect.

> **What goes wrong.** Checking only the feature list. Claim 3 of the card passed Lab 1.1 on exactly that check.

#### [day3#who-gets-wallet-reason] Who is told "short wallet history"?

*One reason, five age bands*

Holdout applicants for whom wallet months is among the three reasons

| Item | Value |
| --- | --- |
| 18-24 | 20.6% |
| 25-34 | 21.3% |
| 35-44 | 25.1% |
| 45-54 | 30.7% |
| 55+ | 46.5% |

For the 55+ band its mean value pushes risk up (+0.073 log-odds).

#### [day3#proxy-narrows-gap] What does the new feature do to the age calibration gap?

*The calibration side*

| Age band | Gap without wallet months | Gap with it |
| --- | --- | --- |
| 18-24 | 4.9 points | 4.7 points |
| 55+ | 1.2 points | 0.8 points |

Observed minus predicted default rate after Platt scaling, holdout rows.

The gaps narrow a little: a proxy brings age information back.

#### [day3#writing-the-caution] A caution names what the feature carries, who receives it and what to do

*The documented misleading result*

> Wallet months correlates with age (r = -0.44) and is a top-three reason for 47% of applicants over 55 against 21% of those aged 18 to 24. Shown to officers or applicants, "short wallet history" would in effect tell older applicants that their age counts against them, in a model that excludes age.

> **Recommendation.** Do not add the feature for an AUC gain of 0.004; if it is added, do not show it as a reason, and audit by age band.

#### [day3#check-proxy] Is wallet months a proxy for age?

*Checkpoint*

**Question:** Wallet months correlates with age band at -0.44, is a top reason for 47% of applicants over 55 against 21% under 25, and narrows the age gap. What can you conclude?

- A. Wallet history causes default, so the feature is legitimate to use
- B. The correlation is too weak to matter
- C. Age is not in the model, so there is no age effect
- D. It carries age information and would deliver age-linked reasons

#### [day3#lab-3-4] A proxy takes the credit

Lab 3.4 · 25 min

Refit the model with mobile-wallet months added, show that the new feature becomes a top reason far more often for older applicants, check its link with age, and write the caution for the validation report.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_4_show_how_correlated.ipynb)

- [ ] Refit with wallet months added (5 min)
- [ ] Shapley values with and without it (5 min)
- [ ] How often it is a top reason, by age band (6 min)
- [ ] Its link with age (4 min)
- [ ] Write the caution (5 min)
- [ ] ✱ Stretch: Remove the proxy and check whether the age-band calibration gap of Lab 1.4 changed

#### [day3#wrap-up] What today showed about the package's explanations

*Day 3 · three things to keep*

- **Correlated features.** Group them: one importance, one reason. Single numbers measure reactions to impossible rows.
- **Stability.** Top reasons survive five refits for 8 of 10 applicants; full sets of three for 1.
- **Proxies.** An excluded attribute comes back through a permitted feature, and so do its reasons.

#### [day3#next] Day 4: validate and decide

*Tomorrow*

- Every finding by subgroup in one table, tagged with a bias type from the national guide.
- A later batch where performance fell, with a cause to find.
- A checklist, a decision, and the choice of your capstone package.

## Day 4: Validate and decide

Turn the evidence into rated findings by subgroup, diagnose a decline, score the package against the validator's checklist and decide

#### [day4#title] Validate and decide

*SDAIA Academy · Uncertainty, Interpretability and Model Validation*

Day 4: Turn the evidence into rated findings by subgroup, diagnose a decline, score the package against the validator's checklist and decide

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-305

#### [day4#agenda] Validate and decide

*Today*

- **Session 1 · Subgroup validation**: Calibration, coverage and error by subgroup are validation evidence, and each gap gets a cause and a bias type from the national guide
- **Session 2 · Diagnosing degradation**: A decline is diagnosed from slices, coverage and explanations together, and the cause decides the action
- **Session 3 · The validator's checklist**: A reporting checklist turns "is it documented?" into items with evidence, and the missing evidence is a finding with its own request
- **Session 4 · The fit-for-use decision**: A validation ends in a decision: fit, fit with conditions, or not fit, with conditions of use, human review and monitoring

#### [day4#review-day3] Which explanation statement can go in the report?

*Review of Day 3*

**Question:** Over five refits, 8 of 10 applicants keep their top reason and 1 of 10 keeps all three. Bank inflow and declared income correlate at 0.84. Which sentence is supported?

- A. Show officers one grouped income reason, and only reasons that survive refits
- B. The three reasons are exact, so they can be shown as they are
- C. Bank inflow is a stronger reason than declared income
- D. The model must be retrained until all three reasons are stable across refits

### Session 1: Subgroup validation

#### [day4#s1] Subgroup validation

*Session 1*

- Tabulate calibration, coverage and error by subgroup in one table
- Put an interval on every gap before flagging it
- Tag each gap with a bias type from the SDAIA AI Bias Reference Guide

Course map: Day 4 of 4, session 1 of 4

#### [day4#one-audit-table] One table, every group the lender answers for, every measure with its uncertainty

*Subgroup validation*

| Groups | Measures per group |
| --- | --- |
| region, age band, gender, channel | n, mean predicted, observed rate with a 95% interval, Brier, AUC |
| the same groups, defaulters only | loss interval coverage and the number of defaults behind it |
| loan size band | loss coverage, because the chief credit officer provisions by loan size |

> **The validator's model.** The package with the Platt repair from Day 1 and one conformal threshold of 8,134 SAR from Day 2.

#### [day4#region-table] Day 1's regions again, now with ranking and loss coverage

*The first block of the table*

| Region | n | Predicted | Observed (95% interval) | AUC | Loss coverage |
| --- | --- | --- | --- | --- | --- |
| Central | 3,448 | 8.9% | 9.8% (8.9 to 10.9) | 0.775 | 90.0% |
| Eastern | 1,951 | 9.2% | 9.0% (7.8 to 10.4) | 0.766 | 93.2% |
| Northern | 508 | 8.7% | 15.4% (12.5 to 18.8) | 0.720 | 87.2% |
| Southern | 1,386 | 9.2% | 9.7% (8.2 to 11.3) | 0.751 | 93.3% |
| Western | 2,707 | 8.9% | 9.8% (8.8 to 11.0) | 0.740 | 91.0% |

#### [day4#flag-rules] Flag a gap only when its interval supports it

*From numbers to flags*

- **Calibration.** Flag when the mean prediction lies outside the observed rate's 95% interval, on at least 50 defaults.
- **Coverage.** Flag when loss coverage is below 85% on at least 50 defaults.

| Flagged | Value |
| --- | --- |
| Northern, calibration | +6.7 points |
| Age 18 to 24, calibration | +4.8 points |
| Men; branch channel, calibration | +1.6; +1.0 points |
| Age 55+, coverage | 83.1% on 83 defaults |
| Loans above 25,000 SAR, coverage | 76.7% on 382 defaults |

#### [day4#bias-guide-tags] A tag names how the gap arose, which points to the remedy

*SDAIA AI Bias Reference Guide*

| Gap | Mechanism in the package | Tag | Guide |
| --- | --- | --- | --- |
| Northern | 5% of rows, pooled with larger regions, fitted worst | Aggregation Bias | p. 12 |
| Age 18 to 24 | age excluded, its differences not accounted for | Age Bias | p. 11 |
| Large loans | 91% marginal coverage overstates how well they are covered | Evaluation Bias | p. 42 |

> **A tag is not a verdict.** It names a mechanism from the guide. Whether a gap is unfair is the committee's judgement, made with the evidence.

#### [day4#rating-rule] Rate by what the gap does to people and how firmly it is supported

*Rating*

1. **High** Affects approval or price, interval supports it, 2 points or more
2. **Medium** Affects provisioning, or supported but small
3. **Low** Neither

Two high findings from this table: the Northern region and applicants aged 18 to 24.

#### [day4#small-cells] Crossing groups multiplies the cells and divides the evidence

*Two groups at once*

- Young Northern applicants default at 39% in the sample, on 18 defaults.
- The interval runs from 26% to 54%; the 12.7% predicted lies outside it. Under 50 defaults, monitor the cell, do not rate it.
- Report crossed cells with their counts and intervals, or not at all.

- **6 to 30** defaults per age band within the Northern region
- **9 to 27** points: width of the observed rate's interval per cell

#### [day4#check-subgroup] How do you report the gap for men?

*Checkpoint*

**Question:** After recalibration, men default at 10.5% against 8.9% predicted, interval 9.6 to 11.4; women at 9.5% against 9.1%. Under the course rules, what goes in the report?

- A. Nothing: the gap is within noise
- B. A high finding of gender bias, since gender is a protected attribute
- C. Evidence that the model discriminates against men
- D. A medium finding: supported, 1.6 points, monitored by gender

#### [day4#lab-4-1] Gaps by group, tagged

Lab 4.1 · 25 min

Build one audit table of calibration, loss-interval coverage and error by region, age band, gender and channel, flag the gaps an interval supports, and tag each with a bias type from the national guide and a reason.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_1_tabulate_calibration_coverage.ipynb)

- [ ] The audit table for one column (7 min)
- [ ] All four columns (4 min)
- [ ] Flag the gaps an interval supports (5 min)
- [ ] Tag each gap with a bias type (6 min)
- [ ] Rate each finding (3 min)
- [ ] ✱ Stretch: Compute the same table for the age band within the Northern region and say what the counts allow

### Session 2: Diagnosing degradation

#### [day4#s2] Diagnosing degradation

*Session 2*

- Find the slice and the month where performance fell
- Check feature distributions, coverage and explanations in that slice
- Replay the same applications through the training and serving paths and read the pattern of differences
- Write a memo that names one cause and one action

Course map: Day 4 of 4, session 2 of 4

#### [day4#model-got-worse] The chief credit officer reports that the package "got worse" in 2025

*Six months in production*

- **0.755 → 0.677** AUC, holdout 2023-24 to the 2025 batch
- **17.6% vs 9.2%** mean predicted against observed default, 2025

- **The tempting memo.** "The model has degraded and must be retrained on recent data."

#### [day4#where-and-since-when] Where did it fail, and since when?

*Slice before you explain*

| Month | App predicted | App observed | App AUC | Branch AUC |
| --- | --- | --- | --- | --- |
| 2025-01 | 9.9% | 10.1% | 0.728 | 0.740 |
| 2025-02 | 9.8% | 9.9% | 0.723 | 0.770 |
| 2025-03 | 46.6% | 11.0% | 0.680 | 0.766 |
| 2025-04 to 06 | 46% | 9 to 11% | 0.53 to 0.68 | 0.69 to 0.77 |

One channel, from one month: a change in a process, not in the world.

#### [day4#psi-inputs] Which input has moved?

*Check the inputs of the failing slice*

The population stability index (PSI) compares two distributions: below 0.1 little change, above 0.25 large.

| Item | Value |
| --- | --- |
| bank_inflow | 8.28 |
| declared_income | 0.037 |
| loan_amount | 0.016 |
| five others | below 0.011 |

- Median app bank inflow: 8,065 SAR in January, **8.14** in March.

#### [day4#coverage-and-reasons] The explanations changed before anyone read the outcomes

*Two more monitors*

| Slice | Bank inflow is the top reason | Loss coverage |
| --- | --- | --- |
| 2025, app from March | 98.4% | 94.8% |
| Holdout, app | 21.6% | 92.4% |
| 2025, branch | 15.9% | 88.1% |

> **Use it.** Reasons exist on the day of scoring, outcomes twelve months later: a sudden change in reasons is an early alarm.

#### [day4#rule-out-decoy] Incomes also rose in 2025. Could that be the cause?

*A second suspect*

- Median declared income rose 9.3% in the app.
- In the branches it rose 8.7%, and their 2025 AUC is 0.747, as before: same rise, no harm.

- **Which type in the guide?** Not Model Drift (p. 66), a model's decline as its world changes, or Concept Drift (p. 28), a new link between inputs and outcome. This is Measurement Bias (p. 63): values recorded too low.

#### [day4#cause-memo] The memo: one cause, three numbers, one action, one thing not to do

*One page to the chief credit officer*

| **Cause** | From March 2025 the app channel's bank inflow arrives about a thousand times too small: a unit change in the data feed. |
| --- | --- |
| **Evidence** | App from March: 46% predicted against 10% observed; PSI of bank inflow 8.3; bank inflow the top reason for 98% of the slice. |
| **Action** | Fix the feed to riyals, rescore March to June, add an input range check before scoring. |
| **Not** | Do not retrain on the 2025 batch. |

#### [day4#replay-same-records] PSI compares different applicants; a replay compares the same applicant twice

*Training and serving features*

- **Training path.** The job that built the training table, run again on the source records.
- **Serving path.** The values the scoring service received and logged on the day.

- **Population drift:** different applicants, different values; the two paths agree.
- **Training-serving skew:** the same applicant gets different values from the two paths.
- **Replay:** rebuild scored applications through the training path and compare each column, with a tolerance fixed before looking.

#### [day4#replay-diff-table] Before go-live, 200 applications go through both paths

*Parallel example · a new branch tablet form*

| Input | Differ | Over tolerance | Serving ÷ training |
| --- | --- | --- | --- |
| Six inputs | 0 | 0 | 1.000 |
| Declared income | 183 | 0 | 1.000 |
| Loan amount | 200 | 200 | 1.020 |

> **Monitoring would miss it.** PSI of the served loan amount is 0.046, against 0.036 for the training values of the same rows. Yet 25 of 200 predictions rise by more than a point.

#### [day4#read-a-replay] The pattern of differences says which path to fix

*Reading a replay*

| Pattern | Likely cause | Action |
| --- | --- | --- |
| Every row, one constant ratio | A unit or a definition in one path | Fix that path, rescore |
| Some rows, one category or source | A code list, a join, a lookup | Fix the mapping, rescore those rows |
| Within tolerance only | Different precision | Nothing |
| No row differs, the distribution moved | The population changed | Review the model, not the feed |

> **Fix the serving path.** The training definition is the one the model learned.

#### [day4#check-degradation] What would have caught the fault in its first week?

*Checkpoint*

**Question:** The feed broke on 1 March 2025. Outcomes of March applications mature in March 2026. Which monitor raises the alarm in March 2025?

- A. Input range checks and top-reason shares, on the day of scoring
- B. Monthly AUC on scored applications, against the holdout AUC of 0.755
- C. Loss interval coverage on defaulted loans
- D. Retraining every quarter on recent applications

#### [day4#lab-4-2] The cause of the decline

Lab 4.2 · 25 min

Score the 2025 batch, find that the decline sits in the app channel from March, trace it to bank inflow arriving a thousand times too small, reject the income rise as a decoy, and write a memo with the cause and the action.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_2_find_seeded_cause.ipynb)

- [ ] Score the batch by month and channel (6 min)
- [ ] Feature stability in the failing slice (5 min)
- [ ] Coverage and explanations in that slice (5 min)
- [ ] Rule out the decoy (4 min)
- [ ] Write the memo (5 min)
- [ ] ✱ Stretch: Write the input check that would have stopped the batch on the first day, then replay 60 app applications through both feature paths

### Session 3: The validator's checklist

#### [day4#s3] The validator's checklist

*Session 3*

- Score a package against a reporting checklist item by item, with the file that shows each
- Treat missing evidence as a finding, distinct from evidence of a problem
- Write the request for what the developers must supply before a decision

Course map: Day 4 of 4, session 3 of 4

#### [day4#why-a-checklist] A checklist turns "is it documented?" into twelve answerable items

*Checklists*

- Each item is **present**, **partial** or **missing**, with the file and field that decide it.
- Two validators reach the same score; the developers know what to send.
- The course list adapts REFORMS (reporting standards for science that uses machine learning) to a credit model.

- **Three parts.** Conceptual soundness (S1 to S5), outcomes (O1 to O5), monitoring (M1, M2): Day 1's three questions.

#### [day4#checklist-items] Twelve items, each with the evidence that would satisfy it

*The course checklist*

| Soundness | Outcomes | Monitoring |
| --- | --- | --- |
| S1 intended and excluded uses | O1 AUC on unseen rows | M1 what is watched, thresholds, cadence, trigger, owner |
| S2 target and its window | O2 calibration, proper score | M2 conditions of use, human review |
| S3 training data, sampling | O3 intervals or sets, coverage |  |
| S4 features, when known, exclusions | O4 results by subgroup |  |
| S5 recipe, seeds, versions | O5 explanation and its stability |  |

#### [day4#partial-is-wrong] How do you score these two items?

*Present, partial or missing?*

- **O1 · AUC on unseen rows.** evidence.json holds an AUC of 0.864, the one you checked in Lab 1.1. **Partial.** It was measured on rows the shipped model trained on.
- **O2 · calibration.** You computed calibration this week, in Labs 1.2 to 1.4. **Missing.** The package has none. The report says who supplied the evidence.

> A number in the evidence file is not full evidence if it answers a different question.

#### [day4#package-scored] How many of the twelve items does the package satisfy?

*The package against the list*

| Part | Present | Partial | Missing |
| --- | --- | --- | --- |
| Soundness | 2 | 3 | 0 |
| Outcomes | 0 | 2 | 3 |
| Monitoring | 0 | 0 | 2 |

Partial: the package answers part of the item, or answers it in a way you showed to be wrong.

#### [day4#request-to-developers] The request names each item and what would satisfy it

*What to send back*

| S4 | The reason for each exclusion and when each feature is known |
| --- | --- |
| S5 | Library versions, so the model can be refitted exactly |
| O1 | The shipped model's AUC on rows it never saw |
| M1 | What is monitored, thresholds, a retraining cadence, a change trigger and an owner |
| M2 | Conditions of use and how officers review declined applicants |

#### [day4#personal-data-in-package] Validation evidence about people is personal data too

*Before you send it*

- Subgroup tables use gender, age band and region of real applicants: the data protection officer signs off the report's annexes.
- Report groups and rates, not rows; the stability panel uses application identifiers, never names.
- The Personal Data Protection Law applies to the validator's copy as to the developers'.

#### [day4#check-checklist] How do you score O5 for the package?

*Checkpoint*

**Question:** metadata.json says officers see the three largest Shapley values. evidence.json says stability_checked: false. You tested stability yourself on Day 3. What is O5?

- A. Present, because the stability panel from Day 3 now exists
- B. Missing, because nothing about explanations is there
- C. Partial: the method is stated, its stability is not checked by the developers
- D. Not applicable, because the reasons were unstable

#### [day4#lab-4-3] The package against a checklist

Lab 4.3 · 25 min

Score the package against a 12-item course checklist drawn from REFORMS, mark each item present, partial or missing with the file that shows it, and turn the gaps into a request to the developers.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_3_score_model_package.ipynb)

- [ ] Read the checklist (4 min)
- [ ] Score each item with its evidence (9 min)
- [ ] Count by part: soundness, outcomes, monitoring (4 min)
- [ ] Write the request for missing evidence (5 min)
- [ ] Which gap blocks a decision (3 min)
- [ ] ✱ Stretch: Score one of the two capstone packages with the same checklist

### Session 4: The fit-for-use decision

#### [day4#s4] The fit-for-use decision

*Session 4*

- Rate findings by severity and link each to evidence
- Draft a decision with conditions of use and human review
- Choose the capstone package and plan its validation

Course map: Day 4 of 4, session 4 of 4

#### [day4#three-decisions] The committee needs one of three answers, and the conditions that go with it

*The fit-for-use decision*

- **Fit.** Use as documented. Rare for a first submission.
- **Fit with conditions.** Use only while named conditions hold, each with an owner.
- **Not fit.** Do not use. Say what would change the answer.

#### [day4#week-findings] Eleven findings from the week. Which are high?

*The week on one page*

| High | Finding |
| --- | --- |
| F2 | Probabilities about four times too high; Platt on calib rows repairs them |
| F3, F4 | Northern region and ages 18 to 24 under-predicted after repair |
| F8 | Reasons shown to officers unstable over refits |
| F10 | App channel bank inflow in the wrong unit from March 2025 |
| F11 | No monitoring, owner, conditions of use or human review |

#### [day4#conditions-with-owners] Every condition says what must hold, who owns it and which findings it answers

*From findings to conditions*

| Condition | Owner | Answers |
| --- | --- | --- |
| C1 Use probabilities only after the Platt map | Credit analytics | F2 |
| C2 No app scoring until the feed is fixed; rescore; range check | Data engineering | F10 |
| C3 Northern and 18 to 24 go to an officer | Branch officers | F3, F4 |
| C4 One grouped income reason; only stable reasons | Credit analytics | F8, F9 |
| C5 Monthly monitoring; two breaches or any product change return it to validation | Model risk | F11, F5, F7 |

#### [day4#human-review-real] C3 sends two groups to an officer. Who else should see one?

*Human review*

- **First draft.** "Borderline cases are reviewed by a human."
- **A rule.** Every application from the Northern region, aged 18 to 24, or with all three grades in its 90% set.

> **Automation Bias** (guide p. 19): officers who see only a score defer to it. They need the grade set, stable reasons, authority to decide differently, and their overrides monitored.

#### [day4#when-not-fit] When is the honest answer "not fit"?

*The hardest call*

- The model ranks well (AUC 0.755) and its probabilities are repaired: the harms found have conditions that remove them while causes are fixed.
- If no one will own C2 or C5, the honest decision is **not fit**.
- A condition without an owner is a wish; a review rule without a list of applicants is a slogan.

#### [day4#capstone-packages] Two packages wait for the capstone. Do their claims hold?

*Your own validation*

|  | Claimed AUC | Holdout AUC | Mean raw prediction | Default rate |
| --- | --- | --- | --- | --- |
| Top-up package · loans for repeat borrowers | 0.902 | 0.711 | 0.412 | 0.089 |
| Farm package · seasonal farm loans | 0.892 | 0.700 | 0.425 | 0.128 |

Each has applications, a later batch, three models, a card, metadata and evidence. Choose one, or a package agreed with your peer, and plan its first three checks.

#### [day4#check-decision] Which condition is written well enough to enforce?

*Checkpoint*

**Question:** Four drafts for the approval committee. Which one could an auditor check next year?

- A. Borderline applications receive careful human review by experienced officers in every branch
- B. Model risk checks calibration by region and age monthly; two breaches mean revalidation
- C. The model will be monitored for fairness
- D. The developers retrain the model when its performance looks weak

#### [day4#lab-4-4] The decision and the capstone choice

Lab 4.4 · 25 min

Collect the week's findings, rate them, draft the decision on the package with conditions of use, human review and monitoring, test that every high finding has a condition, and choose the package for the capstone.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_4_draft_decision_conditions.ipynb)

- [ ] Collect and rate the findings (6 min)
- [ ] Draft the decision and its conditions (8 min)
- [ ] Check every high finding has a condition (4 min)
- [ ] Compare the capstone packages (4 min)
- [ ] Choose one and plan it (3 min)
- [ ] ✱ Stretch: Write the two sentences you would say to the approval committee if it asked to approve without conditions

#### [day4#wrap-up] What a validation report gives the committee

*Day 4 · three things to keep*

- **Supported gaps.** By group, with intervals, tagged with the guide and rated by a rule stated before looking.
- **Causes, not symptoms.** Slice, inputs, reasons, then a replay: a broken feed is not a degraded model.
- **Owned conditions.** A decision the committee can enforce, with monitoring and real human review.

#### [day4#next] Capstone: validate a package and defend the decision

*Next*

Bring the package you chose, your plan's first three checks, and the week's notebooks. Unfinished labs can be finished at home from their reference state.

## Capstone: Capstone: an independent validation

Eight-minute panel defence of a validation report, then four minutes of questions in which the panel picks one finding to rerun

#### [capstone#title] Capstone: an independent validation

*SDAIA Academy · Uncertainty, Interpretability and Model Validation*

Capstone: Eight-minute panel defence of a validation report, then four minutes of questions in which the panel picks one finding to rerun

Data Science Track · 4 teaching days + capstone day · 8 min talk and demo · 4 min Q&A · DS-305

#### [capstone#agenda] How the day runs

*Capstone*

- **The brief and the rubric**: what the committee expects, then a clean-clone check
- **Validation work**: the morning: finish the report on your package
- **Defences**: eight minutes each, four minutes of questions
- **Review and closing**: what the room found, what comes next

#### [capstone#the-brief] Validate one package independently and defend a fit-for-use decision

*The brief*

- **Package.** The top-up package or the farm package from `labs/capstone/`, or a peer's model with its card, data and a later batch.
- **The week, repeated.** Recompute the claims, calibration, intervals and sets, explanation stability, the subgroup table, the later batch, the checklist.
- **The decision.** Fit, fit with conditions or not fit, with owned conditions and named human review.

- **Submission.** A link to a public GitHub repository holding the validation notebooks, the run logs, and a README that reports calibration, coverage, explanation stability, subgroup findings and the decision.

#### [capstone#report-sections] Seven sections, each with the number that supports it

*The README*

| Section | Evidence | From |
| --- | --- | --- |
| 1 · Claims | Each claim of the card: supported, unsupported or untestable | Lab 1.1 |
| 2 · Calibration | Brier and log loss before and after, reliability bins, a scorecard benchmark | Labs 1.2 to 1.4 |
| 3 · Coverage | Target against achieved, by group and by period, widths and set sizes | Day 2 |
| 4 · Explanations | Grouped importance, ALE, stability panel, one misleading result | Day 3 |
| 5 · Subgroups | The flagged, tagged and rated table | Lab 4.1 |
| 6 · Later batch | The memo: cause, evidence, action; a costed cadence and trigger | Labs 2.4, 4.2 |
| 7 · Checklist and decision | Twelve items scored; decision with owned conditions | Labs 4.3, 4.4 |

#### [capstone#rubric] Five criteria, 100 points

*How the validation is scored*

| Item | Value |
| --- | --- |
| Calibration and coverage | 25% |
| Explanations | 20% |
| Subgroup and decay findings | 25% |
| Decision | 20% |
| Reproducibility | 10% |

> **Full marks.** Every finding has a number, an interval where one applies, and the file that produced it.

> **How the course is assessed.** This rubric is 75% of the mark and the panel defence 25%. To pass: 70% overall and at least 60% on the rubric.

#### [capstone#format] Eight minutes before the committee, then four minutes of questions

*The defence*

- **2 min · the package.** What it claims, and which claims failed on your numbers.
- **4 min · the findings.** The high findings, each with its evidence; the later batch's cause.
- **2 min · the decision.** The decision, the conditions and their owners.

> **The panel plays the committee.** In the questions it picks one finding and you rerun the cell that produced it.

#### [capstone#running-order] Who defends when

*Running order*

| # | Participant | Package and repository |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Ten minutes: clone it clean, run one notebook

*Before the first defence*

Clone your public repository into a new folder and run one notebook from its README. If that fails, the panel's will too.

#### [capstone#now-presenting] Defence

*Now defending*

##### Questions

#### [capstone#review] What the validations showed

*After the defences*

- **Found by most.** Which planted problem did nearly everyone find, and with what evidence?
- **Missed by most.** Which one was quieter, and which check would have caught it?
- **Best condition.** Whose condition would you send to a real committee unchanged?

#### [capstone#what-next] Keep going

*After the course*

- **Follow-up task.** A one-page checklist review of a model from your workplace, or a published one, against the twelve items of Lab 4.3.
- **Keep the repository.** It shows how you reach a decision from evidence.
- **Next courses:** DS-309 takes the subgroup findings to their remedies; DS-404 takes coverage to a population that shifts.

#### [capstone#thanks] Thank you

*SDAIA Academy*

Uncertainty, Interpretability and Model Validation
