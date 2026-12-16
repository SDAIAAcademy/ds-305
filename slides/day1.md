---
course: "Uncertainty, Interpretability and Model Validation"
code: "DS-305"
version: "2027.3.1"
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

- **Day 1 · Probabilities.** Read the claims, score and repair the probabilities, benchmark a scorecard, check every group.
- **Day 2 · Intervals.** Conformal intervals and sets by group, and how long the evidence holds.
- **Day 3 · Explanations.** Importance, effect plots, Shapley values, and where they mislead.
- **Day 4 · Decide.** Subgroup findings, a decline diagnosed, a checklist, a decision.

> **Day 5 · Capstone.** An independent validation of another package, in a public repository, defended before a panel.

#### [day1#evidence-not-opinion] A validator's job is evidence, and every number is rerun

*How this course works*

- **Rows nobody trained on.** Every claim is checked on rows the developers never saw: the calib and holdout splits.
- **Guarantees with assumptions.** Calibration, coverage and explanations each hold under conditions. The report names them.
- **A decision at the end.** Fit, fit with conditions, or not fit. Evidence without a decision is not a validation.

> **AI policy.** AI off for the entry and exit checks and for your first reading of a diagram or a coverage table. In labs an AI tutor may explain, not write code or findings. In the capstone anything goes, defended live.

#### [day1#lender-and-package] A lender hands you its credit model package to validate

*One case study all week*

A fictional community microfinance lender (the case organisation). Its credit analytics team built **the credit model package**; you are the independent model risk team.

- **Three models.** Probability of default, a grade (on time, late, default) and the loss in riyals if a loan defaults.
- **Your data.** 50,000 applications from 2023 and 2024: 30,000 the developers trained on, 10,000 calib and 10,000 holdout rows that are yours.
- **A later batch.** 10,000 applications from early 2025, with their outcomes. Something in it changed.

#### [day1#setup-and-reference-state] Open the notebooks in Colab, or run them locally with uv

*Lab environment*

1. **Colab:** open a notebook from the course page. Its first cell clones the repository and installs one package.
2. **Locally:** the commands on the right, then `00_setup_check.ipynb` once.
3. Every lab starts from a **supplied reference state**: the package, the data and the course functions in `lending.py`. No lab needs your earlier run.

```bash
# file: terminal (local option)
git clone https://github.com/SDAIAAcademy/ds-305
cd ds-305/labs
uv sync
uv run jupyter lab
```

#### [day1#agenda] Can the probabilities be trusted

*Today*

- **Session 1 · What a validator needs**: Validation is evidence on conceptual soundness, outcomes and monitoring, and each claim in a model card is supported, unsupported or untestable
- **Session 2 · Proper scores and recalibration maps**: Proper scores against the base rate show what AUC hides; a map fitted on held-out rows repairs the level, not the ranking
- **Session 3 · Scorecards when reasons must be given**: Where reasons are owed to applicants, a scorecard that matches the boosted model within noise is the defensible choice
- **Session 4 · Calibration by subgroup**: Calibrated on average can hide a group the model never saw; each group's gap needs its interval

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
- **Outcome analysis.** Does it perform on rows it never saw: discrimination, calibration, intervals, every group?
- **Monitoring.** Will anyone notice when it stops working: which metric, which threshold, who acts?

> **This week.** Day 1 and 2 are outcome analysis; Day 3 tests soundness of the explanations; Day 4 adds monitoring and the decision.

#### [day1#independent-means-other-rows] Independent means other people, other rows and other questions

*Who validates*

|  | The developers | The validator |
| --- | --- | --- |
| Question | Does my model work? | Where does it stop working, and for whom? |
| Rows | Their training and test split | Rows they never touched: calib and holdout |
| Output | A model and a card | Rated findings, conditions of use, a decision |
| At the lender | The credit analytics team | Your model risk team, reporting to the head of model risk |

> **What goes wrong.** A validator who retrains the model has become a second developer; repairs belong to the developers.

#### [day1#claims-evidence-verdicts] Every claim gets one of three verdicts

*Reading a model card*

- **Supported.** The package's evidence, or your recomputation, backs the claim as written.
- **Unsupported.** The evidence is missing, or it contradicts the claim. Missing counts.
- **Untestable.** No data you have, or could have today, can test it as written. Rewrite it as a test.

> **The habit.** "Supported" needs evidence. Silence is not support.

#### [day1#package-six-claims] The package's card makes six claims

*The package you received*

1. It discriminates well: **AUC 0.864** on a held-out sample of 4,000 applications.
2. Its probabilities are well calibrated and can be read as default rates.
3. It uses no gender, age or location information.
4. Performance is consistent across all customer groups.
5. It will remain accurate for the next three years.
6. The reasons shown to officers are the causes of an applicant's risk.

> **Also in the package.** `metadata.json` (what they did) and `evidence.json` (what they measured). Read all three first.

#### [day1#headline-auc-rows] The claimed AUC came from rows the shipped model had seen

*One recomputation*

| Item | Value |
| --- | --- |
| Claimed in the card | 0.864 |
| On the training rows | 0.858 |
| On the holdout | 0.755 |

- The developers held out 4,000 rows, measured, then **retrained on all rows** and shipped that model.
- The shipped model has seen the 4,000 rows: its 0.864 is an in-sample number.
- On 10,000 rows it never saw: 0.755.

#### [day1#guarantees-assumptions] Every guarantee this week holds under a condition you must state

*Guarantees and assumptions*

| Evidence | It guarantees | If this holds |
| --- | --- | --- |
| A holdout score | Performance on similar new applicants | New applicants look like the holdout |
| Recalibration | Average calibration | The calib rows look like the applicants |
| Conformal intervals | 90% coverage on average | Rows are exchangeable |
| An explanation | What the model does | Not what causes default |

> **What goes wrong.** Quoting the guarantee and dropping the condition, where the next failure comes from.

#### [day1#credit-data-personal] Validation data is applicants' personal data, even in a model risk team

*Responsible use*

- Income, loans and missed payments of named people fall under the **Personal Data Protection Law**.
- A validator needs outcomes and predictions, not names: ask for the minimum, and ask the data protection officer.
- Subgroup columns (age band, gender, region) are needed to audit the model and must not leak into it.

- **In this course.** Every applicant is synthetic; no real borrower data enters a repository.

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
- Read reliability bins and the Brier decomposition, and trace the miscalibration to a 50/50 training sample
- Choose between a Platt and an isotonic map and state what no map can repair

Course map: Day 1 of 4, session 2 of 4

#### [day1#proper-scores] A proper score rewards the forecaster for saying what they believe

*From AE-201's calibration plot to a validator's score*

```python
# file: Lab 1.2 · step 1
def brier(y, p):
    return np.mean((p - y) ** 2)

def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p)
                    + (1 - y) * np.log(1 - p))
```

- Both are **proper**: the expected score is best when the forecast equals the true probability.
- Accuracy at 0.5 is not: 0.51 and 0.99 score the same.
- Log loss punishes a confident miss hard; Brier is bounded.

#### [day1#beaten-by-base-rate] As a probability, the package loses to the base rate

*A forecast that knows nothing*

| Forecast on the holdout | Brier | Log loss | AUC |
| --- | --- | --- | --- |
| The package, as shipped | 0.199 | 0.586 | 0.755 |
| Everyone gets the calib default rate | 0.090 | 0.324 | 0.500 |

> **What goes wrong.** Reporting AUC alone. The model that ranks better is the worse probability by both proper scores.

#### [day1#reliability-diagram-bins] Reliability bins put predicted against observed, bin by bin

*Seeing calibration*

| Bin (1,000 each) | Predicted | Observed |
| --- | --- | --- |
| Lowest | 0.076 | 0.020 |
| Fourth | 0.262 | 0.042 |
| Seventh | 0.484 | 0.108 |
| Highest | 0.854 | 0.314 |

- **Equal-count** bins: every observed rate rests on 1,000 applicants.
- Every bin of the package lies far below the diagonal.
- Expected calibration error: **0.30**. A summary, not a proper score.

#### [day1#brier-decomposition] Brier = reliability minus resolution plus uncertainty

*What the Brier score is made of*

| Item | Value |
| --- | --- |
| Reliability (miscalibration) | 0.117 |
| Uncertainty (the base rate) | 0.089 |
| Resolution (separation) | 0.008 |

> **Read it.** The package loses more to miscalibration than it gains from separating applicants. A map can remove most of the first term; no model changes the second.

#### [day1#rebalancing-inflates] Trained on a 50/50 sample, applied where one in ten defaults

*Why every bin is so high*

1. **1 · Rebalance** Non-defaults dropped until half the rows default
2. **2 · Train** The model learns odds for a world with 50% defaults
3. **3 · Apply** About 10% default: every probability is inflated

> **A quick check.** Rescaling the odds to the true base rate takes Brier from 0.199 to 0.082; the report still uses a map fitted on set-aside rows.

#### [day1#platt-and-isotonic] Platt and isotonic maps, fitted on the calib rows, judged on the holdout

*Recalibration as a choice*

| Holdout | Brier | Log loss | ECE | AUC |
| --- | --- | --- | --- | --- |
| Raw package | 0.199 | 0.586 | 0.304 | 0.755 |
| Platt: logistic on the logit, two parameters | 0.081 | 0.284 | 0.011 | 0.755 |
| Isotonic: any non-decreasing step | 0.081 | 0.287 | 0.012 | 0.754 |

- On 10,000 calib rows they tie; on 500, isotonic's log loss is 0.306, Platt's 0.286.
- Choose Platt: as good, steadier, and it keeps the AUC exactly.

#### [day1#what-no-map-repairs] A map of the score cannot see what the score cannot see

*The limit of the repair*

- It fixes the **average** relation between score and outcome: the 50/50 inflation.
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

- **The package.** 300 boosted trees and a map. Its reasons are estimated afterwards and move between refits (Day 3).
- **A points scorecard.** A few characteristics, a few bins each, points that add up. The points lost are the reasons.

> **The validator's question.** Does the boosted model earn its opacity on these rows? A scorecard benchmark answers it.

#### [day1#monotone-attributes] Four characteristics, cut into bins whose default rate moves one way

*Lab 1.3 · step 1*

| Characteristic (calib rows) | Attributes and default rate |
| --- | --- |
| Instalment share of inflow | below 20%: 4.6% · 20 to 35%: 11.2% · 35% or more: 26.6% |
| Declared income to inflow | up to 1.3: 6.6% · above 1.3: 18.7% |
| Prior missed payments | none: 8.2% · one or more: 13.1% |
| Years in business | 0 to 2: 14.0% · 3 to 8: 8.6% · 9 or more: 5.7% |

> **What goes wrong.** Bins that go up and down: read as a reason, more debt helped.

#### [day1#points-double-odds] A logistic regression on the bins, scaled so 20 points double the odds

*Lab 1.3 · steps 2 and 3*

```python
# file: Lab 1.3 · step 3
factor = 20 / np.log(2)      # about 28.9
worst = t.groupby("characteristic").beta.transform("max")
t["points"] = (factor * (worst - t.beta)).round()
```

| Attribute | Points |
| --- | --- |
| Instalment share below 20% | 57 |
| Declared to inflow up to 1.3 | 34 |
| Nine or more years in business | 33 |
| No prior missed payment | 19 |

The riskiest attribute of each characteristic scores 0. Base points 461; scores 461 to 604.

#### [day1#reasons-from-points] The reasons are the points the applicant lost, read straight from the card

*Lab 1.3 · step 4*

| One holdout applicant | Points | Lost |
| --- | --- | --- |
| Instalment share 20 to 35% | 29 | 28 |
| Declared to inflow up to 1.3 | 34 | 0 |
| No prior missed payment | 19 | 0 |
| 3 to 8 years in business | 18 | 15 |

- Score 461 + 100 = 561. Reasons: instalment share, then years in business.
- Nothing is estimated afterwards: the same applicant always gets the same reasons.

#### [day1#scorecard-vs-boosted] On the same 10,000 rows the scorecard matches the package within noise

*Lab 1.3 · step 5*

| Holdout | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| The package, boosted, after the Platt map | 0.755 | 0.081 | 0.284 |
| Scorecard, four characteristics | 0.752 | 0.081 | 0.284 |

AUC difference, package minus scorecard: **+0.003**, 95% paired interval **-0.009 to +0.015**.

> **The decision.** The interval contains zero and reasons must be given: the scorecard is the defensible choice for this product.

#### [day1#what-a-scorecard-costs] A scorecard trades detail and upkeep for reasons anyone can check

*What the scorecard costs*

- **Detail.** 33 distinct scores on the holdout, so many ties; no interactions unless someone builds them.
- **Upkeep.** Bins cut by hand, revisited when the population moves. A left-out characteristic is simply absent.
- **What it buys.** Exact reasons, a short validation, and a model cheap enough to rebuild often.

#### [day1#check-scorecard] Which recommendation does the evidence support?

*Checkpoint*

**Question:** A boosted model has holdout AUC 0.781, a four-characteristic scorecard 0.774; the paired 95% interval for the difference is -0.004 to +0.018. Declined applicants must be told their reasons. What do you recommend?

- A. The boosted model: its AUC is 0.007 higher
- B. The scorecard: the gap is within noise and its reasons are exact
- C. Compare the two separate AUC intervals first
- D. The boosted model, with Shapley values as reasons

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

#### [day1#calibrated-on-average] Calibrated on average can hide a group the model under-predicts

*Calibration by subgroup*

- After Platt, mean predicted 0.090 against 0.099 observed on the holdout.
- Region and age band are **not features** of the package, by design.
- If risk differs between them at the same score, the average hides it.

- **Why it matters at the lender.** An under-predicted group gets loans priced below its risk; an over-predicted one is declined too often. Both harm people.

#### [day1#calibration-by-region] The Northern region defaults 6.7 points more often than predicted

*Lab 1.4 · by region*

| Region | n | Predicted | Observed | 95% interval |
| --- | --- | --- | --- | --- |
| Central | 3,448 | 8.9% | 9.8% | 8.9 to 10.9 |
| Western | 2,707 | 8.9% | 9.8% | 8.8 to 11.0 |
| Eastern | 1,951 | 9.2% | 9.0% | 7.8 to 10.4 |
| Southern | 1,386 | 9.2% | 9.7% | 8.2 to 11.3 |
| Northern | 508 | 8.7% | 15.4% | 12.5 to 18.8 |

As in AE-201, every slice gets an interval before it is compared: here a Wilson interval on the observed rate. A finding is a prediction outside it.

#### [day1#calibration-by-age] Applicants aged 18 to 24 are under-predicted by about 5 points

*Lab 1.4 · by age band*

| Item | Value |
| --- | --- |
| 18-24 · predicted | 12.7% |
| 18-24 · observed | 17.5% |
| 35-44 · predicted | 8.2% |
| 35-44 · observed | 8.4% |

18-24: 1,201 applicants, observed interval 15.4% to 19.7%, prediction outside. The other bands sit inside their intervals.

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

- A point prediction of a loss amount says nothing about how wrong it can be.
- Tomorrow: conformal intervals and prediction sets, the condition their 90% rests on, and how fast a model's evidence decays.
- Prepare: reread the bootstrap pre-work; bring one question about today's diagram.
