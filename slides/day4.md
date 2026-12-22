---
course: "Uncertainty, Interpretability and Model Validation"
code: "DS-305"
version: "2027.6.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-305/slides/day4.html"
---

# Uncertainty, Interpretability and Model Validation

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
