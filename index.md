---
course: "Uncertainty, Interpretability and Model Validation"
code: "DS-305"
version: "2027.6.1"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-305/index.html"
---

# Uncertainty, Interpretability and Model Validation

عدم اليقين وقابلية الشرح والتحقق من صحة النماذج

Data Science Track · 4 teaching days + capstone day · 26 hours · Level 300

Produce the evidence an independent validator needs: calibrated probabilities, intervals with guarantees, honest explanations and a fit-for-use decision

Participants produce the evidence an independent validator needs about a trained model: whether its probabilities can be trusted, how wide its errors are, how long its evidence holds, what drives its predictions, where it stops working and whom it fails. For a fictional community microfinance lender (the case organisation), they repair calibration, benchmark the model against a points scorecard that gives reasons, wrap models in conformal intervals and prediction sets, test coverage by subgroup, measure decay and choose a retraining cadence by cost, show where explanations mislead, tabulate subgroup error and score the package against a published checklist. Coverage under distribution shift is DS-404; fairness mitigation and documentation are DS-309.

**Who it is for:** Practitioners. Analysts and data scientists who have completed the level 200 set or can show equivalent work: an analysis or model they built, validated and can explain.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with a short revision list before Day 1 and a tracked follow-up task

## The case study

**A fictional community microfinance lender.** The lender's credit analytics team hands its credit model package (a default model, a three-grade model and a loss model) to the model risk team for independent validation. Participants are that team: on 50,000 synthetic applications, a held-out set, a later batch from 2025 and the record of the version before, they test the package's claims, repair calibration, benchmark it against a scorecard, wrap the models in conformal intervals and prediction sets, measure how long the evidence holds, test what the explanations say and how stable they are, find the seeded cause of a decline, and decide whether the package is fit for use and under which conditions. All data is synthetic and generated with a fixed seed.

## The course

### Day 1: Can the probabilities be trusted

Slides: https://sdaiaacademy.github.io/ds-305/slides/day1.md

- **Session 1: What a validator needs**
  - Name the three kinds of evidence an independent validation must produce
  - Separate a claim the data can test from one it cannot
  - Recompute a headline metric on rows the developers never saw
  - [Lab 1.1: Six claims, three verdicts](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_1_mark_six_model.ipynb)
- **Session 2: Proper scores and recalibration maps**
  - Score probabilities with the Brier score and log loss against the base-rate forecast
  - Read reliability bins and the Brier decomposition, and trace what they show to its cause in the metadata
  - Choose between a Platt and an isotonic map and state what no map can repair
  - [Lab 1.2: Proper scores and a recalibration map](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_2_compute_brier_score.ipynb)
- **Session 3: Scorecards when reasons must be given**
  - Build a points scorecard from binned, monotone characteristics, with 20 points to double the odds
  - Read an applicant's reasons straight from the points
  - Compare the scorecard with a boosted model on the same held-out rows with a paired interval, and recommend one
  - [Lab 1.3: A points scorecard against the package model](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_3_build_points_scorecard.ipynb)
- **Session 4: Calibration by subgroup**
  - Break calibration down by a grouping column with an interval for each group
  - Name the worst group and the evidence that it is not chance
  - Say why a map of the score cannot repair a group the model cannot see
  - [Lab 1.4: Calibration by region and age band](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_4_break_calibration_down.ipynb)

### Day 2: Intervals, and how long evidence holds

Slides: https://sdaiaacademy.github.io/ds-305/slides/day2.md

- **Session 1: Conformal intervals**
  - Compute the split conformal threshold with its finite-sample correction
  - Wrap a fitted regression in intervals and check coverage on new rows
  - State the one assumption the guarantee rests on
  - [Lab 2.1: Loss intervals with 90% coverage](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_1_wrap_loss_regression.ipynb)
- **Session 2: Prediction sets**
  - Build LAC prediction sets from calibrated scores
  - Build adaptive (APS) sets and compare their sizes
  - Read a set of size one, two or three as a decision
  - [Lab 2.2: Sets for three risk grades](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_2_build_prediction_sets.ipynb)
- **Session 3: Coverage by group**
  - Measure coverage and width by subgroup
  - Explain why marginal coverage says nothing about a group
  - Apply group-conditional (Mondrian) conformal and read its cost in width
  - [Lab 2.3: Coverage by group, then per group](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_3_measure_subgroup_coverage.ipynb)
- **Session 4: Decay and retraining cadence**
  - Measure AUC, level (mean predicted against observed rate) and interval coverage by the model's age
  - Tell what recalibration fixes from what only retraining fixes
  - Choose a retraining cadence by expected cost in SAR and write a monitoring trigger with its action
  - [Lab 2.4: Decay and a retraining cadence](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_4_replay_decay_cadence.ipynb)

### Day 3: What drives the predictions

Slides: https://sdaiaacademy.github.io/ds-305/slides/day3.md

- **Session 1: Permutation importance**
  - Compute permutation importance on held-out rows with repeats and report its spread
  - Permute correlated features together and explain the difference
  - Say why importance is not a causal lever on an applicant's risk
  - [Lab 3.1: Importance and its spread](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_1_compute_permutation_importance.ipynb)
- **Session 2: Effect plots**
  - Compute a partial dependence curve and individual curves
  - Compute accumulated local effects for the same feature
  - Show where the two disagree and which one to report
  - [Lab 3.2: Partial dependence against local effects](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_2_show_where_partial.ipynb)
- **Session 3: Shapley values**
  - Compute exact tree Shapley values and check that they add up
  - Read the top reasons for one applicant
  - Measure whether the reasons survive five refits
  - [Lab 3.3: Ten applicants, five refits](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_3_explain_ten_applicants.ipynb)
- **Session 4: When explanations mislead**
  - Show how a correlated proxy moves attributions
  - Tell a proxy from a cause with the data you have
  - Write a caution that a validator can attach to the explanations
  - [Lab 3.4: A proxy takes the credit](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_4_show_how_correlated.ipynb)

### Day 4: Validate and decide

Slides: https://sdaiaacademy.github.io/ds-305/slides/day4.md

- **Session 1: Subgroup validation**
  - Tabulate calibration, coverage and error by subgroup in one table
  - Put an interval on every gap before flagging it
  - Tag each gap with a bias type from the SDAIA AI Bias Reference Guide
  - [Lab 4.1: Gaps by group, tagged](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_1_tabulate_calibration_coverage.ipynb)
- **Session 2: Diagnosing degradation**
  - Find the slice and the month where performance fell
  - Check feature distributions, coverage and explanations in that slice
  - Replay the same applications through the training and serving paths and read the pattern of differences
  - Write a memo that names one cause and one action
  - [Lab 4.2: The cause of the decline](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_2_find_seeded_cause.ipynb)
- **Session 3: The validator's checklist**
  - Score a package against a reporting checklist item by item, with the file that shows each
  - Treat missing evidence as a finding, distinct from evidence of a problem
  - Write the request for what the developers must supply before a decision
  - [Lab 4.3: The package against a checklist](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_3_score_model_package.ipynb)
- **Session 4: The fit-for-use decision**
  - Rate findings by severity and link each to evidence
  - Draft a decision with conditions of use and human review
  - Choose the capstone package and plan its validation
  - [Lab 4.4: The decision and the capstone choice](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_4_draft_decision_conditions.ipynb)

### Capstone: Capstone: an independent validation

Slides: https://sdaiaacademy.github.io/ds-305/slides/capstone.md

## Capstone

An independent validation of another participant's or a course model package, in a public repository whose README reports calibration, coverage, explanation stability, subgroup and decay findings and a fit-for-use decision; eight-minute panel defence plus questions

**What you submit:** A link to a public GitHub repository holding the validation notebooks, the run logs, and a README that reports calibration, coverage, explanation stability, subgroup and decay findings and the fit-for-use decision

**Rubric:**

- Calibration and coverage: 25%
- Explanations: 20%
- Subgroup and decay findings: 25%
- Decision: 20%
- Reproducibility: 10%

## Outcomes

- **LO1** Measure calibration with proper scores, reliability bins and the Brier decomposition, choose and apply a recalibration map, and report its effect by subgroup, given a trained default classifier and a held-out set (Applied) Evidence: before-and-after scores and diagrams, and a subgroup table with intervals
- **LO2** Implement conformal intervals and prediction sets and test their coverage overall, by subgroup and over the model's life, given a loss-amount regression and a three-grade risk classifier (Applied) Evidence: a table of target against achieved coverage with widths and set sizes
- **LO3** Apply permutation, accumulated-local-effect and Shapley-value explanations, test their stability across refits and state what they cannot say about causes, given a boosted model with two correlated income features (Applied) Evidence: an explanation report with a stability panel and one documented misleading result
- **LO4** Diagnose why a model degrades over time from slice metrics, calibration and coverage by period and changed explanations, and set a retraining cadence and a monitoring trigger by expected cost, given a later batch with a seeded cause and a predecessor's two-year record (Performance) Evidence: a memo naming the cause and an action, and a costed cadence with a monitoring rule
- **LO5** Audit a model package for conceptual soundness, outcome performance and monitoring readiness and decide whether it is fit for use, given another team's model, documentation and data, with a reporting checklist and the national bias guide (Performance) Evidence: a validation report with rated findings, subgroup gaps and conditions of use, defended before a panel
- **LO6** Build a points scorecard with reason codes and compare it with a boosted model on the same held-out rows with a paired interval, and recommend one where reasons must be given to applicants, given binned monotone characteristics (Applied) Evidence: a points table, reasons for sample applicants and a paired comparison of AUC and Brier score

## Tools

- **Model training and calibration:** scikit-learn, LightGBM, statsmodels
- **Conformal prediction:** MAPIE, course-provided split conformal functions
- **Model explanation:** SHAP, scikit-learn inspection tools, DALEX
- **Subgroup metrics:** Fairlearn, course-provided subgroup audit functions
- **Reporting checklist and documentation:** REFORMS checklist, model cards

## Prerequisites

- AE-201 Machine Learning Foundations and Model Evaluation
- DS-301 Regression and Generalised Linear Modelling
- Trains and cross-validates a gradient-boosted classifier

## Sources

### National references

- [AI Ethics Principles (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf)
- [AI Bias Reference Guide, first edition (SDAIA, May 2026)](https://sdaia.gov.sa/en/MediaCenter/KnowledgeCenter/ResearchLibrary/EN-AI-BIAS.pdf)
- [National AI Risk Management Framework, English executive summary (SDAIA, April 2026)](https://sdaia.gov.sa/en/MediaCenter/KnowledgeCenter/ResearchLibrary/ExecutiveSummaryEn.pdf)
- [Personal Data Protection Law (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf)
- [Implementing Regulation of the Personal Data Protection Law (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf)

### Validation and reporting

- [Board of Governors of the Federal Reserve System, SR 11-7: Guidance on Model Risk Management (2011; replaced by SR 26-2)](https://www.federalreserve.gov/boarddocs/srletters/2011/sr1107.htm)
- [Board of Governors of the Federal Reserve System, SR 26-2: Revised Guidance on Model Risk Management (2026)](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm)
- [Kapoor and others, REFORMS: Reporting Standards for Machine Learning Based Science](https://arxiv.org/abs/2308.07832)
- [REFORMS checklist and guidelines](https://reforms.cs.princeton.edu/)
- [Mitchell and others, Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
- [Gama and others, A Survey on Concept Drift Adaptation (ACM Computing Surveys, 2014)](https://doi.org/10.1145/2523813)

### Calibration

- [Gneiting and Raftery, Strictly Proper Scoring Rules, Prediction, and Estimation (JASA, 2007)](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)
- [Niculescu-Mizil and Caruana, Predicting Good Probabilities with Supervised Learning (ICML, 2005)](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)
- [scikit-learn user guide: probability calibration](https://scikit-learn.org/stable/modules/calibration.html)

### Credit scorecards

- [Siddiqi, Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards, 2nd edition (Wiley, 2017)](https://www.wiley.com/en-us/Intelligent+Credit+Scoring%3A+Building+and+Implementing+Better+Credit+Risk+Scorecards%2C+2nd+Edition-p-9781119279150)

### Conformal prediction

- [Angelopoulos and Bates, A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511)
- [Romano, Sesia and Candes, Classification with Valid and Adaptive Coverage](https://arxiv.org/abs/2006.02544)
- [MAPIE documentation](https://mapie.readthedocs.io/en/stable/)

### Explanations

- [Apley and Zhu, Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models](https://arxiv.org/abs/1612.08468)
- [Hooker, Mentch and Zhou, Unrestricted Permutation forces Extrapolation](https://arxiv.org/abs/1905.03151)
- [Lundberg and Lee, A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- [scikit-learn user guide: permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
- [scikit-learn user guide: partial dependence and individual conditional expectation](https://scikit-learn.org/stable/modules/partial_dependence.html)
- [Molnar, Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/)

### Tools

- [LightGBM documentation](https://lightgbm.readthedocs.io/en/stable/)
- [SHAP documentation](https://shap.readthedocs.io/en/latest/)
- [Fairlearn](https://fairlearn.org/)
- [DALEX](https://dalex.drwhy.ai/)

---

SDAIA Academy · Data Science Track · Uncertainty, Interpretability and Model Validation

Course version 2027.6.1 · engine 1.1.2 · built 2026-12-24 · commit 8d24cd0
