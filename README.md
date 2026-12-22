<!-- academy:title -->
# Uncertainty, Interpretability and Model Validation

عدم اليقين وقابلية الشرح والتحقق من صحة النماذج

Data Science Track · SDAIA Academy · DS-305 · Level 300

Produce the evidence an independent validator needs: calibrated probabilities, intervals with guarantees, honest explanations and a fit-for-use decision

Participants produce the evidence an independent validator needs about a trained model: whether its probabilities can be trusted, how wide its errors are, how long its evidence holds, what drives its predictions, where it stops working and whom it fails. For a fictional community microfinance lender (the case organisation), they repair calibration, benchmark the model against a points scorecard that gives reasons, wrap models in conformal intervals and prediction sets, test coverage by subgroup, measure decay and choose a retraining cadence by cost, show where explanations mislead, tabulate subgroup error and score the package against a published checklist. Coverage under distribution shift is DS-404; fairness mitigation and documentation are DS-309.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with a short revision list before Day 1 and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/ds-305/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Measure calibration with proper scores, reliability bins and the Brier decomposition, choose and apply a recalibration map, and report its effect by subgroup, given a trained default classifier and a held-out set | Applied | before-and-after scores and diagrams, and a subgroup table with intervals |
| LO2 | Implement conformal intervals and prediction sets and test their coverage overall, by subgroup and over the model's life, given a loss-amount regression and a three-grade risk classifier | Applied | a table of target against achieved coverage with widths and set sizes |
| LO3 | Apply permutation, accumulated-local-effect and Shapley-value explanations, test their stability across refits and state what they cannot say about causes, given a boosted model with two correlated income features | Applied | an explanation report with a stability panel and one documented misleading result |
| LO4 | Diagnose why a model degrades over time from slice metrics, calibration and coverage by period and changed explanations, and set a retraining cadence and a monitoring trigger by expected cost, given a later batch with a seeded cause and a predecessor's two-year record | Performance | a memo naming the cause and an action, and a costed cadence with a monitoring rule |
| LO5 | Audit a model package for conceptual soundness, outcome performance and monitoring readiness and decide whether it is fit for use, given another team's model, documentation and data, with a reporting checklist and the national bias guide | Performance | a validation report with rated findings, subgroup gaps and conditions of use, defended before a panel |
| LO6 | Build a points scorecard with reason codes and compare it with a boosted model on the same held-out rows with a paired interval, and recommend one where reasons must be given to applicants, given binned monotone characteristics | Applied | a points table, reasons for sample applicants and a paired comparison of AUC and Brier score |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | Can the probabilities be trusted | What a validator needs; Proper scores and recalibration maps; Scorecards when reasons must be given; Calibration by subgroup | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Intervals, and how long evidence holds | Conformal intervals; Prediction sets; Coverage by group; Decay and retraining cadence | [`slides/day2.html`](slides/day2.html) |
| Day 3 | What drives the predictions | Permutation importance; Effect plots; Shapley values; When explanations mislead | [`slides/day3.html`](slides/day3.html) |
| Day 4 | Validate and decide | Subgroup validation; Diagnosing degradation; The validator's checklist; The fit-for-use decision | [`slides/day4.html`](slides/day4.html) |
| Capstone | Capstone: an independent validation |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

The case organisation is **a fictional community microfinance lender** (جهة خيالية للإقراض المجتمعي متناهي الصغر). Its credit analytics team has built **a credit model package** of three models (the probability of default, a grade of on time, late or default, and the loss in riyals if a loan defaults), and hands it to the model risk team for independent validation. Participants are that team.

The data are synthetic and generated with a fixed seed by `labs/prepare_data.py`: 50,000 applications from 2023 and 2024 (30,000 the developers trained on, 10,000 calibration rows and 10,000 holdout rows for the validator), a later batch of 10,000 applications from the first half of 2025, the package with its model card, metadata and evidence, and two further packages for the capstone. Problems are planted in all of them for the labs to find.

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | Six claims, three verdicts | [`D1_1_mark_six_model.ipynb`](labs/D1_1_mark_six_model.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_1_mark_six_model.ipynb) |
| 1.2 | Day 1 · Session 2 | Proper scores and a recalibration map | [`D1_2_compute_brier_score.ipynb`](labs/D1_2_compute_brier_score.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_2_compute_brier_score.ipynb) |
| 1.3 | Day 1 · Session 3 | A points scorecard against the package model | [`D1_3_build_points_scorecard.ipynb`](labs/D1_3_build_points_scorecard.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_3_build_points_scorecard.ipynb) |
| 1.4 | Day 1 · Session 4 | Calibration by region and age band | [`D1_4_break_calibration_down.ipynb`](labs/D1_4_break_calibration_down.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D1_4_break_calibration_down.ipynb) |
| 2.1 | Day 2 · Session 1 | Loss intervals with 90% coverage | [`D2_1_wrap_loss_regression.ipynb`](labs/D2_1_wrap_loss_regression.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_1_wrap_loss_regression.ipynb) |
| 2.2 | Day 2 · Session 2 | Sets for three risk grades | [`D2_2_build_prediction_sets.ipynb`](labs/D2_2_build_prediction_sets.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_2_build_prediction_sets.ipynb) |
| 2.3 | Day 2 · Session 3 | Coverage by group, then per group | [`D2_3_measure_subgroup_coverage.ipynb`](labs/D2_3_measure_subgroup_coverage.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_3_measure_subgroup_coverage.ipynb) |
| 2.4 | Day 2 · Session 4 | Decay and a retraining cadence | [`D2_4_replay_decay_cadence.ipynb`](labs/D2_4_replay_decay_cadence.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D2_4_replay_decay_cadence.ipynb) |
| 3.1 | Day 3 · Session 1 | Importance and its spread | [`D3_1_compute_permutation_importance.ipynb`](labs/D3_1_compute_permutation_importance.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_1_compute_permutation_importance.ipynb) |
| 3.2 | Day 3 · Session 2 | Partial dependence against local effects | [`D3_2_show_where_partial.ipynb`](labs/D3_2_show_where_partial.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_2_show_where_partial.ipynb) |
| 3.3 | Day 3 · Session 3 | Ten applicants, five refits | [`D3_3_explain_ten_applicants.ipynb`](labs/D3_3_explain_ten_applicants.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_3_explain_ten_applicants.ipynb) |
| 3.4 | Day 3 · Session 4 | A proxy takes the credit | [`D3_4_show_how_correlated.ipynb`](labs/D3_4_show_how_correlated.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D3_4_show_how_correlated.ipynb) |
| 4.1 | Day 4 · Session 1 | Gaps by group, tagged | [`D4_1_tabulate_calibration_coverage.ipynb`](labs/D4_1_tabulate_calibration_coverage.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_1_tabulate_calibration_coverage.ipynb) |
| 4.2 | Day 4 · Session 2 | The cause of the decline | [`D4_2_find_seeded_cause.ipynb`](labs/D4_2_find_seeded_cause.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_2_find_seeded_cause.ipynb) |
| 4.3 | Day 4 · Session 3 | The package against a checklist | [`D4_3_score_model_package.ipynb`](labs/D4_3_score_model_package.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_3_score_model_package.ipynb) |
| 4.4 | Day 4 · Session 4 | The decision and the capstone choice | [`D4_4_draft_decision_conditions.ipynb`](labs/D4_4_draft_decision_conditions.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-305/blob/main/labs/D4_4_draft_decision_conditions.ipynb) |
<!-- /academy:labs -->

## Capstone

An independent validation of another participant's or a course model package, in a public repository whose README reports calibration, coverage, explanation stability, subgroup and decay findings and a fit-for-use decision; eight-minute panel defence plus questions

**Submission:** a link to a public GitHub repository holding the validation notebooks, the run logs, and a README that reports calibration, coverage, explanation stability, subgroup and decay findings and the fit-for-use decision. The defence is eight minutes, then four minutes of questions, in which the panel picks one finding for the participant to rerun and explain what would change its rating.

Packages to validate: the top-up package, for repeat borrowers' renewal top-up loans (`labs/capstone/renewal/`), the farm package, for seasonal farm loans (`labs/capstone/farm/`), or another participant's package with their agreement. Rubric: calibration and coverage 25, explanations 20, subgroup and decay findings 25, decision 20, reproducibility 10.

**Assessment.** The capstone on that rubric (75%) and the panel defence (25%). Passing needs 70% overall and at least 60% on the capstone rubric. The practice questions are a self-check without marks.

## Prerequisites

- AE-201 Machine Learning Foundations and Model Evaluation
- DS-301 Regression and Generalised Linear Modelling
- Trains and cross-validates a gradient-boosted classifier

**Before Day 1.** Revise how to train and cross-validate a gradient-boosted classifier (AE-201), and how to read a logistic model and its 95% intervals (DS-301). Run `labs/00_setup_check.ipynb` once. The practice questions on the course page are a self-check for each day, without marks.

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Model training and calibration:** scikit-learn, LightGBM, statsmodels
- **Conformal prediction:** MAPIE, course-provided split conformal functions
- **Model explanation:** SHAP, scikit-learn inspection tools, DALEX
- **Subgroup metrics:** Fairlearn, course-provided subgroup audit functions
- **Reporting checklist and documentation:** REFORMS checklist, model cards
<!-- /academy:tools -->

<!-- academy:sources -->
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
<!-- /academy:sources -->

### National references

- SDAIA AI Ethics Principles: https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf
- SDAIA AI Bias Reference Guide, first edition (May 2026): https://sdaia.gov.sa/en/MediaCenter/KnowledgeCenter/ResearchLibrary/EN-AI-BIAS.pdf
- National AI Risk Management Framework (April 2026), English executive summary: https://sdaia.gov.sa/en/MediaCenter/KnowledgeCenter/ResearchLibrary/ExecutiveSummaryEn.pdf
- Personal Data Protection Law: https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf, and its Implementing Regulation: https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf
