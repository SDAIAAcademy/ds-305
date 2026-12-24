# Changes

## 2027.6.1 (2026-12-24)

No slide, lab, data, outcome or question changed.

- The audience line now opens with "Practitioners", the word the Academy uses for people who do, or are training to do, the hands-on work of a field. It said "Specialists". Who the course is for has not changed.

## 2027.6.0 (2026-12-22)

- Lab 4.1: the calibration flag now needs at least 50 defaults in the group, as the coverage flag already did. The lab text, its solution, the answer key, the slides `flag-rules` and `small-cells` (day 4) and two practice questions say so. Every audited group has at least 78 defaults, so the same six gaps are flagged and no figure changes. The crossed cells of the stretch, with 6 to 30 defaults, are now outside the rule and only monitored. In the trainer's key, so is the Northern region of the farm package, which has 30 holdout defaults.
- The README and the rubric slide state the marks: the capstone on its rubric counts for 75% and the panel defence for 25%. Passing needs 70% overall and at least 60% on the capstone rubric.
- No outcome, slide id, checkpoint key or practice-question key changed.

## 2027.5.0 (2026-12-20)

The course now promises only what it holds. Text only: no lab, data, outcome, checkpoint key or practice question changed.

- Assessment: the entry and exit checks without AI are no longer promised, because the course holds no items for them. Changed on the AI policy card of Day 1 and on the capstone agenda and its notes. The capstone day keeps its six hours: the time of the exit check goes to the defences and the review.
- Before Day 1: the format line promised guided pre-work, and the course has none. The README now gives a short revision list, with the setup check and the practice questions as a self-check without marks.

## 2027.4.1 (2026-12-20)

- Corrections after a check of every figure and claim against the labs. No lab result, answer key, slide id or outcome tag changed.
- Crossed cells (`small-cells`, the stretch of Lab 4.1, the answer key): in three of the five Northern age bands the prediction lies outside the interval. The course now says so, and says why they are monitored and not rated: no cell has 50 defaults.
- Model risk guidance: SR 26-2 replaced SR 11-7 in April 2026 and keeps its three parts. The notes and the sources say so. The notes of `reasons-must-be-given` no longer place benchmarking under outcome analysis.
- Day 2: the notes of `check-conformal-promise` no longer say that Session 4 shows the loss intervals failing (they held); with outcomes six months late *most* retrains, not all, learn only the old world (`validation-time-limits`, `d2-label-delay`); the two repairs of `recalibrate-or-retrain` and Lab 2.4 state that outcomes are assumed known at once.
- Lab 1.4: after Platt scaling the mean prediction is close to the default rate (9.0% against 9.9%), not equal to it. Lab 4.1: women also default slightly more than predicted, inside the interval.
- Practice questions with a second defensible answer, reworded: `d1-scorecard-cost`, `d3-proxy-evidence`, `d4-crossed-cells`, `d4-condition-quality`, and the checkpoint `check-decision`.
- `review-day1`: shorter explanation and reasons, so that the answered slide fits.

## 2027.4.0 (2026-12-20)

- Pacing: every teaching slide now builds up in steps, the notes follow the presses, and each question comes before its answer. Questions replace many headings that gave the result away. Slide ids, outcome tags, answer keys and measured numbers are unchanged.
- New slides on Day 1: `course-map` and `course-assumes`, a short refresher of what the course relies on. Each technical term is defined once, where it is first needed; `course.json` lists the terms.
- Order: `exchangeability` follows `finite-sample-correction` (Day 2, session 1); `partial-is-wrong` comes before `package-scored` (Day 4, session 3).
- Earlier courses are no longer presumed on the slides: calibration and intervals are recalled in a line. The introductions of Labs 1.2 and 1.4 were reworded to match; the lab code is unchanged.
- Practice questions: three explanations or comments reworded so that they use no term before it is taught; one wrong option of the checkpoint `check-scorecard` reworded. No key changed.
- Review: the slide `proper-scores` says again that the Brier score and log loss are proper; the notes of `pd-ale-disagree` no longer claim that the two curves agree best where few rows are impossible; Model Drift is defined on `rule-out-decoy`; session summaries and outcomes no longer answer a question asked on the slides.
- Corrections: a proper score is best *only* for the honest forecast (`proper-scores`, Lab 1.2); the effect-plot caption says risk is flat below about 9,000 SAR, not 12,000 (`which-curve-report`, Lab 3.2); the cadence checkpoint of Lab 2.4 counts four more cycles over two years, not a year. Lab code that computes a result is unchanged.
- Closing slide: the next courses are DS-309 and DS-404.

## 2027.3.1 (2026-12-15)

- Day 1, session 4: the notes of `calibration-by-region`, the first use of the Wilson interval, now say that DS-309 teaches it and why it suits a proportion (it stays inside 0 to 1 and keeps its coverage for small groups). The interval is used here as a tool; DS-309 is not a prerequisite.

## 2027.3.0 (2026-12-14)

- Prerequisite: AE-201 Machine Learning Foundations and Model Evaluation replaces DS-204; slides that recalled DS-204 now recall AE-201 in one line.
- Day 1: sessions 2 and 3 merged into session 2, "Proper scores and recalibration maps", with one lab (Lab 1.2, "Proper scores and a recalibration map"). New session 3, "Scorecards when reasons must be given": a points scorecard with reason codes, benchmarked against the package model with a paired bootstrap (new Lab 1.3, `D1_3_build_points_scorecard`). Session 4 now starts from AE-201's slice intervals and no longer teaches them.
- Day 2: title "Intervals, and how long evidence holds". Session 4, "Coverage under shift", replaced by "Decay and retraining cadence": decay of the predecessor model across a collections change, recalibrate or retrain, replayed schedules priced by cost per cycle, and a monitoring trigger (new Lab 2.4, `D2_4_replay_decay_cadence`). The simulated-shift reweighting and weighted-calibration slides moved out (DS-404 owns coverage under shift).
- Day 3 session 1: "Importance is not a causal lever", stated as a heading with the example of what changing a feature would and would not do.
- Day 4: session 1 recalls AE-201's interval rule without re-teaching it; session 3 is "The validator's checklist" only, with one recall line for the model card; the decision lab adds the cadence finding (F7) and a change trigger in condition C5.
- Outcomes: LO1 to LO4 rewritten; new LO6 for the scorecard. Capstone rubric line "Subgroup and decay findings".
- Data: `labs/data/history.csv`, four years of applications with a collections change in October 2021 (`prepare_data.py history`). Helpers for scorecards and replays in the course helper module; the income-shift helpers removed.
- Practice questions: 22 added across all 16 sessions; `d1-calib-rows`, `d2-shift-width` and `d2-monitor` removed; `d1-platt-auc` moved to session 2.
- Case names: the case organisation and its model package are described instead of named (a fictional community microfinance lender, "the lender"; "the credit model package", its version 1.0, the top-up package and the farm package). The course helper is now `labs/lending.py` (environment variables `LENDING_QUICK` and `LENDING_WRITE_REF`) and the package's model files are `labs/package/model_*.txt`.
- Sources: Siddiqi, Intelligent Credit Scoring; Gama and others, A Survey on Concept Drift Adaptation. Tibshirani and others on covariate-shift conformal prediction removed with the shift session.
- Review (2026-12-15): three practice items rewritten as cases with a stakeholder and a constraint
  (`d2-cadence-cost`, `d2-decay-after-change`, `d4-cadence-condition`); the notes of `monotone-attributes` say that
  weight of evidence coding is more constrained than one indicator per attribute; the answer key gives the
  full-mode interval of the Lab 1.3 stretch (-0.0133 to +0.0105). Every solution notebook was run in full mode.

## 2027.2.0 (2026-11-24)

- Added: replaying the same applications through the training path and the serving path to tell a broken path from a changed population, `replay-same-records`, `replay-diff-table` and `read-a-replay` (day 4, session 2), with a parallel example of a new branch tablet form.
- Lab 4.2: a second stretch item, a replay of 60 app applications of the 2025 batch through both feature paths (`data/replay_app.csv`); a fourth checkpoint question.
- Practice questions: `d4-replay-paths`.
- Session outcomes: one line for session 4.2.
- Tightened: `rule-out-decoy` (one line moved to the notes) and `coverage-and-reasons` (shorter callout); the day's wrap-up names the replay.
- New script `labs/_tools/replay_examples.py` writes the replay file and computes every number of the new slides and the new question.
