---
course: "Uncertainty, Interpretability and Model Validation"
code: "DS-305"
version: "2027.5.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-305/slides/day3.html"
---

# Uncertainty, Interpretability and Model Validation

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
