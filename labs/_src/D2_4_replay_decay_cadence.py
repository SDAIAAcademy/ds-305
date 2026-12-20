# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "matplotlib>=3.9", "scikit-learn>=1.6", "lightgbm>=4.5"]
# ///
# %% [markdown]
# # Lab 2.4 · Decay and a retraining cadence
#
# Day 2 · Session 4 (Decay and retraining cadence) · 25 min.
#
# Every number so far was measured on 2023 and 2024. How long will it hold? The loan book of the lender
# (a fictional community microfinance lender, the case organisation) answers for the version of the
# credit model package before: **version 1.0**, trained on 2019 and the first half of 2020, calibrated on the second
# half, and used for 2021 and 2022 without ever being retrained. The recipe is in the metadata, so you can
# rebuild 1.0 on its own months and replay its two years. In October 2021 the lender moved instalments from
# cash at the branch to automatic deductions on a fixed date.
#
# **Reference state.** `data/history.csv` (60,000 applications of 2019 to 2022 with outcomes) and the
# helpers `U.v1`, `U.retrain`, `U.replay`. Nothing from another lab. Rebuilding 1.0 and the replays take
# a minute or two on a laptop.
#
# **Tasks**
# - [ ] 1 · Decay by quarter: AUC, calibration in the large, interval coverage (6')
# - [ ] 2 · Recalibrate or retrain: what each one fixes (5')
# - [ ] 3 · Replay four retraining schedules (4')
# - [ ] 4 · Choose a cadence by expected cost in SAR (6')
# - [ ] 5 · Write the monitoring rule: trigger and action (4')
# - [ ] ✱ Stretch · Replay the schedules with outcomes known six months late

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not Path("/content/ds-305").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/SDAIAAcademy/ds-305.git", "/content/ds-305"], check=True)
    os.chdir("/content/ds-305/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("lending.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import lending as U

plt = U.style()
hist = U.load("history")
used = U.months_between(hist, U.USED).copy()
used["quarter"] = U.quarter(used.month)
v1 = U.v1()   # version 1.0: default model, Platt map, loss model and its 90% conformal threshold
calib_rows = U.months_between(hist, U.V1_CALIB)
auc_ref = U.auc(calib_rows["default"], v1["model"].predict(U.X(calib_rows)))
print(f"{len(hist):,} applications; version 1.0 used on {len(used):,} of them (2021 and 2022)")
print(f"AUC of 1.0 on its own calib rows (its validation evidence): {auc_ref:.3f}; "
      f"loss interval half-width {v1['q']:,.0f} SAR; the change: {U.HISTORY_CHANGE}")

# %% [markdown]
# ## 1 · Decay by quarter (6')
#
# Three measures, each watching a different promise: **AUC** (the ranking), **calibration in the large**
# (mean predicted against observed default rate: the level), and **coverage** of the 90% loss intervals
# on the defaults.
#
# ✏️ **Exercise** · Return one row per quarter with `n`, `auc`, `predicted`, `observed` and `coverage`.
# Probabilities are `v1["platt"](v1["model"].predict(U.X(g)))`; the loss interval of a default is
# `v1["loss"].predict(U.X(d))` plus or minus `v1["q"]`.

# %%
def decay_table(rows: pd.DataFrame, v: dict) -> pd.DataFrame:
    # BEGIN SOLUTION
    out = []
    for qn, g in rows.groupby("quarter"):
        s = v["model"].predict(U.X(g))
        d = g[g["default"] == 1]
        covered = np.abs(d.loss_sar - v["loss"].predict(U.X(d))) <= v["q"]
        out.append({"quarter": qn, "n": len(g), "auc": U.auc(g["default"], s), "predicted": v["platt"](s).mean(),
                    "observed": g["default"].mean(), "coverage": covered.mean()})
    return pd.DataFrame(out).set_index("quarter")
    # END SOLUTION

# %%
try:
    decay = decay_table(used, v1)
except NotImplementedError:
    rows = []
    for qn, g in used.groupby("quarter"):
        s = v1["model"].predict(U.X(g)); d = g[g["default"] == 1]
        rows.append({"quarter": qn, "n": len(g), "auc": U.auc(g["default"], s), "predicted": v1["platt"](s).mean(),
                     "observed": g["default"].mean(),
                     "coverage": (np.abs(d.loss_sar - v1["loss"].predict(U.X(d))) <= v1["q"]).mean()})
    decay = pd.DataFrame(rows).set_index("quarter")
print(decay.round(3).to_string())
U.check(decay.loc["2021 Q3", "auc"] - decay.loc["2021 Q4", "auc"] > 0.03, "the ranking drops in the quarter of the change")
U.check(decay.loc["2022 Q4", "observed"] - decay.loc["2022 Q4", "predicted"] > 0.01, "by the end the level is more than a point too low")
U.check(decay.coverage.between(0.85, 0.95).all(), "the loss intervals hold near 90%: the change moved who defaults, not what a default costs")
U.keep("d2_4_decay", decay.round(4).to_dict())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(decay.index, decay.auc, marker="o"); ax[0].axhline(auc_ref, color="grey", ls="--", lw=1)
ax[0].set_title("AUC by quarter (dashed: at validation)", loc="left"); ax[0].tick_params(axis="x", rotation=45)
ax[1].plot(decay.index, decay.predicted, marker="o", label="predicted"); ax[1].plot(decay.index, decay.observed, marker="o", label="observed")
ax[1].set_title("Default rate, predicted and observed", loc="left"); ax[1].legend(frameon=False); ax[1].tick_params(axis="x", rotation=45)
plt.show()

# %% [markdown]
# ## 2 · Recalibrate or retrain (5')
#
# At the start of 2022 two repairs are on the table. **Recalibrate**: refit the Platt map on the latest
# quarter (2021 Q4); cheap, no new model to validate. **Retrain**: the developers' recipe again on
# the twelve months of 2021. A third option uses only the three months since the change. Like the replay in
# step 3, this assumes that outcomes are known at once.

# %%
y22 = used[used.month >= "2022-01"]
s22 = v1["model"].predict(U.X(y22))
q4 = used[used.quarter == "2021 Q4"]
recal = U.fit_platt(v1["model"].predict(U.X(q4)), q4["default"])
m12, m3 = U.retrain("2022-01", window=12), U.retrain("2022-01", window=3)
repairs = pd.DataFrame({
    "1.0 as validated": {"AUC": U.auc(y22["default"], s22), "mean predicted": v1["platt"](s22).mean()},
    "recalibrated on 2021 Q4": {"AUC": U.auc(y22["default"], recal(s22)), "mean predicted": recal(s22).mean()},
    "retrained on 2021": {"AUC": U.auc(y22["default"], m12.predict(U.X(y22))), "mean predicted": np.nan},
    "retrained on Oct to Dec 2021": {"AUC": U.auc(y22["default"], m3.predict(U.X(y22))), "mean predicted": np.nan},
}).T
print(repairs.round(3).to_string())
print(f"observed default rate in 2022: {y22['default'].mean():.3f}")
U.check(abs(repairs.iloc[1].AUC - repairs.iloc[0].AUC) < 1e-6, "recalibration moves the level and leaves the ranking where it was")
U.check(repairs.iloc[2].AUC > repairs.iloc[0].AUC, "retraining recovers part of the ranking")
U.keep("d2_4_repairs", repairs.round(4).to_dict())

# %% [markdown]
# ## 3 · Replay four schedules (4')
#
# `U.replay(months)` uses 1.0 from January 2021, retrains it with the developers' recipe on the previous
# twelve months at the start of each listed month, and each month approves the 80% of applicants the model
# in use ranks safest. It returns, per month, the model's age, its AUC and the losses (SAR) on approved
# loans that defaulted. The replay assumes outcomes are known at once: it flatters retraining.

# %%
replays = {name: U.replay(months) for name, months in U.SCHEDULES.items()}
summary = pd.DataFrame({name: {"retrains": len(U.SCHEDULES[name]), "mean AUC": r.auc.mean(), "losses (SAR)": r.loss_sar.sum()}
                        for name, r in replays.items()}).T.astype({"retrains": int})
print(summary.round({"mean AUC": 3, "losses (SAR)": 0}).to_string())
U.check(summary.loc["quarterly", "losses (SAR)"] < summary.loc["never", "losses (SAR)"], "retraining more often lowers the losses")

fig, ax = plt.subplots(figsize=(8, 3.4))
for name, r in replays.items():
    ax.plot(r.month, r.auc, label=name, lw=1.2)
ax.axvline(U.HISTORY_CHANGE, color="grey", ls=":", lw=1)
ax.set_xticks(ax.get_xticks()[::3]); ax.tick_params(axis="x", rotation=45)
ax.set_title("Monthly AUC of the model in use", loc="left"); ax.legend(frameon=False, ncol=4)
plt.show()

# %% [markdown]
# ## 4 · A cadence by expected cost (6')
#
# Each retraining cycle costs developer time and an independent validation before the new model may be
# used. For a boosted model like the package, the lender's model risk team prices one cycle at **150,000 SAR** (about
# six weeks of validation). The cadence to recommend is the one with the lowest losses plus cycle costs.
#
# ✏️ **Exercise** · Add `cycle cost` and `total` columns to `summary` for a given cost per cycle, and return
# the table sorted by `total`.

# %%
COST_PER_CYCLE = 150_000


def net_cost(summary: pd.DataFrame, cost_per_cycle: float) -> pd.DataFrame:
    # BEGIN SOLUTION
    t = summary.copy()
    t["cycle cost"] = t["retrains"] * cost_per_cycle
    t["total"] = t["losses (SAR)"] + t["cycle cost"]
    return t.sort_values("total")
    # END SOLUTION

# %%
try:
    costed = net_cost(summary, COST_PER_CYCLE)
except NotImplementedError:
    costed = summary.assign(**{"cycle cost": summary.retrains * COST_PER_CYCLE})
    costed["total"] = costed["losses (SAR)"] + costed["cycle cost"]
    costed = costed.sort_values("total")
print(costed.round({"mean AUC": 3, "losses (SAR)": 0, "cycle cost": 0, "total": 0}).to_string())
best = costed.index[0]
gain = summary.loc["half-yearly", "losses (SAR)"] - summary.loc["quarterly", "losses (SAR)"]
print(f"\nrecommended at {COST_PER_CYCLE:,} SAR a cycle: {best}")
print(f"quarterly beats half-yearly only if a cycle costs less than {gain / 4:,.0f} SAR (four more cycles save {gain:,.0f})")

rng = np.random.default_rng(U.SEED)
for name in ("yearly", "half-yearly", "quarterly"):
    saved = (replays["never"].loss_sar - replays[name].loss_sar).to_numpy()
    boot = [saved[rng.integers(0, len(saved), len(saved))].sum() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{name:12s} saves {saved.sum():>10,.0f} SAR in losses against never (95% interval over months {lo:,.0f} to {hi:,.0f})")
U.check(best == "half-yearly", "at 150,000 SAR a cycle, half-yearly has the lowest expected cost")
U.keep("d2_4_cost", costed.round(0).to_dict())

# %% [markdown]
# ## 5 · The monitoring rule (4')
#
# A rule names a trigger and an action. Outcomes arrive late, so it acts on matured quarters, and it does
# not wait for them when the lender itself changes something.
#
# ✏️ **Exercise** · For one quarter, return `"revalidate"` if a product, collections or data-feed change
# happened in it; else `"retrain"` if the AUC is more than 0.03 below the validation AUC; else
# `"recalibrate"` if the predicted rate lies outside the observed rate's 95% Wilson interval; else `"none"`.

# %%
def rule(row: pd.Series, auc_ref: float, changed: bool) -> str:
    # BEGIN SOLUTION
    if changed:
        return "revalidate"
    if row.auc < auc_ref - 0.03:
        return "retrain"
    lo, hi = U.wilson(row.observed * row.n, row.n)
    return "recalibrate" if not (lo <= row.predicted <= hi) else "none"
    # END SOLUTION

# %%
change_quarter = U.quarter([U.HISTORY_CHANGE])[0]
try:
    actions = {qn: rule(r, auc_ref, qn == change_quarter) for qn, r in decay.iterrows()}
except NotImplementedError:
    actions = {}
    for qn, r in decay.iterrows():
        lo, hi = U.wilson(r.observed * r.n, r.n)
        actions[qn] = ("revalidate" if qn == change_quarter else "retrain" if r.auc < auc_ref - 0.03
                       else "recalibrate" if not (lo <= r.predicted <= hi) else "none")
print(pd.Series(actions, name="action").to_string())
U.check(actions["2021 Q4"] == "revalidate" and actions["2022 Q1"] == "retrain", "the change triggers revalidation; the lost ranking, a retrain")

# %% [markdown]
# **Stretch, done.** In practice a loan's outcome is known months after it is granted. With a six-month
# delay, each retrain learns from months that end half a year before it.

# %%
late = pd.DataFrame({name: {"losses (SAR)": U.replay(months, delay=6).loss_sar.sum()} for name, months in U.SCHEDULES.items()}).T
late["saved against never"] = late.loc["never", "losses (SAR)"] - late["losses (SAR)"]
late["cycle cost"] = [len(U.SCHEDULES[n]) * COST_PER_CYCLE for n in late.index]
print(late.round(0).to_string())

# %% [markdown]
# **Look at.** The holdout evidence of 1.0 was true when it was measured and stopped being true within a
# quarter of one decision the lender made about collections. The loss intervals held throughout: one measure
# staying green says nothing about the others. With outcomes six months late, no calendar schedule pays for
# itself: after a known change the trigger is the change, and the fix is a model built on rows after it.
#
# ## Checkpoint
#
# <details><summary>1 · Why does recalibration not bring the AUC back?</summary>
# A map of the score is monotone: it changes what a score means, not the order of applicants. The change
# altered which applicants default, so only a new model can rank them again.</details>
#
# <details><summary>2 · Quarterly retraining saves more in losses. Why is it not the recommendation?</summary>
# Four more cycles over the two years, at 150,000 SAR each (600,000), cost more than the extra 330,000 SAR
# or so they save. A model that is cheaper to validate, such as a scorecard, crosses that line sooner.</details>
#
# <details><summary>3 · Which trigger would have caught the change soonest?</summary>
# The event itself: the lender knew in advance that collections would change. Outcome-based triggers wait for
# loans to mature; a change trigger does not.</details>
#
# ## Carry forward
#
# Finding F7 of Day 4: the package states no retraining cadence or change trigger, and its predecessor's
# record shows what that costs.
