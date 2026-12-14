# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "matplotlib>=3.9", "scikit-learn>=1.6", "lightgbm>=4.5"]
# ///
# %% [markdown]
# # Lab 1.3 · A points scorecard against the package model
#
# Day 1 · Session 3 (Scorecards when reasons must be given) · 25 min.
#
# The lender (a fictional community microfinance lender, the case organisation) must tell a declined
# applicant why. Its credit model package is a boosted model with a calibration map in front of it; its reasons have to be computed afterwards. A points scorecard is its own reason: every applicant's
# score is a sum of points, and the points lost are the reasons. As the validator you build one as a
# benchmark, on your calib rows, and judge both on the holdout. If the scorecard is as good within noise,
# the case for the boosted model has to be made on something else.
#
# **Reference state.** The calib and holdout rows, `U.recalibrated` (the package after the Platt map of Lab 1.2)
# and the scorecard helpers in `lending.py`. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Bin four characteristics and check each is monotone (5')
# - [ ] 2 · Fit the logistic regression on the bins (4')
# - [ ] 3 · Turn the coefficients into points: 20 points double the odds (6')
# - [ ] 4 · Read two reasons straight from the points (4')
# - [ ] 5 · Compare with the package on the same rows, with a paired interval (6')
# - [ ] ✱ Stretch · Add business type as a fifth characteristic and see whether the gap moves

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
cal, hold = U.load("calib"), U.load("holdout")
y_cal, y = cal["default"].to_numpy(), hold["default"].to_numpy()
print(f"fit on {len(cal):,} calib rows, judge on {len(hold):,} holdout rows")

# %% [markdown]
# ## 1 · Four characteristics, binned (5')
#
# A scorecard uses few characteristics, each cut into a handful of **attributes** (bins) whose default
# rate moves in one direction. The four here are built from the package's own features:
#
# | Characteristic | Built from | Attributes |
# |---|---|---|
# | instalment share | loan amount / term / bank inflow | below 20%, 20% to 35%, 35% or more |
# | declared to inflow | declared income / bank inflow | up to 1.3, above 1.3 |
# | prior missed | prior missed payments | none, one or more |
# | years in business | years in business | 0 to 2, 3 to 8, 9 or more |
#
# ✏️ **Exercise** · For one characteristic, return the default rate and the count of each attribute, in
# the order of `U.SCORECARD_BINS[name][1]`, and say whether the rate is monotone.

# %%
attrs_cal = U.attributes(cal)


def attribute_table(attrs: pd.DataFrame, y, name: str) -> tuple[pd.DataFrame, bool]:
    # BEGIN SOLUTION
    order = U.SCORECARD_BINS[name][1]
    t = pd.DataFrame({"a": attrs[name], "y": np.asarray(y)}).groupby("a").y.agg(rate="mean", n="size").reindex(order)
    d = np.diff(t["rate"].to_numpy())
    return t, bool((d > 0).all() or (d < 0).all())
    # END SOLUTION

# %%
for name in U.SCORECARD_BINS:
    try:
        t, mono = attribute_table(attrs_cal, y_cal, name)
    except NotImplementedError:
        order = U.SCORECARD_BINS[name][1]
        t = pd.DataFrame({"a": attrs_cal[name], "y": y_cal}).groupby("a").y.agg(rate="mean", n="size").reindex(order)
        mono = bool((np.diff(t["rate"]) > 0).all() or (np.diff(t["rate"]) < 0).all())
    print(name, "| monotone:", mono)
    print(t.round(3).to_string(), "\n")
    U.check(mono, f"{name}: the default rate moves in one direction across its attributes")

# %% [markdown]
# ## 2 · The logistic regression on the bins (4')
#
# One indicator per attribute, the first attribute of each characteristic as the reference, fitted on the
# calib rows. A coefficient is the log-odds of default against the reference attribute: positive is riskier.

# %%
fit = U.fit_scorecard(cal)
print(fit.round(3).to_string(index=False))
U.check((fit[fit.characteristic == "instalment_share"].beta.diff().dropna() > 0).all(),
        "a larger instalment share is riskier at every step")

# %% [markdown]
# ## 3 · Points: 20 points double the odds (6')
#
# Scorecards are read in points, not log-odds. With `factor = pdo / ln 2`, an attribute is worth
# `factor × (beta of the riskiest attribute of its characteristic − its own beta)` points, rounded, so the
# riskiest attribute of each characteristic scores 0 and safer ones score more. The base points (the
# constant every applicant gets) make 600 stand for odds of 50 repaid to 1 defaulted.
#
# ✏️ **Exercise** · Add a `points` column to the attribute rows of `fit` (not the intercept).

# %%
def to_points(fit: pd.DataFrame, pdo: float = 20) -> pd.DataFrame:
    # BEGIN SOLUTION
    factor = pdo / np.log(2)
    t = fit[fit.characteristic != "intercept"].copy()
    worst = t.groupby("characteristic").beta.transform("max")
    t["points"] = (factor * (worst - t.beta)).round().astype(int)
    return t.reset_index(drop=True)
    # END SOLUTION

# %%
reference, base_points = U.points_table(fit)
try:
    table = to_points(fit)
except NotImplementedError:
    table = reference
print(table[["characteristic", "attribute", "points"]].to_string(index=False))
print(f"base points: {base_points:.0f}")
U.check(table.points.tolist() == reference.points.tolist(), "the points match the reference table")
score_cal = base_points + U.scorecard_points(cal, table).sum(axis=1)
score_hold = base_points + U.scorecard_points(hold, table).sum(axis=1)
p_card = U.score_to_p(score_hold)
print(f"holdout scores from {score_hold.min():.0f} to {score_hold.max():.0f}; "
      f"{score_hold.nunique()} distinct scores; mean predicted {p_card.mean():.3f}, observed {y.mean():.3f}")

# %% [markdown]
# ## 4 · Reasons, read from the points (4')
#
# An applicant's reasons are the characteristics where they lost the most points against the best
# attribute. Nothing is estimated after the fact: the reasons are the model.
#
# ✏️ **Exercise** · Return the two reasons of each applicant in `df` (characteristic names, largest loss
# first, only characteristics where points were lost).

# %%
def two_reasons(df: pd.DataFrame, table: pd.DataFrame) -> list[list[str]]:
    # BEGIN SOLUTION
    pts = U.scorecard_points(df, table)
    best = table.groupby("characteristic").points.max()[pts.columns]
    lost = best.to_numpy() - pts.to_numpy()
    out = []
    for row in lost:
        order = [i for i in np.argsort(-row, kind="stable") if row[i] > 0][:2]
        out.append([pts.columns[i] for i in order])
    return out
    # END SOLUTION

# %%
few = hold.head(5)
try:
    mine = two_reasons(few, table)
except NotImplementedError:
    mine = U.reasons(few, table)
for (app, s), r in zip(score_hold.head(5).items(), mine):
    print(hold.loc[app, "app_id"], f"score {s:.0f}", "| reasons:", ", ".join(r) or "none")
U.check(mine == U.reasons(few, table), "the reasons match the reference")
lead = pd.Series([r[0] if r else "none" for r in U.reasons(hold, table)]).value_counts()
print("\nfirst reason across the holdout:\n" + lead.to_string())

# %% [markdown]
# ## 5 · Against the package, on the same rows (6')
#
# Both models are judged on the holdout, row for row. The paired bootstrap resamples the applicants once
# per draw and recomputes both AUCs on the same draw, so the interval is for the **difference**.
#
# ✏️ **Exercise** · Return your recommendation for a product where reasons must be given to applicants:
# `"scorecard"` or `"boosted"`, given the table and the interval.

# %%
p_pkg = U.recalibrated(hold)
compare = pd.DataFrame({
    "package (boosted + Platt)": {"AUC": U.auc(y, p_pkg), "Brier": U.brier(y, p_pkg), "log loss": U.log_loss(y, p_pkg)},
    "scorecard (4 characteristics)": {"AUC": U.auc(y, p_card), "Brier": U.brier(y, p_card), "log loss": U.log_loss(y, p_card)},
}).T.round(4)
print(compare.to_string())
d, lo, hi = U.paired_auc_difference(y, p_pkg, p_card, n_boot=U.pick(1000, 200))
print(f"\nAUC of the package minus the scorecard: {d:+.4f}, 95% paired interval {lo:+.4f} to {hi:+.4f}")
U.keep("d1_3", {"compare": compare.to_dict(), "auc_diff": [round(d, 4), round(lo, 4), round(hi, 4)]})


def recommend(diff: float, lo: float, hi: float, reasons_required: bool) -> str:
    # BEGIN SOLUTION
    within_noise = lo < 0 < hi
    return "scorecard" if reasons_required and (within_noise or diff < 0) else "boosted"
    # END SOLUTION

# %%
try:
    choice = recommend(d, lo, hi, reasons_required=True)
except NotImplementedError:
    choice = "scorecard"
print("recommendation:", choice)
U.check(lo < 0 < hi, "the interval contains zero: the gap cannot be told from noise on 10,000 rows")
U.check(choice == "scorecard", "within noise, with reasons required, the scorecard is the defensible choice")

# %% [markdown]
# **What the scorecard costs.** Bins throw away detail (only a few dozen distinct scores, so many ties),
# there are no interactions unless someone builds them, the bins are cut by hand and must be revisited when
# the population moves, and a characteristic left out (here business type, region, the grade) is simply
# absent. Write the cost next to the recommendation.
#
# **Stretch, done.** Business type as a fifth characteristic, one attribute per type.

# %%
from sklearn.linear_model import LogisticRegression

A_cal, A_hold = U.attributes(cal), U.attributes(hold)
A_cal["business_type"], A_hold["business_type"] = cal.business_type, hold.business_type
Xc = pd.get_dummies(A_cal.astype(str), drop_first=True)
Xh = pd.get_dummies(A_hold.astype(str), drop_first=True).reindex(columns=Xc.columns, fill_value=0)
p5 = LogisticRegression(C=1e6, max_iter=3000).fit(Xc, y_cal).predict_proba(Xh)[:, 1]
d5, lo5, hi5 = U.paired_auc_difference(y, p_pkg, p5, n_boot=U.pick(1000, 200))
print(f"five characteristics: AUC {U.auc(y, p5):.4f}, Brier {U.brier(y, p5):.4f}; "
      f"package minus this card {d5:+.4f} ({lo5:+.4f} to {hi5:+.4f})")

# %% [markdown]
# **Look at.** The comparison is on the validator's rows, with the same map in front of the package that the
# report recommends. "Within noise" is a statement about these 10,000 rows; it is not a claim that the two
# models are equal everywhere, and the subgroup checks of Lab 1.4 apply to the scorecard too.
#
# ## Checkpoint
#
# <details><summary>1 · Why must each characteristic be monotone before it gets points?</summary>
# Because the points are read as reasons. A bin pattern that goes up and down would tell an applicant that
# a larger instalment share helped them, which no officer could defend and which is usually noise.</details>
#
# <details><summary>2 · An applicant scores 520. How many points would double their odds of repaying?</summary>
# Twenty, by construction: 540 stands for twice the odds of 520, whatever the starting score.</details>
#
# <details><summary>3 · The scorecard's AUC is 0.003 lower. Why is that not a reason to keep the boosted model?</summary>
# The paired interval runs from about -0.009 to +0.015: the difference cannot be told from noise, and the
# scorecard gives reasons that are exact rather than estimated.</details>
#
# ## Carry forward
#
# A benchmark, not a replacement: the report says the boosted model's advantage is not shown on these rows.
# Lab 1.4 continues with the package's Platt-repaired probabilities.
