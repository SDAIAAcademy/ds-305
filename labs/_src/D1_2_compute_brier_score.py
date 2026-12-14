# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "matplotlib>=3.9", "scikit-learn>=1.6", "lightgbm>=4.5"]
# ///
# %% [markdown]
# # Lab 1.2 · Proper scores and a recalibration map
#
# Day 1 · Session 2 (Proper scores and recalibration maps) · 25 min.
#
# The credit model package ranks applicants reasonably well (AUC 0.755 on the holdout). Credit officers, though, read its
# output as a probability. In AE-201 you drew a calibration plot and calibrated your own model on a
# held-out block. Here you judge someone else's: two proper scores against the simplest honest forecast,
# the reliability bins and what the Brier score is made of, the cause in the metadata, and two maps
# compared as a choice.
#
# **AI policy: AI-off for the first reading of the reliability table.** Write down what it shows before you ask anyone.
#
# **Reference state.** `package/model_default.txt`, the calib and holdout rows. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Write the Brier score and log loss (4')
# - [ ] 2 · Score the package against the base-rate forecast (4')
# - [ ] 3 · Reliability bins, the decomposition and the cause (6')
# - [ ] 4 · Fit Platt and isotonic maps on the calib rows (6')
# - [ ] 5 · Choose a map and name what it cannot repair (5')
# - [ ] ✱ Stretch · Fit both maps on only 500 calib rows and compare them again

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

import json
import numpy as np
import pandas as pd
import lending as U

plt = U.style()
cal, hold = U.load("calib"), U.load("holdout")
p_cal, y_cal = U.p_default(cal), cal["default"].to_numpy()
p, y = U.p_default(hold), hold["default"].to_numpy()
print(f"calib {len(cal):,} rows, holdout {len(hold):,} rows, {y.mean():.1%} of the holdout defaulted")

# %% [markdown]
# ## 1 · Two proper scores (4')
#
# A scoring rule is **proper** when the forecaster gets the best expected score by reporting what they
# believe. Both of these are proper; accuracy at a threshold is not.
#
# - Brier score: `mean((p - y)^2)`, between 0 and 1, lower is better.
# - Log loss: `-mean(y log p + (1 - y) log(1 - p))`, lower is better, and very harsh on a confident miss.
#
# ✏️ **Exercise** · Write both. Clip `p` to `[1e-12, 1 - 1e-12]` in the log loss.

# %%
def brier(y, p) -> float:
    # BEGIN SOLUTION
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))
    # END SOLUTION


def log_loss(y, p) -> float:
    # BEGIN SOLUTION
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    # END SOLUTION

# %%
try:
    b, ll = brier([0, 1, 1], [0.2, 0.7, 0.9]), log_loss([0, 1, 1], [0.2, 0.7, 0.9])
except NotImplementedError:
    brier, log_loss = U.brier, U.log_loss
    b, ll = brier([0, 1, 1], [0.2, 0.7, 0.9]), log_loss([0, 1, 1], [0.2, 0.7, 0.9])
U.check(abs(b - 0.0467) < 1e-3 and abs(ll - 0.2284) < 1e-3, f"toy case: Brier {b:.4f}, log loss {ll:.4f}")

# %% [markdown]
# ## 2 · The package against the base rate (4')
#
# The **base-rate forecast** gives every applicant the default rate of the calib rows. It knows nothing
# about anyone, and it is calibrated on average. A model that loses to it on a proper score is doing harm
# as a probability, whatever its AUC.

# %%
base_rate = y_cal.mean()
const = np.full(len(y), base_rate)
scores = pd.DataFrame({
    "package": {"Brier": brier(y, p), "log loss": log_loss(y, p), "AUC": U.auc(y, p)},
    "base rate": {"Brier": brier(y, const), "log loss": log_loss(y, const), "AUC": 0.5},
}).T.round(4)
print(scores.to_string())
U.check(scores.loc["package", "Brier"] > 2 * scores.loc["base rate", "Brier"], "the package's Brier score is more than twice the base rate's")
U.keep("d1_2_scores", scores.to_dict())

# %% [markdown]
# ## 3 · Reliability bins, the decomposition and the cause (6')
#
# Sort the applicants by predicted probability and cut them into `bins` groups of equal size. In each
# group, compare the **mean predicted** probability with the **observed** default rate.
#
# ✏️ **Exercise** · Return a table with columns `predicted`, `observed`, `n`, one row per bin.
# (`pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)` gives the bin of each row.)

# %%
def reliability(y, p, bins: int = 10) -> pd.DataFrame:
    # BEGIN SOLUTION
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
    # END SOLUTION

# %%
try:
    rel = reliability(y, p)
except NotImplementedError:
    rel = U.reliability(y, p)
print(rel.round(3).to_string(index=False))
U.check(len(rel) == 10 and rel.n.sum() == len(y), "ten bins of 1,000 applicants")
U.check((rel.predicted > rel.observed).all(), "every bin predicts more defaults than it has")
ece = float(np.sum(rel.n * (rel.predicted - rel.observed).abs()) / rel.n.sum())
print(f"expected calibration error (ECE): {ece:.3f}")
reading = "Every bin sits far below the diagonal: the scores rank applicants but overstate the risk about fourfold."

# %% [markdown]
# **What the Brier score is made of.** Murphy's decomposition: Brier = reliability - resolution +
# uncertainty. On the ten bins it holds approximately (exactly only when every row of a bin has the same
# prediction). Then the metadata says why every bin is so high.

# %%
ybar = y.mean()
reliab = float(np.sum(rel.n * (rel.predicted - rel.observed) ** 2) / len(y))
resol = float(np.sum(rel.n * (rel.observed - ybar) ** 2) / len(y))
unc = float(ybar * (1 - ybar))
print(f"reliability {reliab:.4f} | resolution {resol:.4f} | uncertainty {unc:.4f} | "
      f"sum {reliab - resol + unc:.4f} | Brier {brier(y, p):.4f}")
U.check(reliab > resol, "the package loses more to miscalibration than it gains from resolution")

meta = json.loads(U.package_file("metadata.json"))
setting = meta["training_settings"]["rebalanced"]
print("training setting:", setting)
U.check("50/50" in setting, "trained on a 50/50 sample, applied where about 10% default")
# a rebalanced model's odds are inflated by the ratio of the sampling rates: undo it, for intuition only
odds = p / (1 - p) * (base_rate / (1 - base_rate))
p_prior = odds / (1 + odds)
print(f"after the prior correction: mean predicted {p_prior.mean():.3f}, Brier {brier(y, p_prior):.4f}")
U.keep("d1_2_reliability", {"ece": round(ece, 3), "reliability": round(reliab, 4), "resolution": round(resol, 4)})

# %% [markdown]
# ## 4 · Two maps, fitted on the calib rows (6')
#
# A recalibration map sits after the model. **Platt scaling** is a one-feature logistic regression of the
# outcome on the logit of the score: two parameters, a smooth curve. **Isotonic regression** fits any
# non-decreasing step function: flexible, hungrier for rows.
#
# ✏️ **Exercise** · Fit Platt scaling on `p_cal, y_cal` and return a function that maps new scores to
# probabilities. (`LogisticRegression(C=1e6)` is an unpenalised fit; `U.logit` clips and transforms.)
# Isotonic regression comes from the helper.

# %%
from sklearn.linear_model import LogisticRegression


def fit_platt(p, y):
    # BEGIN SOLUTION
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(U.logit(p).reshape(-1, 1), np.asarray(y))
    return lambda q: lr.predict_proba(U.logit(q).reshape(-1, 1))[:, 1]
    # END SOLUTION

# %%
try:
    platt = fit_platt(p_cal, y_cal)
except NotImplementedError:
    platt = U.fit_platt(p_cal, y_cal)
iso = U.fit_isotonic(p_cal, y_cal)
p_platt, p_iso = platt(p), iso(p)


def score(q):
    return {"Brier": U.brier(y, q), "log loss": U.log_loss(y, q), "ECE": U.ece(y, q), "AUC": U.auc(y, q),
            "mean predicted": float(np.mean(q))}


table = pd.DataFrame({"raw": score(p), "Platt": score(p_platt), "isotonic": score(p_iso),
                      "base rate": score(const)}).T.round(4)
print(table.to_string())
U.check(table.loc["Platt", "Brier"] < table.loc["base rate", "Brier"], "after Platt, the package beats the base rate")
U.check(abs(table.loc["Platt", "AUC"] - table.loc["raw", "AUC"]) < 1e-6, "a monotone map leaves the AUC exactly where it was")
U.keep("d1_2_table", table.to_dict())

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="perfect calibration")
for name, q in (("raw", p), ("Platt", p_platt), ("isotonic", p_iso)):
    r = U.reliability(y, q)
    ax.plot(r.predicted, r.observed, marker="o", label=name)
ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed default rate"); ax.legend(frameon=False)
ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9); ax.set_title("Holdout reliability, before and after", loc="left")
plt.show()

# %% [markdown]
# ## 5 · Choose, and name what no map repairs (5')
#
# ✏️ **Exercise** · Return the map you recommend, one sentence of reasons that cites a number from `table`,
# and the list of problems a map of the score **cannot** repair, chosen from `candidates`.

# %%
candidates = ["the 50/50 inflation of every probability", "the ranking (AUC)",
              "a group whose risk differs at the same score", "drift after the calib rows were drawn"]


def choose(table: pd.DataFrame) -> tuple[str, str, list[str]]:
    # BEGIN SOLUTION
    why = (f"log loss {table.loc['Platt', 'log loss']:.4f} against {table.loc['isotonic', 'log loss']:.4f} for isotonic: "
           "as good, with two parameters instead of a step function, so it is steadier on a new batch")
    return "Platt", why, candidates[1:]
    # END SOLUTION

# %%
try:
    method, why, cannot = choose(table)
except NotImplementedError:
    method, why, cannot = "Platt", "reference choice", candidates[1:]
print(method, "|", why)
print("no map repairs:", "; ".join(cannot))
U.check(method in ("Platt", "isotonic"), "a method is chosen; the reference repair in later labs is Platt on the calib rows")
U.check(set(cannot) == set(candidates[1:]), "a map fixes the level only: not the ranking, not a group it cannot see, not later drift")

# %% [markdown]
# **Stretch, done.** With 500 calib rows, isotonic has few rows per step.

# %%
rng = np.random.default_rng(U.SEED)
small = rng.choice(len(cal), 500, replace=False)
pl500, is500 = U.fit_platt(p_cal[small], y_cal[small]), U.fit_isotonic(p_cal[small], y_cal[small])
print(f"500 calib rows: Brier Platt {U.brier(y, pl500(p)):.4f}, isotonic {U.brier(y, is500(p)):.4f}; "
      f"log loss Platt {U.log_loss(y, pl500(p)):.4f}, isotonic {U.log_loss(y, is500(p)):.4f}")

# %% [markdown]
# **Look at.** The AUC did not move: a map changes what a score *means*, not who ranks above whom. The
# prior correction and the Platt map both remove the 50/50 inflation; only the map is fitted on rows set
# aside for it, so only the map goes in the report.
#
# ## Checkpoint
#
# <details><summary>1 · Why is accuracy at 0.5 not a proper score?</summary>
# It only asks which side of 0.5 a forecast is on. A forecaster who reports 0.51 where they believe 0.9
# loses nothing, so it does not reward honest probabilities.</details>
#
# <details><summary>2 · Isotonic is as good as Platt on 10,000 calib rows. When would you still pick Platt?</summary>
# When the calibration set is small or the map must travel to a later batch: two parameters overfit less
# than a step function.</details>
#
# <details><summary>3 · Which term of the Brier decomposition can no model change?</summary>
# Uncertainty: it depends only on the base rate. Recalibration removes most of the reliability term;
# resolution is what the ranking buys.</details>
#
# ## Carry forward
#
# The reference repair is `U.recalibrated(df)`: Platt fitted on the calib rows. Every later lab uses it.
