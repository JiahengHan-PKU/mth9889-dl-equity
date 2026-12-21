"""Insert the three result blocks after the Figure 12 caption cell and add one clause to the Discussion.
Existing cells are not modified otherwise."""
import json
import sys
import uuid

NB = sys.argv[1]

A_TEXT = r"""Figure 13 and Table 17 repeat the half-nonlinear simulation ($\rho = 0.5$) at higher signal-to-noise ratios, with the label noise set for an oracle IC of 0.05, 0.10 or 0.20 (realised about 0.048, 0.095 and 0.19). At the stock-return level of 0.05 neither MLP catches random-feature ridge within 64 years (0.037 for the wide MLP against 0.038). At 0.10 the wide MLP reaches random-feature ridge at 16 years (0.080 against 0.077), and at 0.20 both MLPs lead from 4 years on (0.163 and 0.157 against 0.155). Ridge levels off at 68% to 71% of the oracle in every setting because it cannot use the nonlinear half of the score. Deep networks win where the signal is strong, and daily stock returns sit at the weak end of this range."""

A_CODE = r"""snr = {"0.05": sim[sim.rho == 0.5]}
for o in ("0.10", "0.20"):                                    # scripts/sim_capacity.py --oracle-ic 0.10 / 0.20
    snr[o] = pd.concat([pd.read_csv(f) for f in sorted(DIAG.glob(f"sim_snr{o}_rep*.csv"))])
snr = pd.concat(snr, names=["level"]).reset_index(level=0)
tab17 = 100 * snr.pivot_table(index=["level", "years"], columns="model", values="test_ic")[list(SIM)].rename(columns=SIM)
tab17["Oracle"] = 100 * snr.groupby(["level", "years"]).oracle_ic.mean()
display(Image(filename=str(JIAHENG_DIR / "figures" / "overnight" / "fig_sim_snr.png"), width=900))
display(tab17.rename_axis(index=["Target oracle IC", "Training years"], columns=None).round(2))"""

A_CAP = r"""*Figure 13. Simulated learning curves at three signal-to-noise ratios, half nonlinear true score ($\rho = 0.5$). Test rank IC of ridge, random-feature ridge (4,096 random Fourier features) and two-layer MLPs of width 64 and 512, in percent of the oracle IC, against the number of training years (252 daily cross-sections of 100 stocks per year), for a target oracle IC of 0.05 (a), 0.10 (b) and 0.20 (c). Penalties and early stopping are chosen on the last 20% of the training days, and every model is scored on 10 fresh years. Points are means over 5 repetitions in (a), the runs of Figure 12(b), and over 3 repetitions in (b) and (c), each with new data and a new teacher network. Error bars are one standard error across the repetitions, and the vertical line marks the eight years of the real training window. The data are synthetic.*

*Table 17. Mean test rank IC behind Figure 13, in units of $10^{-2}$. Target oracle IC is the value that sets the label noise (`scripts/sim_capacity.py --oracle-ic`), and Oracle is the realised mean daily rank IC of the true score with the noisy label. Means over 5 repetitions at 0.05 and over 3 repetitions at 0.10 and 0.20.*"""

B_TEXT = r"""Figure 14 and Table 18 let the true score drift. It rotates between two independent teachers, so that the truths of two days $k$ years apart have correlation $\cos(\pi k / 3D)$, which is 0.5 after $D = 16$ years (slow drift) or $D = 8$ years (fast drift). Models are trained on the most recent window and tested on the 2 years that follow. With drift the learning curves flatten or turn down, and more data stop helping. Under slow drift random-feature ridge reaches 0.028 with 2 years, 0.031 with 4 and 0.029 with 16, and under fast drift it falls from 0.029 with 2 or 4 years to 0.021 with 8. The wide MLP still gains up to 16 years under slow drift but stays below random-feature ridge. Random-feature ridge is the best model at every window, level with ridge at 2 years under slow drift and at 8 years under fast drift, so drift does not open a gap for the deep models."""

B_CODE = r"""drift = {D: pd.concat([pd.read_csv(f) for f in sorted(DIAG.glob(f"sim_drift{D}_rep*.csv"))]) for D in (16, 8)}
drift = pd.concat({D: d[d.years <= D] for D, d in drift.items()}, names=["drift"]).reset_index(level=0)
tab18 = 100 * drift.pivot_table(index=["drift", "years"], columns="model", values="test_ic")[list(SIM)].rename(columns=SIM)
tab18["Oracle"] = 100 * drift.groupby(["drift", "years"]).oracle_ic.mean()
display(Image(filename=str(JIAHENG_DIR / "figures" / "overnight" / "fig_sim_drift.png"), width=900))
display(tab18.sort_index(level=0, ascending=False, sort_remaining=False)
        .rename_axis(index=["Drift (years)", "Training years"], columns=None).round(2))"""

B_CAP = r"""*Figure 14. Simulated learning curves with a stationary and with a drifting truth, half nonlinear true score ($\rho = 0.5$), oracle IC about 0.05. Test rank IC of ridge, random-feature ridge and two-layer MLPs of width 64 and 512, in percent of the oracle IC, against the number of most recent training years (252 daily cross-sections of 100 stocks per year). Panel (a) is the stationary truth of Figure 12(b), scored on 10 fresh years. In (b) and (c) the truth rotates between two teacher networks so that its correlation with itself falls to 0.5 after 16 years (b) or 8 years (c), and models are scored on the 2 years after training. Only windows up to one drift period are shown, because the rotating truth is uncorrelated with itself after 1.5 periods and negatively correlated beyond, so longer windows mix in data whose relation has the opposite sign. Points are means over 5 repetitions, each with new data and new teacher networks, and error bars are one standard error across the repetitions. The vertical line marks the eight years of the real training window. The data are synthetic.*

*Table 18. Mean test rank IC behind panels (b) and (c) of Figure 14, in units of $10^{-2}$, 5 repetitions, windows up to one drift period. Drift is the number of years after which the truth has correlation 0.5 with itself (`scripts/sim_capacity.py --drift-years`, `--test-years 2`), and Oracle is the mean daily rank IC of the current true score with the noisy label over the 2 test years.*"""

C_TEXT = r"""Table 19 checks on the real data whether the relation drifts as fast as in panel (c). Ridge is fitted on a 3-year window ending in year $y$, frozen, and scored on every later year up to 2015, for the 21 baseline features and the full pool of 305 features (`scripts/signal_decay.py`). For the full pool the raw mean IC is 0.026 at a gap of one year, between 0.017 and 0.032 for gaps of 2 to 9 years, and about zero or negative beyond. Raw means by gap mix the age of the model with the year it is tested in, so the last two columns remove test-year fixed effects. Relative to a gap of one year the full-pool effects are $-0.003$ to $0.003$ for gaps of 2 to 4 years and $0.011$ to $0.021$ for gaps of 5 to 9 years. There is no decay up to 9 years, and older models are if anything better, which is consistent with their windows covering the informative years 2003 to 2008. Gaps of 10 years or more come from only 15 pairs, all trained in 2001 to 2005 and tested in 2011 to 2015, and after test-year effects they are within 0.01 of the one-year gap. Fast drift is therefore not what the data show. The slow-drift case of Figure 14(b) is the relevant one, random-feature ridge still leads there, and the low signal-to-noise ratio of Figure 13 remains the main explanation."""

C_CODE = r"""dec = pd.read_csv(DIAG / "signal_decay.csv")                  # scripts/signal_decay.py
raw = dec.pivot_table(index="gap", columns="features", values="ic", aggfunc=["mean", "count"])
fp = dec[dec.features == "full pool 305"]
Z = pd.concat([pd.get_dummies(fp.gap, prefix="gap", dtype=float).drop(columns="gap_1"),
               pd.get_dummies(fp.test_year, prefix="year", dtype=float)], axis=1)
beta = np.linalg.lstsq(Z.values, fp.ic.values, rcond=None)[0]
resid = fp.ic.values - Z.values @ beta
se = np.sqrt(resid @ resid / (len(fp) - Z.shape[1]) * np.diag(np.linalg.inv(Z.values.T @ Z.values)))
k = Z.columns.str.startswith("gap")
fe = pd.DataFrame({"Full pool, gap effect": beta[k], "SE": se[k]}, index=Z.columns[k].str[4:].astype(int))
fe.loc[1, "Full pool, gap effect"] = 0.0                      # reference gap
tab19 = pd.concat([100 * raw["mean"].rename(columns=lambda c: f"{c.capitalize()}, mean IC"),
                   raw["count"]["full pool 305"].rename("Pairs"), 100 * fe.sort_index()], axis=1)
display(tab19.rename_axis(index="Gap (years)").round(2))"""

C_CAP = r"""*Table 19. Decay of frozen ridge models, real data, training windows ending 2001 to 2014 and test years 2002 to 2015 (the holdout 2016 to 2020 is not used). Ridge is fitted on a 3-year window ending in year $y$ and scored, without refitting, on every later year $y + k$ up to 2015, where $k$ is the gap. Mean IC is the daily rank IC with the 5-day FF5 residual label averaged over the days of the test year and then over the pairs with the same gap, in units of $10^{-2}$, for the 21 baseline features and the full pool of 305 features. Pairs is the number of (training year, test year) pairs per gap, the same for both sets. Gap effect is the least-squares coefficient of the gap dummy in a regression of the full-pool pair IC on gap dummies and test-year dummies (105 pairs), in units of $10^{-2}$ relative to a gap of one year, with its conventional OLS standard error (SE). Gaps of 10 to 14 years come only from training years 2001 to 2005 (`scripts/signal_decay.py`).*"""

OLD = "to catch up with random-feature ridge (Figure 12). They gain"
NEW = ("to catch up with random-feature ridge (Figure 12), catching up only when the signal is two to four times "
       "stronger and not under a drifting truth (Figures 13 and 14, Table 19). They gain")


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    c = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": lines}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = json.load(open(NB))
ids = [c.get("id") for c in nb["cells"]]
pos = ids.index("163a12aa") + 1
assert nb["cells"][pos]["id"] == "410bf2b9"
new = [cell("markdown", A_TEXT), cell("code", A_CODE), cell("markdown", A_CAP),
       cell("markdown", B_TEXT), cell("code", B_CODE), cell("markdown", B_CAP),
       cell("markdown", C_TEXT), cell("code", C_CODE), cell("markdown", C_CAP)]
nb["cells"][pos:pos] = new
disc = nb["cells"][-1]
assert disc["id"] == "73d16629"
s = "".join(disc["source"])
assert s.count(OLD) == 1
disc["source"] = s.replace(OLD, NEW).splitlines(keepends=True)
with open(NB, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
    f.write("\n")
print("inserted at", pos, "to", pos + len(new) - 1, "of", len(nb["cells"]))
