"""
Evaluation of gathered out-of-fold predictions: prediction, calibration, benefit and policy value.

Input: the out-of-fold predictions of every (repeat, fold, model), as written by
`benchmark.run_fold`. Each patient has one prediction per repeat; we average them over
repeats (repeated-CV averaging reduces split-to-split noise) and report the SD across repeats.
Arms and models are read from the data, so the same code evaluates I-SPY2 and the synthetic
test trial. The first arm column is the control.

Outputs (aggregate only, no patient-level data):
  table2_prediction.csv, table3_benefit.csv, table3b_benefit_beyond_clinical.csv,
  table4_policy.csv, fig2_prediction.png, fig3_benefit.png, fig4_policy.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from armbenefit.eval.metrics import (benefit_interaction, bootstrap_ci,  # noqa: E402
                                     c_for_benefit, policy_value, summarise_predictions)
from armbenefit.pipeline.benchmark import META, MODELS as MODEL_ORDER  # noqa: E402

COLORS = dict(zip(MODEL_ORDER, ["#7f7f7f", "#1f77b4", "#aec7e8", "#2ca02c", "#ff7f0e",
                                "#d62728", "#9467bd"]))


def arms_and_models(oof: pd.DataFrame) -> tuple[list[str], list[str]]:
    arms = [c[2:] for c in oof.columns if c.startswith("p_") and c != "p_factual"]
    models = [m for m in MODEL_ORDER if m in set(oof.model)]
    return arms, models


def averaged(oof: pd.DataFrame) -> pd.DataFrame:
    arms, _ = arms_and_models(oof)
    pcols = [f"p_{a}" for a in arms]
    avg = oof.groupby(["model", oof.index])[pcols].mean()
    avg = avg.reset_index(level=0).join(oof.groupby(level=0)[META].first())
    avg["p_factual"] = avg[pcols].to_numpy()[np.arange(len(avg)), avg.arm_idx.to_numpy()]
    return avg


def prediction_table(oof, avg, arms, models, n_boot=1000) -> pd.DataFrame:
    pcols = [f"p_{a}" for a in arms]
    rows = []
    for m in models:
        d = avg[avg.model == m]
        s = summarise_predictions(d.pcr.to_numpy(), d.p_factual.to_numpy(), n_boot=n_boot)
        per_rep = [roc_auc_score(r.pcr, r[pcols].to_numpy()[np.arange(len(r)), r.arm_idx])
                   for _, r in oof[oof.model == m].groupby("rep")]
        rows.append(dict(model=m, **s, auc_sd_repeats=np.std(per_rep), n=len(d)))
    return pd.DataFrame(rows)


def benefit_table(avg, arms, models, n_boot=200) -> pd.DataFrame:
    ctrl = arms[0]
    rows = []
    for m in models:
        d = avg[avg.model == m]
        for arm in arms[1:]:
            s = d[d.arm_code.isin([ctrl, arm])]
            y, t = s.pcr.to_numpy(), (s.arm_code == arm).to_numpy().astype(int)
            tau = (s[f"p_{arm}"] - s[f"p_{ctrl}"]).to_numpy()
            strata = s.stratum.to_numpy()
            inter = benefit_interaction(y, t, tau, strata)
            cfb = c_for_benefit(y, t, tau, strata)
            lo, hi = bootstrap_ci(lambda yy, tt, ta, ss: c_for_benefit(yy, tt, ta, ss),
                                  y, t, tau, strata, n_boot=n_boot)
            rows.append(dict(model=m, arm=arm, n_treated=int(t.sum()), n_ctrl=int((1 - t).sum()),
                             mean_pred_benefit=tau[t == 1].mean(), **inter,
                             c_benefit=cfb, c_benefit_lo=lo, c_benefit_hi=hi))
    out = pd.DataFrame(rows)
    out["q_bh"] = multipletests(out.p, method="fdr_bh")[1]      # multiple comparisons
    return out


def added_value_table(avg, arms, models) -> pd.DataFrame:
    """Does a genomic model's predicted benefit add information BEYOND the clinical model's?

    Among patients randomised to arm a or control:
      logit P(pCR) = β0 + β1·t + β2·τ̂_clin + β3·t·τ̂_clin + β4·τ̂_gen + β5·t·τ̂_gen + strata
    β5 (per SD of τ̂_gen) tests whether genomic benefit modifies the treatment effect after
    allowing the clinical (subtype-level) benefit to do so. Both τ̂ are out-of-fold.
    """
    if "Clinical-LR" not in models:
        return pd.DataFrame()
    ctrl = arms[0]
    clin = avg[avg.model == "Clinical-LR"]
    rows = []
    for m in [x for x in models if x != "Clinical-LR"]:
        d = avg[avg.model == m]
        for arm in arms[1:]:
            s = d[d.arm_code.isin([ctrl, arm])]
            c = clin.loc[s.index]
            t = (s.arm_code == arm).to_numpy().astype(float)
            tg = (s[f"p_{arm}"] - s[f"p_{ctrl}"]).to_numpy()
            tc = (c[f"p_{arm}"] - c[f"p_{ctrl}"]).to_numpy()
            tg, tc = (tg - tg.mean()) / (tg.std() + 1e-12), (tc - tc.mean()) / (tc.std() + 1e-12)
            S = pd.get_dummies(s.stratum, drop_first=True, dtype=float).to_numpy()
            X = sm.add_constant(np.column_stack([t, tc, t * tc, tg, t * tg, S]))
            fit = sm.GLM(s.pcr.to_numpy(), X, family=sm.families.Binomial()).fit()
            b, se = fit.params[5], fit.bse[5]
            rows.append(dict(model=m, arm=arm, beta_added=b, ci_lo=b - 1.96 * se,
                             ci_hi=b + 1.96 * se, p=fit.pvalues[5]))
    out = pd.DataFrame(rows)
    out["q_bh"] = multipletests(out.p, method="fdr_bh")[1]
    return out


def policy_table(avg, arms, models, n_boot=1000, control_name: str | None = None) -> pd.DataFrame:
    """Policy value by Hájek IPW, with propensity = P(arm | HR × MP stratum) estimated empirically.

    Reference strategies: everyone gets the control, and everyone gets each of the two
    experimental arms with the highest observed pCR rate.
    """
    ctrl, pcols = arms[0], [f"p_{a}" for a in arms]
    base = avg[avg.model == models[0]]
    prop_tab = pd.crosstab(base.stratum, base.arm_code, normalize="index")
    rng = np.random.default_rng(0)
    rows = []

    def evaluate(name, d, rec):
        y, arm = d.pcr.to_numpy(), d.arm_code.to_numpy()
        prop = np.array([prop_tab.loc[s, a] for s, a in zip(d.stratum, arm)])
        v = policy_value(y, arm, rec, prop)
        n = len(d)
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            boots.append(policy_value(y[i], arm[i], rec[i], prop[i]))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        share = pd.Series(rec).value_counts(normalize=True).round(2).to_dict()
        rows.append(dict(strategy=name, value=v, lo=lo, hi=hi, n_concordant=int((arm == rec).sum()),
                         recommendation_mix=str(share)))

    evaluate(f"All control ({control_name or ctrl})", base, np.full(len(base), ctrl))
    top = base[base.arm_code != ctrl].groupby("arm_code").pcr.mean().sort_values(ascending=False)
    for arm in top.index[:2]:
        evaluate(f"All {arm}", base, np.full(len(base), arm))
    for m in models:
        d = avg[avg.model == m]
        rec = np.array(arms)[d[pcols].to_numpy().argmax(1)]
        evaluate(f"Model: {m}", d, rec)
    return pd.DataFrame(rows)


def figures(pred, ben, pol, avg, models, fig_dir: Path, label: str = "") -> list[Path]:
    fig_dir = Path(fig_dir)
    paths = []
    n = int(pred.n.iloc[0]) if len(pred) else 0
    # Fig 2: AUC forest + calibration curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, r in pred.iterrows():
        ax[0].errorbar(r.auc, i, xerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt="o",
                       color=COLORS[r.model], capsize=3)
    ax[0].set_yticks(range(len(pred)), pred.model)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("AUC for pCR under the received arm (95% CI)")
    ax[0].set_title(f"a  Discrimination ({label}n={n})")
    for m in [x for x in ["Clinical-LR", "Ridge-S", "LGBM-S", "ArmNet-Ens5"] if x in models]:
        d = avg[avg.model == m]
        bins = pd.qcut(d.p_factual, 8, duplicates="drop")
        g = d.groupby(bins, observed=True).agg(p=("p_factual", "mean"), o=("pcr", "mean"))
        ax[1].plot(g.p, g.o, "o-", color=COLORS[m], label=m, ms=4)
    ax[1].plot([0, 1], [0, 1], ":", c="grey")
    ax[1].set_xlabel("Predicted pCR probability")
    ax[1].set_ylabel("Observed pCR rate")
    ax[1].set_title("b  Calibration (octiles)")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    paths.append(fig_dir / "fig2_prediction.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # Fig 3: interaction β and c-for-benefit per arm
    sel = [m for m in ["Clinical-LR", "Ridge-T", "LGBM-S", "ArmNet-Ens5"] if m in models] or models
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for j, m in enumerate(sel):
        b = ben[ben.model == m].reset_index(drop=True)
        yy = np.arange(len(b)) + (j - (len(sel) - 1) / 2) * 0.18
        ax[0].errorbar(b.beta_int, yy, xerr=[b.beta_int - b.ci_lo, b.ci_hi - b.beta_int], fmt="o",
                       ms=4, capsize=2, color=COLORS[m], label=m)
        ax[1].errorbar(b.c_benefit, yy, xerr=[b.c_benefit - b.c_benefit_lo, b.c_benefit_hi - b.c_benefit],
                       fmt="o", ms=4, capsize=2, color=COLORS[m])
    arm_labels = ben[ben.model == sel[0]].arm.tolist()
    for a_, lab, ref in [(ax[0], "Interaction β per SD of predicted benefit (log-odds)", 0),
                         (ax[1], "c-for-benefit (95% bootstrap CI)", 0.5)]:
        a_.set_yticks(range(len(arm_labels)), arm_labels)
        a_.axvline(ref, c="grey", ls=":")
        a_.set_xlabel(lab)
        a_.invert_yaxis()
    ax[0].set_title("a  Does predicted benefit modify the observed effect?")
    ax[1].set_title("b  Discrimination of benefit")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    paths.append(fig_dir / "fig3_benefit.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # Fig 4: policy value
    fig, ax = plt.subplots(figsize=(7, 4.2))
    p = pol.reset_index(drop=True)
    ax.errorbar(p.value, range(len(p)), xerr=[p.value - p.lo, p.hi - p.value], fmt="o", capsize=3, c="k")
    ax.set_yticks(range(len(p)), p.strategy)
    ax.invert_yaxis()
    ax.set_xlabel("Estimated pCR rate if the strategy were followed (IPW, 95% CI)")
    ax.set_title(f"Policy value{', ' + label.rstrip(', ') if label else ''}")
    fig.tight_layout()
    paths.append(fig_dir / "fig4_policy.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)
    return paths


def evaluate_all(oof: pd.DataFrame, out_dir: Path, fig_dir: Path | None = None, label: str = "",
                 n_boot: int = 1000, control_name: str | None = None) -> dict[str, pd.DataFrame]:
    """Compute and write every table and figure. Returns the tables."""
    out_dir = Path(out_dir)
    fig_dir = Path(fig_dir) if fig_dir else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    arms, models = arms_and_models(oof)
    avg = averaged(oof)
    tables = {
        "table2_prediction": prediction_table(oof, avg, arms, models, n_boot=n_boot),
        "table3_benefit": benefit_table(avg, arms, models, n_boot=max(50, n_boot // 5)),
        "table3b_benefit_beyond_clinical": added_value_table(avg, arms, models),
        "table4_policy": policy_table(avg, arms, models, n_boot=n_boot, control_name=control_name),
    }
    fmt = {"table2_prediction": "%.3f", "table4_policy": "%.3f"}
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, float_format=fmt.get(name, "%.4f"), lineterminator="\n")
    figures(tables["table2_prediction"], tables["table3_benefit"], tables["table4_policy"],
            avg, models, fig_dir, label)
    return tables
