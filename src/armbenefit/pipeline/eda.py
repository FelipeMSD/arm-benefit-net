"""
Cohort summary: patients and pCR by arm × subtype, platform × arm, and a PCA batch check.

Why PCA by platform? Batch effects usually dominate the first principal components of
expression data (Leek et al. 2010). We also quantify the residual platform signal as the
cross-validated AUC for predicting the platform from the top 10 PCs (0.5 = no signal).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402

PLATFORM_COLORS = ["#2ca02c", "#9467bd", "#8c564b", "#e377c2"]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (better than Wald for small n)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def cohort_summary(clin: pd.DataFrame, expr: pd.DataFrame, out_dir: Path, fig_dir: Path | None = None,
                   control: str = "CTRL", platform_label: str = "platform") -> dict:
    out_dir = Path(out_dir)
    fig_dir = Path(fig_dir) if fig_dir else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    expr = expr.loc[:, expr.notna().all()]      # drop genes with missing values (label-free filter)

    rows = []
    for (arm, sub), g in clin.groupby(["arm_code", "subtype"]):
        k, n = int(g.pcr.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rows.append(dict(arm=arm, subtype=sub, n=n, pcr_n=k, pcr_rate=k / n, ci_lo=lo, ci_hi=hi))
    t1 = pd.DataFrame(rows)
    t1.to_csv(out_dir / "table1_cohort.csv", index=False, float_format="%.3f", lineterminator="\n")
    pd.crosstab(clin.arm_code, clin.platform).to_csv(out_dir / "table_platform_by_arm.csv", lineterminator="\n")

    her2neg = clin[clin.her2.eq(0)]
    order = her2neg.groupby("arm_code").pcr.mean().sort_values().index
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, sub in enumerate(["HR+HER2-", "TNBC"]):
        sub_df = her2neg[her2neg.subtype == sub]
        rates, los, his = [], [], []
        for arm in order:
            g = sub_df[sub_df.arm_code == arm]
            k, n = int(g.pcr.sum()), len(g)
            lo, hi = wilson_ci(k, n)
            rates.append(k / n if n else np.nan)
            los.append(lo)
            his.append(hi)
        y = np.arange(len(order)) + (i - 0.5) * 0.35
        rates, los, his = map(np.array, (rates, los, his))
        ax[0].errorbar(rates, y, xerr=[rates - los, his - rates], fmt="o", capsize=2,
                       label=sub, color=["#1f77b4", "#d62728"][i])
    ax[0].set_yticks(np.arange(len(order)), order)
    ax[0].set_xlabel("pCR rate (95% Wilson CI)")
    ax[0].set_title("a  pCR by arm, HER2-negative disease")
    if (her2neg.arm_code == control).any():
        ax[0].axvline(her2neg[her2neg.arm_code == control].pcr.mean(), ls=":", c="grey")
    ax[0].legend(frameon=False)

    z = ((expr - expr.mean()) / expr.std().replace(0, 1)).fillna(0)
    pcs = PCA(n_components=2, random_state=0).fit(z.values)
    sc = pcs.transform(z.values)
    platforms = sorted(clin.platform.unique())
    for plat, c in zip(platforms, PLATFORM_COLORS):
        m = (clin.platform == plat).values
        ax[1].scatter(sc[m, 0], sc[m, 1], s=6, alpha=0.6, c=c, label=f"{plat} (n={m.sum()})")
    ev = pcs.explained_variance_ratio_ * 100
    ax[1].set_xlabel(f"PC1 ({ev[0]:.1f}%)")
    ax[1].set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    ax[1].set_title(f"b  Expression PCA by {platform_label}")
    ax[1].legend(frameon=False, markerscale=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_cohort.png", dpi=200)
    plt.close(fig)

    summary = dict(n_patients=int(len(clin)), n_genes_complete=int(expr.shape[1]),
                   n_arms=int(clin.arm_code.nunique()), pcr_rate=float(clin.pcr.mean()),
                   platforms={p: int((clin.platform == p).sum()) for p in platforms})
    if len(platforms) == 2:
        pcs10 = PCA(n_components=min(10, z.shape[1], z.shape[0] - 1), random_state=0).fit_transform(z.values)
        auc = cross_val_score(LogisticRegression(max_iter=2000), pcs10,
                              (clin.platform == platforms[1]).astype(int), cv=5, scoring="roc_auc")
        summary.update(platform_auc_top10_pcs=float(auc.mean()), platform_auc_sd=float(auc.std()))
    (out_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
