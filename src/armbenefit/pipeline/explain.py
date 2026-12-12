"""
Final ArmNet ensemble on all patients + Integrated Gradients for arm-specific benefit.

What we explain: the predicted BENEFIT of arm a over control, on the logit scale,
    f_a(x) = logit_a(x) − logit_control(x),
averaged over the ensemble members. Integrated Gradients (Sundararajan et al., 2017)
attributes f_a(x) − f_a(baseline) to each input gene. Baseline = all zeros = the average
training patient (inputs are z-scored). IG satisfies "completeness", and we report the
numerical error (convergence delta).

The model is trained on all patients, so attributions DESCRIBE the fitted model; they are
not an independent validation of it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from captum.attr import IntegratedGradients  # noqa: E402
from torch import nn  # noqa: E402

from armbenefit.eval.cv import FoldPreprocessor, clinical_matrix  # noqa: E402
from armbenefit.models.nets import TorchArmModel  # noqa: E402


class Benefit(nn.Module):
    """Wraps the ensemble: input x (genes + clinical) -> ensemble-mean benefit logit of arm k vs control."""

    def __init__(self, nets: list[nn.Module], k: int):
        super().__init__()
        self.nets, self.k = nn.ModuleList(nets), k

    def forward(self, x):
        out = [m(x) for m in self.nets]
        return torch.stack([o[:, self.k] - o[:, 0] for o in out]).mean(0)


def set_test(attr_abs: pd.Series, genes: list[str], rng, n_perm: int = 10_000) -> dict:
    """Mean |attribution| of a gene set vs random gene sets of the same size (one-sided)."""
    genes = [g for g in genes if g in attr_abs.index]
    if not genes:
        return dict(n_in_model=0, obs=np.nan, p_perm=np.nan)
    obs = attr_abs[genes].mean()
    vals = attr_abs.to_numpy()
    null = np.array([vals[rng.choice(len(vals), len(genes), replace=False)].mean() for _ in range(n_perm)])
    return dict(n_in_model=len(genes), genes=",".join(genes), obs=obs,
                null_mean=null.mean(), p_perm=(1 + (null >= obs).sum()) / (n_perm + 1))


def explain(clin: pd.DataFrame, expr: pd.DataFrame, arms: list[str], out_dir: Path,
            fig_dir: Path | None = None, dropout: float = 0.6, weight_decay: float = 1e-2,
            top_k: int = 2000, explain_arms: list[str] | None = None,
            gene_sets: dict[str, dict[str, list[str]]] | None = None, n_seeds: int = 5,
            seed: int = 2026, n_steps: int = 64, n_perm: int = 10_000,
            model_path: Path | None = None) -> dict:
    """Fit the final ensemble, run IG for `explain_arms`, write tables and figure 5.

    explain_arms defaults to the two experimental arms with the highest observed pCR.
    gene_sets maps arm -> {signature name -> genes} for pre-registered enrichment tests.
    """
    out_dir = Path(out_dir)
    fig_dir = Path(fig_dir) if fig_dir else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if explain_arms is None:
        rates = clin[clin.arm_code != arms[0]].groupby("arm_code").pcr.mean().sort_values(ascending=False)
        explain_arms = list(rates.index[:2])

    pp = FoldPreprocessor(top_k=min(top_k, expr.shape[1])).fit(expr)
    G = pp.transform(expr)
    C = clinical_matrix(clin, arms, include_arm=False)
    model = TorchArmModel(len(arms), "armnet", dropout=dropout, weight_decay=weight_decay,
                          n_seeds=n_seeds, seed=seed)
    model.fit(G, C, clin.arm_idx.to_numpy(), clin.pcr.astype(int).to_numpy())
    if model_path:
        torch.save(dict(states=[m.state_dict() for m in model.models], genes=list(pp.genes_),
                        mean=pp.mean_, std=pp.std_, arms=arms, dropout=dropout,
                        weight_decay=weight_decay), model_path)

    X = torch.from_numpy(np.column_stack([G, C]).astype(np.float32))
    rng = np.random.default_rng(0)
    rows_top, rows_set, weights, deltas_out = [], [], {}, {}
    fig, axes = plt.subplots(1, len(explain_arms), figsize=(6 * len(explain_arms), 5), squeeze=False)
    for ax, arm, letter in zip(axes[0], explain_arms, "abcdefgh"):
        k = arms.index(arm)
        ig = IntegratedGradients(Benefit(model.models, k))
        attrs, deltas = [], []
        for chunk in torch.split(X, 64):
            a, d = ig.attribute(chunk, baselines=torch.zeros_like(chunk), n_steps=n_steps,
                                return_convergence_delta=True)
            attrs.append(a.detach().numpy())
            deltas.append(d.detach().numpy())
        A = np.concatenate(attrs)[:, : G.shape[1]]                       # gene columns only
        deltas_out[arm] = float(np.abs(np.concatenate(deltas)).max())
        signed = pd.Series(A.mean(0), index=pp.genes_)
        absval = pd.Series(np.abs(A).mean(0), index=pp.genes_)
        weights[arm] = signed
        top = absval.sort_values(ascending=False).head(25)
        for g in top.index:
            rows_top.append(dict(arm=arm, gene=g, mean_abs_attr=absval[g], mean_signed_attr=signed[g]))
        for name, genes in (gene_sets or {}).get(arm, {}).items():
            rows_set.append(dict(arm=arm, signature=name, **set_test(absval, genes, rng, n_perm)))
        t15 = top.head(15)[::-1]
        ax.barh(t15.index, [signed[g] for g in t15.index],
                color=["#d62728" if signed[g] > 0 else "#1f77b4" for g in t15.index])
        ax.set_xlabel(f"Mean IG attribution to {arm} benefit (logit)")
        ax.set_title(f"{letter}  Top genes driving predicted {arm} benefit")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_explainability.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows_top).to_csv(out_dir / "table5_ig_top_genes.csv", index=False, float_format="%.4g", lineterminator="\n")
    if rows_set:
        pd.DataFrame(rows_set).to_csv(out_dir / "table5b_geneset_tests.csv", index=False, float_format="%.4g", lineterminator="\n")
    pd.DataFrame(weights).to_csv(out_dir / "benefit_signature_weights.csv", float_format="%.5g", lineterminator="\n")
    return dict(explain_arms=explain_arms, ig_completeness_error=deltas_out,
                dropout=dropout, weight_decay=weight_decay)
