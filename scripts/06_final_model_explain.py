"""
Step 10a: final ArmNet ensemble on ALL HER2-negative patients + Integrated Gradients.

Hyperparameters: the most frequent (dropout, weight decay) chosen by inner CV across the
outer folds (results/tuning_choices.csv).

Biological sanity checks (hypotheses fixed BEFORE looking at the results):
  PEMBRO     benefit should load on T-cell / IFN-γ / checkpoint genes (CD8 T effector,
             Immune Checkpoint, APM signatures from Mariathasan et al. 2018).
  VELI_CARBO benefit should load on DNA-damage-repair / proliferation genes (DDR,
             homologous recombination, Fanconi, cell cycle).
Test: mean |attribution| of the set vs 10,000 random gene sets of the same size.

The analysis lives in `armbenefit.pipeline.explain.explain`, shared with the Nextflow pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from armbenefit.data.cohort import benefit_cohort
from armbenefit.data.imvigor210 import signature_genes
from armbenefit.data.ispy2 import load_ispy2
from armbenefit.pipeline.explain import explain

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "PEMBRO": ["CD 8 T effector", "Immune Checkpoint", "APM"],
    "VELI_CARBO": ["DDR", "Homologous recombination", "Fanconi", "Cell cycle"],
}


def main() -> None:
    clin, expr, arms = benefit_cohort(*load_ispy2())
    tune = pd.read_csv(ROOT / "results" / "tuning_choices.csv")
    do, wd = tune[tune.model == "ArmNet"][["dropout", "weight_decay"]].mode().iloc[0]
    print(f"final hyperparameters (mode over outer folds): dropout={do}, weight_decay={wd}")
    sigs = signature_genes()
    gene_sets = {arm: {s: sigs[s] for s in names} for arm, names in SETS.items()}
    (ROOT / "artifacts").mkdir(exist_ok=True)
    info = explain(clin, expr, arms, ROOT / "results", ROOT / "docs" / "figures",
                   dropout=float(do), weight_decay=float(wd), explain_arms=list(SETS),
                   gene_sets=gene_sets, model_path=ROOT / "artifacts" / "armnet_final.pt")
    print(info)


if __name__ == "__main__":
    main()
