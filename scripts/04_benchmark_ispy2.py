"""
Step 4–7: nested cross-validated benchmark on HER2-negative I-SPY2.

Cohort: HER2-negative patients (n = 741), 8 arms sharing ONE control arm.
For each outer fold (5-fold, stratified by arm × subtype × pCR, repeated over seeds):
  1. FoldPreprocessor: top-2000 most variable genes + z-scoring, fitted on training only.
  2. Torch models: (dropout, weight decay) chosen by inner 3-fold CV on the training fold.
  3. Every model predicts P(pCR) under ALL 8 arms for the held-out patients.

Each fold is `armbenefit.pipeline.benchmark.run_fold`. Here it runs in a loop; the Nextflow
pipeline runs the same function as one task per fold, in parallel.

Out-of-fold predictions (patient-level) go to data_processed/ (git-ignored).
Aggregate results go to results/.

Usage:  python scripts/04_benchmark_ispy2.py [--repeats 3] [--quick]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from armbenefit.data.cohort import benefit_cohort
from armbenefit.data.ispy2 import load_ispy2
from armbenefit.pipeline.benchmark import run_fold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_processed"


def main(repeats: int, quick: bool, n_splits: int = 5) -> None:
    clin, expr, arms = benefit_cohort(*load_ispy2())
    print(f"HER2-negative cohort: {len(clin)} patients, {expr.shape[1]} genes, arms={arms}")
    oofs, chosen = [], []
    for rep in range(repeats):
        for fold in range(n_splits):
            oof, tune = run_fold(clin, expr, arms, rep, fold, n_splits=n_splits,
                                 top_k=500 if quick else 2000, tune=not quick)
            oofs.append(oof)
            chosen.append(tune)
    oof = pd.concat(oofs)
    OUT.mkdir(exist_ok=True)
    oof.to_csv(OUT / "ispy2_oof_predictions.csv.gz")
    pd.concat(chosen).to_csv(ROOT / "results" / "tuning_choices.csv", index=False)
    print("saved", OUT / "ispy2_oof_predictions.csv.gz", oof.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    main(args.repeats, args.quick)
