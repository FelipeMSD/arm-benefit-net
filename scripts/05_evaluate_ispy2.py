"""
Step 5–7 evaluation: prediction, calibration, benefit and policy value (Tables 2–4, Figures 2–4).

Input: data_processed/ispy2_oof_predictions.csv.gz (from 04_benchmark_ispy2.py).
The analysis lives in `armbenefit.pipeline.evaluate.evaluate_all`, shared with the Nextflow
pipeline (bin/armbenefit_evaluate.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from armbenefit.pipeline.evaluate import evaluate_all

ROOT = Path(__file__).resolve().parents[1]


def main(path: Path) -> None:
    oof = pd.read_csv(path, index_col=0)
    oof.index = oof.index.astype(str)
    tables = evaluate_all(oof, ROOT / "results", ROOT / "docs" / "figures",
                          label="HER2−, ", control_name="paclitaxel")
    pd.set_option("display.width", 200)
    print(tables["table2_prediction"][["model", "auc", "auc_lo", "auc_hi", "auc_sd_repeats",
                                       "brier", "cal_slope"]].round(3))
    print(tables["table4_policy"][["strategy", "value", "lo", "hi", "n_concordant"]].round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=str(ROOT / "data_processed" / "ispy2_oof_predictions.csv.gz"))
    main(Path(ap.parse_args().oof))
