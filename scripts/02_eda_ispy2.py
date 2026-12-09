"""
Step 2b: exploratory analysis of I-SPY2-990 (Table 1, Figure 1, platform batch check).

The analysis itself lives in `armbenefit.pipeline.eda.cohort_summary`, shared with the
Nextflow pipeline (bin/armbenefit_cohort_summary.py). This script runs it on the full
downloaded cohort.

Outputs (aggregate only): results/table1_cohort.csv, results/table_platform_by_arm.csv,
results/cohort_summary.json, docs/figures/fig1_cohort.png
"""

from __future__ import annotations

import json
from pathlib import Path

from armbenefit.data.ispy2 import load_ispy2
from armbenefit.pipeline.eda import cohort_summary

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    clin, expr = load_ispy2()
    summary = cohort_summary(clin, expr, ROOT / "results", ROOT / "docs" / "figures",
                             platform_label="Agilent platform")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
