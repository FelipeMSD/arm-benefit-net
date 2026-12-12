"""
The tidy cohort format shared by the scripts, the Nextflow pipeline and the test data.

A cohort is two files:
  <id>.clinical.csv          one row per patient. Required columns: patient_id, hr, her2,
                             mp, pcr, arm_code, platform (subtype is derived if missing).
  <id>.expression.tsv.gz     genes × patients log-expression matrix (first column = gene).

Keeping one small, documented format lets every downstream step (summary, benchmark,
evaluation) work the same on the real I-SPY2 data and on synthetic test data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["hr", "her2", "mp", "pcr", "arm_code", "platform"]


def add_subtype(clin: pd.DataFrame) -> pd.DataFrame:
    clin = clin.copy()
    clin["subtype"] = np.select(
        [clin.her2.eq(1) & clin.hr.eq(1), clin.her2.eq(1) & clin.hr.eq(0),
         clin.her2.eq(0) & clin.hr.eq(1), clin.her2.eq(0) & clin.hr.eq(0)],
        ["HR+HER2+", "HR-HER2+", "HR+HER2-", "TNBC"], default="NA")
    return clin


def write_cohort(clin: pd.DataFrame, expr: pd.DataFrame, prefix: str | Path) -> tuple[Path, Path]:
    """Write clinical (patients as rows) and expression (genes × patients) for one cohort."""
    prefix = Path(prefix)
    c_path = prefix.with_name(prefix.name + ".clinical.csv")
    e_path = prefix.with_name(prefix.name + ".expression.tsv.gz")
    clin.rename_axis("patient_id").to_csv(c_path, lineterminator="\n")
    expr.T.rename_axis("gene").to_csv(e_path, sep="\t", float_format="%.5g", lineterminator="\n")
    return c_path, e_path


def read_cohort(clinical: str | Path, expression: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a tidy cohort; return (clinical, expression as patients × genes), aligned."""
    clin = pd.read_csv(clinical, index_col="patient_id")
    clin.index = clin.index.astype(str)
    missing = [c for c in REQUIRED if c not in clin.columns]
    if missing:
        raise ValueError(f"clinical table is missing columns: {missing}")
    for col in ("hr", "her2", "mp", "pcr"):
        clin[col] = pd.to_numeric(clin[col], errors="coerce").astype("Int64")
    if "subtype" not in clin.columns:
        clin = add_subtype(clin)
    expr = pd.read_csv(expression, sep="\t", index_col=0).T.astype(np.float32)
    expr.index = expr.index.astype(str)
    expr.index.name = "patient_id"
    ids = clin.index.intersection(expr.index)
    clin = clin.loc[ids]
    clin = clin[clin["pcr"].notna()]
    return clin, expr.loc[clin.index]


def benefit_cohort(clin: pd.DataFrame, expr: pd.DataFrame, control: str = "CTRL",
                   arms: list[str] | None = None, her2_negative: bool = True):
    """Select the shared-control cohort used for arm-benefit modelling.

    Returns (clinical with arm_idx and stratum, expression without incomplete genes, arm list).
    The arm list is the control first, then the experimental arms in alphabetical order. For
    I-SPY2 HER2-negative disease that gives CTRL, AMG386, GANE, GANI, MK2206, NERA, PEMBRO,
    VELI_CARBO, the same order used throughout the report.
    """
    if her2_negative:
        keep = clin.her2.eq(0)
        clin, expr = clin[keep], expr[keep]
    if arms is None:
        arms = [control] + sorted(a for a in clin.arm_code.unique() if a != control)
    if arms[0] != control:
        raise ValueError(f"the first arm must be the control '{control}'")
    keep = clin.arm_code.isin(arms)
    clin, expr = clin[keep], expr[keep]
    expr = expr.loc[:, expr.notna().all()]       # label-free filter: not leakage
    clin = clin.assign(arm_idx=clin.arm_code.map({a: i for i, a in enumerate(arms)}),
                       stratum=clin.hr.astype(str) + "|" + clin.mp.astype(str))
    return clin, expr, list(arms)
