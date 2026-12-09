"""
Synthetic multi-arm trial in the tidy cohort format, for tests and the pipeline's `-profile test`.

The data mimic the structure of I-SPY2 HER2-negative disease, at toy size: a shared control
arm plus experimental arms, HR and MammaPrint strata, two expression platforms, and
pCR generated from a known model:
  * prognostic genes (G0001–G0005) raise pCR in every arm;
  * ARM_A works better in HR-negative tumours (a subtype-level effect);
  * ARM_B helps only when gene G0010 is high (a true gene × arm interaction);
  * ARM_C has no effect.
The trial is deliberately tiny (240 patients, 300 genes) so the pipeline's `-profile test` runs in
minutes. At this size the subtype-level ARM_A effect is visible, but the gene x arm interaction
of ARM_B is usually too weak to recover: exactly the power problem the real analysis
reports. It tests the MECHANICS of the pipeline (shapes, files, determinism), not its science.
Model-recovery tests with stronger, larger synthetic effects live in tests/test_models.py.
No real patient data is involved.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ARMS = ["CTRL", "ARM_A", "ARM_B", "ARM_C"]


def make_synthetic_trial(n: int = 240, n_genes: int = 300, seed: int = 2026):
    """Return (clinical, expression as patients × genes)."""
    rng = np.random.default_rng(seed)
    ids = [f"SYN{i:04d}" for i in range(n)]
    hr = rng.integers(0, 2, n)
    mp = rng.integers(0, 2, n)
    platform = np.where(rng.uniform(size=n) < 0.6, "PLATFORM_1", "PLATFORM_2")
    arm = rng.choice(ARMS, n, p=[0.34, 0.22, 0.22, 0.22])

    genes = [f"G{j:04d}" for j in range(1, n_genes + 1)]
    X = rng.normal(8.0, 1.0, size=(n, n_genes))
    X[:, :20] += 0.8 * (1 - hr)[:, None]                 # an HR-linked expression programme
    X += np.where(platform == "PLATFORM_2", 0.15, 0.0)[:, None]   # mild residual batch shift
    z = (X - X.mean(0)) / X.std(0)

    logit = -1.6 + 0.9 * (1 - hr) + 0.4 * mp + 0.35 * z[:, :5].sum(1) / np.sqrt(5)
    logit += np.where(arm == "ARM_A", 0.4 + 0.9 * (1 - hr), 0.0)
    logit += np.where(arm == "ARM_B", 0.3 + 1.2 * z[:, 9], 0.0)
    pcr = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    clin = pd.DataFrame({"hr": hr, "her2": 0, "mp": mp, "pcr": pcr, "arm_code": arm,
                         "platform": platform}, index=pd.Index(ids, name="patient_id"))
    expr = pd.DataFrame(X.astype(np.float32), index=clin.index, columns=genes)
    return clin, expr
