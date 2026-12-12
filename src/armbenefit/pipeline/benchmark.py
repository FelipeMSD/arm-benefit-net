"""
One outer fold of the nested cross-validated benchmark (the unit of parallel work).

`run_fold` trains every model on the training part of one (repeat, fold) split and predicts
P(pCR) under every arm for the held-out patients. The local script loops over folds; the
Nextflow pipeline runs each fold as its own task (scatter) and gathers the results later.
Because the split is a deterministic function of (cohort, repeat, n_splits), both give
identical predictions.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from armbenefit.eval.cv import FoldPreprocessor, clinical_matrix, outer_folds
from armbenefit.models.baselines import LGBMS, ClinicalLR, RidgeS, RidgeT
from armbenefit.models.nets import TorchArmModel

GRID = list(itertools.product([0.3, 0.6], [1e-3, 1e-2]))     # (dropout, weight_decay)
MODELS = ["Clinical-LR", "Ridge-S", "Ridge-T", "LGBM-S", "MLP-S", "ArmNet", "ArmNet-Ens5"]
META = ["arm_code", "arm_idx", "pcr", "subtype", "hr", "mp", "stratum", "platform"]


def tune_torch(kind, G, C, arm, y, seed, n_arms, grid=GRID):
    """Inner 3-fold CV over `grid`. Returns the (dropout, weight_decay) with the lowest factual log-loss."""
    strata = pd.Series(arm).astype(str) + "|" + pd.Series(y).astype(int).astype(str)
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    scores = {}
    for do, wd in grid:
        losses = []
        for tr, va in skf.split(G, strata):
            m = TorchArmModel(n_arms, kind=kind, dropout=do, weight_decay=wd, seed=seed)
            P = m.fit(G[tr], C[tr], arm[tr], y[tr]).predict_arms(G[va], C[va])
            p = np.clip(P[np.arange(len(va)), arm[va]], 1e-6, 1 - 1e-6)
            losses.append(-np.mean(y[va] * np.log(p) + (1 - y[va]) * np.log(1 - p)))
        scores[(do, wd)] = np.mean(losses)
    return min(scores, key=scores.get)


def fold_indices(clin: pd.DataFrame, rep: int, fold: int, n_splits: int = 5):
    for k, (tr, te) in enumerate(outer_folds(clin, n_splits, seed=rep)):
        if k == fold:
            return tr, te
    raise ValueError(f"fold {fold} out of range for n_splits={n_splits}")


def run_fold(clin: pd.DataFrame, expr: pd.DataFrame, arms: list[str], rep: int, fold: int,
             n_splits: int = 5, top_k: int = 2000, tune: bool = True,
             models: list[str] | None = None, verbose: bool = True):
    """Train all models on one outer-fold training set; return (out-of-fold predictions, tuning rows)."""
    models = models or MODELS
    t0 = time.time()
    k = len(arms)
    tr, te = fold_indices(clin, rep, fold, n_splits)
    C_all = clinical_matrix(clin, arms, include_arm=False)
    arm_all, y_all = clin.arm_idx.to_numpy(), clin.pcr.astype(int).to_numpy()
    pp = FoldPreprocessor(top_k=min(top_k, expr.shape[1])).fit(expr.iloc[tr])
    Gtr, Gte = pp.transform(expr.iloc[tr]), pp.transform(expr.iloc[te])
    Ctr, Cte = C_all[tr], C_all[te]
    a, y = arm_all[tr], y_all[tr]
    seed = 100 * rep + fold
    factories = {
        "Clinical-LR": lambda: ClinicalLR(k),
        "Ridge-S": lambda: RidgeS(k, seed),
        "Ridge-T": lambda: RidgeT(k, seed),
        "LGBM-S": lambda: LGBMS(k, seed),
    }
    chosen = []
    for kind, name in [("pooled", "MLP-S"), ("armnet", "ArmNet")]:
        if name not in models and not (name == "ArmNet" and "ArmNet-Ens5" in models):
            continue
        do, wd = tune_torch(kind, Gtr, Ctr, a, y, seed, k) if tune else (0.6, 1e-2)
        chosen.append(dict(rep=rep, fold=fold, model=name, dropout=do, weight_decay=wd))
        factories[name] = (lambda kind=kind, do=do, wd=wd:
                           TorchArmModel(k, kind, dropout=do, weight_decay=wd, seed=seed))
        if kind == "armnet":
            factories["ArmNet-Ens5"] = (lambda do=do, wd=wd:
                                        TorchArmModel(k, "armnet", dropout=do, weight_decay=wd,
                                                      n_seeds=5, seed=seed))
    records = []
    for name in models:
        P = factories[name]().fit(Gtr, Ctr, a, y).predict_arms(Gte, Cte)
        df = pd.DataFrame(P, columns=[f"p_{x}" for x in arms], index=clin.index[te])
        df["model"], df["rep"], df["fold"] = name, rep, fold
        records.append(df)
    oof = pd.concat(records).join(clin[META])
    if verbose:
        print(f"rep {rep} fold {fold}: {len(te)} test patients, {time.time() - t0:.0f}s", flush=True)
    # Always write the header, even when no neural network was trained (no tuning rows).
    return oof, pd.DataFrame(chosen, columns=["rep", "fold", "model", "dropout", "weight_decay"])
