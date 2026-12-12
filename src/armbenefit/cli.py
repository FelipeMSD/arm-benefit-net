"""
`armbenefit` command-line interface: one subcommand per pipeline step.

The Nextflow modules call these subcommands inside the container. Each subcommand reads
explicit input files and writes its outputs to the working directory (or --outdir), so a
step behaves the same in a Nextflow task, in a terminal and in tests.

    armbenefit prepare        GEO series matrices or tidy files -> tidy cohort + checksums
    armbenefit summary        Table 1, platform × arm, Figure 1, cohort_summary.json
    armbenefit benchmark      one (repeat, fold): out-of-fold predictions of every model
    armbenefit evaluate       gather folds: Tables 2–4, Figures 2–4
    armbenefit explain        final ensemble + Integrated Gradients: Table 5, Figure 5
    armbenefit synthetic      write the synthetic test trial (tidy cohort)
    armbenefit version        print the package version

Every step also writes MultiQC custom-content files (*_mqc.tsv, *_mqc.png) so the
pipeline's MultiQC report shows the results without extra code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from armbenefit import __version__


# ---------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mqc_table(df: pd.DataFrame, path: Path, section: str, description: str, plot_type: str = "table"):
    """Write a MultiQC custom-content TSV with its YAML-in-comment header."""
    header = (f"# id: '{Path(path).stem.replace('_mqc', '')}'\n"
              f"# section_name: '{section}'\n"
              f"# description: '{description}'\n"
              f"# plot_type: '{plot_type}'\n")
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(header)
        df.to_csv(fh, sep="\t", index=False, float_format="%.4g")


def mqc_image(src: Path, dest: Path):
    shutil.copyfile(src, dest)


def read_tuning(files) -> pd.DataFrame:
    """Concatenate per-fold tuning tables, skipping empty files (runs without neural networks)."""
    frames = []
    for f in files:
        if not Path(f).is_file():               # e.g. an unmatched glob when no folds were tuned
            continue
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:        # header-less file from an older run
            continue
        if len(df):
            frames.append(df)
    return pd.concat(frames) if frames else pd.DataFrame(columns=["rep", "fold", "model", "dropout", "weight_decay"])


def _benefit_args(p):
    p.add_argument("--control", default="CTRL", help="control arm code (default CTRL)")
    p.add_argument("--all-her2", action="store_true",
                   help="keep HER2-positive patients (default: HER2-negative only)")


# ---------------------------------------------------------------------------- subcommands
def cmd_prepare(a):
    from armbenefit.data.cohort import add_subtype, read_cohort, write_cohort
    from armbenefit.data.ispy2 import load_ispy2_files

    inputs = [Path(a.expression)] + [Path(c) for c in a.clinical]
    if a.format == "geo":
        clin, expr = load_ispy2_files(Path(a.expression), [Path(c) for c in a.clinical])
    else:
        if len(a.clinical) != 1:
            sys.exit("format 'tidy' takes exactly one clinical file")
        clin, expr = read_cohort(a.clinical[0], a.expression)
    if "subtype" not in clin.columns:
        clin = add_subtype(clin)
    keep = ["hr", "her2", "mp", "pcr", "arm_code", "platform", "subtype"]
    write_cohort(clin[keep], expr, a.id)
    pd.DataFrame([dict(file=p.name, sha256=sha256(p), bytes=p.stat().st_size) for p in inputs]) \
        .to_csv(f"{a.id}.checksums.tsv", sep="\t", index=False, lineterminator="\n")
    info = dict(id=a.id, format=a.format, n_patients=int(len(clin)), n_genes=int(expr.shape[1]),
                n_arms=int(clin.arm_code.nunique()))
    Path(f"{a.id}.prepare.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


def cmd_summary(a):
    from armbenefit.data.cohort import read_cohort
    from armbenefit.pipeline.eda import cohort_summary

    out = Path(a.outdir)
    clin, expr = read_cohort(a.clinical, a.expression)
    s = cohort_summary(clin, expr, out, out, control=a.control, platform_label=a.platform_label)
    mqc_table(pd.read_csv(out / "table1_cohort.csv"), out / "table1_cohort_mqc.tsv",
              "Cohort: pCR by arm and subtype", "Patients and pCR rate (95% Wilson CI) by arm x receptor subtype.")
    gen = pd.DataFrame([{"Sample": a.id, "patients": s["n_patients"], "genes": s["n_genes_complete"],
                         "arms": s["n_arms"], "pCR_rate": s["pcr_rate"],
                         "platform_AUC": s.get("platform_auc_top10_pcs")}])
    mqc_table(gen, out / "cohort_general_stats_mqc.tsv", "Cohort overview",
              "Cohort size, pCR rate and residual platform signal (AUC predicting platform from 10 PCs; 0.5 = none).")
    mqc_image(out / "fig1_cohort.png", out / "fig1_cohort_mqc.png")
    print(json.dumps(s))


def cmd_benchmark(a):
    from armbenefit.data.cohort import benefit_cohort, read_cohort
    from armbenefit.pipeline.benchmark import run_fold

    clin, expr, arms = benefit_cohort(*read_cohort(a.clinical, a.expression), control=a.control,
                                      her2_negative=not a.all_her2)
    oof, tune = run_fold(clin, expr, arms, a.rep, a.fold, n_splits=a.n_splits, top_k=a.top_k,
                         tune=not a.no_tune, models=a.models)
    tag = f"{a.id}.rep{a.rep}_fold{a.fold}"
    oof.to_csv(f"{tag}.oof.csv.gz", lineterminator="\n")
    tune.to_csv(f"{tag}.tuning.csv", index=False, lineterminator="\n")


def cmd_evaluate(a):
    from armbenefit.pipeline.evaluate import evaluate_all

    oof = pd.concat([pd.read_csv(f, index_col=0) for f in a.oof])
    oof.index = oof.index.astype(str)
    out = Path(a.outdir)
    tables = evaluate_all(oof, out, out, label=a.label, n_boot=a.n_boot,
                          control_name=a.control_name)
    mqc_table(tables["table2_prediction"][["model", "auc", "auc_lo", "auc_hi", "brier", "cal_slope"]],
              out / "table2_prediction_mqc.tsv", "Response prediction",
              "Out-of-fold AUC (95% bootstrap CI), Brier score and calibration slope per model.")
    mqc_table(tables["table3_benefit"][["model", "arm", "beta_int", "ci_lo", "ci_hi", "p", "q_bh", "c_benefit"]],
              out / "table3_benefit_mqc.tsv", "Arm-specific benefit",
              "Does predicted benefit modify the randomised treatment effect? Interaction beta per SD, BH q-value, c-for-benefit.")
    mqc_table(tables["table4_policy"][["strategy", "value", "lo", "hi", "n_concordant"]],
              out / "table4_policy_mqc.tsv", "Policy value",
              "Estimated pCR rate if each strategy were followed (IPW, 95% CI).")
    for f in ("fig2_prediction", "fig3_benefit", "fig4_policy"):
        mqc_image(out / f"{f}.png", out / f"{f}_mqc.png")
    if a.tuning:
        read_tuning(a.tuning).sort_values(["rep", "fold", "model"]).to_csv(
            out / "tuning_choices.csv", index=False, lineterminator="\n")


def cmd_explain(a):
    from armbenefit.data.cohort import benefit_cohort, read_cohort
    from armbenefit.pipeline.explain import explain

    clin, expr, arms = benefit_cohort(*read_cohort(a.clinical, a.expression), control=a.control,
                                      her2_negative=not a.all_her2)
    do, wd = 0.6, 1e-2
    if a.tuning:
        t = read_tuning(a.tuning)
        t = t[t.model == "ArmNet"]
        if len(t):
            do, wd = (float(x) for x in t[["dropout", "weight_decay"]].mode().iloc[0])
    gene_sets = json.loads(Path(a.gene_sets).read_text()) if a.gene_sets else None
    out = Path(a.outdir)
    info = explain(clin, expr, arms, out, out, dropout=do, weight_decay=wd, top_k=a.top_k,
                   explain_arms=a.arms, gene_sets=gene_sets, n_seeds=a.n_seeds,
                   n_steps=a.n_steps, n_perm=a.n_perm)
    (out / "explain.json").write_text(json.dumps(info, indent=2) + "\n")
    mqc_table(pd.read_csv(out / "table5_ig_top_genes.csv").groupby("arm").head(10),
              out / "table5_ig_top_genes_mqc.tsv", "Explainability (Integrated Gradients)",
              "Top genes by mean |attribution| to predicted benefit (arm vs control) of the final ensemble.")
    mqc_image(out / "fig5_explainability.png", out / "fig5_explainability_mqc.png")
    print(json.dumps(info))


def cmd_synthetic(a):
    from armbenefit.data.cohort import add_subtype, write_cohort
    from armbenefit.data.synthetic import make_synthetic_trial

    clin, expr = make_synthetic_trial(n=a.n, n_genes=a.n_genes, seed=a.seed)
    paths = write_cohort(add_subtype(clin), expr, a.prefix)
    print("written:", *paths)


# ---------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="armbenefit", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="build a tidy cohort from GEO or tidy inputs")
    p.add_argument("--id", required=True)
    p.add_argument("--format", choices=["geo", "tidy"], required=True)
    p.add_argument("--expression", required=True)
    p.add_argument("--clinical", nargs="+", required=True)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("summary", help="cohort tables, Figure 1 and batch check")
    p.add_argument("--id", required=True)
    p.add_argument("--clinical", required=True)
    p.add_argument("--expression", required=True)
    p.add_argument("--outdir", default=".")
    p.add_argument("--control", default="CTRL")
    p.add_argument("--platform-label", default="platform")
    p.set_defaults(func=cmd_summary)

    p = sub.add_parser("benchmark", help="one outer fold of the nested-CV benchmark")
    p.add_argument("--id", required=True)
    p.add_argument("--clinical", required=True)
    p.add_argument("--expression", required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--no-tune", action="store_true", help="skip inner-CV tuning of the networks")
    p.add_argument("--models", nargs="+", default=None)
    _benefit_args(p)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("evaluate", help="gather folds: Tables 2–4, Figures 2–4")
    p.add_argument("--oof", nargs="+", required=True)
    p.add_argument("--tuning", nargs="*", default=[])
    p.add_argument("--outdir", default=".")
    p.add_argument("--label", default="")
    p.add_argument("--control-name", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("explain", help="final ensemble + Integrated Gradients")
    p.add_argument("--clinical", required=True)
    p.add_argument("--expression", required=True)
    p.add_argument("--tuning", nargs="*", default=[])
    p.add_argument("--gene-sets", default=None, help="JSON: {arm: {signature: [genes]}}")
    p.add_argument("--arms", nargs="*", default=None)
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--n-steps", type=int, default=64)
    p.add_argument("--n-perm", type=int, default=10_000)
    p.add_argument("--outdir", default=".")
    _benefit_args(p)
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("synthetic", help="write the synthetic test trial")
    p.add_argument("--prefix", required=True)
    p.add_argument("--n", type=int, default=240)
    p.add_argument("--n-genes", type=int, default=300)
    p.add_argument("--seed", type=int, default=2026)
    p.set_defaults(func=cmd_synthetic)

    p = sub.add_parser("version", help="print the package version")
    p.set_defaults(func=lambda a: print(__version__))
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
