# FelipeMSD/arm-benefit-net: Output

## Introduction

This page describes what the pipeline writes to `--outdir`. Results are grouped by step,
then by cohort id. Only **aggregate** results are published. Patient-level intermediates
(the tidy cohort and the out-of-fold predictions) stay in Nextflow's `work/` directory.

```
<outdir>/
├── prepare_cohort/<id>/       input checksums and cohort counts
├── cohort_summary/<id>/       Table 1, platform × arm, Figure 1, batch check
├── evaluate/<id>/             Tables 2–4, Figures 2–4, tuning choices
├── explain/<id>/              Table 5, gene-set tests, Figure 5
├── multiqc/                   one HTML report with all of the above
└── pipeline_info/             software versions, execution report, timeline, trace, DAG
```

## Pipeline overview

- [PREPARE_COHORT](#prepare_cohort): tidy cohort and input checksums
- [COHORT_SUMMARY](#cohort_summary): who is in the trial, and is there residual batch?
- [BENCHMARK_FOLD](#benchmark_fold): one outer fold of the nested CV (not published)
- [EVALUATE](#evaluate): prediction, calibration, benefit, policy value
- [EXPLAIN](#explain): final ensemble and Integrated Gradients
- [MultiQC](#multiqc): the report
- [Pipeline information](#pipeline-information)

### PREPARE_COHORT

<details markdown="1">
<summary>Output files</summary>

- `prepare_cohort/<id>/`
  - `<id>.checksums.tsv`: SHA-256 and size of every input file, so you can prove which data a result came from.
  - `<id>.prepare.json`: number of patients, genes and arms.

</details>

Reads GEO series matrices (`format: geo`; the platform is read from each file) or a tidy
clinical CSV (`format: tidy`). Writes one tidy cohort that every later step uses.

### COHORT_SUMMARY

<details markdown="1">
<summary>Output files</summary>

- `cohort_summary/<id>/`
  - `table1_cohort.csv`: patients and pCR rate (95% Wilson CI) by arm × receptor subtype.
  - `table_platform_by_arm.csv`: expression platform × arm, to expose design confounding.
  - `cohort_summary.json`: cohort size, pCR rate and the residual platform signal (cross-validated AUC for predicting the platform from the top 10 principal components; 0.5 = none).
  - `fig1_cohort.png`: (a) pCR by arm and subtype; (b) PCA coloured by platform.

</details>

### BENCHMARK_FOLD

Not published (patient-level). One task per `(repeat, fold)`:

1. select the most variable genes on the training patients;
2. z-score them;
3. tune the networks by inner CV;
4. train every model;
5. predict pCR under **every** arm for the held-out patients.

`EVALUATE` gathers all tasks of a cohort.

### EVALUATE

<details markdown="1">
<summary>Output files</summary>

- `evaluate/<id>/`
  - `table2_prediction.csv`: per model: out-of-fold AUC (95% bootstrap CI), Brier score, calibration intercept and slope, SD of AUC across repeats.
  - `table3_benefit.csv`: per model × arm: does predicted benefit modify the randomised treatment effect? (interaction β per SD, 95% CI, p, Benjamini–Hochberg q) and c-for-benefit.
  - `table3b_benefit_beyond_clinical.csv`: the same test, adjusted for the clinical model's predicted benefit, i.e. what expression adds beyond subtype.
  - `table4_policy.csv`: estimated pCR rate if each strategy were followed (inverse-probability weighted, 95% CI), with the mix of recommended arms.
  - `tuning_choices.csv`: hyperparameters chosen by inner CV in each fold.
  - `fig2_prediction.png`, `fig3_benefit.png`, `fig4_policy.png`: the corresponding figures.

</details>

How to read them: a high AUC in Table 2 shows that a model predicts **who responds**. Only
Tables 3/3b show whether it predicts **who benefits from a given arm**. The difference
between the two is the scientific point of the pipeline (see the [report](report.md)).

### EXPLAIN

<details markdown="1">
<summary>Output files</summary>

- `explain/<id>/`
  - `table5_ig_top_genes.csv`: genes with the largest mean |Integrated Gradients| attribution to predicted benefit (arm vs control) of the final ensemble.
  - `table5b_geneset_tests.csv`: only if `--gene_sets` is given: permutation tests of pre-registered gene sets.
  - `benefit_signature_weights.csv`: mean signed attribution per gene and arm (usable as a frozen score in another cohort).
  - `explain.json`: arms explained, hyperparameters, and the Integrated Gradients completeness error.
  - `fig5_explainability.png`: top genes per arm.

</details>

The final model is fitted on all patients, so these attributions **describe** the model.
They are not an independent validation of it.

### MultiQC

<details markdown="1">
<summary>Output files</summary>

- `multiqc/`
  - `multiqc_report.html`: one report with the cohort overview, every result table and figure, the parameters used, the software versions and a methods paragraph.
  - `multiqc_data/`, `multiqc_plots/`: the same content as data and static plots.

</details>

[MultiQC](http://multiqc.info) collects the `*_mqc` files that each step writes.

### Pipeline information

<details markdown="1">
<summary>Output files</summary>

- `pipeline_info/`
  - Reports generated by Nextflow: `execution_report.html`, `execution_timeline.html`, `execution_trace.txt` and `pipeline_dag.html`.
  - `armbenefit_software_mqc_versions.yml`: versions of the software used in every step.
  - `params.json`: the parameters used for the run.

</details>
