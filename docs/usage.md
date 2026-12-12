# FelipeMSD/arm-benefit-net: Usage

## Introduction

The pipeline asks, for a multi-arm randomised trial with pre-treatment expression data,
whether gene expression predicts **which arm** each patient benefits from. It benchmarks a
treatment-conditioned neural network (ArmNet) against clinical, penalised-regression,
gradient-boosting and pooled-network baselines under nested, patient-level
cross-validation. Each outer fold runs as its own task, so the benchmark scales out on a
cluster or in the cloud. Benefit is then evaluated against the randomised comparison with
the shared control arm.

## Samplesheet input

Give one row per cohort with `--input`:

```bash
--input '[path to samplesheet file]'
```

| Column       | Description                                                                                                   |
| ------------ | ------------------------------------------------------------------------------------------------------------- |
| `id`         | Cohort name: letters, digits, `_`, `.` or `-`. Used to name every output.                                     |
| `format`     | `geo` (a GEO gene-level matrix plus its series matrices) or `tidy` (an expression TSV plus one clinical CSV). |
| `expression` | Gene-level expression, **genes × patients**, tab-separated, optionally gzipped. First column: gene.           |
| `clinical_1` | `tidy`: a clinical CSV. `geo`: a GEO series matrix (`.txt.gz`).                                               |
| `clinical_2` | Optional second GEO series matrix (e.g. a second platform).                                                   |

Local paths and `https://` / `s3://` URLs both work; Nextflow downloads remote files itself.

**Tidy clinical CSV:** one row per patient, with the columns `patient_id`, `hr` (0/1),
`her2` (0/1), `mp` (MammaPrint high, 0/1), `pcr` (0/1), `arm_code` and `platform`.
`subtype` is derived if absent. Patient IDs must match the expression matrix's column names.

**I-SPY2 (GEO GSE194040)**, as in [`assets/samplesheet_ispy2.csv`](../assets/samplesheet_ispy2.csv):

```csv
id,format,expression,clinical_1,clinical_2
ispy2,geo,https://ftp.ncbi.nlm.nih.gov/.../GSE194040_..._geneLevel_n988.txt.gz,https://ftp.ncbi.nlm.nih.gov/.../GSE194040-GPL20078_series_matrix.txt.gz,https://ftp.ncbi.nlm.nih.gov/.../GSE194040-GPL30493_series_matrix.txt.gz
```

The samplesheet is validated against [`assets/schema_input.json`](../assets/schema_input.json)
before anything runs. A wrong format, a missing file or a bad id stops the pipeline with
a clear message.

## Running the pipeline

The typical command:

```bash
nextflow run FelipeMSD/arm-benefit-net \
    -profile docker \
    --input samplesheet.csv \
    --outdir results
```

Ready-made profiles:

| Profile                                                         | What it runs                                                                                                                                                     |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test`                                                          | A synthetic 4-arm trial bundled with the pipeline (240 patients × 300 genes; no real patient data), 1 × 3-fold CV, no tuning. A few minutes on a laptop.         |
| `test_full`                                                     | The published analysis: I-SPY2 from GEO, HER2-negative patients, 3 × 5-fold nested CV with inner tuning, pre-registered gene-set tests. Several hours on 4 CPUs. |
| `laptop`                                                        | Caps resources at 4 CPUs / 4 GB (e.g. WSL2). Combine: `-profile test_full,docker,laptop`.                                                                        |
| `docker`, `singularity`, `apptainer`, `podman`, `conda`, `wave` | Software environment, as in every nf-core pipeline.                                                                                                              |

Quick check that everything works:

```bash
nextflow run FelipeMSD/arm-benefit-net -profile test,docker --outdir results_test
```

### Main parameters

| Parameter                     | Default   | Meaning                                                                                                       |
| ----------------------------- | --------- | ------------------------------------------------------------------------------------------------------------- |
| `--control_arm`               | `CTRL`    | Arm code of the shared control.                                                                               |
| `--include_her2_positive`     | `false`   | Keep HER2-positive patients. In I-SPY2 they have their own small control arm, so they're excluded by default. |
| `--cv_repeats` / `--cv_folds` | `3` / `5` | Outer cross-validation: `repeats × folds` parallel tasks.                                                     |
| `--top_k_genes`               | `2000`    | Most variable genes, chosen on each training fold only (no leakage).                                          |
| `--tune_networks`             | `true`    | Inner 3-fold CV over dropout × weight decay for the neural networks.                                          |
| `--models`                    | all       | Comma-separated subset, e.g. `Clinical-LR,Ridge-S,ArmNet`.                                                    |
| `--skip_explain`              | `false`   | Skip the final ensemble + Integrated Gradients step.                                                          |
| `--gene_sets`                 | none      | JSON `{arm: {signature: [genes]}}` of pre-registered gene sets to test.                                       |

See `nextflow run FelipeMSD/arm-benefit-net --help` (or `--help_full`) for all parameters.
On Seqera Platform the same schema becomes the launch form.

Pipeline settings can also be kept in a YAML file and passed with `-params-file params.yaml`:

```yaml
input: "samplesheet.csv"
outdir: "results"
cv_repeats: 3
models: "Clinical-LR,Ridge-S,ArmNet-Ens5"
```

### Reproducibility

Run a specific release, so a rerun uses exactly the same code:

```bash
nextflow run FelipeMSD/arm-benefit-net -r 0.2.0 -profile docker --input samplesheet.csv --outdir results
```

Every module runs in `ghcr.io/felipemsd/arm-benefit-net:<version>`. The image contains the
pinned software stack and the `armbenefit` package of that release. Input files are
checksummed (SHA-256) by `PREPARE_COHORT`. Cross-validation splits are fixed by
`(repeat, fold)`, so reruns, and a task retried on another machine, give the same folds.

### Running on Seqera Platform / in the cloud

The pipeline needs nothing beyond a container engine: add it to a Launchpad from the
repository URL, choose a compute environment, and use `-profile docker` (or Wave with
Fusion for cloud object storage). The folds run in parallel, which is where a cloud
compute environment pays off.

## Core Nextflow arguments

- `-profile`: configuration profiles (see above). Several can be combined: `-profile test,docker`.
- `-resume`: reuse cached results of tasks whose inputs and code have not changed. After a
  crash, or after changing only `EVALUATE` settings, the folds are not recomputed.
- `-c`: a custom config file, e.g. for your cluster's executor or resource limits.

Resources requested by each step can be capped for your machine:

```groovy
process {
    resourceLimits = [ cpus: 8, memory: '16.GB', time: '24.h' ]
}
```

## Running in the background

Use `screen`/`tmux`, or `nextflow -bg`, and keep the Nextflow head job alive until the run
completes. Use `NXF_OPTS='-Xms1g -Xmx4g'` to limit the memory of the Nextflow JVM itself.
