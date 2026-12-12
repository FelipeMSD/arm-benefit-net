# arm-benefit-net

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24246595.svg)](https://doi.org/10.5281/zenodo.24246595)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![ci](https://github.com/FelipeMSD/arm-benefit-net/actions/workflows/ci.yml/badge.svg)](https://github.com/FelipeMSD/arm-benefit-net/actions/workflows/ci.yml)
[![nf-test](https://github.com/FelipeMSD/arm-benefit-net/actions/workflows/nf-test.yml/badge.svg)](https://github.com/FelipeMSD/arm-benefit-net/actions/workflows/nf-test.yml)
[![Nextflow](https://img.shields.io/badge/version-%E2%89%A525.10.4-green?style=flat&logo=nextflow&logoColor=white&color=%230DC09D&link=https%3A%2F%2Fnextflow.io)](https://www.nextflow.io/)
[![nf-core template version](https://img.shields.io/badge/nf--core_template-4.2.2-green?style=flat&logo=nfcore&logoColor=white&color=%2324B064&link=https%3A%2F%2Fnf-co.re)](https://github.com/nf-core/tools/releases/tag/4.2.2)
[![run with docker](https://img.shields.io/badge/run%20with-docker-0db7ed?labelColor=000000&logo=docker)](https://www.docker.com/)
[![Launch on Seqera Platform](https://img.shields.io/badge/Launch%20%F0%9F%9A%80-Seqera%20Platform-%234256e7)](https://cloud.seqera.io/launch?pipeline=https://github.com/FelipeMSD/arm-benefit-net)

**Which trial arm is each patient most likely to respond to? Treatment-conditioned deep learning on public oncology clinical-trial transcriptomics, built step by step in PyTorch, with leakage-safe validation.**

📄 **Full report (Nature-style):** [`docs/report.md`](docs/report.md) · 🎓 **Course:** [`lessons/`](lessons/) · ⚙️ **Nextflow pipeline:** [usage](docs/usage.md), [output](docs/output.md)

## Key findings

Data: I-SPY2 (GSE194040): 741 randomised HER2-negative breast cancer patients, 7 drug arms plus a shared control. IMvigor210: 348 patients on atezolizumab, used as an external test.

1. **Expression improves response prediction over clinical subtype:** AUC 0.765 (95% CI 0.73–0.80) vs 0.723 (0.68–0.77). A multi-task network (**ArmNet**) **ties with ridge regression** (both 0.765). Deep learning doesn't win on this tabular problem.
2. **No model identifies _which drug benefits whom_ beyond subtype.** None of 49 benefit tests survives FDR correction. The strongest signal (veliparib + carboplatin) is matched by a clinical-only model.
3. **Explanations confirm it:** Integrated-Gradients attributions for pembrolizumab and PARP + platinum benefit are highly correlated (ρ = 0.62) and not enriched for immune or DNA-repair genes.
4. **External test:** the transferred "pembrolizumab benefit" score doesn't predict atezolizumab response (AUC 0.48), while the positive controls TMB (0.73) and CD8 T-effector (0.61) do.
5. **Foundation model:** frozen **BulkFormer** embeddings add nothing over mutational burden for survival (C-index 0.57 vs 0.57).

**Take-home:** at single-trial scale, transcriptomes give a well-calibrated _prognosis_, not a reliable _treatment choice_. Benefit models need pooled randomised data and external validation.

|                                       |                                    |
| ------------------------------------- | ---------------------------------- |
| ![](docs/figures/fig2_prediction.png) | ![](docs/figures/fig3_benefit.png) |

## Run it as a Nextflow pipeline

The whole analysis is also an [nf-core](https://nf-co.re/)-style Nextflow DSL2 pipeline, built from the nf-core template, so it runs the same on a laptop, an HPC cluster or the cloud.

```bash
# quick check on a synthetic 4-arm trial (a few minutes, no real data)
nextflow run FelipeMSD/arm-benefit-net -profile test,docker --outdir results_test

# the published I-SPY2 analysis, downloaded from GEO
nextflow run FelipeMSD/arm-benefit-net -r 0.2.0 -profile test_full,docker --outdir results_ispy2
```

```mermaid
flowchart LR
    S[samplesheet<br/>nf-schema validated] --> P[PREPARE_COHORT<br/>tidy cohort + SHA-256]
    P --> C[COHORT_SUMMARY<br/>Table 1, batch check]
    P --> B1[BENCHMARK_FOLD<br/>rep 0 · fold 0]
    P --> B2[BENCHMARK_FOLD<br/>rep 0 · fold 1]
    P --> Bn[BENCHMARK_FOLD<br/>… repeats × folds]
    B1 & B2 & Bn --> E[EVALUATE<br/>Tables 2–4]
    B1 & B2 & Bn -. tuning .-> X[EXPLAIN<br/>Integrated Gradients]
    P --> X
    C & E & X --> M[MultiQC report]
```

- **Scatter/gather:** each outer cross-validation fold is its own task (`repeats × folds` in parallel), gathered by `EVALUATE`. With `-resume`, changing only the evaluation does not retrain any model.
- **Validated inputs:** the samplesheet and every parameter are checked against JSON schemas (nf-schema) before anything runs. The same schema drives `--help` and the Seqera Platform launch form.
- **Containers:** every step runs in `ghcr.io/felipemsd/arm-benefit-net:<version>`, built from this repository's `Dockerfile` by GitHub Actions. Conda and Wave profiles are also available.
- **Tests:** `pytest` for the Python package, `nf-test` for each module and the whole pipeline (snapshots plus content assertions), and `nf-core pipelines lint` in CI. Lint exceptions are listed, with reasons, in `.nf-core.yml`.
- **One source of truth:** modules only call the `armbenefit` CLI. The numbered scripts below call the same package functions, and both reproduce the published tables exactly.

See [`docs/usage.md`](docs/usage.md) for the samplesheet and parameters, [`docs/output.md`](docs/output.md) for the outputs, and [lesson 11](lessons/11_nextflow_nf_core.md) for how a Python analysis becomes an nf-core-style pipeline.

## Reproduce

```bash
conda env create -f environment.yml && conda activate armbenefit
pytest -q                                   # unit tests on synthetic data (also run in CI)
python scripts/01_download_ispy2.py         # GEO download with SHA-256 manifest
python scripts/02_eda_ispy2.py              # Table 1, Fig 1
python scripts/04_benchmark_ispy2.py        # nested CV, 3x5 folds (~20 min on a 4-core laptop CPU)
python scripts/05_evaluate_ispy2.py         # Tables 2-4, Figs 2-4
python scripts/06_final_model_explain.py    # final ArmNet ensemble + Integrated Gradients (Table 5, Fig 5)
# IMvigor210: see the headers of scripts/03_export_imvigor210.R (R env) and 08_bulkformer_embeddings.py (BulkFormer env)
python scripts/07_imvigor210.py             # Tables 6-7, Fig 6
```

## Course (`lessons/`)

| #   | Lesson                             | PyTorch / ML concept                                            |
| --- | ---------------------------------- | --------------------------------------------------------------- |
| 00  | Setup                              | reproducible environments, seeds, tests                         |
| 01  | Tensors and autograd               | logistic regression from scratch, checked against scikit-learn  |
| 02  | Know the trial                     | I-SPY2 design, confounding, batch effects                       |
| 03  | Leakage-safe validation            | nested CV, calibration, benefit metrics                         |
| 04  | Baselines                          | ridge, T/S-learners, gradient boosting, two real bugs           |
| 05  | `nn.Module` and training loop      | DataLoader, AdamW, dropout, early stopping                      |
| 06  | ArmNet                             | multi-task heads, factual loss, treatment-effect heterogeneity  |
| 07  | Ensembles and calibration          | deep ensembles, calibration slope                               |
| 08  | Transformers and foundation models | attention, `huggingface_hub`, BulkFormer                        |
| 09  | Custom losses and transfer         | Cox partial likelihood, DeepCox, external validation            |
| 10  | Explainability and reporting       | Captum Integrated Gradients, writing negative results           |
| 11  | From script to pipeline            | Nextflow DSL2, nf-core template, nf-schema, containers, nf-test |

## Repository map

| Folder                                                        | Content                                                                                                          |
| ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `src/armbenefit/`                                             | data loaders, leakage-safe CV and metrics, models (ArmNet, baselines, DeepCox), pipeline steps, `armbenefit` CLI |
| `main.nf`, `workflows/`, `modules/`, `subworkflows/`, `conf/` | the Nextflow pipeline (nf-core template structure)                                                               |
| `assets/`                                                     | samplesheet schemas, example samplesheets, synthetic test trial, gene sets, MultiQC config                       |
| `scripts/`                                                    | numbered scripts reproducing every table and figure                                                              |
| `results/`                                                    | aggregate result tables (no patient-level data)                                                                  |
| `docs/`                                                       | report, figures, references                                                                                      |
| `tests/`                                                      | unit and integration tests                                                                                       |

## Citation

Morillo Sanz Dias, F. (2026). _arm-benefit-net: treatment-conditioned deep learning on public oncology clinical-trial transcriptomics_ (v0.1.0). Zenodo. https://doi.org/10.5281/zenodo.24246596

To cite all versions, use the concept DOI: https://doi.org/10.5281/zenodo.24246595. GitHub's **"Cite this repository"** button (from `CITATION.cff`) gives BibTeX and APA.

## How it was built

Developed with an AI coding agent (Claude Code), with every step reviewed, tested and documented by the author.

## License

Code: MIT. No patient-level data is stored in this repository; scripts download it from the original sources.

**Data attribution.** I-SPY2-990: NCBI GEO GSE194040 (Wolf et al., _Cancer Cell_ 2022). IMvigor210 data: Mariathasan S et al., _Nature_ 2018 (doi:10.1038/nature25501), IMvigor210CoreBiologies R package v1.0.1 (http://research-pub.gene.com/IMvigor210CoreBiologies/), licensed under CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/). We did not redistribute the data; we converted counts to log2 CPM, mapped gene identifiers and derived aggregate statistics.
BulkFormer weights: https://huggingface.co/zhfanrui/BulkFormer-37M (MIT); Kang B, Fan R, Yi M, Cui C, Cui Q. BulkFormer: a large-scale foundation model for bulk transcriptomes. _Cell Systems_ 2026;17:101657. doi:10.1016/j.cels.2026.101657 (preprint: bioRxiv 2025, doi:10.1101/2025.06.11.659222).
