# Lesson 11: From a Python analysis to an nf-core-style Nextflow pipeline

**Goal:** understand why and how the analysis of lessons 02–10 became a Nextflow pipeline, and be able to explain every design choice.
Code: [`main.nf`](../main.nf), [`workflows/armbenefit.nf`](../workflows/armbenefit.nf), [`modules/local/`](../modules/local/), [`conf/`](../conf/), [`nextflow_schema.json`](../nextflow_schema.json), [`assets/schema_input.json`](../assets/schema_input.json). Docs: [`docs/usage.md`](../docs/usage.md), [`docs/output.md`](../docs/output.md).

```bash
nextflow run FelipeMSD/arm-benefit-net -profile test,docker --outdir results_test   # run it
nf-test test --profile=+docker                                                      # test it
nf-core pipelines lint                                                              # lint it
```

## 1. Why a workflow manager at all?

The numbered scripts work, but they assume one machine, one run order and one person who remembers it. A workflow manager makes four things explicit (Di Tommaso et al., 2017; Wratten et al., 2021):

| Problem with scripts                          | What Nextflow gives                                                                                                                             |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| 15 CV folds run one after another             | Each fold is an independent **task**. Nextflow runs them in parallel on whatever executor you choose: laptop, Slurm, AWS Batch, Seqera Platform |
| A crash at fold 13 means rerunning everything | `-resume` reuses every task whose inputs and code are unchanged                                                                                 |
| "Which versions did I use?"                   | Each task runs in a container. Versions are collected automatically                                                                             |
| Inputs are files someone downloaded once      | Inputs are URLs or paths in a **validated samplesheet**, and Nextflow stages them                                                               |

## 2. The dataflow model

Nextflow connects **processes** (units of work) with **channels** (queues of values). A process runs once for every item that arrives.

```groovy
ch_folds = channel.of(0..<params.cv_repeats).combine(channel.of(0..<params.cv_folds))  // (rep, fold) pairs
BENCHMARK_FOLD( ch_cohort.combine(ch_folds) )          // SCATTER: one task per (cohort, rep, fold)
ch_oof = BENCHMARK_FOLD.out.oof.groupTuple(size: n)    // GATHER: wait for all n folds of a cohort
EVALUATE( ch_oof.join(ch_tuning) )
```

- `combine` is a Cartesian product, which turns 1 cohort into `repeats × folds` tasks.
- `groupTuple(size: n)` collects them back by `meta` (the cohort). The `size` lets the group close as soon as the last fold arrives, instead of waiting for the whole channel.
- Because the split depends only on `(repeat, fold)` (lesson 03), it doesn't matter which machine runs a fold, or in what order.

## 3. Anatomy of an nf-core module

[`modules/local/benchmark_fold/main.nf`](../modules/local/benchmark_fold/main.nf):

```groovy
process BENCHMARK_FOLD {
    tag "${meta.id}:rep${rep}_fold${fold}"     // readable name in logs and reports
    label 'process_low'                        // resources come from conf/base.config, not the module
    container 'ghcr.io/felipemsd/arm-benefit-net:0.2.0'
    input:  tuple val(meta), path(clinical), path(expression), val(rep), val(fold)
    output: tuple val(meta), path("*.oof.csv.gz"), emit: oof
            tuple val("${task.process}"), val('armbenefit'), eval('armbenefit version'), topic: versions
    script:
    def args = task.ext.args ?: ''             // options come from conf/modules.config
    """
    armbenefit benchmark --id ${meta.id} --clinical ${clinical} --expression ${expression} --rep ${rep} --fold ${fold} ${args}
    """
    stub: ...                                   // fake outputs: test the wiring in seconds
}
```

nf-core conventions, and what each one buys you:

- **`meta` map:** sample or cohort metadata travels with the files, so joins and groups are by `meta`, not by fragile file names.
- **No `params` inside modules:** options arrive through `ext.args`, built in `conf/modules.config`. The same module works in any pipeline.
- **Labels, not numbers:** resources are set centrally (`conf/base.config`) and capped per machine (`resourceLimits`, the `laptop` profile).
- **Versions via topic channels:** every module publishes `(process, tool, version)` to the `versions` topic. The workflow collects them into `pipeline_info/` and MultiQC without any wiring.
- **Stubs:** `-stub` runs the DAG with fake outputs, a fast check of the channel logic.

## 4. One source of truth

The modules don't contain analysis code. They call the `armbenefit` CLI (`src/armbenefit/cli.py`), which calls the same package functions as the numbered scripts. We verified that the refactor reproduces the published tables **exactly**, before writing a single module. Customers' pipelines often start the other way round: logic buried in shell blocks, untestable outside Nextflow.

## 5. Validated inputs: nf-schema

- `nextflow_schema.json` describes every parameter (type, default, range, pattern). nf-schema validates them at launch, prints `--help`, and Seqera Platform renders it as the launch form.
- `assets/schema_input.json` validates each **samplesheet row**: allowed `format` values, file existence, extensions. `samplesheetToList` turns the rows into the input channel. A bad samplesheet fails in a second, not after an hour of compute.

## 6. Containers, and two bugs they caught

The image is built from the repository's `Dockerfile` and published to GHCR by GitHub Actions. Two real failures from building this pipeline:

1. **`libgomp.so.1: cannot open shared object file`.** LightGBM needs the OpenMP runtime, which the slim Python image doesn't have. It worked on Windows because conda had installed it silently. _Lesson:_ a container makes hidden system dependencies visible. That's the point.
2. **`EmptyDataError` in `EVALUATE`.** With the neural networks switched off, a fold's tuning table was written with no header, just a newline (1 byte, so a size check said "not empty"). Fixed by always writing the header and skipping header-only files. _Lesson:_ test the unusual parameter combinations; nf-test made this failure show up in minutes.

## 7. Testing a pipeline: three layers

| Layer    | Tool                                                  | What it proves                                                                          |
| -------- | ----------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Package  | `pytest`                                              | Functions are correct (lessons 01–10)                                                   |
| Module   | `nf-test` (`modules/local/*/tests/`)                  | Each process runs in its container, with expected outputs; stubs keep the wiring honest |
| Pipeline | `nf-test` (`tests/default.nf.test`) + `-profile test` | The whole DAG on the synthetic trial                                                    |

**Snapshots vs assertions.** A snapshot (`.nf.test.snap`) stores checksums of outputs and fails if they change. That's ideal for deterministic outputs (checksums, Table 1, versions). Model metrics can differ in the last digits across CPUs and thread counts, so they're checked with **assertions** instead (row counts, value ranges, the IG completeness error), and listed in `tests/.nftignore`.

### What the full run taught us about reproducibility

Running the real analysis (`-profile test_full`) through the pipeline took 11.6 minutes (folds in parallel), against about 20 minutes for the sequential script. It reproduced the input checksums, Table 1 and the deterministic models **exactly**. The neural networks moved slightly (AUC ≤0.005), because floating-point arithmetic depends on the platform and the number of threads, and PyTorch doesn't guarantee bitwise reproducibility across platforms. Their benefit estimates moved more (e.g. a p-value from 0.013 to 0.043), while the conclusions stayed the same. A pipeline doesn't make a model stable. It makes instability _visible and measurable_, which is why the report now says so.

## 8. Linting: follow the template, document the exceptions

`nf-core pipelines lint` checks ~180 conventions. This pipeline passes all that apply. The rest only make sense inside the nf-core organisation (Dockstore, bot comments, branch rules), and each exception is listed **with its reason** in `.nf-core.yml`. That's what reviewers want to see: deliberate deviations, not silent ones.

## ✅ Check yourself

1. Why does `groupTuple` need `size: n` here?
2. A colleague puts `params.top_k_genes` directly inside `modules/local/benchmark_fold/main.nf`. What's wrong with that?
3. Why would a snapshot test of `table2_prediction.csv` be flaky, and what replaces it?
4. You change only the bootstrap count of `EVALUATE` and rerun with `-resume`. Which tasks run again?

<details><summary>Answers</summary>

1. Without it, `groupTuple` waits until the upstream channel is closed, i.e. until every fold of every cohort has finished. With `size`, each cohort is emitted as soon as its n folds are in.
2. The module is no longer reusable, and its behaviour depends on hidden global state. nf-core passes options through `ext.args` in `conf/modules.config`.
3. Floating-point results depend on BLAS, threads and CPU, so checksums can change without any real change. Use assertions on structure and ranges, and snapshot only deterministic files.
4. Only `EVALUATE` (its `ext.args` changed) and the steps downstream of it (MultiQC). The 15 benchmark folds are cached.

</details>

## References

- Di Tommaso P et al. Nextflow enables reproducible computational workflows. _Nat Biotechnol_ 2017;35:316–319. https://doi.org/10.1038/nbt.3820
- Ewels PA et al. The nf-core framework for community-curated bioinformatics pipelines. _Nat Biotechnol_ 2020;38:276–278. https://doi.org/10.1038/s41587-020-0439-x
- Wratten L, Wilm A, Göke J. Reproducible, scalable, and shareable analysis pipelines with bioinformatics workflow managers. _Nat Methods_ 2021;18:1161–1168. https://doi.org/10.1038/s41592-021-01254-9
- Langer BE et al. Empowering bioinformatics communities with Nextflow and nf-core. _Genome Biol_ 2025;26:228. https://doi.org/10.1186/s13059-025-03673-9
- nf-test documentation. https://www.nf-test.com · nf-schema documentation. https://nextflow-io.github.io/nf-schema/
- Nextflow documentation: channels, operators, topic channels. https://www.nextflow.io/docs/latest/
