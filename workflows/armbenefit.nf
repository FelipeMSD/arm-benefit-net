/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    IMPORT MODULES / SUBWORKFLOWS / FUNCTIONS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/
include { PREPARE_COHORT         } from '../modules/local/prepare_cohort/main'
include { COHORT_SUMMARY         } from '../modules/local/cohort_summary/main'
include { BENCHMARK_FOLD         } from '../modules/local/benchmark_fold/main'
include { EVALUATE               } from '../modules/local/evaluate/main'
include { EXPLAIN                } from '../modules/local/explain/main'
include { MULTIQC                } from '../modules/nf-core/multiqc/main'
include { paramsSummaryMap       } from 'plugin/nf-schema'
include { paramsSummaryMultiqc   } from '../subworkflows/nf-core/utils_nfcore_pipeline'
include { softwareVersionsToYAML } from '../subworkflows/nf-core/utils_nfcore_pipeline'
include { methodsDescriptionText } from '../subworkflows/local/utils_nfcore_armbenefit_pipeline'

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    RUN MAIN WORKFLOW
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    cohort (samplesheet row)
      └─ PREPARE_COHORT ──┬─ COHORT_SUMMARY ─────────────────────────────┐
                          ├─ BENCHMARK_FOLD × (repeats × folds) ─┐ scatter│
                          │                                      └─ EVALUATE (gather) ─┤
                          └─ EXPLAIN (after all folds: uses the tuning choices) ───────┴─ MULTIQC
*/

workflow ARMBENEFIT {

    take:
    ch_samplesheet // channel: [ meta(id, format), expression, [ clinical files ] ]
    multiqc_config
    multiqc_logo
    multiqc_methods_description
    outdir

    main:

    def ch_versions = channel.empty()
    def ch_multiqc_files = channel.empty()

    //
    // MODULE: tidy cohort + input checksums
    //
    PREPARE_COHORT ( ch_samplesheet )
    def ch_cohort = PREPARE_COHORT.out.cohort    // [ meta, clinical, expression ]

    //
    // MODULE: cohort tables, Figure 1, batch check
    //
    COHORT_SUMMARY ( ch_cohort )
    ch_multiqc_files = ch_multiqc_files.mix(COHORT_SUMMARY.out.mqc.map { _meta, files -> files })

    //
    // MODULE: nested cross-validation, one task per (repeat, fold): the scatter
    //
    def n_tasks = params.cv_repeats * params.cv_folds
    def ch_folds = channel.of(0..<params.cv_repeats).combine(channel.of(0..<params.cv_folds))
    BENCHMARK_FOLD (
        ch_cohort.combine(ch_folds)                 // [ meta, clinical, expression, rep, fold ]
    )

    //
    // MODULE: gather every fold of a cohort, then evaluate
    //
    def ch_oof    = BENCHMARK_FOLD.out.oof.groupTuple(size: n_tasks)
    def ch_tuning = BENCHMARK_FOLD.out.tuning.groupTuple(size: n_tasks)
    EVALUATE ( ch_oof.join(ch_tuning) )             // [ meta, [oof...], [tuning...] ]
    ch_multiqc_files = ch_multiqc_files.mix(EVALUATE.out.mqc.map { _meta, files -> files })

    //
    // MODULE: final ensemble + Integrated Gradients (optional)
    //
    if (!params.skip_explain) {
        def gene_sets = params.gene_sets ? file(params.gene_sets, checkIfExists: true) : []
        EXPLAIN (
            ch_cohort.join(ch_tuning),              // [ meta, clinical, expression, [tuning...] ]
            gene_sets
        )
        ch_multiqc_files = ch_multiqc_files.mix(EXPLAIN.out.mqc.map { _meta, files -> files })
    }

    //
    // Collate and save software versions
    //
    def topic_versions = channel.topic("versions")
        .distinct()
        .branch { entry ->
            versions_file: entry instanceof Path
            versions_tuple: true
        }

    def topic_versions_string = topic_versions.versions_tuple
        .map { process, tool, version ->
            [ process[process.lastIndexOf(':')+1..-1], "  ${tool}: ${version}" ]
        }
        .groupTuple(by:0)
        .map { process, tool_versions ->
            tool_versions.unique().sort()
            "${process}:\n${tool_versions.join('\n')}"
        }

    def ch_collated_versions = softwareVersionsToYAML(ch_versions.mix(topic_versions.versions_file))
        .mix(topic_versions_string)
        .collectFile(
            storeDir: "${outdir}/pipeline_info",
            name:  'armbenefit_software_'  + 'mqc_'  + 'versions.yml',
            sort: true,
            newLine: true
        )

    //
    // MODULE: MultiQC
    //
    ch_multiqc_files = ch_multiqc_files.mix(ch_collated_versions)
    def ch_summary_params = paramsSummaryMap(workflow, parameters_schema: "nextflow_schema.json")
    def ch_workflow_summary = channel.value(paramsSummaryMultiqc(ch_summary_params))
    ch_multiqc_files = ch_multiqc_files.mix(ch_workflow_summary.collectFile(name: 'workflow_summary_mqc.yaml'))
    def ch_multiqc_custom_methods_description = multiqc_methods_description
        ? file(multiqc_methods_description, checkIfExists: true)
        : file("${projectDir}/assets/methods_description_template.yml", checkIfExists: true)
    def ch_methods_description = channel.value(methodsDescriptionText(ch_multiqc_custom_methods_description))
    ch_multiqc_files = ch_multiqc_files.mix(ch_methods_description.collectFile(name: 'methods_description_mqc.yaml', sort: true))
    MULTIQC(
        ch_multiqc_files.flatten().collect().map { files ->
            [
                [id: 'armbenefit'],
                files,
                multiqc_config
                    ? file(multiqc_config, checkIfExists: true)
                    : file("${projectDir}/assets/multiqc_config.yml", checkIfExists: true),
                multiqc_logo ? file(multiqc_logo, checkIfExists: true) : [],
                [],
                [],
            ]
        }
    )
    emit:multiqc_report = MULTIQC.out.report.map { _meta, report -> [report] }.toList() // channel: /path/to/multiqc_report.html
    versions       = ch_versions                 // channel: [ path(versions.yml) ]
}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    THE END
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/
