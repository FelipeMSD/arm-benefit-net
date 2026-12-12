process COHORT_SUMMARY {
    tag "${meta.id}"
    label 'process_single'

    conda "${moduleDir}/environment.yml"
    container 'ghcr.io/felipemsd/arm-benefit-net:0.2.0'

    input:
    tuple val(meta), path(clinical), path(expression)

    output:
    tuple val(meta), path("*.{csv,json,png}"), emit: results
    tuple val(meta), path("*_mqc.{tsv,png}"), emit: mqc
    tuple val("${task.process}"), val('armbenefit'), eval('armbenefit version'), topic: versions, emit: versions_armbenefit
    tuple val("${task.process}"), val('python'), eval("python --version | sed 's/Python //'"), topic: versions, emit: versions_python

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    """
    export OMP_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus}
    export MPLCONFIGDIR=\$PWD/.matplotlib
    armbenefit summary \\
        --id ${meta.id} \\
        --clinical ${clinical} \\
        --expression ${expression} \\
        --outdir . \\
        ${args}
    """

    stub:
    """
    touch table1_cohort.csv cohort_summary.json fig1_cohort.png table1_cohort_mqc.tsv fig1_cohort_mqc.png
    """
}
