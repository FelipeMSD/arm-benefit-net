process EVALUATE {
    tag "${meta.id}"
    label 'process_single'

    conda "${moduleDir}/environment.yml"
    container 'ghcr.io/felipemsd/arm-benefit-net:0.2.0'

    input:
    tuple val(meta), path(oof, stageAs: 'oof/*'), path(tuning, stageAs: 'tuning/*')

    output:
    tuple val(meta), path("*.{csv,png}"), emit: results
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
    armbenefit evaluate \\
        --oof oof/* \\
        --tuning tuning/* \\
        --outdir . \\
        ${args}
    """

    stub:
    """
    touch table2_prediction.csv table3_benefit.csv table4_policy.csv fig2_prediction.png table2_prediction_mqc.tsv fig2_prediction_mqc.png
    """
}
