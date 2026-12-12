process BENCHMARK_FOLD {
    tag "${meta.id}:rep${rep}_fold${fold}"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container 'ghcr.io/felipemsd/arm-benefit-net:0.2.0'

    input:
    tuple val(meta), path(clinical), path(expression), val(rep), val(fold)

    output:
    tuple val(meta), path("*.oof.csv.gz"), emit: oof
    tuple val(meta), path("*.tuning.csv"), emit: tuning
    tuple val("${task.process}"), val('armbenefit'), eval('armbenefit version'), topic: versions, emit: versions_armbenefit
    tuple val("${task.process}"), val('python'), eval("python --version | sed 's/Python //'"), topic: versions, emit: versions_python

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    """
    export OMP_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus}
    export MPLCONFIGDIR=\$PWD/.matplotlib
    armbenefit benchmark \\
        --id ${meta.id} \\
        --clinical ${clinical} \\
        --expression ${expression} \\
        --rep ${rep} \\
        --fold ${fold} \\
        ${args}
    """

    stub:
    """
    echo | gzip > ${meta.id}.rep${rep}_fold${fold}.oof.csv.gz
    touch ${meta.id}.rep${rep}_fold${fold}.tuning.csv
    """
}
