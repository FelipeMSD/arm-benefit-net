process PREPARE_COHORT {
    tag "${meta.id}"
    label 'process_single'

    conda "${moduleDir}/environment.yml"
    container 'ghcr.io/felipemsd/arm-benefit-net:0.2.0'

    input:
    tuple val(meta), path(expression), path(clinical)

    output:
    tuple val(meta), path("${meta.id}.clinical.csv"), path("${meta.id}.expression.tsv.gz"), emit: cohort
    tuple val(meta), path("${meta.id}.checksums.tsv"), emit: checksums
    tuple val(meta), path("${meta.id}.prepare.json"), emit: json
    tuple val("${task.process}"), val('armbenefit'), eval('armbenefit version'), topic: versions, emit: versions_armbenefit
    tuple val("${task.process}"), val('python'), eval("python --version | sed 's/Python //'"), topic: versions, emit: versions_python

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    """
    export OMP_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus}
    export MPLCONFIGDIR=\$PWD/.matplotlib
    armbenefit prepare \\
        --id ${meta.id} \\
        --format ${meta.format} \\
        --expression ${expression} \\
        --clinical ${clinical} \\
        ${args}
    """

    stub:
    """
    touch ${meta.id}.clinical.csv ${meta.id}.checksums.tsv ${meta.id}.prepare.json
    echo | gzip > ${meta.id}.expression.tsv.gz
    """
}
