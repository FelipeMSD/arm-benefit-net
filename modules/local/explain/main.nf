process EXPLAIN {
    tag "${meta.id}"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container 'ghcr.io/felipemsd/arm-benefit-net:0.2.0'

    input:
    tuple val(meta), path(clinical), path(expression), path(tuning, stageAs: 'tuning/*')
    path gene_sets

    output:
    tuple val(meta), path("*.{csv,json,png}"), emit: results
    tuple val(meta), path("*_mqc.{tsv,png}"), emit: mqc
    tuple val("${task.process}"), val('armbenefit'), eval('armbenefit version'), topic: versions, emit: versions_armbenefit
    tuple val("${task.process}"), val('python'), eval("python --version | sed 's/Python //'"), topic: versions, emit: versions_python

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    def sets = gene_sets ? "--gene-sets ${gene_sets}" : ''
    """
    export OMP_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus}
    export MPLCONFIGDIR=\$PWD/.matplotlib
    armbenefit explain \\
        --clinical ${clinical} \\
        --expression ${expression} \\
        --tuning tuning/* \\
        --outdir . \\
        ${sets} \\
        ${args}
    """

    stub:
    """
    touch table5_ig_top_genes.csv explain.json fig5_explainability.png table5_ig_top_genes_mqc.tsv fig5_explainability_mqc.png
    """
}
