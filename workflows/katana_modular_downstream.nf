// Native nf-core scatter-gather downstream workflow orchestrating Katana-PRISM 1.1.1 packages:
//   1. SPLICEMANIFOLD (study-wide PS-DAS qualification + Empirical-Bayes PSI Clustermap/PCA/UMAP)
//   2. SPLICELINK      (study-wide Excess-BioVar Signed TOM co-splicing network)
//   3. SPLICETRACE         (per-contrast parallel 169-human / 168-mouse RBP [621 PWM] splicing map, module bridge & NMD/UniProt consequences)
//   4. KATANA_CROSS_PARADIGM (rMATS × DEXSeq × SUPPA2 AF/AL × stageR DTU × GTF cross-paradigm resolver)
//   5. KATANA_REPORT       (unified 4-facet GO/KEGG ORA + MultiQC 5'->3' synthesis + REPORT.html & REPORT.zip)

include { SPLICEMANIFOLD; SPLICELINK; SPLICETRACE; KATANA_CROSS_PARADIGM; KATANA_REPORT } from '../modules/local/katana_prism_modules'

workflow KATANA_MODULAR_DOWNSTREAM {
    take:
    ch_bundle        // path: katana_bundle
    ch_contrasts     // path: contrastsheet.csv
    ch_fasta         // path: genome.fasta
    ch_gtf           // path: annotation.gtf

    main:
    ch_versions = Channel.empty()

    // 1. Study-wide PS-DAS qualification & Splicing Manifold (SpliceManifold)
    SPLICEMANIFOLD(
        params.study_name,
        ch_bundle,
        params.rmats_mode,
        params.das_fdr,
        params.das_dpsi
    )
    ch_manifold = SPLICEMANIFOLD.out.results.first()
    ch_versions = ch_versions.mix(SPLICEMANIFOLD.out.versions)

    // 2. Study-wide Co-Splicing Network (SpliceLink)
    if (!params.skip_network) {
        SPLICELINK(
            params.study_name,
            ch_bundle,
            params.rmats_mode,
            params.network_min_module_size,
            params.network_merge_cut_height,
            params.with_network_bootstrap ? 30 : 0
        )
        ch_splicelink = SPLICELINK.out.results.first()
        ch_versions  = ch_versions.mix(SPLICELINK.out.versions)
    } else {
        ch_splicelink = Channel.value(file('NO_SPLICELINK'))
    }

    // 3. Per-Contrast Parallel Cis-Regulatory RBP Map & Isoform Protein Consequences (SpliceTrace)
    if (!params.skip_splicetrace) {
        ch_contrast_rmats = ch_contrasts
            .splitCsv(header: true)
            .combine(ch_bundle)
            .map { row, bundle ->
                def cid = (row.contrast ?: row.contrast_id ?: row.comparison_id)?.toString()?.trim()
                def treat = (row.treatment ?: row.numerator ?: '')?.toString()?.trim()
                def ctrl = (row.control ?: row.denominator ?: '')?.toString()?.trim()
                def cands = [
                    "rmats/${cid}/rmats_post",
                    "rmats/${cid}",
                    "rnasplicing/rmats/${cid}/rmats_post",
                    treat && ctrl ? "rnasplicing/rmats/${treat}-${ctrl}/rmats_post" : null,
                    treat && ctrl ? "rnasplicing/rmats/${ctrl}-${treat}/rmats_post" : null,
                ].findAll { it != null }.collect { bundle.resolve(it) }
                def chosen = cands.find { java.nio.file.Files.isDirectory(it) } ?: cands[0]
                tuple(cid, chosen)
            }

        SPLICETRACE(
            ch_contrast_rmats,
            ch_fasta,
            ch_gtf,
            params.species ?: 'mouse',
            params.rmats_mode ?: 'JCEC',
            ch_splicelink,
            ch_bundle
        )
        ch_splicetrace_all = SPLICETRACE.out.results.map { cid, dir -> dir }.collect()
        ch_versions        = ch_versions.mix(SPLICETRACE.out.versions.first())
    } else {
        ch_splicetrace_all = Channel.value(file('NO_SPLICETRACE'))
    }

    // 4. Cross-Paradigm Synthesis (rMATS × DEXSeq × SUPPA2 AF/AL × stageR DTU × GTF)
    if (!params.skip_cross_paradigm) {
        KATANA_CROSS_PARADIGM(
            params.study_name,
            ch_bundle,
            ch_gtf,
            params.rmats_mode ?: 'JCEC',
            params.das_fdr,
            ch_splicetrace_all
        )
        ch_cross_paradigm = KATANA_CROSS_PARADIGM.out.results.first()
        ch_versions       = ch_versions.mix(KATANA_CROSS_PARADIGM.out.versions)
    } else {
        ch_cross_paradigm = Channel.value(file('NO_CROSS_PARADIGM'))
    }

    // 5. Unified Executive Report & Portable Archive (Katana Report)
    KATANA_REPORT(
        params.study_name,
        ch_bundle,
        ch_fasta,
        ch_gtf,
        params.species ?: 'auto',
        params.rmats_mode ?: 'JCEC',
        params.das_fdr,
        params.das_dpsi,
        ch_manifold,
        ch_splicelink,
        ch_splicetrace_all,
        ch_cross_paradigm
    )
    ch_versions = ch_versions.mix(KATANA_REPORT.out.versions)

    emit:
    report_html    = KATANA_REPORT.out.html
    report_zip     = KATANA_REPORT.out.archive
    report_dir     = KATANA_REPORT.out.report_dir
    splicemanifold = ch_manifold
    splicelink      = ch_splicelink
    cross_paradigm = ch_cross_paradigm
    versions       = ch_versions
}
