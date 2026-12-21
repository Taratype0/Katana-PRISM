# Katana Studio & Katana Report (`katana-studio` `v1.1.1`)

[← Back to Katana-PRISM Root](../../README.md) · [Open Live Bulk Report](https://taratype0.github.io/Katana-PRISM/bulk/REPORT.html) · [Open Live Single-Cell Report](https://taratype0.github.io/Katana-PRISM/singlecell/REPORT.html)

**`katana-studio`** is the synthesis, visualization, and interactive exploration package of **Katana-PRISM**. It provides two complementary CLI tools:

1. **`katana-report`** — Compiles upstream Nextflow outputs (or standalone `SpliceManifold` + `SpliceLink` + `SpliceTrace` runs) into a **zero-server, self-contained 8-chapter `REPORT.html`** and a **SHA256-audited `REPORT.zip` archive** containing every underlying CSV/TSV plot table.
2. **`katana-studio`** — Launches a **local interactive web workbench (`http://127.0.0.1:18775`)** on any `REPORT.zip` or report directory to explore candidate genes, filter gene biotypes without reprocessing BAMs, run live GO/KEGG/Reactome enrichment, inspect 13-channel RBP motif maps, and render on-demand 4-track Sashimi & UniProt cards.

---

## Standalone Installation

```bash
pip install ./packages/katana_studio
katana-report --version
katana-studio --version
```

---

## Quick Start

### 1. Build a Self-Contained Bulk RNA-seq Report

#### From a Nextflow `katana_bundle` Directory:

```bash
katana-report bulk \
  --bundle results/katana_bundle \
  --splicemanifold-dir results/splicemanifold \
  --splicelink-dir results/splicelink \
  --splicetrace-dirs results/splicetrace/* \
  --study-name "Cortical Activity Splicing Study" \
  --species mouse \
  --outdir results/report
```

#### Direct from Standalone `rMATS` Outputs (No Nextflow Bundle Needed):

```bash
katana-report bulk \
  --rmats path/to/rmats_post \
  --samples samplesheet.csv \
  --contrasts contrasts.csv \
  --deseq2 path/to/deseq2_results \
  --fasta genome.fa \
  --gtf annotation.gtf \
  --splicemanifold-dir out_manifold \
  --splicelink-dir out_splicelink \
  --splicetrace-dirs out_splicetrace \
  --outdir out_report
```

### 2. Build a Self-Contained Single-Cell (`Smart-seq2/3`) Report

```bash
katana-report single-cell \
  --events sc_events.tsv \
  --cells sc_cells.tsv \
  --psi-matrix sc_psi.tsv.gz \
  --support-matrix sc_support.tsv.gz \
  --expression sc_expression.tsv.gz \
  --gtf annotation.gtf \
  --splicemanifold-dir out_sc_manifold \
  --scsplicelink-dir out_scsplicelink \
  --scsplicetrace-dir out_scsplicetrace \
  --species human \
  --study-name "Human CD4+ T-Cell Smart-seq3 Atlas" \
  --outdir out_sc_report
```

### 3. Launch the Interactive Local Web Workbench

```bash
katana-studio results/report/REPORT.zip --port 18775
```

*(Pass `--no-browser` and `--host 0.0.0.0` on a remote workstation or HPC login tunnel, then forward port `18775` over SSH.)*

---

## What Is Inside the 8-Chapter Report & Interactive Sub-Apps?

Every `REPORT.html` / `REPORT.zip` organizes bulk or single-cell splicing discovery into **eight structured chapters** plus **four standalone interactive HTML explorers** that open directly in any modern browser—even completely offline:

| Chapter / Interactive App | Bulk RNA-seq Scope | Single-Cell `Smart-seq2/3` Scope |
| :--- | :--- | :--- |
| **Ch 01 · Study Design & Sequencing QC** | Library strandedness audit, alignment metrics, 5' → 3' gene-body coverage (`MultiQC`) | Per-cell & per-donor fragment depth, multi-isoform host-gene yield, donor × subtype balance |
| **Ch 02 · Splicing Manifold Landscape** | Empirical-Bayes Z-PSI Ward clustermap, paired/unpaired PERMANOVA PCA, Event-PSI UMAP | Precision-weighted `SpliceManifold-SC` UMAP vs Procrustes host-expression UMAP (`ΔkNN`) |
| **Ch 03 · Precision Differential Splicing** | `PS-DAS` Jeffreys precision volcano & asymmetric switch rescue vs raw `rMATS` | Two-tier global & cell-subtype donor-stratified ΔΨ contrasts and donor concordance |
| **Ch 04 · Cross-Layer Isoform Convergence** | Multi-caller synthesis (`PS-DAS` × `DESeq2` DEG × `DEXSeq` exon bins × `DRIMSeq/stageR` DTU × `SUPPA2` AF/AL) | Expression-silent vs expression-coupled isoform switching (`ΔΨ` vs host `log2FC`) |
| **Ch 05 · Functional Pathway Enrichment** | Host-gene deduplicated GO / KEGG / Reactome ORA across contrasts | Pathway partitioning comparing splicing switches vs differential expression |
| **Ch 06 · Co-Splicing Network Hub (`SpliceLink`)** | `SpliceLink` `ExcessBioVar` signed TOM modules, `kME` hubs, eigengene trajectories | Donor-aware `scSpliceLink` modules, shrunk cross-gene edges, and module ORA |
| **Ch 07 · Cis-Regulatory RBP Maps (`SpliceTrace`)** | 169-human / 168-mouse RBP 13-channel FWL rankings, positional maps, & Module-to-RBP Bridge | `scSpliceTrace` donor sign-flip RBP rankings, mature-RNA motif gain/loss, & module bridge |
| **Ch 08 · 4-Track GeneCards & Proteome Surgery** | BAM RPKM native Sashimi, isoform tracks, `50-nt EJC` NMD, and Swiss-Prot domain remodeling | Single-cell / donor Sashimi tracks, per-donor violin `Ψ`, NMD, and Swiss-Prot domain cards |
| **`CANDIDATE_GENE_WORKBENCH.html`** | Interactive 2×2 multi-evidence gene dossier & searchable priority target table | Interactive single-cell candidate gene & donor-concordance workbench |
| **`SPLICE_NETWORK_EXPLORER.html`** | Interactive force-directed `SpliceLink` hub graph & module inspector | Interactive `scSpliceLink` co-usage graph & module inspector |
| **`PSI_MATRIX.html`** | Searchable, downloadable sample-level `PSI` & read-support matrix browser | Searchable cell- and donor-level `PSI` matrix browser |

---

## Re-Plotting & Data Transparency Guarantee

Every figure in `REPORT.html` is paired with its exact machine-readable source `.tsv` inside `outputs/views/` and recorded with a SHA256 checksum in `report-manifest.json` (`missing_plot_data = 0`), so collaborators can re-plot any panel in `R`, `Python`, or `GraphPad Prism` without hunting through intermediate directories.
