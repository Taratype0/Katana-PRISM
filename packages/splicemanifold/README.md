# SpliceManifold (`splicemanifold` `v1.1.1`)

[← Back to Katana-PRISM Root](../../README.md) · [Interactive Documentation & Live Demo](https://taratype0.github.io/Katana-PRISM/#module-splicemanifold)

**SpliceManifold** is a standalone Python package for **read-precision differential splicing qualification (`PS-DAS`)** and **depth-stabilized splicing manifold embeddings** across both bulk RNA-seq (`rMATS` or custom PSI tables) and full-length single-cell RNA-seq (`Smart-seq2/3`).

---

## What Problem Does It Solve?

1. **Symmetric read-depth filters discard asymmetric biology (`PS-DAS`):**
   Standard `rMATS` post-filters typically require `mean total junction reads ≥ 20` across both groups. Whenever an alternative exon introduces a premature termination codon and triggers **nonsense-mediated mRNA decay (NMD)**—or whenever a receptor isoform is expressed only after cellular activation—one condition naturally has low read counts and gets discarded. Conversely, unfiltered `rMATS` calls thousands of noisy low-depth events.
   **Solution:** `SpliceManifold` evaluates uncertainty directly from raw inclusion/skipping junction counts using a **Jeffreys posterior standard error gate (`SE ≤ 0.16`)** paired with an **anchor-supported asymmetric switch rescue rule**, cutting experimental-background calls by ~70% while retaining ~75% of genuine asymmetric switches without altering native `rMATS` *P* values or FDRs.

2. **Dropout and low coverage distort splicing PCA and UMAP (`SpliceManifold` & `SpliceManifold-SC`):**
   In multi-donor bulk cohorts and `Smart-seq2/3` single-cell atlases, complete-case PCA drops almost every high-variance splicing event, whereas unweighted mean imputation pulls low-coverage cells toward artificial centers.
   **Solution:** `SpliceManifold` applies **label-free global-mean Empirical-Bayes binomial shrinkage (`κ = 10`)**—never using sample condition labels—and computes **Fisher-information precision-weighted PCA, Ward clustermaps, donor-stratified PERMANOVA, and Procrustes-aligned splicing-vs-expression dual UMAPs (`ΔkNN`)**.

---

## Standalone Installation

No Nextflow, STAR, or `rMATS` binary installation is required:

```bash
pip install ./packages/splicemanifold
splicemanifold --version
```

---

## Quick Start

### 1. Bulk RNA-seq (Direct from an `rMATS` Output Folder)

```bash
splicemanifold bulk \
  --rmats-dir path/to/rmats_post \
  --samples samplesheet.csv \
  --contrasts contrasts.csv \
  --outdir out_manifold
```

### 2. Bulk RNA-seq (From Any Precomputed `PSI` + Read-Support Matrix)

```bash
splicemanifold bulk \
  --psi-matrix psi_events_by_samples.tsv \
  --support-matrix depth_events_by_samples.tsv \
  --samples samplesheet.csv \
  --outdir out_manifold
```

### 3. Single-Cell `Smart-seq2/3` Embedding & Expression Divergence

```bash
splicemanifold single-cell \
  --psi sc_psi.tsv.gz \
  --support sc_support.tsv.gz \
  --metadata sc_cells.tsv \
  --events sc_events.tsv \
  --expression sc_expression.tsv.gz \
  --cells-as-rows \
  --outdir out_sc_manifold
```

---

## Input File Formats

| Flag | Format | Required Columns / Layout |
| :--- | :--- | :--- |
| `--rmats-dir` | Directory | Standard `rMATS` output folder containing `{SE,MXE,RI,A5SS,A3SS}.MATS.{JCEC,JC}.txt` |
| `--samples` | CSV / TSV | `sample` (or `sample_id`), `condition`, and optional `subject` / `donor_id` for paired PERMANOVA strata |
| `--contrasts` | CSV / TSV | Optional: `contrast`, `treatment`, `control`, and optional `paired` (`True`/`False`) |
| `--psi` / `--psi-matrix` | TSV(`.gz`) | Numeric `PSI` values in `[0, 1]` (`events × samples/cells`, or `cells × events` with `--cells-as-rows`) |
| `--support` / `--support-matrix` | TSV(`.gz`) | Matching effective or total junction read counts (`IJC + SJC`) per entry |
| `--metadata` (single-cell) | TSV / CSV | `cell_id`, `condition`, `cell_type`, and `donor_id` (auto-detected or specified via `--donor-col`) |
| `--expression` (single-cell) | TSV(`.gz`) | Optional log-normalized host-gene expression matrix for Procrustes dual-modality UMAP and `ΔkNN` divergence |

---

## Key CLI Parameters

### `splicemanifold bulk`

| Option | Default | Description |
| :--- | :--- | :--- |
| `--rmats-mode` | `JCEC` | `rMATS` count table to load (`JCEC` or `JC`) |
| `--fdr-cutoff` | `0.05` | Maximum `rMATS` BH-adjusted FDR for `PS-DAS` qualification |
| `--dpsi-cutoff` | `0.10` | Minimum effect size `\|ΔΨ\|` (`0.10` = 10 percentage points) |
| `--min-effective-reads` | `10` | Minimum length-normalized effective junction reads required in `≥ 75%` of replicates |
| `--max-jeffreys-se` | `0.16` | Maximum pooled Jeffreys raw junction-proportion posterior `SE_Jeff(Δp̂)` ceiling |
| `--prior-kappa` | `10.0` | Label-free Empirical-Bayes binomial prior concentration (`κ`) |
| `--manifold-top-n` | `2500` | Number of top excess-biological-variance events entering unsupervised PCA/UMAP |
| `--supervised` | `off` | Restrict manifold embedding to qualified `PS-DAS` events (diagnostic only; default is unsupervised) |

### `splicemanifold single-cell`

| Option | Default | Description |
| :--- | :--- | :--- |
| `--cells-as-rows` | `off` | Set when `--psi`, `--support`, and `--expression` store `cell_id` on rows |
| `--donor-col` | auto | Explicit biological donor/animal column name for stratified PERMANOVA |
| `--manifold-top-n` | `1000` | Top high-variance events/isoforms entering the precision-weighted kernel |
| `--min-present-fraction` | `0.10` | Minimum fraction of cells with observed junction support per feature |
| `--prior-kappa` | `10.0` | Global-mean Empirical-Bayes shrinkage strength (`κ`) |
| `--k-neighbors` | `12` | Neighborhood size `k` for UMAP and cross-modality `ΔkNN` divergence |

---

## Output Files Reference

### Bulk Outputs (`--outdir`)

| File | Contents |
| :--- | :--- |
| `ps_das_events.tsv` | Complete event catalog annotated with `ordinary_das`, `ps_das`, `asymmetric_rescued`, Jeffreys `SE(ΔΨ)`, and per-group effective support |
| `psi_matrix.tsv` / `support_matrix.tsv` | Harmonized event-by-sample observed `PSI` and junction depth matrices (`0-based` canonical event IDs) |
| `sample_manifold_coordinates.tsv` | Sample PC1–PC5 and UMAP coordinates with condition/subject annotations |
| `psi_clustermap.{svg,png}` | Editable vector SVG & 600-DPI PNG Empirical-Bayes Z-PSI Ward clustermap |
| `psi_pca.{svg,png}` | Precision-weighted PCA plot annotated with permutation PERMANOVA `R²` and *P* value (paired-strata aware when `subject` is present) |
| `run_receipt.json` | Full parameter provenance, event counts, PERMANOVA statistics, and SHA256 audit |

### Single-Cell Outputs (`--outdir`)

| File | Contents |
| :--- | :--- |
| `sc_cell_manifold_coordinates.tsv` | Per-cell splicing PCA/UMAP coordinates, Procrustes-aligned expression UMAP coordinates, and per-cell `ΔkNN` modality divergence |
| `sc_dual_psi_umap.{svg,png}` | Publication-ready side-by-side Splicing (`Ψ`) vs Host-Gene Expression UMAP |
| `sc_psi_pca.{svg,png}` / `sc_psi_clustermap.{svg,png}` | Precision-weighted single-cell splicing PCA and donor/cell-type clustermap |
| `run_receipt.json` | Feature retention audit, donor-stratified PERMANOVA `R²`/*P*, and global `ΔkNN` summary |

---

## Operating Guidelines

- **Minimum Replicates:** `PS-DAS` supports `≥ 2` replicates per group (`≥ 3–4` recommended). Native `rMATS` *P* values and FDRs are preserved unchanged.
- **Unsupervised Default:** By default, `SpliceManifold` embeds events selected by **label-free excess biological variance** across all samples so PCA/UMAP separation is never circularly inflated by pre-selecting differential hits.
