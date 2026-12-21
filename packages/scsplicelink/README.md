# scSpliceLink (`scsplicelink` `v1.1.1`)

[← Back to Katana-PRISM Root](../../README.md) · [Interactive Documentation & Live Demo](https://taratype0.github.io/Katana-PRISM/#module-scsplicelink)

**scSpliceLink** is a standalone Python package for **donor-aware, support-precision isoform co-usage network construction and module discovery** on full-length single-cell RNA-seq (`Smart-seq2/3`).

---

## What Problem Does It Solve?

Building co-splicing or isoform co-usage networks in single-cell RNA-seq fails under standard cell-pooled correlation pipelines for three reasons:

1. **Severe per-cell junction sparsity:** Most splicing events are observed in only a subset of cells, and low-read cells exhibit extreme `0 / 1` binary `PSI` variance driven purely by binomial sampling.
2. **Unequal cell counts per biological donor:** Treating 500 cells from one donor and 30 cells from another donor equally lets a single high-cell-count individual dominate pairwise correlations.
3. **Trivial same-gene isoform competition:** Mutually exclusive transcripts or adjacent splice junctions inside the *same* host gene negatively correlate by arithmetic construction (`u₁ + u₂ = 1`), creating fake "co-splicing modules" that reflect single-gene bookkeeping rather than trans-gene regulatory programs.

**How `scSpliceLink` works:**
- **Hybrid-Manifold `ExcessBioVar` Selection:** Combines binomial-debiased excess biological variance with precision-manifold neighborhood coherence (and optional host-expression orthogonality) to select genuinely structured single-cell splicing events.
- **Donor-Capped Kish Precision Weighting:** Caps per-donor leverage and weights pairwise cell/block co-usage by read-support precision and Kish effective sample size (`N_eff`).
- **Empirical-Bayes Fisher-`z` Shrinkage & Intra-Gene Zeroing:** Shrinks noisy low-overlap pairwise correlations toward zero in Fisher-`z` space and explicitly zeroes same-host-gene event pairs before signed Topological Overlap (TOM) clustering.

---

## Standalone Installation

```bash
pip install ./packages/scsplicelink
scsplicelink --version
```

---

## Quick Start

### 1. Full Multi-Donor `Smart-seq2/3` Co-Splicing Network

```bash
scsplicelink \
  --usage sc_psi.tsv.gz \
  --support sc_support.tsv.gz \
  --metadata sc_cells.tsv \
  --event-genes sc_event_genes.tsv \
  --host-expr sc_expression.tsv.gz \
  --gmt pathways.gmt \
  --out out_scsplicelink
```

### 2. Restrict Network Discovery to a Specific Pairwise Contrast

```bash
scsplicelink \
  --usage sc_psi.tsv.gz \
  --support sc_support.tsv.gz \
  --metadata sc_cells.tsv \
  --event-genes sc_event_genes.tsv \
  --group-col condition \
  --numerator Activated \
  --denominator Resting \
  --out out_scsplicelink_contrast
```

---

## Input File Formats

| Flag | Format | Required Columns / Layout |
| :--- | :--- | :--- |
| `--usage` | TSV(`.gz`) | Rows = `cell_id`, columns = `event_id` (or isoform ID), values = observed `PSI` / relative usage in `[0, 1]` (`NA` for unobserved entries) |
| `--support` | TSV(`.gz`) | Optional `cell_id × event_id` read-count denominators (`IJC + SJC` or gene estimated fragments) |
| `--metadata` | TSV / CSV | `cell_id`, `donor_id` (or auto-detected animal/subject column), `cell_type`, `condition`, and optional `qc_pass` |
| `--event-genes` | TSV | `event_id`, `gene_id` (and optional `gene_symbol`) — required to enforce zeroed intra-gene pairs and host-gene deduplicated ORA |
| `--host-expr` | TSV(`.gz`) | Optional `cell_id × gene_id` log-expression matrix for the `hybrid_manifold_excess_bio_var` selector |
| `--gmt` | `.gmt` | Optional pathway gene-set file (GO / Reactome / MSigDB) for host-gene deduplicated module enrichment |

---

## Key CLI Parameters

| Option | Default | Description |
| :--- | :--- | :--- |
| `--donor-col` | auto | Explicit biological donor/animal column name (`donor_id`, `mouse_id`, `subject`, etc.) |
| `--select-budget` | `1500` | Top-`K` single-cell events/isoforms selected prior to TOM construction (`0` = keep all QC-eligible features) |
| `--selector` | `hybrid_manifold_excess_bio_var` | Feature selector: `hybrid_manifold_excess_bio_var`, `reliability_excess_bio_var`, or `excess_bio_var` |
| `--level` | `cell_state_distribution` | Aggregation/correlation regime (`between_donor`, `cell_state_distribution`, or `within_state_cell`) |
| `--min-module-size` | `15` | Minimum assigned events required to form a non-grey single-cell co-splicing module |
| `--repeats` | `20` | Subsampling repeats for module co-assignment stability auditing |
| `--threads` | auto | CPU thread hint for vectorized BLAS correlation kernels |

---

## Output Files Reference (`--out`)

| File | Contents |
| :--- | :--- |
| `scsplicelink_modules.tsv` | Per-event module assignment (`M1`, `M2`, ...), signed connectivity, host gene, and stability support (pass directly to `scsplicetrace --splicelink-modules`) |
| `scsplicelink_edges.tsv` | Top precision-shrunk cross-gene co-splicing edges (`event_u`, `event_v`, `gene_u`, `gene_v`, shrunk `r`, and TOM weight) |
| `scsplicelink_selected_events.tsv` | Ranked feature-selection table with `ExcessBioVar`, manifold reliability, and effective donor coverage |
| `scsplicelink_event_audit.tsv` | Full QC audit recording per-event cell coverage, donor representation, and exclusion reasons |
| `scsplicelink_module_enrichment.tsv` | *(With `--gmt`)* Host-gene deduplicated BH-adjusted pathway enrichment table across discovered modules |
| `scsplicelink_summary.json` | Run summary, donor counts, module counts, and provenance metadata |

---

## Operating Guidelines

- **Biological Replicates:** Multi-donor cohorts (`D ≥ 2` donors, `≥ 30` cells per `donor × state` block at `support ≥ 10`) are strongly recommended so `scSpliceLink` can separate reproducible cross-donor isoform programs from single-donor baseline offsets.
- **Module-to-RBP Attribution:** Pipe `scsplicelink_modules.tsv` into `scsplicetrace --splicelink-modules` to test which cis-regulatory RBP motifs are enriched within each single-cell module.
