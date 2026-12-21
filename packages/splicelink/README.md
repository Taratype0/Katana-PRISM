# SpliceLink (`splicelink` `v1.1.1`)

[← Back to Katana-PRISM Root](../../README.md) · [Interactive Documentation & Live Demo](https://taratype0.github.io/Katana-PRISM/#module-splicelink)

**SpliceLink** is a standalone Python package for **binomial-debiased, donor-equitable co-splicing network construction and module discovery** across multi-condition or multi-donor bulk RNA-seq cohorts.

---

## What Problem Does It Solve?

Applying standard gene co-expression tools (such as raw-variance WGCNA) directly to splicing `PSI` ratios introduces two systematic artifacts:

1. **Low-depth binomial noise masquerades as high variance:** An exon covered by only `10` junction reads has a binomial sampling variance of up to `0.25 / 10 = 0.025` even when true biological inclusion is constant across every sample—causing raw-variance feature selection to fill networks with noisy, low-coverage junctions.
2. **Single-donor baseline outliers dominate modules:** In multi-donor cohorts or longitudinal time courses, an individual donor with a private genetic splicing quantitative trait locus (sQTL) can drive high variance that looks like a cohort-wide module.

**How `SpliceLink` works:**
- **Competing-junction usage masking:** Masks individual sample observations with fewer than `10` supporting junction reads (`u = c / t`) without dropping the entire event across well-covered samples.
- **Donor-equitable `ExcessBioVar` selection:** Subtracts expected per-sample binomial sampling variance from total donor-weighted variance and excludes events where a single biological donor/subject accounts for `≥ 50%` of variance.
- **Robust Tukey `bicor` + Signed Topological Overlap (TOM):** Builds outlier-resistant biweight midcorrelation (`bicor`) signed TOM networks, identifies modules via Dynamic Tree Cut + eigengene merging, scores per-sample module PC1 trajectories, and optionally tests MSigDB/GO pathway enrichment against deduplicated network host genes.

---

## Standalone Installation

```bash
pip install ./packages/splicelink
splicelink --version
```

---

## Quick Start

### 1. Direct from an `rMATS` Directory

```bash
splicelink \
  --rmats-dir path/to/rmats_post \
  --samples samplesheet.csv \
  --contrasts contrasts.csv \
  --output-dir out_splicelink
```

### 2. From Precomputed Usage (`PSI`) and Read-Support Matrices

```bash
splicelink \
  --usage psi_events_by_samples.tsv \
  --support depth_events_by_samples.tsv \
  --samples samplesheet.csv \
  --annotation event_to_gene.tsv \
  --gmt pathways.gmt \
  --output-dir out_splicelink
```

### 3. Feed `SpliceLink` Modules Directly into `SpliceTrace` (Module-to-RBP Bridge)

```bash
splicetrace \
  --rmats path/to/rmats_post \
  --fasta genome.fa \
  --gtf annotation.gtf \
  --splicelink-modules out_splicelink/module_assignments.tsv \
  --splicelink-scores out_splicelink/module_scores.tsv \
  --output-dir out_splicetrace
```

---

## Input File Formats

| Flag | Format | Required Columns / Layout |
| :--- | :--- | :--- |
| `--rmats-dir` or `--bundle` | Directory | External `rMATS` directory or Katana upstream `katana_bundle` directory |
| `--usage` | TSV(`.gz`) | Rows = `event_key`, columns = `sample_id`, values = `PSI` / relative junction usage in `[0, 1]` |
| `--support` | TSV(`.gz`) | Optional matching read-depth denominator matrix (`IJC + SJC`) for binomial variance subtraction |
| `--samples` | CSV / TSV | `sample` (or `sample_id`), `condition`, and optional `subject` / `biological_sample_id` / `donor_id` |
| `--annotation` | TSV | Optional `event_key`, `gene_id` (and `gene_symbol`) mapping when running from custom `--usage` matrices |
| `--gmt` | `.gmt` | Optional Gene Matrix Transposed file (GO / Reactome / MSigDB) for host-gene deduplicated module ORA |

---

## Key CLI Parameters

| Option | Default | Description |
| :--- | :--- | :--- |
| `--feature-cap` | `5000` | Maximum top `ExcessBioVar` events entering TOM construction |
| `--ranking-metric` | `excess_bio_variance` | Feature ranking criterion (`excess_bio_variance` or raw `variance` baseline) |
| `--power` | `6` (`0` = auto) | Soft-thresholding power `β` (defaults to `6`; set `0` to automatically select scale-free `pick_soft_threshold`) |
| `--min-module-size` | `20` | Minimum number of splicing events required to form a non-grey module |
| `--merge-cut-height` | `0.25` | Module eigengene dissimilarity threshold (`1 − r`) for merging closely correlated modules |
| `--backend` | `python` | Pure-Python signed TOM + Dynamic Tree Cut (`python`, assigns all selected events) or `r-wgcna` (`blockwiseModules` reference backend) |
| `--subsamples` | `0` | Optional outer donor-deletion resampling count for partition stability auditing |
| `--threads` | auto | CPU thread hint for vectorized BLAS correlation and TOM matrix kernels |

---

## Output Files Reference (`--output-dir`)

| File | Contents |
| :--- | :--- |
| `module_assignments.tsv` | Per-event module membership (`M1`, `M2`, ..., or `M0`/unassigned), signed eigengene connectivity (`kME`), host gene, and excess biological variance |
| `module_summary.tsv` | Per-module event counts, unique host-gene counts, PC1 variance explained, and between-donor variance share |
| `module_scores.tsv` | Sample-by-module PC1 eigengene trajectory scores (standardized across the study cohort) |
| `module_pc1_basis.tsv` | Frozen event loadings defining each module's PC1 score for held-out projection |
| `module_genes.tsv` | Deduplicated host-gene lists per co-splicing module |
| `module_pathway_enrichment.tsv` | Joint BH-corrected module × pathway hypergeometric enrichment table (when `--gmt` is provided; deduplicated by host gene against the network background) |
| `event_selection_audit.tsv.gz` | Complete audit of every input event, including read-depth eligibility, single-donor variance share, and exclusion reason |
| `run_receipt.json` | Selected soft-threshold power, feature counts, runtime diagnostics, and SHA256 provenance |

---

## Sample-Size & Interpretation Guidelines

- **Recommended Cohort Size:** **`N ≥ 12` bulk RNA-seq libraries** spanning multiple conditions, time points, or biological donors (`N = 8–11` runs should be treated as exploratory because dendrogram partition boundaries become sensitive near small sample floors).
- **Biological Donor Column:** Always supply a `subject` / `donor_id` column in `--samples` when multiple libraries originate from the same individual or animal so donor-equitable weighting and between-donor variance diagnostics activate automatically.
