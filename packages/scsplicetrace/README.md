# scSpliceTrace (`scsplicetrace` `v1.1.1`)

[← Back to Katana-PRISM Root](../../README.md) · [Interactive Documentation & Live Demo](https://taratype0.github.io/Katana-PRISM/#module-scsplicetrace)

**scSpliceTrace** is a standalone Python engine for **donor-stratified cis-regulatory RBP motif discovery**, **single-cell co-splicing module bridging**, and **single-cell isoform ORF / `50-nt EJC` NMD / UniProt domain consequence prediction** on full-length single-cell RNA-seq (`Smart-seq2/3`).

---

## What Problem Does It Solve?

In single-cell splicing studies, treating hundreds of cells from the same human donor or mouse as independent statistical replicates (**pseudoreplication**) severely inflates false discoveries: under realistic inter-donor baseline heterogeneity (`σ ≥ 0.05–0.15`), cell-pooled Wilcoxon motif scans reach **up to 70% family-wise false-positive rates** on null datasets.

**How `scSpliceTrace` solves pseudoreplication and sparse coverage:**
1. **Within-Donor Aggregation (`donor × state` blocks):** Aggregates junction/isoform usage strictly within each biological donor and condition before computing per-donor ΔΨ shifts, respecting the true biological unit of replication.
2. **Per-Donor FWL Covariate Orthogonalization:** Regresses out GC fraction, CpG density, exon length, baseline inclusion, and host-gene read depth separately on each donor's observed event mask—so missing single-cell coverage never leaks false RBP signal.
3. **Exact `2^D` Paired Donor Sign-Flip `maxT` Permutation:** Evaluates all `169` human (`168` mouse) RBPs (`621` PWMs × `13` spatial/mature-RNA channels) using donor-level sign flips (paired designs) or donor-label permutations (unpaired designs), holding empirical family-wise error near or below the nominal `5%` ceiling.
4. **Single-Cell Isoform Protein & NMD Surgery (`--gtf`):** Translates both inclusion and exclusion isoforms across single-cell switches (`SE`, `A3SS`, `A5SS`, `MXE`, `RI`), classifies `50-nt EJC` poison-exon / skipping NMD fates, and maps altered peptide regions onto `32,408` reviewed Swiss-Prot entries.

---

## Donor Sample-Size Guardrails (Automatic Enforcement)

Because exact two-sided paired sign-flip *P* values have a discrete combinatorics floor of `2 / 2^D`, `scSpliceTrace` enforces transparent donor-count boundaries automatically:

| Paired Biological Donors (`D`) | Minimum Attainable Two-Sided *P* (`2 / 2^D`) | Population-Level `FWER ≤ 0.05` Claim | `scSpliceTrace` Automatic Behavior |
| :--- | :--- | :--- | :--- |
| **`D ≥ 8`** *(Recommended)* | `≤ 0.0078` (`256+` sign flips) | **Supported (high power)** | Full exact/Monte-Carlo donor sign-flip `maxT` FWER & BH FDR |
| **`D = 6–7`** *(Minimum floor)* | `0.03125` (`D = 6`) / `0.0156` (`D = 7`) | **Supported** | Exact `2^D` paired donor sign-flip `maxT` FWER |
| **`D = 2–5`** | `≥ 0.0625` (`D = 5`) | **Not attainable** | Reports donor sign agreement & gene-block within-cohort rankings while **disabling** population donor-FWER claims |
| **`D = 1`** (`--allow-single-donor`) | Single donor / cell line (`N = 1`) | **Exploratory only** | Requires explicit `--allow-single-donor`; runs within-donor gene-block `maxT` labeled as single-donor exploratory |

---

## Standalone Installation

```bash
pip install ./packages/scsplicetrace
scsplicetrace --version
```

---

## Quick Start

### 1. Multi-Donor Paired / Unpaired Cell-State Contrast + Proteome Surgery

```bash
scsplicetrace \
  --events sc_events.tsv \
  --psi sc_psi.tsv.gz \
  --support sc_support.tsv.gz \
  --metadata sc_cells.tsv \
  --fasta GRCh38.primary_assembly.genome.fa \
  --gtf gencode.v44.annotation.gtf \
  --species human \
  --group-col condition \
  --numerator Activated \
  --denominator Resting \
  --out out_scsplicetrace
```

### 2. Bridge `scSpliceLink` Co-Splicing Modules to Candidate RBPs

```bash
scsplicetrace \
  --events sc_events.tsv \
  --psi sc_psi.tsv.gz \
  --metadata sc_cells.tsv \
  --fasta GRCh38.primary_assembly.genome.fa \
  --gtf gencode.v44.annotation.gtf \
  --species human \
  --numerator Activated \
  --denominator Resting \
  --splicelink-modules out_scsplicelink/scsplicelink_modules.tsv \
  --expression sc_expression.tsv.gz \
  --query-rbp PTBP1 \
  --out out_scsplicetrace
```

---

## Input File Formats

| Flag | Format | Required Columns / Layout |
| :--- | :--- | :--- |
| `--events` | TSV | Event coordinate catalog (`event_id`, `gene_id`, `gene_symbol`, `event_type`, `chr`, `strand`, and `0-based` splice coordinates) |
| `--psi` | TSV(`.gz`) | `cell_id × event_id` `PSI` matrix (pass `--transpose-psi` if formatted as `event_id × cell_id`) |
| `--support` | TSV(`.gz`) | Optional matching junction read-depth matrix (`cell_id × event_id`) |
| `--metadata` | TSV / CSV | `cell_id`, `donor_id` (or explicit `--donor-col`), `condition` (or `--group-col`), and `cell_type` |
| `--fasta` | `.fa` (`.fa.fai`) | Indexed reference genome FASTA matching `--events` |
| `--gtf` | `.gtf` / `.gtf.gz` | Optional GENCODE/Ensembl GTF for single-cell ORF, `50-nt EJC` NMD, and Swiss-Prot domain remodeling + 5 vector plots |
| `--splicelink-modules` | TSV | Optional `scsplicelink_modules.tsv` from `scsplicelink` for module-to-RBP motif bridging |
| `--expression` | TSV(`.gz`) | Optional single-cell or pseudobulk expression matrix to flag expressed RBP paralogs (`--min-rbp-expr 1.0`) |

---

## Key CLI Parameters

| Option | Default | Description |
| :--- | :--- | :--- |
| `--species` | `human` | Target species namespace (`human`: 169 RBPs; `mouse`: 168 RBPs; `621` PWMs) |
| `--group-col` | `condition` | Metadata column defining experimental groups (`--numerator` vs `--denominator`) |
| `--donor-col` | auto | Explicit donor/animal column name in `--metadata` |
| `--design-mode` | `auto` | Contrast dispatch mode: `auto`, `paired` (`2^D` donor sign flips), `unpaired`, or `stratified_meta` |
| `--allow-single-donor` | `off` | Explicitly opt in to single-donor (`D = 1`) exploratory gene-block inference when no multi-donor column exists |
| `--distal-intron-nt` | `500` | Outer flanking intronic window bound in nt (`500` includes `200–500 nt` distal introns) |
| `--query-rbp` | none | Optional RBP symbol (e.g. `Rbfox1`, `PTBP1`) to export a dedicated target-event dossier (`scsplicetrace_targets_<RBP>.tsv`) |
| `--permutations` | `1999` | Maximum Monte-Carlo donor/gene-block permutations when exact `2^D` exceeds enumeration ceiling |

---

## Output Files & Figures Reference (`--out`)

| File | Contents |
| :--- | :--- |
| `scsplicetrace_rbp_ranking.tsv` | Per-RBP ranking with best spatial/mature-RNA channel, donor-level / gene-block statistics, `P_FWER`, BH `q_value`, and inference-unit badge |
| `scsplicetrace_region_tests.tsv` | Full `RBP × PWM × 13-channel` single-cell splicing map statistics and donor denominators |
| `scsplicetrace_event_contrasts.tsv` | Per-event donor-stratified `ΔΨ`, contributing donor count, donor sign concordance, and support tier |
| `scsplicetrace_mature_consequences.tsv` | Mature inclusion vs exclusion mRNA motif gain/loss and junction-spanning motif shifts |
| `sc_module_rbp_bridge.tsv` | *(With `--splicelink-modules`)* Single-cell `Module × RBP` FWL enrichment table with module/study FWER control |
| `sc_protein_and_nmd_consequences.tsv` | *(With `--gtf`)* Single-cell bilateral ORF translation, `50-nt EJC` NMD predictions, and Swiss-Prot domain remodeling |
| `figures/sc_style1..sc_style5_*.{svg,png}` | *(With `--gtf`)* 5 vector SVG & PNG single-cell proteome, NMD, lollipop, and causal alluvial plots |
| `scsplicetrace_summary.json` | Complete donor-evaluability audit, inference mode, and SHA256 output manifest |
