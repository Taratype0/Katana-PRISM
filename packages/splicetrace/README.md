# SpliceTrace (`splicetrace` `v1.1.1`)

[← Back to Katana-PRISM Root](../../README.md) · [Interactive Documentation & Live Demo](https://taratype0.github.io/Katana-PRISM/#module-splicetrace)

**SpliceTrace** is a standalone Python engine that connects bulk differential splicing events and co-splicing modules to **upstream cis-regulatory RNA-binding proteins (RBPs)** and **downstream mature-mRNA ORF, `50-nt EJC` nonsense-mediated decay (NMD), and UniProt protein-domain consequences**.

---

## What Problem Does It Solve?

1. **Boundary-only motif scans miss interior exonic regulators and suffer from GC confounding:**
   Traditional RBP splicing maps scan only fixed windows near splice junctions using unadjusted Wilcoxon tests. That approach (a) misses interior exonic enhancers/silencers on long exons (such as `HNRNPF` G-tracts) and novel junction-spanning motifs created upon exon skipping, and (b) produces dozens of false-positive RBP calls on negative-control datasets because high-GC/CpG exons and multi-exon host genes violate independence.
   **Solution:** `SpliceTrace` reconstructs both **5' → 3' exon-included and exon-skipped mature mRNA paths** alongside **12 flanking intronic/exonic spatial windows (out to `±500 nt`)** across **169 human / 168 mouse RBP families (`621` curated PWMs)**, removes sequence-composition and depth confounding via **Frisch–Waugh–Lovell (FWL) orthogonalization** (or 5-covariate discrete caliper matching), and calibrates family-wise error via **host-gene-block Westfall–Young `maxT` permutation** (achieving `0 / 0 / 0` false positives across negative controls).

2. **Exon-skipping-only translation misses inclusion-arm poison exons:**
   Many pathogenic and developmental splicing switches act by **including** a "poison" cassette exon that introduces a premature termination codon (PTC) `≥ 50 nt` upstream of the final exon–exon junction (EJC). Tools that only translate exon-skipping deletions miss inclusion-triggered NMD entirely.
   **Solution:** When given `--gtf`, `SpliceTrace` translates **both** inclusion and exclusion full-length host transcripts (`SE`, `A3SS`, `A5SS`, `MXE`, `RI`), applies the **`50-nt EJC` rule** (including wild-type stop-codon exemption and conditional `SELENOP` selenocysteine `UGA` tracking), and aligns altered peptide intervals at single-residue resolution onto **32,408 reviewed human and mouse UniProtKB/Swiss-Prot entries**.

3. **Deconvolving mixed RBP programs (`SpliceLink` Module Bridge):**
   Complex biological transitions (such as differentiation or neuronal activation) involve multiple opposing RBP programs simultaneously. Passing `--splicelink-modules` tests each `SpliceLink` co-splicing module against the remaining network background across all 12 spatial windows with both per-module `maxT` and study-wide `minP` FWER control.

---

## Standalone Installation

```bash
pip install ./packages/splicetrace
splicetrace --version

# Inspect the built-in 169-human / 168-mouse RBP PWM catalog
splicetrace --species human --list-rbps
splicetrace --species mouse --list-rbps --filter-rbp Rbfox
```

---

## Quick Start

### 1. Full Contrast Run (13-Channel RBP Map + NMD & Swiss-Prot Domains)

```bash
splicetrace \
  --rmats path/to/rmats_post \
  --fasta GRCh38.primary_assembly.genome.fa \
  --gtf gencode.v44.annotation.gtf \
  --species human \
  --contrast-id PTBP1_KD_vs_Ctrl \
  --output-dir out_splicetrace
```

### 2. With Cross-Module Regulatory Bridge (`SpliceLink` → `SpliceTrace`) & RBP Expression Disambiguation

```bash
splicetrace \
  --rmats path/to/rmats_post \
  --fasta GRCh38.primary_assembly.genome.fa \
  --gtf gencode.v44.annotation.gtf \
  --species human \
  --splicelink-modules out_splicelink/module_assignments.tsv \
  --splicelink-scores out_splicelink/module_scores.tsv \
  --rbp-expression normalised_counts.tsv \
  --min-rbp-expr 1.0 \
  --output-dir out_splicetrace
```

### 3. Add Custom User Motifs (`.meme` / `.jaspar` / `.pfm` / `.motif`)

```bash
splicetrace \
  --rmats path/to/rmats_post \
  --fasta genome.fa \
  --species mouse \
  --extra-motifs my_custom_rbps.meme \
  --output-dir out_custom_splicetrace
```

---

## Input File Formats

| Flag | Format | Description |
| :--- | :--- | :--- |
| `--rmats` | Directory / `.tar.gz` / TSV | `rMATS` output directory (`{SE,A3SS,A5SS,MXE,RI}.MATS.{JCEC,JC}.txt`) or unified event table |
| `--fasta` | `.fa` (indexed `.fa.fai`) | Reference genome FASTA matching the event coordinates (`samtools faidx genome.fa` if `.fai` is missing) |
| `--gtf` | `.gtf` / `.gtf.gz` | Optional GENCODE/Ensembl GTF enabling bilateral ORF translation, `50-nt EJC` NMD classification, Swiss-Prot domain mapping, and 5 summary plots |
| `--splicelink-modules` | TSV | Optional `module_assignments.tsv` from `splicelink` enabling the Cross-Module RBP Regulatory Bridge |
| `--rbp-expression` | TSV / CSV | Optional gene expression matrix/table (`TPM` or normalized counts) to flag unexpressed RBP paralogs sharing similar PWMs |
| `--foreground` / `--background` | TSV / CSV / Parquet | Optional explicit foreground & background event tables for discrete caliper-matched runs |

---

## Key CLI Parameters

| Option | Default | Description |
| :--- | :--- | :--- |
| `--species` | `human` | Curated RBP PWM & Swiss-Prot namespace (`human`: 169 RBPs; `mouse`: 168 RBPs; `621` PWMs) |
| `--rmats-mode` | `JCEC` | `rMATS` count table (`JCEC` or `JC`) |
| `--reverse-direction` | `off` | Flip `rMATS` `group1 − group2` sign so `ΔΨ = treatment − control` |
| `--mode` | `auto` | Inference mode: `rescue` (continuous 13-channel FWL + gene-block `maxT`), `discrete` (5-caliper matched pairs), or `auto` |
| `--distal-intron-nt` | `500` | Outer flanking intronic window boundary in nt (`500` includes `200–500 nt` distal windows; `0` restricts to `0–200 nt`) |
| `--calibration` | `gene_block_permutation` | Exchangeable between-gene permutation (`gene_block_permutation`) or heteroskedasticity-robust Rademacher sign flips (`rademacher_hc`) |
| `--permutations` | `1999` | Number of host-gene-block permutations (`maxT` FWER resolution `1 / (B + 1)`) |
| `--min-rbp-expr` | `1.0` | Minimum mean cohort expression to flag a candidate RBP paralog as expressed when `--rbp-expression` is supplied |
| `--threads` | `0` (auto) | CPU threads for Numba-accelerated PWM scanning and permutation kernels |

---

## Output Files & Figures Reference (`--output-dir`)

| File | Contents |
| :--- | :--- |
| `rbp_ranking.tsv` | Per-RBP summary ranking sorted by family-wise `P_FWER`, best spatial/mature-RNA channel, signed `Z` statistic, BH `q_value`, and paralog expression status |
| `region_tests.tsv` | Complete `RBP × PWM × 13-channel` statistics (mature-RNA path + 12 flanking intronic/exonic windows, gene-block denominators, FWL-adjusted slopes, and `P_FWER`) |
| `evaluated_events.tsv` | All evaluated splicing events with reconstructed local lengths, GC/CpG covariates, and motif log-odds summaries |
| `motif_consequence_changes.tsv` | Event-level motif sites gained, lost, or formed across novel exon–exon junctions between inclusion and exclusion mRNAs |
| `module_rbp_bridge.tsv` | *(With `--splicelink-modules`)* `Module × RBP` 12-window FWL enrichment matrix with within-module `module_P_FWER` and study-wide `study_P_FWER` |
| `protein_and_nmd_consequences.tsv` | *(With `--gtf`)* Bilateral inclusion/exclusion ORF lengths, frameshift class, `50-nt EJC` NMD switch category (`poison_exon_inclusion_NMD`, `skipping_triggered_NMD`, `productive_switch`), PTC-to-last-EJC distance, and overlapped UniProtKB/Swiss-Prot domains |
| `figures/style1..style5_*.{svg,png}` | *(With `--gtf`)* 5 publication-ready vector SVG & PNG figures: proteome consequence landscape, dual-track NMD architecture, in-frame domain remodeling, residue lollipop map, and RBP-to-proteome alluvial diagram |
| `run_receipt.json` | Complete parameter provenance, library checksums, and SHA256 output manifest |

---

## Interpretation Boundaries

- **Sequence motifs vs physical occupancy:** `SpliceTrace` identifies statistically calibrated cis-motif enrichment and mature-RNA motif gain/loss; paralogs sharing nearly identical PWMs (e.g., `PTBP1` vs `PTBP2`, or `RBFOX1/2/3`) should be disambiguated with `--rbp-expression` and orthogonal CLIP/perturbation evidence.
- **Coordinate convention:** Always verify whether your `rMATS` run computed `group1 − group2` as `treatment − control`; pass `--reverse-direction` (or supply `--bundle`) whenever `group1` was the control arm.
