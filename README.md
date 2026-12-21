# Katana-PRISM (`v1.1.1`)

**An integrated framework for alternative splicing analysis across bulk and full-length single-cell RNA-seq**

[![CI](https://github.com/Taratype0/Katana-PRISM/actions/workflows/ci.yml/badge.svg)](https://github.com/Taratype0/Katana-PRISM/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25289384.svg)](https://doi.org/10.5281/zenodo.25289384)
[![Documentation & Live Portal](https://img.shields.io/badge/Docs_%26_Live_Portal-GitHub_Pages-2251FF)](https://taratype0.github.io/Katana-PRISM/)
[![Live Bulk Report](https://img.shields.io/badge/Live_Bulk_Report-REPORT.html-051C2C)](https://taratype0.github.io/Katana-PRISM/bulk/REPORT.html)
[![Live Single-Cell Report](https://img.shields.io/badge/Live_Smart--seq3_Report-REPORT.html-0077C8)](https://taratype0.github.io/Katana-PRISM/singlecell/REPORT.html)
[![Container](https://img.shields.io/badge/GHCR-katana--prism%3A1.1.1-0F766E)](https://github.com/Taratype0/Katana-PRISM/pkgs/container/katana-prism)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569.svg)](LICENSE)

<p align="center">
  <img src="docs/assets/graphical_abstract.svg" alt="Katana-PRISM Graphical Abstract and Module Architecture" width="100%" />
</p>

---

## Why Katana-PRISM?

Standard RNA-seq splicing pipelines run isolated callers and stop at long tables of splice junctions. Connecting those junctions to **upstream RNA-binding protein (RBP) regulators** and **downstream mRNA/protein consequences** usually breaks down at four points:

1. **Coverage filters discard real biology:** Requiring high read depth in *both* conditions (`mean ≥ 20`) throws away asymmetric switches such as nonsense-mediated decay (NMD) poison exons and state-induced single-cell receptors—whereas unfiltered output is flooded with low-depth noise.
2. **Sparse single-cell PSI matrices distort embeddings:** Complete-case PCA drops >99% of variable exons in `Smart-seq2/3`, while naive mean imputation collapses cell-state separation.
3. **Unadjusted motif scans produce false positives:** Exon GC content, CpG density, exon length, and multiple exons per host gene confound naive motif enrichment, while pooling single cells across donors inflates false-positive rates up to 70% under donor heterogeneity.
4. **Co-splicing networks cluster sampling noise:** Applying standard WGCNA directly to raw `PSI` ratios selects low-depth high-variance events rather than genuine biological co-splicing hubs.

**Katana-PRISM** solves these problems in one unified ecosystem—available **either** as an end-to-end **Nextflow DSL2 workflow** (from `FASTQ` or coordinate-sorted `BAM`) **or** as **six lightweight, standalone Python packages** that run directly on existing `rMATS`, `STARsolo`, `MARVEL`, or `kallisto` tables without installing Nextflow or aligners.

> **Try It Instantly in Your Browser (Zero Installation):**
> Explore full 8-chapter interactive HTML reports and embedded sub-apps on **[GitHub Pages](https://taratype0.github.io/Katana-PRISM/)**:
> - **Bulk RNA-seq Showcase:** [Full 8-Chapter Report](https://taratype0.github.io/Katana-PRISM/bulk/REPORT.html) · [Candidate Gene 2×2 Workbench](https://taratype0.github.io/Katana-PRISM/bulk/outputs/synthesis/CANDIDATE_GENE_WORKBENCH.html) · [SpliceLink Network Explorer](https://taratype0.github.io/Katana-PRISM/bulk/outputs/network/browser/SPLICE_NETWORK_EXPLORER.html) · [PSI Matrix Browser](https://taratype0.github.io/Katana-PRISM/bulk/outputs/landscape/PSI_MATRIX.html)
> - **Single-Cell Smart-seq3 Showcase:** [Full 8-Chapter Report](https://taratype0.github.io/Katana-PRISM/singlecell/REPORT.html) · [Single-Cell Gene Workbench](https://taratype0.github.io/Katana-PRISM/singlecell/outputs/synthesis/CANDIDATE_GENE_WORKBENCH.html) · [scSpliceLink Network Explorer](https://taratype0.github.io/Katana-PRISM/singlecell/outputs/network/browser/SPLICE_NETWORK_EXPLORER.html) · [Cell/Donor PSI Browser](https://taratype0.github.io/Katana-PRISM/singlecell/outputs/landscape/PSI_MATRIX.html)

---

## Which Entry Path Should I Use?

| Starting Data | Recommended Tool | Install Required | Jump To |
| :--- | :--- | :--- | :--- |
| **Quick 1-minute verification** (bundled 2.4 MB fixtures) | `nextflow run main.nf -profile test,docker` | Nextflow + Docker/Apptainer | [1-Minute Self-Test](#1-minute-self-contained-verification) |
| **Bulk `FASTQ` or coordinate-sorted `BAM`** | `nextflow run main.nf --mode complete` | Nextflow + Container/Conda | [Path A: End-to-End Nextflow](#path-a-end-to-end-nextflow-pipeline) |
| **Full-length `Smart-seq2/3` (`FASTQ`, `BAM`, or matrices)** | `nextflow run main.nf --mode single-cell` | Nextflow + Container/Conda | [Path A: Single-Cell Nextflow](#single-cell-smart-seq23-via-nextflow) |
| **Existing `rMATS` output directory** (no Nextflow needed) | `splicemanifold`, `splicelink`, `splicetrace`, `katana-report` | Python 3.10+ (`pip install`) | [Path B: Standalone Bulk Python](#path-b-standalone-python-packages-no-nextflow-required) |
| **Existing single-cell `PSI` & metadata tables** | `splicemanifold`, `scsplicelink`, `scsplicetrace`, `katana-report` | Python 3.10+ (`pip install`) | [Path B: Standalone Single-Cell Python](#standalone-single-cell-smart-seq23-python-workflow) |

---

## Modular Ecosystem & Sub-Module Documentation

Click any package below to open its dedicated standalone manual (with full CLI flag tables, input/output schemas, and interpretation guides):

| Module | Standalone Package & Manual | CLI Command | Modality | What It Does in Plain Terms |
| :--- | :--- | :--- | :--- | :--- |
| **`Katana`** | Root (`main.nf`, `workflows/`) | `nextflow run main.nf` | Bulk & SC | End-to-end Nextflow DSL2 orchestrator (`STAR`, zero-resort `BAM` ingestion, `Salmon`, `DESeq2`, `DEXSeq`, `DRIMSeq/stageR`, `SUPPA2`, `rMATS-turbo`, `STARsolo`, `MARVEL`) |
| **`SpliceManifold`** | [`packages/splicemanifold`](packages/splicemanifold/README.md) | `splicemanifold` | Bulk & SC | **`PS-DAS`** Jeffreys read-precision filtering with asymmetric switch rescue; Empirical-Bayes shrunk `PSI` clustermap, donor-aware PERMANOVA PCA, and precision-weighted `PSI` vs expression UMAP (`ΔkNN`) |
| **`SpliceTrace`** | [`packages/splicetrace`](packages/splicetrace/README.md) | `splicetrace` | Bulk | Reconstructs exon-included & skipped mature mRNAs; maps **169 human / 168 mouse RBPs (621 PWMs)** across 13 spatial/mature-RNA channels with FWL sequence-bias adjustment & gene-block `maxT` FWER; predicts bilateral ORFs, `50-nt EJC` NMD, and UniProt domain remodeling |
| **`SpliceLink`** | [`packages/splicelink`](packages/splicelink/README.md) | `splicelink` | Bulk | Subtracts binomial read-depth noise (`ExcessBioVar`) and single-donor dominance to build Tukey `bicor` signed Topological Overlap (TOM) co-splicing modules, eigengene trajectories, and pathway enrichments |
| **`scSpliceTrace`** | [`packages/scsplicetrace`](packages/scsplicetrace/README.md) | `scsplicetrace` | `Smart-seq2/3` | Donor-aware single-cell RBP motif discovery (`donor × state` aggregation + exact `2^D` paired donor sign-flip `maxT` permutation) + single-cell NMD & Swiss-Prot domain surgery |
| **`scSpliceLink`** | [`packages/scsplicelink`](packages/scsplicelink/README.md) | `scsplicelink` | `Smart-seq2/3` | Single-cell isoform co-usage network with Hybrid-Manifold selection, Kish donor-effective-size weighting, Empirical-Bayes Fisher-`z` correlation shrinkage, and zeroed intra-gene pairs |
| **`Katana Studio`** | [`packages/katana_studio`](packages/katana_studio/README.md) | `katana-report`, `katana-studio` | Bulk & SC | Compiles SHA256-audited, self-contained 8-chapter `REPORT.html` / `REPORT.zip` deliverables and launches the local interactive web workbench (`http://127.0.0.1:18775`) |

---

## Quick Start

### 1-Minute Self-Contained Verification

Test the complete pipeline immediately using bundled minimal reference fixtures (`tests/testdata/`, ~2.4 MB—no external genome downloads needed):

```bash
# 1. Bulk RNA-seq end-to-end verification (~30-45 s -> test_bulk_out/report/REPORT.html)
nextflow run main.nf -profile test,docker --outdir test_bulk_out

# 2. Single-cell Smart-seq3 verification (~30-45 s -> test_sc_out/report/REPORT.html)
nextflow run main.nf -profile test_sc,docker --outdir test_sc_out
```

*(Replace `docker` with `singularity`, `apptainer`, `conda`, or `local` to match your system.)*

---

### Path A: End-to-End Nextflow Pipeline

#### Bulk RNA-seq (from `FASTQ` or Coordinate-Sorted `BAM`)

```bash
nextflow run main.nf \
  --mode complete \
  --input samplesheet.csv \
  --contrasts contrasts.csv \
  --fasta GRCm39.primary_assembly.genome.fa \
  --gtf gencode.vM33.annotation.gtf \
  --species mouse \
  --reference_build GRCm39 \
  --outdir results \
  -profile docker
```

> **Zero-Resort Coordinate-BAM Ingestion:** If your `samplesheet.csv` supplies `genome_bam` instead of `fastq_1`/`fastq_2`, Katana verifies coordinate sort order via `htslib` index headers and skips redundant `samtools sort` tasks automatically while producing identical caller outputs.

#### Single-Cell `Smart-seq2/3` via Nextflow

```bash
nextflow run main.nf \
  --mode single-cell \
  --sc_events sc_events.tsv \
  --sc_psi sc_psi.tsv.gz \
  --sc_support sc_support.tsv.gz \
  --sc_metadata sc_cells.tsv \
  --sc_event_genes sc_event_genes.tsv \
  --sc_expression sc_expression.tsv.gz \
  --sc_numerator Activated \
  --sc_denominator Resting \
  --fasta GRCh38.primary_assembly.genome.fa \
  --gtf gencode.v44.annotation.gtf \
  --species human \
  --outdir results_sc \
  -profile docker
```

---

### Path B: Standalone Python Packages (No Nextflow Required)

Install only the package(s) you need into any Python 3.10+ environment:

```bash
git clone https://github.com/Taratype0/Katana-PRISM.git
cd Katana-PRISM

pip install ./packages/splicemanifold \
            ./packages/splicelink \
            ./packages/splicetrace \
            ./packages/scsplicelink \
            ./packages/scsplicetrace \
            ./packages/katana_studio
```

#### Standalone Bulk RNA-seq Workflow (Direct from `rMATS`)

```bash
# 1. Precision-supported DAS (PS-DAS) filtering + Empirical-Bayes PSI Clustermap, PCA & UMAP
splicemanifold bulk \
  --rmats-dir path/to/rmats_post \
  --samples samplesheet.csv \
  --outdir out_manifold

# 2. Binomial-debiased co-splicing network & hub modules
splicelink \
  --rmats-dir path/to/rmats_post \
  --samples samplesheet.csv \
  --output-dir out_splicelink

# 3. 13-channel RBP splicing map + Cross-Module RBP Bridge + 50-nt EJC NMD & UniProt domains
splicetrace \
  --rmats path/to/rmats_post \
  --fasta genome.fa \
  --gtf annotation.gtf \
  --species human \
  --splicelink-modules out_splicelink/module_assignments.tsv \
  --output-dir out_splicetrace

# 4. Build standalone 8-chapter REPORT.html + REPORT.zip and open Katana Studio
katana-report bulk \
  --rmats path/to/rmats_post \
  --samples samplesheet.csv \
  --fasta genome.fa \
  --gtf annotation.gtf \
  --splicemanifold-dir out_manifold \
  --splicelink-dir out_splicelink \
  --splicetrace-dirs out_splicetrace \
  --outdir out_report

katana-studio out_report/REPORT.zip --port 18775
```

#### Standalone Single-Cell (`Smart-seq2/3`) Python Workflow

```bash
# 1. Depth-weighted single-cell PSI embedding & expression Procrustes divergence (Delta_kNN)
splicemanifold single-cell \
  --psi sc_psi.tsv.gz \
  --support sc_support.tsv.gz \
  --metadata sc_cells.tsv \
  --expression sc_expression.tsv.gz \
  --cells-as-rows \
  --outdir sc_manifold

# 2. Donor-aware single-cell co-splicing modules
scsplicelink \
  --usage sc_psi.tsv.gz \
  --support sc_support.tsv.gz \
  --metadata sc_cells.tsv \
  --event-genes sc_event_genes.tsv \
  --out sc_net

# 3. Donor-stratified RBP motif discovery, module bridge & single-cell protein/NMD surgery
scsplicetrace \
  --events sc_events.tsv \
  --psi sc_psi.tsv.gz \
  --metadata sc_cells.tsv \
  --fasta genome.fa \
  --gtf annotation.gtf \
  --species human \
  --numerator Activated \
  --denominator Resting \
  --splicelink-modules sc_net/scsplicelink_modules.tsv \
  --out sc_trace
```

---

## Input File Schemas (Copy-Paste Templates)

### 1. Bulk `samplesheet.csv`

Provide either paired/single-end `FASTQ` paths (`fastq_1`, `fastq_2`) **or** coordinate-sorted `BAM` paths (`genome_bam`). Include `subject` whenever multiple samples come from the same donor or animal:

```csv
sample,condition,fastq_1,fastq_2,strandedness,subject
WT_Basal_rep1,WT_Basal,/data/WT_Basal_1_R1.fastq.gz,/data/WT_Basal_1_R2.fastq.gz,reverse,Mouse_01
WT_Basal_rep2,WT_Basal,/data/WT_Basal_2_R1.fastq.gz,/data/WT_Basal_2_R2.fastq.gz,reverse,Mouse_02
WT_Stim_rep1,WT_Stim,/data/WT_Stim_1_R1.fastq.gz,/data/WT_Stim_1_R2.fastq.gz,reverse,Mouse_01
WT_Stim_rep2,WT_Stim,/data/WT_Stim_2_R1.fastq.gz,/data/WT_Stim_2_R2.fastq.gz,reverse,Mouse_02
```

*(Supported `strandedness` values: `auto`, `reverse` [dUTP / TruSeq / SMARTer Pico v2], `forward`, `unstranded`.)*

### 2. Bulk `contrasts.csv`

`dPSI` and `log2FC` are always computed as **`treatment − control`**. Set `paired=True` and `design=~ subject + condition` for paired-donor designs:

```csv
contrast,treatment,control,paired,design
WT_Stim_vs_WT_Basal,WT_Stim,WT_Basal,True,~ subject + condition
KO_Basal_vs_WT_Basal,KO_Basal,WT_Basal,False,~ condition
```

### 3. Single-Cell `sc_cells.tsv`

```tsv
cell_id	donor_id	condition	cell_type	qc_pass
Donor1_Cell01	Donor1	Activated	CD4_Naive	True
Donor1_Cell02	Donor1	Resting	CD4_Naive	True
Donor2_Cell01	Donor2	Activated	CD4_Memory	True
```

---

## Output Directory Layout

```text
results/
├── report/
│   ├── REPORT.html                         # Self-contained 8-chapter executive report (open in any browser)
│   ├── REPORT.zip                          # Portable SHA256-verified archive for Katana Studio & sharing
│   └── outputs/
│       ├── synthesis/CANDIDATE_GENE_WORKBENCH.html
│       ├── network/browser/SPLICE_NETWORK_EXPLORER.html
│       ├── cross_paradigm/CROSS_PARADIGM_EXPLORER.html
│       ├── landscape/PSI_MATRIX.html
│       └── views/*.html + plot source TSVs # Every chart's underlying table for custom re-plotting
├── splicemanifold/                         # PS-DAS calls, EB-shrunk PSI matrices, Clustermap, PCA & UMAP
├── splicelink/                             # Co-splicing modules, kME hubs, eigengene scores & pathway ORA
├── splicetrace/<contrast>/                 # 13-channel RBP rankings, module bridge, NMD & UniProt domains
└── katana_bundle/                          # Harmonized upstream BAMs, QC/MultiQC, DESeq2, DEXSeq, rMATS, SUPPA2
```

---

## Recommended Sample Sizes & Statistical Operating Boundaries

Katana-PRISM enforces explicit sample-size guardrails rather than silently reporting miscalibrated *P* values:

| Analytical Stage | Minimum Supported | Recommended | Built-In Statistical Guardrail |
| :--- | :--- | :--- | :--- |
| **`SpliceManifold` (`PS-DAS`)** | `≥ 2` replicates / group | `≥ 3–4` / group | Raw-count Jeffreys posterior `SE_Jeff(Δp̂) ≤ 0.16` + `≥ 75%` replicate support (`N_eff ≥ 10`), rescuing asymmetric switches (`≥ 2.5×` median-`N_eff` ratio, `|Δp̂| ≥ 0.10`, `|ΔΨ| ≥ 0.10`) |
| **`SpliceTrace` (Bulk RBP Map)** | `≥ 2` replicates / group (`≥ 20` matched host genes) | `≥ 3` / group or deep perturbation | FWL orthogonalization across nucleotide/length/depth covariates + host-gene-block Westfall–Young `maxT` permutation (`--calibration rademacher_hc` available for heteroskedastic stress) |
| **`SpliceLink` (Bulk Network)** | `N ≥ 8` libraries (exploratory) | **`N ≥ 12`** bulk libraries | Subtracts binomial sampling variance (`ExcessBioVar`), masks `support < 10`, and removes single-donor-dominated events (`≥ 50%` variance from one unit) |
| **`scSpliceTrace` (Single-Cell RBP)** | **`D ≥ 6`** paired donors for `FWER ≤ 0.05` (`2 / 2^6 = 0.03125`) | **`D ≥ 8`** biological donors | Exact `2^D` paired donor sign-flip `maxT` permutation; cohorts with `D < 5` donors automatically disable population-level donor FWER claims |

---

## Execution Profiles & Reproducibility

- **Container & Cluster Profiles:** `-profile docker`, `-profile singularity`, `-profile apptainer`, `-profile conda`, `-profile slurm`, `-profile pdc_dardel`.
- **Manuscript Benchmark Suite:** [`benchmarks/nar_reproducibility/`](benchmarks/nar_reproducibility/README.md) bundles all `52` verified summary tables (`--verify-bundled`) accompanying our *Nucleic Acids Research* paper.

```bash
python benchmarks/nar_reproducibility/reproduce_nar_benchmarks.py --verify-bundled
pytest tests/ -v
```

---

## Maintenance & Lifecycle Policy

- **Issue Tracking & Regression CI:** Bug reports, dependency updates, and feature requests are managed through [GitHub Issues](https://github.com/Taratype0/Katana-PRISM/issues), with pushes and pull requests gated by automated `pytest` suites (unit, scientific regression, CLI entrypoint, and bundled bulk/single-cell test-fixture checks) alongside automated GHCR container builds.
- **Semantic Versioning & Archival Continuity:** Releases follow Semantic Versioning (`MAJOR.MINOR.PATCH`). Breaking CLI or schema changes increment the major version, and release snapshots are archived on Zenodo and GitHub Container Registry (`GHCR`).
- **License Isolation & Third-Party Notices:** All native Katana-PRISM packages are distributed under the [MIT License](LICENSE). Isolated third-party scripts/sources bundled strictly for external comparison or upstream interoperability retain their original licenses and headers: [`vendor/dexseq/`](vendor/dexseq/README.md) (`GPL-3.0`), [`packages/katana_studio/katana_next/vendor/MAPP/`](packages/katana_studio/katana_next/vendor/MAPP/SOURCE.json) (per-file `Apache-2.0`, `GPL-2.0-or-later`, and `GPL-3.0`), and [`packages/katana_studio/katana_next/vendor/DJExpress/`](packages/katana_studio/katana_next/vendor/DJExpress/LICENSE) (`MIT`). The default container image (`containers/Dockerfile`) executes Katana-PRISM's pure-Python runtime; optional `--backend r-wgcna` requires an external R installation with `WGCNA`.
- **Deprecation Policy:** Deprecated CLI flags or output columns emit explicit warnings for at least one minor release cycle prior to removal. Should active maintenance ever conclude, advance notice, final pinned container digests, and recommended alternatives will be posted at the top of this README and in the Zenodo record.

---

## Authors & Citation

If you use **Katana-PRISM** or any of its standalone sub-modules (`splicemanifold`, `splicetrace`, `splicelink`, `scsplicetrace`, `scsplicelink`, `katana-studio`), please cite:

> **Dhruba Tara Maharjan (张星杰)** and **Onur Dagliyan** (2026) **Katana-PRISM: an integrated framework for alternative splicing analysis across bulk and full-length single-cell RNA-seq.** Department of Medical Biochemistry and Biophysics, Karolinska Institutet, Stockholm, Sweden. Zenodo Concept DOI (all versions): [https://doi.org/10.5281/zenodo.25289384](https://doi.org/10.5281/zenodo.25289384) (`v1.1.0`: [10.5281/zenodo.25462358](https://doi.org/10.5281/zenodo.25462358); manuscript submission snapshot `v1.0.9`: [10.5281/zenodo.25289495](https://doi.org/10.5281/zenodo.25289495)).

- **Dhruba Tara Maharjan (张星杰)** — Software Creator, Lead Architect & Maintainer (`@Taratype0`, `dhruba.tara.maharjan@ki.se`, ORCID: [0009-0004-6131-609X](https://orcid.org/0009-0004-6131-609X))
- **Onur Dagliyan** — Principal Investigator & Co-Corresponding Author (`onur.dagliyan@ki.se`)

## License

Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Dhruba Tara Maharjan (张星杰)`), excluding the isolated third-party vendored components noted under *License Isolation & Third-Party Notices* above.
