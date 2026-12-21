"""Verification tests for `-profile test`, `-profile test_sc`, GitHub Pages demo workflow, and v1.1.1 metadata."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for pkg in ("katana_studio", "splicemanifold", "splicelink", "splicetrace", "scsplicelink", "scsplicetrace"):
    p_dir = str(REPO_ROOT / "packages" / pkg)
    if p_dir not in sys.path:
        sys.path.insert(0, p_dir)


def test_version_and_pages_metadata_consistency() -> None:
    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'version: "1.1.1"' in cff

    main_nf = (REPO_ROOT / "main.nf").read_text(encoding="utf-8")
    assert "Version: 1.1.1" in main_nf
    assert "(1.1.1)" in main_nf

    nf_cfg = (REPO_ROOT / "nextflow.config").read_text(encoding="utf-8")
    assert "includeConfig 'conf/test.config'" in nf_cfg
    assert "includeConfig 'conf/test_sc.config'" in nf_cfg
    assert (REPO_ROOT / "conf" / "test.config").is_file()
    assert (REPO_ROOT / "conf" / "test_sc.config").is_file()
    assert (REPO_ROOT / "docs" / "index.html").is_file()
    assert (REPO_ROOT / ".github" / "workflows" / "pages.yml").is_file()


def test_bulk_test_profile_fixture_end_to_end(tmp_path: Path) -> None:
    from splicemanifold.cli import main as sm_main
    from splicelink.cli import main as sn_main
    from splicetrace.cli import main as st_main
    from katana_studio.cross_paradigm import cli_main as cp_main
    from katana_studio.cli import report_main

    td = REPO_ROOT / "tests" / "testdata"
    bundle = td / "bulk_test" / "katana_bundle"
    fasta = td / "refs" / "genome.fasta"
    gtf = td / "refs" / "annotation.gtf"
    csheet = pd.read_csv(bundle / "pipeline_info" / "contrastsheet.valid.csv")

    sm_out = tmp_path / "sm"
    sn_out = tmp_path / "sn"
    cp_out = tmp_path / "cp"
    rep_out = tmp_path / "report"

    assert sm_main(["bulk", "--bundle", str(bundle), "--rmats-mode", "JCEC", "--outdir", str(sm_out)]) == 0
    assert sn_main(["--bundle", str(bundle), "--rmats-mode", "JCEC", "--min-module-size", "8", "--output-dir", str(sn_out)]) == 0

    st_outs = []
    for cid in csheet["contrast"].astype(str):
        st_c = tmp_path / f"st_{cid}"
        rc = st_main([
            "--rmats", str(bundle / "rmats" / cid / "rmats_post"),
            "--bundle", str(bundle),
            "--rmats-mode", "JCEC",
            "--fasta", str(fasta),
            "--gtf", str(gtf),
            "--species", "mouse",
            "--contrast-id", cid,
            "--splicelink-modules", str(sn_out / "module_assignments.tsv"),
            "--splicelink-scores", str(sn_out / "module_scores.tsv"),
            "--rbp-expression", str(bundle / "DEG" / "all.normalised_counts.tsv"),
            "--permutations", "99",
            "--output-dir", str(st_c),
        ])
        assert rc == 0
        st_outs.append(str(st_c))

    assert cp_main([
        "--bundle", str(bundle),
        "--gtf", str(gtf),
        "--rmats-mode", "JCEC",
        "--splicetrace-dirs", *st_outs,
        "--outdir", str(cp_out),
    ]) == 0

    assert report_main([
        "bulk",
        "--bundle", str(bundle),
        "--rmats-mode", "JCEC",
        "--fasta", str(fasta),
        "--gtf", str(gtf),
        "--species", "mouse",
        "--study-name", "Katana-PRISM Minimal Bulk Test Cohort",
        "--splicemanifold-dir", str(sm_out),
        "--splicelink-dir", str(sn_out),
        "--splicetrace-dirs", *st_outs,
        "--cross-paradigm-dir", str(cp_out),
        "--outdir", str(rep_out),
    ]) == 0

    assert (rep_out / "REPORT.html").is_file()
    assert (rep_out / "REPORT.zip").is_file()
    man = json.loads((rep_out / "report-manifest.json").read_text(encoding="utf-8"))
    assert man["figure_data_links"]["missing_plot_data"] == []


def test_singlecell_test_profile_fixture_end_to_end(tmp_path: Path) -> None:
    from splicemanifold.cli import main as sm_main
    from scsplicelink.cli import main as sc_sn_main
    from scsplicetrace.cli import main as sc_st_main
    from katana_studio.cli import report_main

    td = REPO_ROOT / "tests" / "testdata"
    sc_dir = td / "sc_test"
    fasta = td / "refs" / "genome.fasta"
    gtf = td / "refs" / "annotation.gtf"

    sm_out = tmp_path / "sc_sm"
    sn_out = tmp_path / "sc_sn"
    st_out = tmp_path / "sc_st"
    rep_out = tmp_path / "sc_report"

    assert sm_main([
        "single-cell",
        "--psi", str(sc_dir / "sc_psi.tsv.gz"),
        "--support", str(sc_dir / "sc_support.tsv.gz"),
        "--metadata", str(sc_dir / "sc_cells.tsv"),
        "--events", str(sc_dir / "sc_events.tsv"),
        "--expression", str(sc_dir / "sc_expression.tsv.gz"),
        "--donor-col", "donor_id",
        "--cells-as-rows",
        "--outdir", str(sm_out),
    ]) == 0

    assert sc_sn_main([
        "--usage", str(sc_dir / "sc_psi.tsv.gz"),
        "--metadata", str(sc_dir / "sc_cells.tsv"),
        "--event-genes", str(sc_dir / "sc_event_genes.tsv"),
        "--support", str(sc_dir / "sc_support.tsv.gz"),
        "--host-expr", str(sc_dir / "sc_expression.tsv.gz"),
        "--donor-col", "donor_id",
        "--min-module-size", "6",
        "--out", str(sn_out),
    ]) == 0

    assert sc_st_main([
        "--events", str(sc_dir / "sc_events.tsv"),
        "--psi", str(sc_dir / "sc_psi.tsv.gz"),
        "--support", str(sc_dir / "sc_support.tsv.gz"),
        "--metadata", str(sc_dir / "sc_cells.tsv"),
        "--expression", str(sc_dir / "sc_expression.tsv.gz"),
        "--fasta", str(fasta),
        "--gtf", str(gtf),
        "--species", "mouse",
        "--group-col", "condition",
        "--donor-col", "donor_id",
        "--numerator", "Depol_Stim",
        "--denominator", "Basal_Ctrl",
        "--splicelink-modules", str(sn_out / "scsplicelink_modules.tsv"),
        "--permutations", "99",
        "--out", str(st_out),
    ]) == 0

    assert report_main([
        "single-cell",
        "--events", str(sc_dir / "sc_events.tsv"),
        "--cells", str(sc_dir / "sc_cells.tsv"),
        "--psi-matrix", str(sc_dir / "sc_psi.tsv.gz"),
        "--support-matrix", str(sc_dir / "sc_support.tsv.gz"),
        "--expression", str(sc_dir / "sc_expression.tsv.gz"),
        "--gtf", str(gtf),
        "--splicemanifold-dir", str(sm_out),
        "--scsplicelink-dir", str(sn_out),
        "--scsplicetrace-dir", str(st_out),
        "--species", "mouse",
        "--donor-col", "donor_id",
        "--study-name", "Katana-PRISM Minimal Single-Cell Test Cohort",
        "--outdir", str(rep_out),
    ]) == 0

    assert (rep_out / "REPORT.html").is_file()
    assert (rep_out / "REPORT.zip").is_file()
    man = json.loads((rep_out / "report-manifest.json").read_text(encoding="utf-8"))
    assert man["figure_data_links"]["missing_plot_data"] == []
