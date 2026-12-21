"""Build the complete static GitHub Pages interactive demo site (`_site/`) for Katana-PRISM v1.1.1.

Generates two self-contained, 8-chapter interactive HTML showcase reports (Bulk RNA-seq + Single-Cell Smart-seq3)
plus all interactive sub-workbenches (`CANDIDATE_GENE_WORKBENCH.html`, `SPLICE_NETWORK_EXPLORER.html`, `PSI_MATRIX.html`)
without storing large binary report archives in Git history.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("katana_studio", "splicemanifold", "splicelink", "splicetrace", "scsplicelink", "scsplicetrace"):
    sys.path.insert(0, str(ROOT / "packages" / pkg))
sys.path.insert(0, str(ROOT / "scripts"))

from build_dummy_inspection_reports import (
    build_mini_reference_and_events,
    run_bulk_dummy_pipeline,
    run_sc_dummy_pipeline,
)


def _polish_showcase_titles(report_dir: Path, old_title: str, new_title: str) -> None:
    for p in [report_dir / "REPORT.html", report_dir / "report-manifest.json"]:
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            p.write_text(txt.replace(old_title, new_title), encoding="utf-8")
    # Omit redundant ZIP archive from static web hosting so GitHub Pages artifact stays compact
    z = report_dir / "REPORT.zip"
    if z.is_file():
        z.unlink()


def build_site(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs_dir = ROOT / "docs"
    if docs_dir.is_dir():
        for src_p in docs_dir.rglob("*"):
            if src_p.is_file():
                rel_p = src_p.relative_to(docs_dir)
                dst_p = out_dir / rel_p
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst_p)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    work_root = Path(tempfile.mkdtemp(prefix="katana_prism_pages_work_"))
    try:
        rng = np.random.default_rng(20261121)
        fasta_p, gtf_p, catalog = build_mini_reference_and_events(work_root, rng)

        bulk_dir = out_dir / "bulk"
        m_bulk = run_bulk_dummy_pipeline(fasta_p, gtf_p, catalog, work_root, bulk_dir, rng)
        _polish_showcase_titles(
            bulk_dir,
            "Katana-PRISM Bulk One-Click Reference Dummy Study (Mouse Cortical Splicing)",
            "Katana-PRISM Reference Benchmark Showcase — Cortical Rbfox1-KO × Activity Splicing (Bulk RNA-seq, v1.1.1)",
        )

        sc_dir = out_dir / "singlecell"
        m_sc = run_sc_dummy_pipeline(fasta_p, gtf_p, catalog, work_root, sc_dir, rng)
        _polish_showcase_titles(
            sc_dir,
            "Katana-PRISM Single-Cell One-Click Reference Dummy Study (Mouse Neuronal Subtypes)",
            "Katana-PRISM Reference Benchmark Showcase — Neuronal Subtype Splicing & Donor Inference (Smart-seq3, v1.1.1)",
        )

        for label, rdir, man in (("BULK", bulk_dir, m_bulk), ("SINGLE-CELL", sc_dir, m_sc)):
            assert (rdir / "REPORT.html").is_file(), f"{label} missing REPORT.html"
            assert (rdir / "outputs/synthesis/CANDIDATE_GENE_WORKBENCH.html").is_file(), f"{label} missing workbench"
            assert (rdir / "outputs/network/browser/SPLICE_NETWORK_EXPLORER.html").is_file(), f"{label} missing network explorer"
            assert man.get("figure_data_links", {}).get("missing_plot_data") == [], f"{label} missing plot data"
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    tot_mb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"Live demo site built at {out_dir} ({tot_mb:.2f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Katana-PRISM GitHub Pages interactive demo site.")
    ap.add_argument("--outdir", type=Path, default=ROOT / "_site", help="Output directory for static site")
    args = ap.parse_args()
    build_site(args.outdir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
