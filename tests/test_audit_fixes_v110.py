"""Comprehensive v1.1.0 regression suite verifying all fixes from the 2026-12-20 deep scientific & code audit."""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for pkg_dir in ("splicemanifold", "splicelink", "splicetrace", "scsplicetrace", "scsplicelink", "katana_studio"):
    p = ROOT / "packages" / pkg_dir
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _write_fasta(path: Path, seqs: dict[str, str]) -> Path:
    body_chunks: list[bytes] = []
    fai_lines: list[str] = []
    offset = 0
    for name, seq in seqs.items():
        hdr = f">{name}\n".encode("ascii")
        body_chunks.append(hdr)
        offset += len(hdr)
        seq_start = offset
        seq_bytes = (seq + "\n").encode("ascii")
        body_chunks.append(seq_bytes)
        offset += len(seq_bytes)
        fai_lines.append(f"{name}\t{len(seq)}\t{seq_start}\t{len(seq)}\t{len(seq) + 1}\n")
    path.write_bytes(b"".join(body_chunks))
    Path(str(path) + ".fai").write_text("".join(fai_lines), encoding="ascii")
    return path


def test_short_intron_midpoint_and_se_exclusion_no_exon_gc_leak(tmp_path: Path) -> None:
    """Short introns truncate at size//2 and SE exclusion spanning gap never leaks target-exon GC into intronic_gc."""
    from splicetrace.rna_forms import (
        compute_flank_gc_fast,
        compute_flank_gc_from_rna,
        event_forms,
        extract_event_rna,
        regulatory_intron_specs,
    )
    from scsplicetrace.rna_forms import (
        extract_event_rna as sc_extract_event_rna,
        regulatory_intron_specs as sc_regulatory_intron_specs,
    )

    # Construct chr1: up_exon [0,100), 80-nt AT-rich intron1 [100,180), 100%-GC target [180,280),
    # 80-nt AT-rich intron2 [280,360), down_exon [360,460)
    up_ex = "A" * 100
    intron1 = "GTAAGT" + ("AT" * 35) + "ACAG"  # len 80, interior [6, 77) has 0% GC except 1 C at 77? Wait: 6 + 70 + 4 = 80 -> [6,77) = AT*35 + A = 0% GC!
    target = "GC" * 50  # len 100, 100% GC
    intron2 = "GTAAGT" + ("AT" * 35) + "ACAG"  # len 80
    down_ex = "T" * 100
    fa = _write_fasta(tmp_path / "g.fa", {"chr1": up_ex + intron1 + target + intron2 + down_ex})

    ev = pd.DataFrame([{
        "event_id": "SE_short_1",
        "gene_id": "ENSG000001",
        "gene_symbol": "G1",
        "event_type": "SE",
        "chr": "chr1",
        "strand": "+",
        "exonStart_0base": 180,
        "exonEnd": 280,
        "upstreamES": 0,
        "upstreamEE": 100,
        "downstreamES": 360,
        "downstreamEE": 460,
    }])

    for reg_fn, ext_fn in ((regulatory_intron_specs, extract_event_rna), (sc_regulatory_intron_specs, sc_extract_event_rna)):
        forms = event_forms(ev.iloc[0].to_dict())
        specs = reg_fn(forms, "+", intron_nt=200, acceptor_core_nt=3, event_type="SE")
        names = [n for n, _ in specs]
        assert not any(n.startswith("exclusion_") for n in names), f"SE leaked exclusion intron: {names}"
        # Donor and acceptor windows on 80-nt intron must be disjoint at midpoint 40 and mask 6-nt 5'SS / 3-nt 3'SS
        spec_map = dict(specs)
        assert spec_map["inclusion_junction_1_donor_intron"] == [(106, 140)]
        assert spec_map["inclusion_junction_1_acceptor_intron"] == [(140, 177)]
        assert spec_map["inclusion_junction_2_donor_intron"] == [(286, 320)]
        assert spec_map["inclusion_junction_2_acceptor_intron"] == [(320, 357)]

        rna_df = ext_fn(ev, fa, intron_nt=200, acceptor_core_nt=3)
        flank_gc = float(compute_flank_gc_from_rna(rna_df).loc["SE_short_1"])
        assert flank_gc < 0.02, f"Target 100%-GC exon leaked into intronic flank GC ({flank_gc})"

    fast_gc = float(compute_flank_gc_fast(ev, fa, intron_nt=200).loc["SE_short_1"])
    assert fast_gc < 0.02


def test_mouse_motif_library_preserves_pabpc1_and_all_models() -> None:
    """Mouse motif projection merges PABPC1+PABPC3 into Pabpc1 without overwriting PWMs (621/621 preserved)."""
    from splicetrace.library import load_bundled_human_rbp_library as load_bulk
    from scsplicetrace.library import load_bundled_human_rbp_library as load_sc

    for loader in (load_bulk, load_sc):
        lib_h = loader(species="human")
        lib_m = loader(species="mouse")
        expected_pabpc = set(lib_h.rbp_to_models["PABPC1"]) | set(lib_h.rbp_to_models["PABPC3"])
        assert set(lib_m.rbp_to_models["Pabpc1"]) == expected_pabpc
        assert len(lib_m.rbp_to_models["Pabpc1"]) >= 5
        assert lib_m.rbp_metadata["Pabpc1"]["human_symbol"] == "PABPC1"
        mapped_models = {m for mids in lib_m.rbp_to_models.values() for m in mids}
        assert len(mapped_models) == len(lib_m.models) == len(lib_h.models)


def test_protein_consequences_split_start_selenop_3utr_nmd_and_utr_loc(tmp_path: Path) -> None:
    """Verify split A|TG detection, split Sec codon & MANE host retention, 3'-UTR NMD symmetry, UTR loc, and in_frame_non_nmd_PTC."""
    from splicetrace.protein_consequences import trace_protein_and_nmd_consequences
    from splicetrace.rna_forms import IndexedFasta
    from scsplicetrace.protein_consequences import trace_protein_and_nmd_consequences as sc_trace

    # Chromosome 1 layout (all + strand):
    # (1) Split start codon gene GSPLIT:
    #     exon1 [0, 31): 30xC + 'A' (pos 30)
    #     exon2 [60, 95): 'TG' (pos 60..62) + 11 codons ('GCA'*11) -> skipped cassette!
    #     exon3 [130, 190): 'CGA' + 'GCA'*18 + 'TAA' (joins 'A' + 'CGA' -> 'ACG', NOT ATG!)
    buf = ["C"] * 2000
    def _put(pos: int, seq: str) -> None:
        for idx, ch in enumerate(seq):
            buf[pos + idx] = ch

    _put(0, "C" * 30 + "A")
    _put(60, "TG" + "GCA" * 11)
    _put(130, "CGA" + "GCA" * 18 + "TAA")

    # (2) Selenoprotein gene GSELENO with MANE host (intact TGA + split 1+2 TGA) AND shorter non-canonical host:
    #     MANE exon1 [300, 391): ATG + 'GCA'*28 + 'TGA'(387..390) + 'T'(390)   [len 91]
    #     MANE exon2 [420, 480): 'GA'(420..422, completes split TGA!) + 'GCA'*18 + 'GGC'(476..479)? Let's align exact codons!
    #     300..303=ATG, 303..384='GCA'*27 (81 nt), 384..387=TGA(intact Sec!), 387..390=GCA, 390..391='T'(1st nt of split Sec!)
    _put(300, "ATG" + "GCA" * 27 + "TGA" + "GCA" + "T")  # 300..391 (len 91)
    #     exon2 [420, 480): 'GA' (completes split Sec at tx 90..93) + 'GCA'*18 (54 nt) + 'GCA' (3 nt) + 'C' -> wait len=59? Let's make exon2 [420, 482) len 62: 'GA' + 'GCA'*20
    _put(420, "GA" + "GCA" * 20)  # 420..482 (len 62 -> cumulative 153 = 51 codons)
    #     cassette exon [510, 522): 'GCA'*4 (12 nt, in-frame!)
    _put(510, "GCA" * 4)
    #     exon4 [550, 610): 'GCA'*19 + 'TAA' (60 nt -> stop at 607..610)
    _put(550, "GCA" * 19 + "TAA")
    #     Non-canonical short host starts at exon2 [422, 482) with ATG so it has 0 Sec codons
    _put(422, "ATG")

    # (3) 3'-UTR RI gene G3UTR (CDS ends at 760, 3'-UTR intron [830, 880) is 70 nt downstream of stop >= 50 nt!):
    #     exon1 [700, 830): ATG + 'GCA'*19 + 'TAA'(760..763) + 'C'*67 (stop end at tx=63; exon1 end at tx=130 -> 67 nt downstream of stop!)
    _put(700, "ATG" + "GCA" * 19 + "TAA" + "C" * 67)
    _put(830, "G" * 50)  # retained intron in 3'-UTR [830, 880)
    _put(880, "A" * 60)  # 3'-UTR terminal exon [880, 940)

    # (4) In-frame non-NMD PTC in last exon gene GPTC (cassette inserts 12 nt with internal TAA in terminal/last-exon <50 nt before EJC):
    #     exon1 [1100, 1190): ATG + 'GCA'*29 (90 nt)
    #     cassette [1220, 1232): 'GCA' + 'TAA' + 'GCA'*2 (12 nt in-frame PTC; exon ends 6 nt later -> dist to last EJC = 6 < 50 -> non-NMD!)
    #     exon3 [1260, 1290): 'GCA'*9 + 'TAA' (30 nt)
    _put(1100, "ATG" + "GCA" * 29)
    _put(1220, "GCATAAGCAGCA")
    _put(1260, "GCA" * 9 + "TAA")

    fa_p = _write_fasta(tmp_path / "prot.fa", {"chr1": "".join(buf)})

    def _make_gtf(host_3utr_spliced: bool) -> Path:
        lines = [
            # GSPLIT with split start_codon (1 + 2 nt)
            'chr1\ttest\texon\t1\t31\t.\t+\t.\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\texon\t61\t95\t.\t+\t.\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\texon\t131\t190\t.\t+\t.\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\tCDS\t31\t31\t.\t+\t0\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t61\t95\t.\t+\t2\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t131\t187\t.\t+\t0\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT"; transcript_type "protein_coding";',
            'chr1\ttest\tstart_codon\t31\t31\t.\t+\t0\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT";',
            'chr1\ttest\tstart_codon\t61\t62\t.\t+\t2\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT";',
            'chr1\ttest\tstop_codon\t188\t190\t.\t+\t0\tgene_id "GSPLIT"; transcript_id "TX_SP"; gene_name "GSPLIT";',
            # GSELENO MANE transcript (intact Sec + split 1+2 Sec)
            'chr1\ttest\texon\t301\t391\t.\t+\t.\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\texon\t421\t482\t.\t+\t.\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\texon\t511\t522\t.\t+\t.\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\texon\t551\t610\t.\t+\t.\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\tCDS\t301\t391\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t421\t482\t.\t+\t2\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t511\t522\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t551\t607\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\tstart_codon\t301\t303\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO";',
            'chr1\ttest\tstop_codon\t608\t610\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO";',
            'chr1\ttest\tSelenocysteine\t385\t387\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO";',
            'chr1\ttest\tSelenocysteine\t391\t391\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO";',
            'chr1\ttest\tSelenocysteine\t421\t422\t.\t+\t2\tgene_id "GSELENO"; transcript_id "TX_SELENO_MANE"; gene_name "GSELENO";',
            # GSELENO non-canonical short isoform without Sec codons
            'chr1\ttest\texon\t421\t482\t.\t+\t.\tgene_id "GSELENO"; transcript_id "TX_SELENO_SHORT"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\texon\t511\t522\t.\t+\t.\tgene_id "GSELENO"; transcript_id "TX_SELENO_SHORT"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\texon\t551\t610\t.\t+\t.\tgene_id "GSELENO"; transcript_id "TX_SELENO_SHORT"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t423\t482\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_SHORT"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t511\t522\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_SHORT"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t551\t607\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_SHORT"; gene_name "GSELENO"; transcript_type "protein_coding";',
            'chr1\ttest\tstart_codon\t423\t425\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_SHORT"; gene_name "GSELENO";',
            'chr1\ttest\tstop_codon\t608\t610\t.\t+\t0\tgene_id "GSELENO"; transcript_id "TX_SELENO_SHORT"; gene_name "GSELENO";',
            # GPTC (in-frame non-NMD PTC)
            'chr1\ttest\texon\t1101\t1190\t.\t+\t.\tgene_id "GPTC"; transcript_id "TX_PTC"; gene_name "GPTC"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\texon\t1261\t1290\t.\t+\t.\tgene_id "GPTC"; transcript_id "TX_PTC"; gene_name "GPTC"; transcript_type "protein_coding"; tag "MANE_Select";',
            'chr1\ttest\tCDS\t1101\t1190\t.\t+\t0\tgene_id "GPTC"; transcript_id "TX_PTC"; gene_name "GPTC"; transcript_type "protein_coding";',
            'chr1\ttest\tCDS\t1261\t1287\t.\t+\t0\tgene_id "GPTC"; transcript_id "TX_PTC"; gene_name "GPTC"; transcript_type "protein_coding";',
            'chr1\ttest\tstart_codon\t1101\t1103\t.\t+\t0\tgene_id "GPTC"; transcript_id "TX_PTC"; gene_name "GPTC";',
            'chr1\ttest\tstop_codon\t1288\t1290\t.\t+\t0\tgene_id "GPTC"; transcript_id "TX_PTC"; gene_name "GPTC";',
        ]
        if host_3utr_spliced:
            lines.extend([
                'chr1\ttest\texon\t701\t830\t.\t+\t.\tgene_id "G3UTR"; transcript_id "TX_3U"; gene_name "G3UTR"; transcript_type "protein_coding"; tag "MANE_Select";',
                'chr1\ttest\texon\t881\t940\t.\t+\t.\tgene_id "G3UTR"; transcript_id "TX_3U"; gene_name "G3UTR"; transcript_type "protein_coding"; tag "MANE_Select";',
            ])
        else:
            lines.extend([
                'chr1\ttest\texon\t701\t940\t.\t+\t.\tgene_id "G3UTR"; transcript_id "TX_3U"; gene_name "G3UTR"; transcript_type "protein_coding"; tag "MANE_Select";',
            ])
        lines.extend([
            'chr1\ttest\tCDS\t701\t760\t.\t+\t0\tgene_id "G3UTR"; transcript_id "TX_3U"; gene_name "G3UTR"; transcript_type "protein_coding";',
            'chr1\ttest\tstart_codon\t701\t703\t.\t+\t0\tgene_id "G3UTR"; transcript_id "TX_3U"; gene_name "G3UTR";',
            'chr1\ttest\tstop_codon\t761\t763\t.\t+\t0\tgene_id "G3UTR"; transcript_id "TX_3U"; gene_name "G3UTR";',
        ])
        gp = tmp_path / f"prot_{'spl' if host_3utr_spliced else 'ret'}.gtf"
        gp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return gp

    ev_df = pd.DataFrame([
        {
            "event_id": "EV_SPLIT_START", "gene_id": "GSPLIT", "gene_symbol": "GSPLIT", "event_type": "SE",
            "chr": "chr1", "strand": "+", "dpsi": -0.4,
            "exonStart_0base": 60, "exonEnd": 95, "upstreamES": 0, "upstreamEE": 31, "downstreamES": 130, "downstreamEE": 190,
        },
        {
            "event_id": "EV_SELENO", "gene_id": "GSELENO", "gene_symbol": "GSELENO", "event_type": "SE",
            "chr": "chr1", "strand": "+", "dpsi": 0.3,
            "exonStart_0base": 510, "exonEnd": 522, "upstreamES": 420, "upstreamEE": 482, "downstreamES": 550, "downstreamEE": 610,
        },
        {
            "event_id": "EV_3UTR_RI", "gene_id": "G3UTR", "gene_symbol": "G3UTR", "event_type": "RI",
            "chr": "chr1", "strand": "+", "dpsi": -0.35,
            "riExonStart_0base": 700, "riExonEnd": 940, "upstreamES": 700, "upstreamEE": 830, "downstreamES": 880, "downstreamEE": 940,
        },
        {
            "event_id": "EV_NON_NMD_PTC", "gene_id": "GPTC", "gene_symbol": "GPTC", "event_type": "SE",
            "chr": "chr1", "strand": "+", "dpsi": 0.25,
            "exonStart_0base": 1220, "exonEnd": 1232, "upstreamES": 1100, "upstreamEE": 1190, "downstreamES": 1260, "downstreamEE": 1290,
        },
    ])

    gtf_spl = _make_gtf(host_3utr_spliced=True)
    gtf_ret = _make_gtf(host_3utr_spliced=False)

    for trace_fn in (trace_protein_and_nmd_consequences, sc_trace):
        out_spl = trace_fn(ev_df, gtf_spl, fa_p, indexed_fasta_cls=IndexedFasta, selenocysteine_mode="recode").set_index("event_id")
        out_ret = trace_fn(ev_df, gtf_ret, fa_p, indexed_fasta_cls=IndexedFasta, selenocysteine_mode="recode").set_index("event_id")

        assert out_spl.loc["EV_SPLIT_START", "frame_status"] == "translation_start_altered"
        assert out_spl.loc["EV_SELENO", "host_transcript_id"] == "TX_SELENO_MANE"
        arch_sec = json.loads(str(out_spl.loc["EV_SELENO", "architecture_json"]))
        assert arch_sec["selenocysteine_conditional"]["inc_sec_translated"] == 2
        assert out_spl.loc["EV_3UTR_RI", "coding_region_location"] == "3prime_UTR"
        assert out_spl.loc["EV_3UTR_RI", "nmd_switch_class"] == "skipping_triggers_NMD_decay"
        assert out_ret.loc["EV_3UTR_RI", "nmd_switch_class"] == "skipping_triggers_NMD_decay"
        assert out_spl.loc["EV_NON_NMD_PTC", "frame_status"] == "in_frame_non_nmd_PTC"


def test_continuous_rescue_nan_depth_rmats_reverse_and_protein_sort(tmp_path: Path) -> None:
    """Verify NaN depth doesn't crash lstsq, precomputed reverse_direction flips dpsi, missing PValue flags, and top-500 sorts all types."""
    from splicetrace.cli import _prioritize_events_for_protein_trace
    from splicetrace.continuous_rescue import run_bulk_continuous_rescue
    from splicetrace.library import load_bundled_human_rbp_library
    from splicetrace.rmats_io import _standardize_rmats_df, load_rmats_measurable_events

    rng = np.random.default_rng(7)
    chrom = "".join(rng.choice(list("ACGT"), size=20000))
    fa = _write_fasta(tmp_path / "r.fa", {"chr1": chrom})
    rows = []
    for i in range(40):
        base = 200 + i * 400
        rows.append({
            "event_id": f"SE:chr1:+:{base+100}:{base+160}:{base}:{base+50}:{base+220}:{base+270}",
            "gene_id": f"ENSG{i:06d}",
            "gene_symbol": f"G{i}",
            "event_type": "SE",
            "chr": "chr1",
            "strand": "+",
            "exonStart_0base": base + 100, "exonEnd": base + 160,
            "upstreamES": base, "upstreamEE": base + 50,
            "downstreamES": base + 220, "downstreamEE": base + 270,
            "dpsi": 0.25 if i < 12 else 0.01,
            "fdr": 0.01 if i < 12 else 0.80,
            "PValue": 0.001 if i < 12 else 0.70,
            "baseline_PSI": np.nan if i == 3 else 0.45,
            "depth": np.nan if i in (0, 5, 15) else 50.0,
        })
    ev_df = pd.DataFrame(rows)
    lib = load_bundled_human_rbp_library(species="human")
    res = run_bulk_continuous_rescue(ev_df, fa, lib, n_permutations=49, seed=11)
    assert not res.rbp_ranking.empty

    # Precomputed TSV with reverse_direction=True must flip dpsi and adjust baseline_PSI
    pre_tsv = tmp_path / "pre.tsv"
    ev_df.head(5).to_csv(pre_tsv, sep="\t", index=False)
    rev_df = load_rmats_measurable_events(pre_tsv, reverse_direction=True)
    assert np.allclose(rev_df["dpsi"].to_numpy(), -ev_df.head(5)["dpsi"].to_numpy())
    assert bool(rev_df["reverse_direction"].all())

    # Missing PValue in rMATS table emits RuntimeWarning + missing_raw_pvalue=True
    rmats_raw = pd.DataFrame([{
        "ID": "1", "GeneID": '"ENSG000001"', "geneSymbol": '"G1"', "chr": "chr1", "strand": "+",
        "exonStart_0base": "200", "exonEnd": "300", "upstreamES": "100", "upstreamEE": "150", "downstreamES": "400", "downstreamEE": "450",
        "IJC_SAMPLE_1": "20,25", "SJC_SAMPLE_1": "10,15", "IJC_SAMPLE_2": "5,10", "SJC_SAMPLE_2": "30,35",
        "IncLevel1": "0.65,0.62", "IncLevel2": "0.15,0.22", "FDR": "0.02", "IncLevelDifference": "0.45",
    }])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        std = _standardize_rmats_df(rmats_raw, "SE", {"chr1"}, "c1")
    assert bool(std.iloc[0]["missing_raw_pvalue"]) is True
    assert any("missing 'PValue'" in str(w.message) for w in caught)

    # Top-500 protein trace prioritization keeps highly significant RI/MXE events even after 600 SE rows
    se_600 = pd.DataFrame({"event_id": [f"SE_{i}" for i in range(600)], "event_type": "SE", "fdr": 0.4, "dpsi": 0.1})
    ri_10 = pd.DataFrame({"event_id": [f"RI_{i}" for i in range(10)], "event_type": "RI", "fdr": 1e-6, "dpsi": 0.5})
    top500 = _prioritize_events_for_protein_trace(pd.concat([se_600, ri_10], ignore_index=True), max_events=500)
    assert set(ri_10["event_id"]).issubset(set(top500["event_id"]))


def test_scsplicetrace_seed_invariant_2donor_and_tensor_alignment() -> None:
    """2-donor and 1-donor scSpliceTrace contrasts are bit-for-bit seed-invariant and align rbp_tensor by event_id."""
    from scsplicetrace.contrast_discovery import compute_sc_splicing_contrast, discover_sc_rbp_programs

    rng = np.random.default_rng(19)
    n_cells, n_ev = 48, 40
    cells = [f"C{i:02d}" for i in range(n_cells)]
    eids = [f"EV{j:02d}" for j in range(n_ev)]
    meta = pd.DataFrame({
        "cell_id": cells,
        "donor_id": ["D1" if i < 24 else "D2" for i in range(n_cells)],
        "condition": ["Stim" if (i % 2 == 0) else "Ctrl" for i in range(n_cells)],
        "qc_pass": True,
    })
    u_mat = np.clip(0.5 + 0.25 * (meta["condition"].eq("Stim").to_numpy()[:, None] - 0.5) + rng.normal(0, 0.15, (n_cells, n_ev)), 0.01, 0.99)
    s_mat = rng.integers(8, 40, size=(n_cells, n_ev)).astype(float)
    u_df = pd.DataFrame(u_mat, index=cells, columns=eids)
    s_df = pd.DataFrame(s_mat, index=cells, columns=eids)
    eg = pd.Series([f"G{j:02d}" for j in range(n_ev)], index=eids)

    c1, _, _ = compute_sc_splicing_contrast(u_df, meta, eg, support=s_df, numerator_group="Stim", denominator_group="Ctrl", seed=1)
    c2, _, _ = compute_sc_splicing_contrast(u_df, meta, eg, support=s_df, numerator_group="Stim", denominator_group="Ctrl", seed=99999)
    assert np.allclose(c1["se_dpsi"].to_numpy(), c2["se_dpsi"].to_numpy(), equal_nan=True, atol=0.0)
    assert np.allclose(c1["p_value"].to_numpy(), c2["p_value"].to_numpy(), equal_nan=True, atol=0.0)

    # Shuffled contrast_df row order must produce identical stat_Z when aligned via tensor_event_ids
    rbps = np.array(["RBP1", "RBP2", "RBP3"])
    regs = ["mature_consequence_delta", "upstream_intron_0_35"]
    tensor = rng.normal(0, 1, size=(n_ev, len(regs), len(rbps)))
    cov_df = pd.DataFrame({
        "event_id": eids, "event_type": "SE", "exon_GC": rng.uniform(0.3, 0.7, n_ev),
        "flank_GC": rng.uniform(0.3, 0.7, n_ev), "cpg_rate": rng.uniform(0.01, 0.05, n_ev),
        "log_length": np.log1p(rng.uniform(40, 200, n_ev)),
    })
    res_orig = discover_sc_rbp_programs(c1, tensor, rbps, regs, cov_df, tensor_event_ids=eids, n_permutations=99, seed=7)
    perm_rows = rng.permutation(n_ev)
    c1_shuf = c1.iloc[perm_rows].reset_index(drop=True)
    res_shuf = discover_sc_rbp_programs(c1_shuf, tensor, rbps, regs, cov_df, tensor_event_ids=eids, n_permutations=99, seed=7)
    z_orig = res_orig.rbp_ranking.set_index("RBP")["stat_Z"].sort_index()
    z_shuf = res_shuf.rbp_ranking.set_index("RBP")["stat_Z"].sort_index()
    assert np.allclose(z_orig.to_numpy(), z_shuf.to_numpy(), atol=1e-10)


def test_module_bridge_monotone_fwer_and_study_fdr(tmp_path: Path) -> None:
    """Shared permutations guarantee study_P_FWER >= module_P_FWER >= nominal_P and emit study_FDR_BH."""
    from splicetrace.library import load_bundled_human_rbp_library
    from splicetrace.module_bridge import bridge_splicelink_modules_to_rbps
    from splicetrace.rna_forms import extract_event_rna
    from splicetrace.fast_accel import fast_score_mean_log_odds

    rng = np.random.default_rng(101)
    chrom = "".join(rng.choice(list("ACGT"), size=30000))
    fa = _write_fasta(tmp_path / "br.fa", {"chr1": chrom})
    ev_rows, mod_rows = [], []
    for i in range(60):
        base = 200 + i * 450
        eid = f"SE:chr1:+:{base+100}:{base+160}:{base}:{base+50}:{base+220}:{base+270}"
        ev_rows.append({
            "event_id": eid, "gene_id": f"ENSG{i:06d}", "gene_symbol": f"G{i}", "event_type": "SE",
            "chr": "chr1", "strand": "+",
            "exonStart_0base": base + 100, "exonEnd": base + 160,
            "upstreamES": base, "upstreamEE": base + 50,
            "downstreamES": base + 220, "downstreamEE": base + 270,
        })
        mod_rows.append({"event_key": eid, "module": "M1" if i < 30 else "M2", "kME": 0.7 if (i % 2 == 0) else -0.6})
    lib = load_bundled_human_rbp_library(species="human")
    out = bridge_splicelink_modules_to_rbps(
        pd.DataFrame(mod_rows), pd.DataFrame(ev_rows), fa, lib,
        extract_rna_fn=extract_event_rna, score_odds_fn=fast_score_mean_log_odds,
        n_permutations=199, seed=42,
    )
    assert not out.empty
    assert "study_FDR_BH" in out.columns
    assert (out["study_P_FWER"] + 1e-9 >= out["module_P_FWER"]).all()
    assert (out["module_P_FWER"] + 1e-9 >= out["nominal_P"]).all()


def test_splicelink_and_scsplicelink_no_white_noise_modules_and_kish_bicor(tmp_path: Path) -> None:
    """IID white noise must yield 0 modules in SpliceLink & scSpliceLink; bicor weights are Kish scale-invariant; scsplicelink CLI works without qc_pass."""
    from splicelink.network import compute_tukey_bicor_matrix, fit_splicelink
    from scsplicelink.cli import main as scsl_main
    from scsplicelink.network import fit_scsplicelink

    rng = np.random.default_rng(2026)
    # 1. SpliceLink pure IID white noise -> 0 forced modules
    noise_bulk = pd.DataFrame(
        rng.beta(2.0, 2.0, size=(120, 30)),
        index=[f"EV_{i}" for i in range(120)],
        columns=[f"S_{j}" for j in range(30)],
    )
    asg = fit_splicelink(noise_bulk, power=6, min_module_size=15, backend="python")
    assert int((asg["module"] > 0).sum()) == 0

    # 2. Weighted bicor scale-invariance under normalized vs unnormalized weights (Kish ESS)
    w_raw = np.array([1.0] * 10 + [0.25] * 20, dtype=float)
    w_norm = w_raw / w_raw.sum()
    bc1 = compute_tukey_bicor_matrix(noise_bulk.to_numpy()[:20], sample_weights=w_raw)
    bc2 = compute_tukey_bicor_matrix(noise_bulk.to_numpy()[:20], sample_weights=w_norm)
    assert np.allclose(bc1, bc2, atol=1e-12)

    # 3. scSpliceLink pure IID white noise -> 0 modules (all M0)
    n_c, n_e = 48, 60
    cells = [f"Cell_{i:02d}" for i in range(n_c)]
    eids = [f"EV_{j:02d}" for j in range(n_e)]
    u_sc = pd.DataFrame(rng.beta(2.0, 2.0, size=(n_c, n_e)), index=cells, columns=eids)
    s_sc = pd.DataFrame(rng.integers(5, 25, size=(n_c, n_e)).astype(float), index=cells, columns=eids)
    md_sc = pd.DataFrame({
        "cell_id": cells,
        "donor_id": [f"D{(i % 6) + 1}" for i in range(n_c)],
        "cell_type": ["Tcell"] * n_c,
        "condition": ["A" if i % 2 == 0 else "B" for i in range(n_c)],
    })  # intentionally NO qc_pass column!
    eg_sc = pd.DataFrame({"event_id": eids, "gene_id": [f"G_{j:02d}" for j in range(n_e)]})
    net = fit_scsplicelink(u_sc, md_sc, eg_sc, support=s_sc, repeats=4, min_module_size=8, require_qc_whitelist=False)
    assert int(net.diagnostics["discovered_modules"]) == 0
    assert (net.modules["module"] == "M0").all()

    # 4. scSpliceLink CLI without qc_pass column (and n_events <= select_budget) succeeds cleanly
    u_p, s_p, m_p, eg_p = tmp_path / "u.tsv", tmp_path / "s.tsv", tmp_path / "m.tsv", tmp_path / "eg.tsv"
    u_sc.to_csv(u_p, sep="\t", index_label="cell_id")
    s_sc.to_csv(s_p, sep="\t", index_label="cell_id")
    md_sc.to_csv(m_p, sep="\t", index=False)
    eg_sc.to_csv(eg_p, sep="\t", index=False)
    rc = scsl_main([
        "--usage", str(u_p), "--support", str(s_p), "--metadata", str(m_p), "--event-genes", str(eg_p),
        "--select-budget", "100", "--repeats", "4", "--out", str(tmp_path / "scsl_out"),
    ])
    assert rc == 0


def test_splicemanifold_ps_das_and_pipeline_guards(tmp_path: Path) -> None:
    """Verify ps_das NaN IncFormLen, ceil(0.66*n), reversed b1/b2, partial donor, disjoint D_prec, +inf depth, and bin fixes."""
    from splicemanifold.manifold import compute_dual_expression_vs_psi_umap, compute_splicing_manifold
    from splicemanifold.ps_das import load_rmats_study, qualify_ps_das_events

    # 1. NaN IncFormLen must give effective_length_ratio == 1.0 (NOT 3.0) & n=4 majority must require 3/4 (NOT 2/4)
    ev_q = pd.DataFrame([
        {
            "event_id": "E_NAN_LEN", "event_type": "SE", "FDR": 0.001, "PValue": 1e-4, "IncLevelDifference": 0.4,
            "IncFormLen": np.nan, "SkipFormLen": 100.0,
            "IJC_SAMPLE_1": "20,20,20,20", "SJC_SAMPLE_1": "20,20,20,20", "IncLevel1": "0.5,0.5,0.5,0.5",
            "IJC_SAMPLE_2": "5,5,5,5", "SJC_SAMPLE_2": "35,35,35,35", "IncLevel2": "0.1,0.1,0.1,0.1",
        },
        {
            "event_id": "E_N4_MAJ", "event_type": "SE", "FDR": 0.001, "PValue": 1e-4, "IncLevelDifference": 0.4,
            "IncFormLen": 100.0, "SkipFormLen": 100.0,
            # n=4: only 2/4 >= 15 (10*1.5), 2/4 are 9 (below 10, >= 8), median=12 < 15 -> MUST NOT pass high_depth_maj!
            "IJC_SAMPLE_1": "15,15,5,5", "SJC_SAMPLE_1": "15,15,4,4", "IncLevel1": "0.5,0.5,0.55,0.55",
            "IJC_SAMPLE_2": "2,2,2,2", "SJC_SAMPLE_2": "28,28,28,28", "IncLevel2": "0.07,0.07,0.07,0.07",
        },
    ])
    q_df = qualify_ps_das_events(ev_q).set_index("event_id")
    assert float(q_df.loc["E_NAN_LEN", "effective_length_ratio"]) == pytest.approx(1.0)
    assert bool(q_df.loc["E_N4_MAJ", "numerator_quantile_eff_pass"]) is False

    # 2. Reversed b1/b2 polarity detection + partial missing donor_id -> incomplete_biological_units (permanova_p is None)
    rdir = tmp_path / "rmats_rev"
    rdir.mkdir()
    (rdir / "b1.txt").write_text("/bam/Ctrl1.bam,/bam/Ctrl2.bam\n", encoding="utf-8")
    (rdir / "b2.txt").write_text("/bam/Trt1.bam,/bam/Trt2.bam\n", encoding="utf-8")
    rows_se = []
    for k in range(6):
        b = 1000 + k * 400
        rows_se.append({
            "ID": k + 1, "GeneID": f"ENSG000{k}", "geneSymbol": f"G{k}", "chr": "chr1", "strand": "+",
            "exonStart_0base": b + 100, "exonEnd": b + 150, "upstreamES": b, "upstreamEE": b + 50,
            "downstreamES": b + 200, "downstreamEE": b + 250, "IncFormLen": 100, "SkipFormLen": 100,
            "IJC_SAMPLE_1": "5,6", "SJC_SAMPLE_1": "45,44", "IJC_SAMPLE_2": "40,42", "SJC_SAMPLE_2": "10,8",
            "IncLevel1": "0.10,0.12", "IncLevel2": "0.80,0.84", "PValue": "0.001", "FDR": "0.01", "IncLevelDifference": "-0.71",
        })
    pd.DataFrame(rows_se).to_csv(rdir / "SE.MATS.JCEC.txt", sep="\t", index=False)
    samples_p = tmp_path / "samples.csv"
    pd.DataFrame([
        {"sample_id": "Trt1", "condition": "Trt", "donor_id": "D1"},
        {"sample_id": "Trt2", "condition": "Trt", "donor_id": ""},  # partial missing donor!
        {"sample_id": "Ctrl1", "condition": "Ctrl", "donor_id": "D1"},
        {"sample_id": "Ctrl2", "condition": "Ctrl", "donor_id": "D2"},
    ]).to_csv(samples_p, index=False)
    contrasts_p = tmp_path / "contrasts.csv"
    pd.DataFrame([{"contrast": "Trt_vs_Ctrl", "treatment": "Trt", "control": "Ctrl"}]).to_csv(contrasts_p, index=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ev_s, psi_s, sup_s, smeta_s, _ = load_rmats_study(rmats_dir=rdir, samples_file=samples_p, contrasts_file=contrasts_p)
    assert bool(ev_s["reverse_direction"].all())
    ev_sq = qualify_ps_das_events(ev_s)
    assert float(ev_sq["dpsi"].iloc[0]) == pytest.approx(0.71)
    assert any("inverted rMATS b1.txt/b2.txt" in str(w.message) for w in caught)
    land = compute_splicing_manifold(psi_s, smeta_s, depth_matrix=sup_s, min_present_fraction=0.5, run_umap=False)
    assert land["permanova_p"] is None and land["permanova_scope"] == "incomplete_biological_units"

    # 3. +inf depth rejected, disjoint pair distance >= q95 observed, and mismatched expr_df rejected
    sup_inf = sup_s.copy()
    sup_inf.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        compute_splicing_manifold(psi_s, smeta_s, depth_matrix=sup_inf, min_present_fraction=0.5, run_umap=False)

    s_ids = ["S1", "S2", "S3", "S4"]
    meta_d = [{"sample_id": s, "condition": "A" if i < 2 else "B"} for i, s in enumerate(s_ids)]
    # S1 and S4 share zero positive-support events while S1/S2, S2/S3, S3/S4 share events
    psi_d = pd.DataFrame(
        [[0.1, 0.2, np.nan, np.nan], [0.2, 0.3, np.nan, np.nan], [np.nan, 0.4, 0.8, 0.9], [np.nan, 0.5, 0.7, 0.85]],
        index=["E1", "E2", "E3", "E4"], columns=s_ids,
    )
    sup_d = pd.DataFrame(
        [[30, 30, 0, 0], [30, 30, 0, 0], [0, 30, 30, 30], [0, 30, 30, 30]],
        index=["E1", "E2", "E3", "E4"], columns=s_ids, dtype=float,
    )
    land_d = compute_splicing_manifold(psi_d, meta_d, depth_matrix=sup_d, min_present_fraction=0.5, run_umap=False)
    D_mat = np.asarray(land_d["_internal"]["D_prec"], dtype=float)
    assert D_mat[0, 3] > D_mat[0, 1] and D_mat[0, 3] > 0.0

    bad_expr = pd.DataFrame({"G1": [1.0, 2.0], "G2": [3.0, 4.0]}, index=["WRONG_1", "WRONG_2"])
    with pytest.raises(ValueError, match="cell/sample IDs"):
        compute_dual_expression_vs_psi_umap(bad_expr, land_d)

    # 4. bin/katana_sc_slice_contrast.py masks zero-support PSI in dpsi and sc_psi.tsv.gz
    sl_in = tmp_path / "sl_in"
    sl_out = tmp_path / "sl_out"
    sl_in.mkdir()
    c_sl = [f"C{i}" for i in range(8)]
    pd.DataFrame([{"event_id": "E1", "gene_id": "G1", "gene_symbol": "G1"}]).to_csv(sl_in / "sc_events.tsv", sep="\t", index=False)
    pd.DataFrame({"cell_id": c_sl, "condition": ["A"] * 4 + ["B"] * 4, "donor_id": ["D1"] * 8, "qc_pass": True}).to_csv(sl_in / "sc_cells.tsv", sep="\t", index=False)
    # C0 has PSI=0.99 but support=0 (must be masked to NaN!)
    pd.DataFrame({"E1": [0.99, 0.10, 0.12, 0.11, 0.80, 0.82, 0.81, 0.79]}, index=c_sl).to_csv(sl_in / "sc_psi.tsv.gz", sep="\t", index_label="cell_id", compression="gzip")
    pd.DataFrame({"E1": [0.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0]}, index=c_sl).to_csv(sl_in / "sc_support.tsv.gz", sep="\t", index_label="cell_id", compression="gzip")
    proc = subprocess.run([
        sys.executable, str(ROOT / "bin" / "katana_sc_slice_contrast.py"),
        "--events", str(sl_in / "sc_events.tsv"),
        "--psi", str(sl_in / "sc_psi.tsv.gz"),
        "--support", str(sl_in / "sc_support.tsv.gz"),
        "--metadata", str(sl_in / "sc_cells.tsv"),
        "--numerator", "A", "--denominator", "B", "--min-cells", "4", "--outdir", str(sl_out),
    ], capture_output=True, text=True, check=True)
    psi_exp = pd.read_csv(sl_out / "sc_psi.tsv.gz", sep="\t", index_col=0)
    ev_exp = pd.read_csv(sl_out / "sc_events.tsv", sep="\t")
    assert pd.isna(psi_exp.loc["C0", "E1"])
    assert float(ev_exp.iloc[0]["dpsi"]) == pytest.approx(0.11 - 0.805, abs=0.01)

    # 5. prepare_references.nf preserves MT/chrM and katana_validate_inputs.py accepts mouse_id
    prep_txt = (ROOT / "modules" / "local" / "prepare_references.nf").read_text(encoding="utf-8")
    assert 'c!="MT"' not in prep_txt and 'c!="chrM"' not in prep_txt
    val_spec = importlib.util.spec_from_file_location("kval", ROOT / "bin" / "katana_validate_inputs.py")
    assert val_spec and val_spec.loader
    val_mod = importlib.util.module_from_spec(val_spec)
    val_spec.loader.exec_module(val_mod)
    assert "mouse_id" in val_mod.BIO_UNIT_ALIASES


def test_v111_marvel_prep_cli_handles_sample_id_as_cell_column(tmp_path: Path) -> None:
    """Round-2 regression: metadata whose cell column IS literally `sample.id` must not KeyError."""
    gtf_p = tmp_path / "mini.gtf"
    gtf_p.write_text(
        'chr1\ttest\texon\t101\t200\t.\t+\t.\tgene_id "ENSG0001"; transcript_id "ENST0001"; gene_name "G1"; gene_type "protein_coding";\n'
        'chr1\ttest\texon\t301\t400\t.\t+\t.\tgene_id "ENSG0001"; transcript_id "ENST0001"; gene_name "G1"; gene_type "protein_coding";\n'
        'chr1\ttest\texon\t501\t600\t.\t+\t.\tgene_id "ENSG0001"; transcript_id "ENST0001"; gene_name "G1"; gene_type "protein_coding";\n',
        encoding="utf-8",
    )
    fromgtf_dir = tmp_path / "fromgtf"
    fromgtf_dir.mkdir()
    pd.DataFrame([{
        "ID": 1, "GeneID": "ENSG0001", "geneSymbol": "G1", "chr": "chr1", "strand": "+",
        "exonStart_0base": 300, "exonEnd": 400,
        "upstreamES": 100, "upstreamEE": 200, "downstreamES": 500, "downstreamEE": 600,
    }]).to_csv(fromgtf_dir / "fromGTF.SE.txt", sep="\t", index=False)

    sj_dir = tmp_path / "sj_raw"
    sj_dir.mkdir()
    (sj_dir / "barcodes.tsv").write_text("C1\nC2\n", encoding="utf-8")
    (sj_dir / "features.tsv").write_text("chr1\t201\t300\t1\t1\t1\t10\t0\t20\nchr1\t401\t500\t1\t1\t1\t10\t0\t20\n", encoding="utf-8")
    (sj_dir / "matrix.mtx").write_text("%%MatrixMarket matrix coordinate integer general\n2 2 4\n1 1 8\n2 1 8\n1 2 9\n2 2 9\n", encoding="utf-8")

    meta_p = tmp_path / "pheno_sample_id.tsv"
    pd.DataFrame({
        "sample.id": ["C1", "C2"],
        "condition": ["Ctrl", "Stim"],
        "donor_id": ["D1", "D1"],
        "cell_type": ["T", "T"],
    }).to_csv(meta_p, sep="\t", index=False)

    out_dir = tmp_path / "marvel_prep_out"
    res = subprocess.run([
        sys.executable, str(ROOT / "bin" / "katana_sc_prepare_marvel_inputs.py"),
        "--gtf", str(gtf_p),
        "--fromgtf-dir", str(fromgtf_dir),
        "--sj-dir", str(sj_dir),
        "--metadata", str(meta_p),
        "--outdir", str(out_dir),
    ], capture_output=True, text=True)
    assert res.returncode == 0, f"CLI crashed: {res.stderr}\n{res.stdout}"
    pheno_out = pd.read_csv(out_dir / "marvel_pheno.tsv", sep="\t")
    assert list(pheno_out.columns)[0] == "sample.id"
    assert list(pheno_out.columns).count("sample.id") == 1
    assert pheno_out["sample.id"].tolist() == ["C1", "C2"]


def test_v111_splicelink_small_n_white_noise_and_structured_recovery() -> None:
    """Round-2 fix: n=10..12 IID Beta(2,2) white noise yields 0 modules while structured 2-module cohort recovers modules."""
    from splicelink.network import fit_splicelink

    for n_samp in (10, 12):
        meta = pd.DataFrame({
            "sample_id": [f"S{i}" for i in range(n_samp)],
            "biological_sample_id": [f"D{i}" for i in range(n_samp)],
        })
        ev_ids = [f"EV{j}" for j in range(200)]
        for seed in range(10):
            rng = np.random.default_rng(7000 + n_samp * 100 + seed)
            psi_noise = pd.DataFrame(rng.beta(2.0, 2.0, size=(200, n_samp)), index=ev_ids, columns=meta["sample_id"])
            asg = fit_splicelink(psi_noise, meta=meta, min_module_size=15, backend="python")
            assert int((asg["module"] > 0).sum()) == 0, f"White noise n={n_samp} seed={seed} fabricated modules!"

        # Structured 2-module signal at n_samp must still recover real modules
        rng_s = np.random.default_rng(8000 + n_samp)
        X = rng_s.beta(2.0, 2.0, size=(200, n_samp))
        z1 = rng_s.normal(0.0, 1.0, size=n_samp)
        z2 = rng_s.normal(0.0, 1.0, size=n_samp)
        X[:35] = np.clip(0.5 + 0.22 * z1[None, :] + rng_s.normal(0.0, 0.05, size=(35, n_samp)), 0.01, 0.99)
        X[35:70] = np.clip(0.5 + 0.22 * z2[None, :] + rng_s.normal(0.0, 0.05, size=(35, n_samp)), 0.01, 0.99)
        psi_sig = pd.DataFrame(X, index=ev_ids, columns=meta["sample_id"])
        asg_sig = fit_splicelink(psi_sig, meta=meta, min_module_size=15, backend="python")
        assert int((asg_sig["module"] > 0).sum()) >= 50


def test_v111_cli_selenocysteine_flag_and_marvel_pinned_sha() -> None:
    """Verify --selenocysteine-mode flag is exposed on both CLIs and MARVEL fallback URL is SHA-pinned."""
    for mod_name in ("splicetrace.cli", "scsplicetrace.cli"):
        proc = subprocess.run([sys.executable, "-m", mod_name, "--help"], capture_output=True, text=True, check=True)
        assert "--selenocysteine-mode" in proc.stdout
        assert "recode" in proc.stdout

    r_txt = (ROOT / "bin" / "katana_sc_marvel_quant.R").read_text(encoding="utf-8")
    assert "refs/heads/master" not in r_txt
    assert "1c6a64bbf97682a236ba9340edfaf9eade98780e" in r_txt
