"""Standalone CLI for scsplicetrace (1.1.1) with Extensible Motif Library, Module Bridge & GTF/UniProt Proteome Viz."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile
import time
import pandas as pd

from scsplicetrace.contrast_discovery import (
    compute_sc_splicing_contrast,
    discover_sc_rbp_programs,
)
from scsplicetrace.fast_accel import configure_server_threads, fast_score_mean_log_odds
from scsplicetrace.module_bridge import annotate_rbp_expression_disambiguation, bridge_splicelink_modules_to_rbps
from scsplicetrace.protein_consequences import trace_protein_and_nmd_consequences
from scsplicetrace.rna_forms import IndexedFasta, extract_event_rna
from scsplicetrace.sequence_and_consequence import (
    build_sc_directional_motif_tensor,
    extract_sc_event_sequences,
    trace_sc_mature_motif_consequences,
)
from scsplicetrace.target_and_psi_models import rank_rbp_target_events

__version__ = "1.1.1"


def write_nfcore_versions_yml(path: Path | str, process_name: str = "KATANA_SCSPLICETRACE") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f'"{process_name}":\n    scsplicetrace: "{__version__}"\n    python: "{platform.python_version()}"\n', encoding="utf-8")


def add_extensible_library_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Motif Library & Extensible Database Options")
    grp.add_argument("--species", choices=["human", "mouse"], default="human", help="Target species namespace (`human` or `mouse`)")
    grp.add_argument("--extra-motifs", nargs="+", type=Path, default=None)
    grp.add_argument("--no-extended-motifs", action="store_true")
    grp.add_argument("--no-user-packs", action="store_true")
    grp.add_argument("--list-rbps", action="store_true")
    grp.add_argument("--filter-rbp", default=None)
    grp.add_argument("--import-motifs", type=Path, default=None)
    grp.add_argument("--export-pack", type=Path, default=None)
    grp.add_argument("--install-pack", type=Path, default=None)
    grp.add_argument("--pack-name", default="custom_user_pack")
    grp.add_argument("--remove-pack", default=None)


def handle_library_management_commands(args: argparse.Namespace) -> tuple[bool, object | None]:
    from scsplicetrace.library import (
        export_katana_motif_pack,
        get_user_motif_packs_dir,
        load_bundled_human_rbp_library,
        load_curated_human_rbp_library,
        load_external_motif_entries,
    )

    if args.remove_pack:
        pdir = get_user_motif_packs_dir()
        removed = []
        for cand in (pdir / f"{args.remove_pack}.json.gz", pdir / f"{args.remove_pack}.json"):
            if cand.is_file():
                cand.unlink()
                removed.append(str(cand))
        print(json.dumps({"action": "remove_pack", "removed": removed}))
        return True, None

    if args.import_motifs is not None:
        if args.export_pack is None:
            raise ValueError("--export-pack <out.json.gz> is required with --import-motifs")
        ents = load_external_motif_entries(args.import_motifs, default_source=args.pack_name)
        info = export_katana_motif_pack(ents, args.export_pack, pack_name=args.pack_name)
        print(json.dumps({"action": "import_motifs", **info}, indent=2))
        return True, None

    if args.install_pack is not None:
        pdir = get_user_motif_packs_dir()
        pdir.mkdir(parents=True, exist_ok=True)
        dst = pdir / f"{args.pack_name}.json.gz"
        ents = load_external_motif_entries(args.install_pack, default_source=args.pack_name)
        info = export_katana_motif_pack(ents, dst, pack_name=args.pack_name)
        print(json.dumps({"action": "install_pack", **info}, indent=2))
        return True, None

    if getattr(args, "models_json", None) is not None and getattr(args, "assignments_tsv", None) is not None:
        lib = load_curated_human_rbp_library(
            args.models_json, args.assignments_tsv,
            include_extended_motifs=not args.no_extended_motifs, extra_motif_files=args.extra_motifs,
            include_installed_user_packs=not args.no_user_packs, species=args.species,
        )
    else:
        lib = load_bundled_human_rbp_library(
            include_extended_motifs=not args.no_extended_motifs, extra_motif_files=args.extra_motifs,
            include_installed_user_packs=not args.no_user_packs, species=args.species,
        )

    if args.list_rbps:
        df_sum = lib.to_summary_dataframe()
        if args.filter_rbp:
            q = str(args.filter_rbp).upper()
            df_sum = df_sum[
                df_sum["RBP"].str.upper().str.contains(q)
                | df_sum["mouse_symbol"].str.upper().str.contains(q)
                | df_sum["category"].str.upper().str.contains(q)
            ]
        print(df_sum.to_string(index=False))
        return True, lib

    return False, lib


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="scsplicetrace",
        description="scSpliceTrace 1.1.1: Smart-seq3 RBP discovery, mature-mRNA motif, Module Bridge & GTF/UniProt Proteome Consequences.",
    )
    p.add_argument("--version", action="version", version=f"scsplicetrace {__version__}")
    p.add_argument("--events", type=Path, required=False)
    p.add_argument("--psi", type=Path, required=False)
    p.add_argument("--metadata", type=Path, required=False)
    p.add_argument("--fasta", type=Path, required=False)
    p.add_argument("--gtf", type=Path, default=None, help="Optional GTF/GTF.gz for automated single-cell ORF/NMD/UniProt consequences & 5-style figures")
    p.add_argument(
        "--selenocysteine-mode",
        choices=["conditional", "recode", "ignore"],
        default="conditional",
        help="GTF Selenocysteine (UGA->Sec) handling: 'conditional' (default) keeps standard-stop primary TSV columns and stores Sec-recoded translation in architecture_json; 'recode' writes Sec-recoded translation directly into primary TSV columns; 'ignore' disables Sec tracking",
    )
    p.add_argument("--splicelink-modules", type=Path, default=None, help="Optional scsplicelink_modules.tsv to bridge SC-SpliceLink modules -> RBP motifs")
    p.add_argument("--expression", "--rbp-expression", dest="expression", type=Path, default=None, help="Optional single-cell/cohort expression matrix or summary table for RBP paralog disambiguation")
    p.add_argument("--min-rbp-expr", type=float, default=1.0, help="Minimum mean expression to flag an RBP as expressed (default: 1.0)")
    p.add_argument("--distal-intron-nt", type=int, default=500, help="Distal intronic cis-regulatory window outer bound in nt (default: 500; 0 for proximal 200-nt only)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads for Numba acceleration (0 = auto)")
    p.add_argument("--support", type=Path, default=None)
    p.add_argument("--transpose-psi", action="store_true")
    p.add_argument("--group-col", default="condition")
    p.add_argument("--numerator", default=None)
    p.add_argument("--denominator", default=None)
    p.add_argument("--donor-col", default=None, help="Explicit donor/animal column name (auto-detects unambiguous donor aliases if omitted)")
    p.add_argument("--allow-single-donor", action="store_true", help="Explicitly allow single-donor exploratory analysis when metadata lacks a donor column")
    p.add_argument(
        "--design-mode",
        choices=["auto", "paired", "unpaired", "stratified_meta"],
        default="auto",
        help="Donor contrast dispatch mode (default: auto, unified with Python API)",
    )
    p.add_argument("--query-rbp", default=None)
    p.add_argument("--models-json", type=Path, default=None)
    p.add_argument("--assignments-tsv", type=Path, default=None)
    p.add_argument("--permutations", type=int, default=4999)
    p.add_argument("--seed", type=int, default=20261117)
    p.add_argument("-o", "--out", "--output-dir", dest="out", type=Path, required=False)
    p.add_argument("--emit-versions-yml", type=Path, default=None)
    p.add_argument("--process-name", default="KATANA_SCSPLICETRACE")
    add_extensible_library_args(p)
    args = p.parse_args(argv)

    handled, lib = handle_library_management_commands(args)
    if handled:
        return 0

    if args.emit_versions_yml is not None and args.out is None:
        write_nfcore_versions_yml(args.emit_versions_yml, args.process_name)
        return 0
    if args.events is None or args.fasta is None or args.out is None:
        p.error("--events, --fasta, and --out (or --list-rbps / --import-motifs / --install-pack) are required.")

    active_threads = configure_server_threads(args.threads)
    t0 = time.monotonic()
    final_out = Path(args.out)
    final_out.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f".{final_out.name}.staging_", dir=str(final_out.parent)))

    def _commit_sc_staging(stage_d: Path, dst_d: Path) -> None:
        dst_d.mkdir(parents=True, exist_ok=True)
        for stale_name in (
            "sc_protein_and_nmd_consequences.tsv",
            "scsplicetrace_mature_consequences.tsv",
            "sc_module_rbp_bridge.tsv",
            "scsplicetrace_rbp_ranking.tsv",
            "scsplicetrace_region_tests.tsv",
            "scsplicetrace_event_contrasts.tsv",
        ):
            (dst_d / stale_name).unlink(missing_ok=True)
        fig_dir_clean = dst_d / "figures"
        if fig_dir_clean.is_dir():
            for fp in fig_dir_clean.glob("sc_style*.*"):
                if fp.is_file() and fp.suffix.lower() in {".png", ".svg"}:
                    fp.unlink(missing_ok=True)
        for src_fp in sorted(stage_d.rglob("*")):
            if not src_fp.is_file():
                continue
            rel = src_fp.relative_to(stage_d)
            dst_fp = dst_d / rel
            dst_fp.parent.mkdir(parents=True, exist_ok=True)
            src_fp.replace(dst_fp)
        shutil.rmtree(stage_d, ignore_errors=True)

    try:
        written_files: list[Path] = []
        events_df = pd.read_csv(args.events, sep="\t", dtype={"event_id": str, "gene_id": str, "gene_symbol": str})
        events_df["event_id"] = events_df["event_id"].astype(str)
        if "gene_id" in events_df.columns:
            events_df["gene_id"] = events_df["gene_id"].astype(str)
        rna_df, cov_df = extract_sc_event_sequences(events_df, Path(args.fasta), distal_intron_nt=args.distal_intron_nt)
        rbp_tensor, ev_ids, rbps, region_names = build_sc_directional_motif_tensor(
            events_df,
            rna_df,
            lib,
            include_distal_flanks=(args.distal_intron_nt > 200),
        )

        def _read_tbl(path: Path) -> pd.DataFrame:
            nm = path.name.lower()
            if nm.endswith(".parquet"):
                return pd.read_parquet(path)
            sep = "," if nm.endswith((".csv", ".csv.gz")) else "\t"
            return pd.read_csv(path, sep=sep, dtype={0: str})

        def _read_id_matrix(path: Path) -> pd.DataFrame:
            nm = path.name.lower()
            sep = "," if nm.endswith((".csv", ".csv.gz")) else "\t"
            opener = gzip.open if nm.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
                hdr_raw = next(csv.reader(fh, delimiter=sep), None)
            if hdr_raw:
                seen_cols: set[str] = set()
                dup_hdrs = [c for c in (str(x).strip() for x in hdr_raw[1:]) if c in seen_cols or seen_cols.add(c)]
                if dup_hdrs:
                    raise ValueError(f"Duplicate event/column identifiers in {path.name}: {sorted(set(dup_hdrs))[:10]}")
            df_m = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
            if df_m.shape[1] > 0:
                idx_c = df_m.columns[0]
                df_m[idx_c] = df_m[idx_c].astype(str).str.strip()
                df_m = df_m.set_index(idx_c)
            df_m.index = df_m.index.astype(str)
            df_m.columns = df_m.columns.astype(str)
            if df_m.index.duplicated().any():
                dup_r = df_m.index[df_m.index.duplicated()].unique().tolist()[:10]
                raise ValueError(f"Duplicate row identifiers in {path.name}: {dup_r}")
            if df_m.columns.duplicated().any():
                dup_c = df_m.columns[df_m.columns.duplicated()].unique().tolist()[:10]
                raise ValueError(f"Duplicate column identifiers in {path.name}: {dup_c}")
            return df_m.apply(pd.to_numeric, errors="coerce")

        rbp_expr_df = _read_tbl(args.expression) if args.expression is not None else None

        eff_cid_sum = f"{args.numerator}_vs_{args.denominator}" if (args.numerator and args.denominator) else ""
        summary: dict = {"version": __version__, "library": lib.name, "n_rbps": lib.n_rbps, "n_models": lib.n_models, "active_threads": int(active_threads), "contrast_id": eff_cid_sum, "status": "complete"}
        contrast_df = None
        conseq_df = pd.DataFrame()

        if args.query_rbp is not None:
            resolved_q = lib.resolve_rbp_symbol(args.query_rbp) or args.query_rbp
            t_df = rank_rbp_target_events(resolved_q, ev_ids, events_df["gene_id"].astype(str).to_numpy(), rbp_tensor, rbps, region_names)
            t_out = out / f"scsplicetrace_targets_{resolved_q}.tsv"
            t_df.to_csv(t_out, sep="\t", index=False)
            written_files.append(t_out)
            summary["ranked_targets_for"] = resolved_q

        if args.psi is not None and args.metadata is not None and args.numerator is not None and args.denominator is not None:
            psi_df = _read_id_matrix(args.psi)
            sup_df = _read_id_matrix(args.support) if args.support else None
            if args.transpose_psi:
                psi_df = psi_df.T
                if sup_df is not None:
                    sup_df = sup_df.T
            md_sep = "," if str(args.metadata).lower().endswith((".csv", ".csv.gz")) else "\t"
            md = pd.read_csv(args.metadata, sep=md_sep, dtype=str, keep_default_na=False)
            eg = events_df.assign(event_id=events_df["event_id"].astype(str)).set_index("event_id")["gene_id"].astype(str)
            u_aligned = psi_df.reindex(columns=events_df["event_id"].astype(str))
            s_aligned = sup_df.reindex(columns=events_df["event_id"].astype(str)) if sup_df is not None else None

            contrast_df, donor_deltas, c_info = compute_sc_splicing_contrast(
                u_aligned, md, eg, support=s_aligned, group_col=args.group_col,
                numerator_group=args.numerator, denominator_group=args.denominator,
                donor_col=args.donor_col, allow_single_donor=args.allow_single_donor,
                design_mode=args.design_mode, seed=args.seed,
            )
            summary["numerator_group"] = str(args.numerator)
            summary["denominator_group"] = str(args.denominator)

            conseq_df = trace_sc_mature_motif_consequences(rna_df, contrast_df, lib)
            res = discover_sc_rbp_programs(
                contrast_df, rbp_tensor, rbps, region_names, cov_df,
                tensor_event_ids=ev_ids,
                donor_delta_df=donor_deltas, mature_consequences_df=conseq_df,
                n_permutations=args.permutations, seed=args.seed,
            )
            rank_out = res.rbp_ranking
            if rbp_expr_df is not None and not rank_out.empty:
                rank_out = annotate_rbp_expression_disambiguation(
                    rank_out,
                    rbp_expr_df,
                    fwer_col="rbp_P_FWER",
                    z_col="stat_Z",
                    min_rbp_expr=args.min_rbp_expr,
                )
            for fn, df_w in (
                ("scsplicetrace_rbp_ranking.tsv", rank_out),
                ("scsplicetrace_region_tests.tsv", res.region_tests),
                ("scsplicetrace_event_contrasts.tsv", res.event_contrasts),
                ("scsplicetrace_mature_consequences.tsv", res.mature_consequences),
            ):
                p_w = out / fn
                df_w.to_csv(p_w, sep="\t", index=False)
                written_files.append(p_w)
            summary.update({**c_info, **res.diagnostics})

        if args.splicelink_modules is not None:
            mod_in = pd.read_csv(args.splicelink_modules, sep="\t")
            br_df = bridge_splicelink_modules_to_rbps(
                mod_in, events_df, args.fasta, lib,
                extract_rna_fn=extract_event_rna, score_odds_fn=fast_score_mean_log_odds,
                distal_intron_nt=args.distal_intron_nt,
                rbp_expr_df=rbp_expr_df,
                min_rbp_expr=args.min_rbp_expr,
                n_permutations=args.permutations, seed=args.seed,
            )
            br_p = out / "sc_module_rbp_bridge.tsv"
            br_df.to_csv(br_p, sep="\t", index=False)
            written_files.append(br_p)
            summary["bridged_module_rbp_rows"] = int(len(br_df))

        if args.gtf is not None:
            if contrast_df is not None:
                elig_c = contrast_df[contrast_df["eligible"]].copy()
                elig_c["abs_z"] = elig_c["z_shift"].abs()
                shifted = elig_c[elig_c["abs_z"] >= 1.5]
                if len(shifted) < 30:
                    shifted = elig_c.sort_values("abs_z", ascending=False).head(250)
                else:
                    shifted = shifted.sort_values("abs_z", ascending=False).head(350)
                ev_for_prot = events_df.drop(columns=[c for c in ("dpsi",) if c in events_df.columns]).merge(
                    shifted[["event_id", "raw_dpsi", "z_shift"]].rename(columns={"raw_dpsi": "dpsi"}),
                    on="event_id",
                    how="inner",
                )
            else:
                ev_for_prot = events_df.head(350).copy()
                if "dpsi" not in ev_for_prot.columns:
                    ev_for_prot["dpsi"] = 0.0

            p_df = trace_protein_and_nmd_consequences(
                ev_for_prot,
                args.gtf,
                args.fasta,
                indexed_fasta_cls=IndexedFasta,
                species=args.species,
                selenocysteine_mode=args.selenocysteine_mode,
            )
            prot_p = out / "sc_protein_and_nmd_consequences.tsv"
            p_df.to_csv(prot_p, sep="\t", index=False)
            written_files.append(prot_p)
            summary["protein_consequences_evaluated"] = int(len(p_df))
            summary["nmd_switch_events"] = int(p_df["nmd_switch_class"].isin(["inclusion_triggers_NMD_poison_exon", "skipping_triggers_NMD_decay"]).sum()) if not p_df.empty else 0

            try:
                from scsplicetrace.protein_viz import (
                    plot_causal_alluvial_flow,
                    plot_consequence_landscape,
                    plot_dual_track_nmd_architecture,
                    plot_lollipop_protein_splicing_map,
                    plot_side_by_side_inframe_domains,
                )
                if not p_df.empty:
                    fig_dir = out / "figures"
                    cid_lbl = f"{args.numerator}_vs_{args.denominator}" if (args.numerator and args.denominator) else "sc_panel"
                    m_map = {}
                    if not conseq_df.empty and "event_id" in conseq_df.columns:
                        from scsplicetrace.protein_viz import _clean_rbp_label
                        for eid_m, grp_m in conseq_df.groupby("event_id"):
                            m_map[str(eid_m)] = ", ".join(list(dict.fromkeys(f"{_clean_rbp_label(r.RBP)}({r.hit_RNA})" for r in grp_m.itertuples()))[:3])
                    stems = [
                        "sc_style1_proteome_landscape",
                        "sc_style2_dual_track_nmd",
                        "sc_style3_inframe_domains",
                        "sc_style4_lollipop_protein_map",
                        "sc_style5_causal_alluvial",
                    ]
                    plot_consequence_landscape({cid_lbl: p_df}, cid_lbl, fig_dir / stems[0], dataset_title="Single-Cell Smart-seq3")
                    plot_dual_track_nmd_architecture(p_df, m_map, fig_dir / stems[1], cid_lbl)
                    plot_side_by_side_inframe_domains(p_df, fig_dir / stems[2], cid_lbl)
                    plot_lollipop_protein_splicing_map(p_df, fig_dir / stems[3], cid_lbl)
                    plot_causal_alluvial_flow(p_df, conseq_df, fig_dir / stems[4], cid_lbl)
                    for st in stems:
                        for ext in (".png", ".svg"):
                            fp = fig_dir / f"{st}{ext}"
                            if fp.is_file():
                                written_files.append(fp)
            except Exception:
                pass

        artifacts: dict[str, dict[str, object]] = {}
        for fp in written_files:
            if fp.is_file():
                h = hashlib.sha256()
                with fp.open("rb") as fh:
                    for blk in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(blk)
                artifacts[fp.relative_to(out).as_posix()] = {"sha256": h.hexdigest(), "bytes": int(fp.stat().st_size)}
        summary["artifacts"] = artifacts
        summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        (out / "scsplicetrace_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _commit_sc_staging(out, final_out)
    finally:
        if out.exists():
            shutil.rmtree(out, ignore_errors=True)
    if args.emit_versions_yml is not None:
        write_nfcore_versions_yml(args.emit_versions_yml, args.process_name)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
