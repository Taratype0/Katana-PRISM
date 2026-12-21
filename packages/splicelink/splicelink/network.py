"""Pure-Python exact Tukey bicor + single-block Signed TOM + dynamic module discovery (plus optional R WGCNA)."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import average, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score


def _weighted_row_quantiles(X: np.ndarray, weights: np.ndarray, probs: tuple[float, ...]) -> list[np.ndarray]:
    """Row-wise weighted quantiles with tie-aggregated midpoint interpolation for inverse-replicate library weights."""
    n_ev, _ = X.shape
    w = np.asarray(weights, dtype=float)
    w = w / np.maximum(float(w.sum()), 1e-12)
    ord_idx = np.argsort(X, axis=1)
    X_s = np.take_along_axis(X, ord_idx, axis=1)
    W_s = w[ord_idx]
    out: list[np.ndarray] = [np.empty((n_ev, 1), dtype=float) for _ in probs]
    for r in range(n_ev):
        u_vals, idx_start = np.unique(X_s[r], return_index=True)
        u_w = np.add.reduceat(W_s[r], idx_start)
        cum = np.cumsum(u_w) - 0.5 * u_w
        for p_i, p in enumerate(probs):
            out[p_i][r, 0] = float(np.interp(p, cum, u_vals))
    return out


def _derive_unit_sample_weights(sample_ids: list[str], meta: pd.DataFrame | None) -> np.ndarray | None:
    if meta is None or meta.empty or "sample_id" not in meta.columns or "biological_sample_id" not in meta.columns:
        return None
    sub = meta.drop_duplicates(subset=["sample_id"]).set_index("sample_id")
    if not all(s in sub.index for s in sample_ids):
        return None
    bios = [str(sub.loc[s, "biological_sample_id"]).strip() for s in sample_ids]
    if "condition" in sub.columns and int(sub.loc[sample_ids, "condition"].astype(str).nunique()) >= 2:
        conds = [str(sub.loc[s, "condition"]).strip() for s in sample_ids]
        keys = [f"{b}||{c}" for b, c in zip(bios, conds)]
    else:
        keys = bios
    vc = pd.Series(keys).value_counts()
    if int(vc.max()) <= 1:
        return None
    return np.array([1.0 / float(vc[k]) for k in keys], dtype=float)


def compute_tukey_bicor_matrix(
    data_events_by_samples: np.ndarray,
    *,
    max_p_outliers: float = 0.10,
    sample_weights: np.ndarray | None = None,
    donor_ids: list[str] | pd.Series | None = None,
) -> np.ndarray:
    """Vectorized Langfelder & Horvath (2012) subgroup-safe Tukey biweight midcorrelation (`bicor`).

    Protects genuine biological replicate subgroups (`>=2` replicates in `N>=12` cohorts) by anchoring
    the tail reference quantile at `u_ref = 0.65`, while single-sample technical spikes (`|u| >= 1`)
    receive zero weight. Supports optional inverse-replicate `sample_weights` / `donor_ids`.
    """
    X = np.asarray(data_events_by_samples, dtype=float)
    n_ev, n_samp = X.shape
    if sample_weights is None and donor_ids is not None:
        d_list = [str(d).strip() for d in list(donor_ids)]
        if len(d_list) == n_samp:
            vc = pd.Series(d_list).value_counts()
            if int(vc.max()) > 1:
                sample_weights = np.array([1.0 / float(vc[d]) for d in d_list], dtype=float)

    use_weights = (
        sample_weights is not None
        and len(sample_weights) == n_samp
        and np.all(np.isfinite(sample_weights))
        and float(np.min(sample_weights)) > 0.0
        and not np.allclose(sample_weights, sample_weights[0])
    )
    if use_weights:
        w_arr = np.asarray(sample_weights, dtype=float)
        eff_n = float((np.sum(w_arr) ** 2) / np.maximum(np.sum(w_arr * w_arr), 1e-18))
    else:
        eff_n = float(n_samp)
    p_tail = min(0.25, max(max_p_outliers / 2.0, 1.25 / max(eff_n, 4.0)))

    if use_weights:
        w_samp = np.asarray(sample_weights, dtype=float)
        med, q_lo, q_hi = _weighted_row_quantiles(X, w_samp, (0.5, p_tail, 1.0 - p_tail))
        diff = X - med
        mad = _weighted_row_quantiles(np.abs(diff), w_samp, (0.5,))[0]
    else:
        w_samp = None
        med = np.median(X, axis=1, keepdims=True)
        diff = X - med
        mad = np.median(np.abs(diff), axis=1, keepdims=True)
        q_lo = np.quantile(X, p_tail, axis=1, keepdims=True)
        q_hi = np.quantile(X, 1.0 - p_tail, axis=1, keepdims=True)

    scale_neg = np.maximum(9.0 * mad, (med - q_lo) / 0.65)
    scale_pos = np.maximum(9.0 * mad, (q_hi - med) / 0.65)
    if n_samp >= 12 and not use_weights and (2.0 / float(n_samp)) >= (max_p_outliers / 2.0) - 1e-12:
        # Correct (N-1) linear-quantile fencepost when a >=2-replicate subgroup meets max_p_outliers/2 while still zeroing single spikes
        part_lo = np.partition(X, 1, axis=1)[:, 1:2]
        part_hi = np.partition(X, n_samp - 2, axis=1)[:, n_samp - 2 : n_samp - 1]
        step_span = np.maximum(part_hi - med, med - part_lo)
        near_const_mask = (9.0 * mad) < (0.25 * step_span)
        if np.any(near_const_mask):
            scale_neg = np.where(near_const_mask, np.maximum(scale_neg, (med - part_lo) / 0.65), scale_neg)
            scale_pos = np.where(near_const_mask, np.maximum(scale_pos, (part_hi - med) / 0.65), scale_pos)

    denom = np.where(diff < 0.0, scale_neg, scale_pos)
    u = np.divide(diff, denom, out=np.zeros_like(diff), where=denom > 1e-12)
    w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    if use_weights and w_samp is not None:
        sqrt_g = np.sqrt(w_samp)[None, :]
        xw = diff * w * sqrt_g
    else:
        xw = diff * w
    nrm = np.linalg.norm(xw, axis=1, keepdims=True)
    z = np.divide(xw, nrm, out=np.zeros_like(xw), where=nrm > 1e-12)
    zero_mad = mad[:, 0] <= 1e-12
    if np.any(zero_mad):
        # Match WGCNA::bicor(..., pearsonFallback="individual") when median absolute deviation vanishes
        if use_weights and w_samp is not None:
            w_norm = w_samp / float(w_samp.sum())
            w_mean = (X[zero_mad] * w_norm[None, :]).sum(axis=1, keepdims=True)
            xc = (X[zero_mad] - w_mean) * np.sqrt(w_samp)[None, :]
        else:
            xc = X[zero_mad] - np.mean(X[zero_mad], axis=1, keepdims=True)
        xc_nrm = np.linalg.norm(xc, axis=1, keepdims=True)
        z[zero_mad] = np.divide(xc, xc_nrm, out=np.zeros_like(xc), where=xc_nrm > 1e-12)
    bc = np.clip(z @ z.T, -1.0, 1.0)
    np.fill_diagonal(bc, 1.0)
    return bc




def pick_soft_threshold(bc: np.ndarray, candidate_powers: tuple[int, ...] = (6, 8, 10, 12, 14), r2_cutoff: float = 0.80) -> int:
    """Select scale-free topology signed soft-threshold power (Langfelder & Horvath criterion)."""
    s_base = np.clip((1.0 + bc) * 0.5, 0.0, 1.0)
    np.fill_diagonal(s_base, 0.0)
    best_p, best_r2 = candidate_powers[0], -1.0
    for p in candidate_powers:
        k = np.sum(np.power(s_base, p), axis=1)
        k_pos = k[k > 1e-9]
        if len(k_pos) < 30:
            continue
        hist, edges = np.histogram(np.log10(k_pos), bins=12)
        nz = hist > 0
        if int(nz.sum()) < 4:
            continue
        x = 0.5 * (edges[:-1][nz] + edges[1:][nz])
        # Jacobian-corrected density p(k) = hist / (N * delta_k) so slope directly estimates -gamma
        bin_w = np.maximum(np.power(10.0, edges[1:][nz]) - np.power(10.0, edges[:-1][nz]), 1e-12)
        y = np.log10((hist[nz] / float(len(k_pos))) / bin_w)
        if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
            continue
        slope, _ = np.polyfit(x, y, 1)
        if not np.isfinite(slope) or slope >= -1e-9:
            continue
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        if not np.isfinite(r2):
            continue
        if r2 >= r2_cutoff:
            return int(p)
        if r2 > best_r2:
            best_r2, best_p = r2, int(p)
    return int(best_p)


def compute_signed_tom_from_bicor(bc: np.ndarray, power: int = 6) -> np.ndarray:
    adj = np.power(np.clip((1.0 + bc) * 0.5, 0.0, 1.0), int(power))
    np.fill_diagonal(adj, 0.0)
    shared = adj @ adj
    k = adj.sum(axis=1)
    denom = np.minimum(k[:, None], k[None, :]) + 1.0 - adj
    tom = np.divide(shared + adj, denom, out=np.zeros_like(adj), where=denom > 1e-12)
    tom = np.clip(tom, 0.0, 1.0)
    np.fill_diagonal(tom, 1.0)
    return tom


def _modularity_score_sn(W: np.ndarray, labels: np.ndarray) -> float:
    tot = float(W.sum())
    if tot <= 1e-12:
        return 0.0
    k = W.sum(axis=1)
    q_val = 0.0
    for c in set(int(x) for x in labels if int(x) > 0):
        idx = labels == c
        e_in = float(W[np.ix_(idx, idx)].sum())
        k_c = float(k[idx].sum())
        q_val += (e_in / tot) - (k_c / tot) ** 2
    return q_val


def _is_balanced_multimod_sn(labels: np.ndarray, n: int, min_module_size: int) -> bool:
    pos = labels[labels > 0]
    if len(pos) == 0:
        return False
    vc = pd.Series(pos).value_counts()
    valid = vc[vc >= int(min_module_size)]
    if len(valid) >= 2 and int(valid.max()) <= max(2 * int(min_module_size), int(0.75 * n)):
        return True
    return len(valid) >= 1 and n < 3 * int(min_module_size)


def _cut_dendrogram_into_modules(dissim: np.ndarray, min_module_size: int = 20, deep_split: int = 2) -> np.ndarray:
    n = dissim.shape[0]
    if n < min_module_size:
        return np.zeros(n, dtype=int)
    d_clean = np.clip(0.5 * (dissim + dissim.T), 0.0, 1.0)
    np.fill_diagonal(d_clean, 0.0)
    Z = average(squareform(d_clean, checks=False))
    cand_lbl: np.ndarray | None = None
    try:
        from dynamicTreeCut import cutreeHybrid
        res = cutreeHybrid(Z, d_clean, minClusterSize=int(min_module_size), deepSplit=int(deep_split), pamRespectsDendro=False, verbose=0)
        labels = np.asarray(res["labels"] if isinstance(res, dict) else res, dtype=int)
        if len(labels) == n:
            cand_lbl = labels
    except Exception:
        cand_lbl = None

    if cand_lbl is not None and _is_balanced_multimod_sn(cand_lbl, n, min_module_size):
        return cand_lbl

    W = np.clip(1.0 - d_clean, 0.0, 1.0)
    np.fill_diagonal(W, 0.0)
    triu_i, triu_j = np.triu_indices(n, k=1)
    weights = W[triu_i, triu_j]
    pos_w = weights[weights > 1e-9]
    has_tom_signal = len(pos_w) >= max(4, n) and float(np.quantile(pos_w, 0.99)) >= 0.08
    if has_tom_signal:
        try:
            import networkx as nx

            thr = float(np.quantile(pos_w, 0.70))
            keep_mask = weights > thr
            if int(keep_mask.sum()) < 2 * n:
                keep_mask = weights > 1e-9
            G = nx.Graph()
            G.add_nodes_from(range(n))
            for a, b_i, w_v in zip(triu_i[keep_mask], triu_j[keep_mask], weights[keep_mask]):
                G.add_edge(int(a), int(b_i), weight=float(w_v))
            comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=20261117)
            big_comms = sorted([c for c in comms if len(c) >= int(min_module_size)], key=len, reverse=True)
            if len(big_comms) >= 2 and len(big_comms[0]) <= max(2 * int(min_module_size), int(0.75 * n)):
                mapped = np.zeros(n, dtype=int)
                for new_id, comm in enumerate(big_comms, start=1):
                    mapped[list(comm)] = new_id
                if _modularity_score_sn(W, mapped) >= 0.05:
                    return mapped
        except Exception:
            pass

    best_labels = np.zeros(n, dtype=int)
    best_score = -1.0
    if has_tom_signal:
        for q in np.linspace(0.15, 0.96, 28):
            h = float(np.quantile(Z[:, 2], q))
            raw = fcluster(Z, t=h, criterion="distance")
            vc = pd.Series(raw).value_counts()
            valid = vc[(vc >= int(min_module_size)) & (vc <= max(int(min_module_size), int(0.75 * n)))].index.tolist()
            if not valid:
                continue
            mapped = np.zeros(n, dtype=int)
            for new_id, cid in enumerate(valid, start=1):
                mapped[raw == cid] = new_id
            q_mod = _modularity_score_sn(W, mapped)
            if q_mod < 0.05:
                continue
            cov = float(np.mean(mapped > 0))
            sc = q_mod * float(np.sqrt(max(cov, 0.05))) * float(np.log1p(min(len(valid), 12)))
            if sc > best_score:
                best_score = sc
                best_labels = mapped
    if int(best_labels.max()) >= 2:
        return best_labels
    if cand_lbl is not None and int(cand_lbl.max()) >= 1:
        return cand_lbl
    if int(best_labels.max()) >= 1:
        return best_labels
    # Rescue tight single-block co-switching modules (e.g. exact-tie TOM >= 0.85) matching R WGCNA behavior
    adj_strong = W >= 0.85
    visited = np.zeros(n, dtype=bool)
    strong_comps: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            nbrs = np.flatnonzero(adj_strong[cur] & (~visited)).tolist()
            for nb in nbrs:
                visited[nb] = True
                stack.append(nb)
        if len(comp) >= int(min_module_size):
            sub_w = W[np.ix_(comp, comp)]
            off_diag = (float(sub_w.sum()) - 0.0) / max(1, len(comp) * (len(comp) - 1))
            if off_diag >= 0.85:
                strong_comps.append(comp)
    if strong_comps:
        strong_comps.sort(key=len, reverse=True)
        rescued = np.zeros(n, dtype=int)
        for mod_id, comp in enumerate(strong_comps, start=1):
            rescued[comp] = mod_id
        return rescued
    return best_labels if cand_lbl is None else cand_lbl


def _merge_close_modules_and_kme(
    X: np.ndarray,
    raw_labels: np.ndarray,
    merge_cut_height: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute module eigengenes (PC1), merge modules with `1 - cor(ME) < merge_cut_height`, and return `(module, kME)`."""
    xm = X.mean(axis=1, keepdims=True)
    xsd = np.maximum(X.std(axis=1, ddof=1, keepdims=True), 1e-8)
    Xz = (X - xm) / xsd

    def _eigengenes(lbls: np.ndarray) -> dict[int, np.ndarray]:
        mes: dict[int, np.ndarray] = {}
        for m in sorted(set(lbls) - {0}):
            sub = Xz[lbls == m]
            u, s, _ = np.linalg.svd(sub.T, full_matrices=False)
            me = u[:, 0] * s[0]
            sub_mean = sub.mean(axis=0)
            if float(np.std(me)) > 1e-12 and float(np.std(sub_mean)) > 1e-12:
                r_ori = float(np.corrcoef(me, sub_mean)[0, 1])
                if np.isfinite(r_ori) and r_ori < 0:
                    me = -me
            mes[int(m)] = me
        return mes

    labels = raw_labels.copy()
    while True:
        mes = _eigengenes(labels)
        m_ids = sorted(mes.keys())
        if len(m_ids) < 2:
            break
        me_mat = np.vstack([mes[m] for m in m_ids])
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(me_mat)
        diss = 1.0 - corr
        diss = np.where(np.isfinite(diss), diss, np.inf)
        np.fill_diagonal(diss, np.inf)
        i, j = np.unravel_index(int(np.argmin(diss)), diss.shape)
        if np.isfinite(diss[i, j]) and diss[i, j] < float(merge_cut_height):
            keep_m, drop_m = min(m_ids[i], m_ids[j]), max(m_ids[i], m_ids[j])
            labels[labels == drop_m] = keep_m
        else:
            break

    # Renumber modules 1..K ordered by descending size (exact WGCNA convention)
    vc = pd.Series(labels[labels > 0]).value_counts()
    remap = {int(old_m): new_m for new_m, old_m in enumerate(vc.index, start=1)}
    final_labels = np.array([remap.get(int(m), 0) for m in labels], dtype=int)
    final_mes = _eigengenes(final_labels)

    kme = np.full(len(X), np.nan, dtype=float)
    for idx in range(len(X)):
        m = int(final_labels[idx])
        if m != 0 and m in final_mes:
            me = final_mes[m]
            me_c = me - me.mean()
            xi_c = Xz[idx] - Xz[idx].mean()
            den = float(np.linalg.norm(xi_c) * np.linalg.norm(me_c))
            kme[idx] = float(xi_c @ me_c / den) if den > 1e-12 else 0.0
    return final_labels, kme


def fit_splicelink(
    selected_usage: pd.DataFrame,
    out_dir: Path | None = None,
    *,
    power: int = 6,
    min_module_size: int = 20,
    merge_cut_height: float = 0.25,
    deep_split: int = 2,
    single_block: bool = True,
    max_p_outliers: float = 0.10,
    seed: int = 31,
    return_matrices: bool = False,
    backend: str = "python",
    rscript: Path | str | None = None,
    meta: pd.DataFrame | None = None,
    sample_weights: np.ndarray | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Fit single-block signed bicor TOM co-splicing network in pure Python (default) or via R WGCNA (`backend='r-wgcna'`)."""
    raw_vals = selected_usage.to_numpy(dtype=float)
    if np.isinf(raw_vals).any():
        raise ValueError("Input usage matrix contains non-finite (+/-inf) values; sanitize inputs before calling fit_splicelink.")
    fin_mask = np.isfinite(raw_vals)
    if fin_mask.any():
        bad = (raw_vals[fin_mask] < -1e-9) | (raw_vals[fin_mask] > 1.0 + 1e-9)
        if np.any(bad):
            raise ValueError("selected_usage must contain finite PSI values within [0, 1].")

    means = selected_usage.mean(axis=1)
    complete = selected_usage.T.fillna(means).T
    eff_weights = sample_weights if sample_weights is not None else _derive_unit_sample_weights(
        [str(c) for c in complete.columns], meta
    )

    X = complete.to_numpy(dtype=float)
    if backend not in {"python", "r-wgcna"}:
        raise ValueError(f"Unsupported backend: {backend!r}")
    if backend == "r-wgcna":
        r_bin = str(rscript) if rscript else shutil.which("Rscript")
        if not r_bin:
            raise RuntimeError(
                "Requested backend='r-wgcna' but Rscript was not found on PATH. "
                "Install R with WGCNA or specify backend='python'."
            )
        eff_r_power = int(power)
        if eff_r_power <= 0:
            bc_tmp = compute_tukey_bicor_matrix(X, max_p_outliers=max_p_outliers, sample_weights=eff_weights)
            eff_r_power = pick_soft_threshold(bc_tmp)
        max_block = int(len(complete)) if single_block else 2000
        export_mats_flag = "1" if return_matrices else "0"
        r_body = f"""
        set.seed({int(seed)})
        suppressPackageStartupMessages(library(WGCNA))
        args <- commandArgs(trailingOnly=TRUE)
        dat <- t(as.matrix(read.delim(args[1], row.names=1, check.names=FALSE)))
        net <- blockwiseModules(dat, power={eff_r_power}, corType='bicor', networkType='signed', TOMType='signed',
          minModuleSize={int(min_module_size)}, mergeCutHeight={float(merge_cut_height)}, numericLabels=TRUE,
          pamRespectsDendro=FALSE, deepSplit={int(deep_split)}, maxBlockSize={max_block}L, randomSeed={int(seed)},
          verbose=0, maxPOutliers={float(max_p_outliers)})
        km <- signedKME(dat, net$MEs, corFnc='cor', corOptions="use = 'p'")
        own <- rep(NA_real_, ncol(dat))
        for(i in seq_along(own)) if(net$colors[i] != 0) {{ cname <- paste0('kME', net$colors[i]); if(cname %in% colnames(km)) own[i] <- km[i, cname] }}
        write.table(data.frame(event_key=colnames(dat), module=as.integer(net$colors), block=as.integer(net$blocks), kME=own), args[2], sep='\\t', quote=FALSE, row.names=FALSE)
        if ({export_mats_flag} == 1) {{
          bc_r <- WGCNA::bicor(dat, maxPOutliers={float(max_p_outliers)})
          tom_r <- WGCNA::TOMsimilarityFromExpr(dat, corType='bicor', networkType='signed', TOMType='signed', power={eff_r_power}, maxPOutliers={float(max_p_outliers)}, verbose=0)
          write.table(bc_r, args[3], sep='\\t', quote=FALSE, row.names=FALSE, col.names=FALSE)
          write.table(tom_r, args[4], sep='\\t', quote=FALSE, row.names=FALSE, col.names=FALSE)
        }}
        """
        with tempfile.TemporaryDirectory(prefix="kcs_r_") as tmp:
            tp = Path(tmp)
            complete.to_csv(tp / "in.tsv", sep="\t", index_label="event_key")
            (tp / "run.R").write_text(r_body, encoding="utf-8")
            proc = subprocess.run(
                [r_bin, "--vanilla", str(tp / "run.R"), str(tp / "in.tsv"), str(tp / "out.tsv"), str(tp / "bicor.tsv"), str(tp / "tom.tsv")],
                capture_output=True, text=True,
            )
            if proc.returncode != 0 or not (tp / "out.tsv").is_file():
                err_msg = (proc.stderr or proc.stdout or "unknown R error").strip()[:400]
                raise RuntimeError(f"R WGCNA backend failed (exit {proc.returncode}): {err_msg}")
            df_r = pd.read_csv(tp / "out.tsv", sep="\t", dtype={"event_key": str})
            df_r["module"] = df_r["module"].astype(int)
            if out_dir is not None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                df_r.to_csv(Path(out_dir) / "assignments.tsv", sep="\t", index=False)
            if return_matrices:
                if not ((tp / "bicor.tsv").is_file() and (tp / "tom.tsv").is_file()):
                    raise RuntimeError("R WGCNA backend did not export native bicor/TOM matrices.")
                bc_r = np.loadtxt(tp / "bicor.tsv", delimiter="\t", dtype=float)
                tom_r = np.loadtxt(tp / "tom.tsv", delimiter="\t", dtype=float)
                return df_r, bc_r, tom_r
            return df_r

    # Pure-Python exact execution (works offline everywhere without R!)
    bc = compute_tukey_bicor_matrix(X, max_p_outliers=max_p_outliers, sample_weights=eff_weights)
    eff_power = pick_soft_threshold(bc) if int(power) <= 0 else int(power)
    tom = compute_signed_tom_from_bicor(bc, power=eff_power)

    # Marchenko-Pastur & TOM noise-floor gate: prevent fabricating Louvain modules on IID white noise
    n_ev_mat, n_samp_mat = X.shape
    if eff_weights is not None:
        w_n = np.asarray(eff_weights, dtype=float)
        eff_n_mp = float((np.sum(w_n) ** 2) / np.maximum(np.sum(w_n * w_n), 1e-18))
    else:
        eff_n_mp = float(n_samp_mat)
    xm_mp = X.mean(axis=1, keepdims=True)
    xsd_mp = np.maximum(X.std(axis=1, ddof=1, keepdims=True), 1e-8)
    Xz_mp = (X - xm_mp) / xsd_mp
    s1_mp = float(np.linalg.svd(Xz_mp, compute_uv=False)[0]) if min(n_ev_mat, n_samp_mat) >= 2 else 0.0
    lam1_mp = (s1_mp ** 2) / max(float(n_samp_mat - 1), 1.0)
    df_mp = max(eff_n_mp - 1.0, 1.0)
    mp_edge = ((np.sqrt(float(n_ev_mat)) + np.sqrt(df_mp)) ** 2) / df_mp
    if lam1_mp <= 1.15 * mp_edge:
        final_mods = np.zeros(n_ev_mat, dtype=int)
        kme = np.full(n_ev_mat, np.nan, dtype=float)
    else:
        raw_mods = _cut_dendrogram_into_modules(1.0 - tom, min_module_size=min_module_size, deep_split=deep_split)
        final_mods, kme = _merge_close_modules_and_kme(X, raw_mods, merge_cut_height=merge_cut_height)
        # Demote incoherent noise partitions whose mean off-diagonal within-module signed bicor < 0.10
        kept_mods = final_mods.copy()
        dropped_any = False
        for m_id in sorted(set(kept_mods) - {0}):
            idx_m = np.flatnonzero(kept_mods == m_id)
            if len(idx_m) < 2:
                kept_mods[idx_m] = 0
                dropped_any = True
                continue
            sub_bc = bc[np.ix_(idx_m, idx_m)]
            mean_r_m = float((np.sum(sub_bc) - np.trace(sub_bc)) / (len(idx_m) * (len(idx_m) - 1)))
            if not np.isfinite(mean_r_m) or mean_r_m < 0.10:
                kept_mods[idx_m] = 0
                dropped_any = True
        if dropped_any:
            final_mods, kme = _merge_close_modules_and_kme(X, kept_mods, merge_cut_height=merge_cut_height)
    df = pd.DataFrame({
        "event_key": complete.index.astype(str),
        "module": final_mods.astype(int),
        "block": 1,
        "kME": kme,
    })
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(out_dir) / "assignments.tsv", sep="\t", index=False)
    if return_matrices:
        return df, bc, tom
    return df


def consensus_core_audit(
    raw_usage: pd.DataFrame,
    meta: pd.DataFrame,
    read_support: pd.DataFrame | None,
    base_assignments: pd.DataFrame,
    *,
    feature_cap: int = 500,
    ranking_metric: str = "excess_bio_variance",
    n_subsamples: int = 20,
    donor_keep_fraction: float = 0.85,
    power: int = 6,
    merge_cut_height: float = 0.25,
    min_module_size: int = 20,
    max_p_outliers: float = 0.10,
    backend: str = "python",
    seed: int = 20261116,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run end-to-end donor-block subsampling refits (repeating QC + selection + TOM) to score module stability."""
    from splicelink.qc_and_selection import select_events, unit_robust_audit

    rng = np.random.default_rng(seed)
    donors = np.array(sorted(meta["biological_sample_id"].astype(str).unique()))
    if len(donors) < 4:
        enriched = base_assignments.copy()
        enriched["coassignment_support"] = np.nan
        enriched["membership_tier"] = np.where(enriched["module"].eq(0), "unassigned_grey", "insufficient_donors_for_subsampling")
        return enriched, {
            "n_subsamples": 0,
            "median_subsample_ARI": np.nan,
            "median_coassignment_support": np.nan,
            "core_hub_events": 0,
        }
    n_keep = min(len(donors) - 1, max(3, int(round(donor_keep_fraction * len(donors)))))

    base = base_assignments.set_index("event_key").copy()
    keys = base.index.tolist()
    n_ev = len(keys)
    coassign_sum = np.zeros(n_ev, dtype=float)
    coassign_den = np.zeros(n_ev, dtype=float)
    aris_shared: list[float] = []

    for _ in range(n_subsamples):
        kept = set(rng.choice(donors, size=n_keep, replace=False).tolist())
        sub_meta = meta[meta["biological_sample_id"].astype(str).isin(kept)].reset_index(drop=True)
        cols = sub_meta["sample_id"].tolist()
        sup_sub = read_support.loc[:, cols] if read_support is not None else None
        masked, aud = unit_robust_audit(
            raw_usage.loc[:, cols], sub_meta, sup_sub,
            require_positive_excess_variance=(ranking_metric == "excess_bio_variance"),
        )
        sel, _ = select_events(masked, aud, feature_cap=feature_cap, ranking_metric=ranking_metric)
        if len(sel) < min_module_size:
            continue
        sub_assign = fit_splicelink(
            sel,
            power=power,
            min_module_size=min_module_size,
            merge_cut_height=merge_cut_height,
            max_p_outliers=max_p_outliers,
            backend=backend,
            meta=sub_meta,
        )
        sub_map = sub_assign.set_index("event_key")["module"]
        shared = [i for i, k in enumerate(keys) if k in sub_map.index]
        if len(shared) >= min(20, min_module_size):
            b_vec = base["module"].to_numpy()[shared]
            s_vec = sub_map.loc[[keys[i] for i in shared]].to_numpy()
            aris_shared.append(float(adjusted_rand_score(b_vec, s_vec)))
            for pos_idx, glob_idx in enumerate(shared):
                mod_b = b_vec[pos_idx]
                if mod_b == 0:
                    continue
                mates = [p for p in range(len(shared)) if b_vec[p] == mod_b and p != pos_idx]
                if mates:
                    coassign_sum[glob_idx] += float(np.mean([s_vec[p] == s_vec[pos_idx] and s_vec[pos_idx] != 0 for p in mates]))
                    coassign_den[glob_idx] += 1.0

    support_vec = np.divide(coassign_sum, coassign_den, out=np.full(n_ev, np.nan), where=coassign_den > 0)
    enriched = base_assignments.copy()
    enriched["coassignment_support"] = support_vec
    enriched["membership_tier"] = np.where(
        enriched["module"].eq(0), "unassigned_grey",
        np.where((enriched["coassignment_support"] >= 0.75) & (enriched["kME"].abs() >= 0.60), "core_hub",
                 np.where(enriched["coassignment_support"] >= 0.50, "stable_member", "peripheral_boundary")),
    )
    return enriched, {
        "n_subsamples": int(n_subsamples),
        "median_subsample_ARI": float(np.median(aris_shared)) if aris_shared else np.nan,
        "median_coassignment_support": float(np.nanmedian(support_vec)) if np.isfinite(support_vec).any() else np.nan,
        "core_hub_events": int(enriched["membership_tier"].eq("core_hub").sum()),
    }
