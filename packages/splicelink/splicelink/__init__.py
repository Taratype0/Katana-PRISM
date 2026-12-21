"""SpliceLink 1.1.1 — Pure-Python Excess-BioVar Signed TOM Co-Splicing Network."""
from splicelink.evaluation import enrich_module_genes, orthogonalize_host_depth, score_modules
from splicelink.network import (
    compute_signed_tom_from_bicor,
    compute_tukey_bicor_matrix,
    consensus_core_audit,
    fit_splicelink,
    pick_soft_threshold,
)
from splicelink.qc_and_selection import select_events, unit_robust_audit

__version__ = "1.1.1"

__all__ = [
    "__version__",
    "unit_robust_audit",
    "select_events",
    "compute_tukey_bicor_matrix",
    "compute_signed_tom_from_bicor",
    "fit_splicelink",
    "pick_soft_threshold",
    "consensus_core_audit",
    "score_modules",
    "orthogonalize_host_depth",
    "enrich_module_genes",
]
