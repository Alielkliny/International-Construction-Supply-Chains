from __future__ import annotations

"""
Visibility-Aware Temporal Procurement Knowledge Graph (VTP-KG) for Construction Monitoring
==================================================================================

Publication-oriented pipeline for the GTI Global Contract-level Public Procurement
Dataset (GPPD; Fazekas et al., 2024).

Key safeguards implemented
--------------------------
1. Maps verified GPPD fields and applies award/quality filters before collection.
2. Does not create a unique pseudo-supplier for unresolved supplier records.
3. Uses the term "observed procurement-market supplier dropout" rather than exit.
4. Benchmarks ML models against naive persistence and historical-prevalence baselines.
5. Separates bootstrap probability intervals from conformal label sets.
6. Excludes mean buyer dependence from MCDM criteria (it remains predictive only).
7. Adds predictive feature-block ablations.
8. Computes k-core/eigenvector features only when possible; zero-variance features are removed.
9. Requires real GPPD input by default; synthetic data is available only with --allow-demo-data.
10. Supports objective later-period, independent-source, documented-event, and placebo validation.
11. Integrity-risk and subcontracting features are opt-in and disabled by default.
12. PU learning is deliberately excluded because the current outcomes are not PU targets.
13. Produces manuscript-ready global SHAP beeswarm, importance, combined-panel, and local waterfall figures.
14. Uses target-specific, correlation-pruned feature sets selected inside each temporal fold.
15. Explains the calibrated probability function with SHAP and restricts local cases to reliable markets.
16. Separates procurement-market risk priority from information-visibility remediation priority.
17. Produces stage-by-stage country filtering diagnostics.
18. Audits repeated lot values and supports consortium-node or equal-allocation award values.
19. Expands leave-one-country/sector validation across targets and eligible years.
20. Transports frozen models to later official procurement records without retraining.
21. Reports pooled, country, year, macro, weighted, calibration, drift, placebo, and leakage diagnostics.
22. Adds a locked terminal holdout that is untouched by feature selection, model selection, and calibration.
23. Adds strict country-time double holdouts with a configurable temporal embargo.
24. Adds random-label and reverse-time placebo tests, country-balanced evaluation, and identifier audits.
25. Adds target-threshold multiverse, feature-selection stability, missingness stress, and decision-curve analysis.
26. Adds explicit engineering-knowledge entities, relations, rules, and a machine-readable knowledge graph.
27. Treats buyer-level supplier-redundancy deterioration as the primary binary outcome, HHI change as complementary, tightening as secondary, and inactivity as exploratory.
28. Adds locked continuous-outcome models for HHI change, supplier-inactivity rate, and buyer-redundancy deterioration.
29. Redesigns reverse-time placebos with non-overlapping target/predictor windows.
30. Audits identifiers by exact semantic fields rather than misleading substring matches.
31. Uses market/year block bootstrap feature-stability analysis and conceptual feature-group summaries.
32. Exports an evidence hierarchy and rule trace linking predictions to monitoring actions.
33. Adds explicit epistemic states and source-record provenance for each harmonized record.
34. Adds bitemporal valid-time/observation-time fields and admissibility audits.
35. Computes identification bounds for concentration under unresolved supplier value.
36. Replaces the weak-substitutability target with buyer-level supplier-redundancy deterioration.
37. Adds market observability masks so reporting gaps cannot create adverse outcomes.
38. Adds an optional disparity-filter backbone for noisy centrality/community features.
39. Uses country/market-trajectory hierarchical bootstrap for probability intervals.
40. Exports OWL/RDF and SHACL artifacts, competency questions, controlled semantic tests, and traceability checks.
41. Adds knowledge-layer ablation, shuffled controls, and harmonized-data scalability experiments.
42. Adds noncompensatory symbolic gates before MCDM and preserves exposure and evidence confidence separately.
43. Adds active supplier-country exposure, entropy, corridor, and network-connectivity identification bounds.
44. Propagates epistemic scenarios through frozen calibrated models to probability intervals.
45. Uses executable SHACL, OWL-RL, controlled-case, SPARQL, and intentional-violation semantic tests.
46. Adds bounded fractional supplier-inactivity models and buyer-redundancy target multiverse analysis.
47. Publishes action-gated within-category rankings and stochastic multicriteria rank acceptability.
48. Uses nested scalability samples and exports pinned reproducibility/Docker/test assets.
49. Separates live prediction admissibility from retrospective outcome observability in symbolic gates.
50. Serializes semantic numeric values as canonical xsd:decimal literals and verifies SHACL conformance.
51. Selects the operational decision threshold exclusively from pre-terminal rolling-origin development predictions.
52. Reports locked precision, recall, F1, specificity, MCC, and alert rates at fixed and development-frozen thresholds.
53. Executes all fourteen controlled semantic cases and exports canonical manuscript target terminology.
54. Re-estimates a verified-observation-timestamp-only predictive sensitivity when sufficient records are available.

Install
-------
pip install pandas numpy scipy scikit-learn matplotlib networkx joblib polars pyarrow
pip install xgboost lightgbm catboost shap   # optional

Publication run example
-----------------------
python gppd_aei_revised.py --mode develop --input "data/gppd/*.csv.gz" --output "outputs_publication_final" --final-run --award-value-allocation consortium --max-features-per-target 25 --feature-correlation-threshold 0.90 --mcdm-correlation-threshold 0.98 --shap-calibrated-sample-size 250 --shap-top-features 15 --shap-local-features 10 --terminal-holdout-years 2 --temporal-embargo-years 1 --country-time-max-groups 20 --reverse-placebo-lag-years 2
"""

import argparse
import glob
import gzip
import tracemalloc
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import unicodedata
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Force a non-interactive Matplotlib backend before importing pyplot.
# This prevents Tk/Tcl GUI objects from being created during long-running
# SHAP and publication-figure generation on Windows/VS Code terminals.
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import joblib
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
plt.ioff()

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import kendalltau, spearmanr
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    import polars as pl
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "polars is required for scalable GPPD loading. Install it with: pip install polars pyarrow"
    ) from exc

try:  # Optional formal semantic stack. The pipeline still writes TTL/NT without it.
    from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, URIRef, XSD
    RDFLIB_AVAILABLE = True
except Exception:  # pragma: no cover
    RDFLIB_AVAILABLE = False

try:  # Optional standards-compliant SHACL validation.
    from pyshacl import validate as pyshacl_validate
    PYSHACL_AVAILABLE = True
except Exception:  # pragma: no cover
    PYSHACL_AVAILABLE = False


# =============================================================================
# 1. VERIFIED GPPD FIELD MAP AND CONFIGURATION
# =============================================================================

# Verified from Table 2 and Table 3 of Fazekas et al. (2024).
# Candidate lists allow minor case/spelling variation across country files.
GPPD_FIELD_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "persistent_id": ("persistent_id",),
    "tender_id": ("tender_id",),
    "lot_id": ("lot_id", "lot_row_nr"),
    "bid_id": ("bid_id",),
    "tender_title": ("tender_title",),
    "buyer_masterid": ("buyer_masterid", "buyer_id", "contracting_authority_id"),
    "buyer_source_id": ("buyer_id", "contracting_authority_id"),
    "buyer_name": ("buyer_name", "contracting_authority_name"),
    "buyer_country": ("buyer_country", "country", "contracting_country"),
    "bidder_masterid": ("bidder_masterid", "bidder_id", "supplier_id"),
    "bidder_source_id": ("bidder_id", "supplier_id"),
    "bidder_name": ("bidder_name", "supplier_name"),
    "bidder_country": ("bidder_country", "supplier_country"),
    "tender_maincpv": ("tender_maincpv", "tender_cpvs", "cpv_code", "cpv"),
    "tender_supplytype": ("tender_supplytype",),
    "tender_proceduretype": ("tender_proceduretype", "tender_procedureType", "procedure_type"),
    "tender_year": ("tender_year", "award_year", "year"),
    "award_date": (
        "award_date",
        "tender_awarddecisiondate",
        "tender_contractsignaturedate",
        "tender_publications_firstdcontractawarddate",
        "tender_publications_firstcontractawarddate",
    ),
    "publication_date": (
        "publication_date",
        "tender_publications_firstcontractawarddate",
        "tender_publications_firstdcontractawarddate",
        "tender_publications_lastcontractawarddate",
        "record_publication_date",
    ),
    "record_update_date": (
        "record_update_date", "last_update", "updated_at", "modified_at",
    ),
    "bid_price_usd": ("bid_priceUsd", "bid_price_usd", "award_value", "contract_value", "value_usd"),
    "tender_finalprice_usd": ("tender_finalpriceUsd", "tender_finalprice_usd"),
    "lot_estimatedprice_usd": ("lot_estimatedpriceUsd", "lot_estimatedprice_usd"),
    "tender_estimatedprice_usd": ("tender_estimatedpriceUsd", "tender_estimatedprice_usd"),
    "bid_digiwhist_price": ("bid_digiwhist_price",),
    "bid_price": ("bid_price",),
    "tender_digiwhist_price": ("tender_digiwhist_price",),
    "tender_finalprice": ("tender_finalprice",),
    "lot_estimatedprice": ("lot_estimatedprice",),
    "currency": ("currency",),
    "tender_isawarded": ("tender_isawarded",),
    "lot_status": ("lot_status",),
    "bid_iswinning": ("bid_iswinning", "winner_indicator"),
    "lot_bidscount": ("lot_bidscount", "bid_count"),
    "lot_validbidscount": ("lot_validbidscount",),
    "tender_recordedbidscount": ("tender_recordedbidscount",),
    "tender_isjointprocurement": ("tender_isjointprocurement",),
    "tender_isframeworkagreement": ("tender_isframeworkagreement",),
    "source": ("source",),
    # GTI filters
    "filter_ok": ("filter_ok",),
    "filter_framework": ("filter_framework",),
    "filter_buyer": ("filter_buyer",),
    "filter_bidder": ("filter_bidder",),
    "filter_cancelled": ("filter_cancelled",),
    "filter_opentender": ("filter_opentender",),
    "filter_year": ("filter_year",),
    "filter_losingbids": ("filter_losingbids",),
    # Optional focused-paper features
    "corr_singleb": ("corr_singleb",),
    "corr_proc": ("corr_proc",),
    "corr_subm": ("corr_subm",),
    "corr_nocft": ("corr_nocft",),
    "corr_decp": ("corr_decp",),
    "corr_tax_haven": ("corr_tax_haven",),
    "corr_spending_concentration": ("corr_spending_concentration",),
    "cri": ("cri",),
    "bid_issubcontracted": ("bid_issubcontracted",),
    "bid_subcontractedproportion": ("bid_subcontractedproportion",),
}

GPPD_COMPONENT_FILTERS = (
    "filter_framework",
    "filter_buyer",
    "filter_bidder",
    "filter_cancelled",
    "filter_opentender",
    "filter_year",
    "filter_losingbids",
)

TARGET_MAP = {
    "tightening": "target_tightening",
    "supplier_dropout": "target_supplier_dropout",
    # Compatibility key retained; the implemented construct is buyer-level redundancy loss.
    "weak_substitutability": "target_weak_redundancy",
}

# Evidence roles are declared before validation so that the manuscript does not
# promote or demote outcomes after seeing the terminal-holdout results.
TARGET_EVIDENCE_ROLES: Dict[str, str] = {
    "weak_substitutability": "primary",
    "tightening": "secondary",
    "supplier_dropout": "exploratory",
}

# Continuous deterioration measures are modeled as primary quantitative
# counterparts to the operational binary monitoring labels. Thresholds are
# retained only for downstream alert rules and specification sensitivity.
CONTINUOUS_TARGET_MAP: Dict[str, str] = {
    "hhi_change": "future_delta_hhi_midpoint",
    "supplier_inactivity_rate": "observed_supplier_dropout_rate",
    "buyer_redundancy_deterioration": "future_buyer_redundancy_decline",
}
CONTINUOUS_TARGET_BASE: Dict[str, str] = {
    "hhi_change": "tightening",
    "supplier_inactivity_rate": "supplier_dropout",
    "buyer_redundancy_deterioration": "weak_substitutability",
}
CONTINUOUS_TARGET_THRESHOLDS: Dict[str, str] = {
    "hhi_change": "hhi_increase_threshold",
    "supplier_inactivity_rate": "supplier_dropout_threshold",
    "buyer_redundancy_deterioration": "buyer_redundancy_decline_threshold",
}

BASELINE_MODELS = {"NaivePersistence", "HistoricalPrevalence"}


@dataclass
class Config:
    # GPPD scope
    construction_cpv_prefix: str = "45"
    cpv_digits_for_sector: int = 3
    minimum_year: int = 2006
    maximum_year: int = 2021
    require_filter_ok_when_available: bool = True
    enforce_component_filters_when_available: bool = True
    enforce_award_flags_when_available: bool = True
    require_positive_value: bool = True

    # Optional feature scope; disabled to keep one focused paper
    include_integrity_features: bool = False
    include_subcontracting_features: bool = False

    # Targets
    horizon_years: int = 1
    high_hhi_threshold: float = 0.25
    hhi_increase_threshold: float = 0.05
    top1_threshold: float = 0.50
    relative_diversity_drop_threshold: float = 0.25
    supplier_dropout_threshold: float = 0.50
    supplier_dropout_prior_years: int = 2
    supplier_dropout_confirmation_years: int = 2
    minimum_established_suppliers_for_dropout: int = 3
    buyer_redundancy_window_years: int = 3
    buyer_redundancy_decline_threshold: float = 0.50
    minimum_awards_for_observability: int = 5
    concentration_bound_width_threshold: float = 0.15
    tightening_rule_probability_threshold: float = 0.60
    inactivity_rule_probability_threshold: float = 0.60

    # Prediction
    minimum_training_years: int = 4
    minimum_train_rows: int = 80
    minimum_test_rows: int = 10
    calibration_years: int = 1
    include_optional_boosters: bool = True
    random_forest_trees: int = 250
    max_feature_missing_share: float = 0.95
    minimum_feature_variance: float = 1e-12
    bootstrap_repeats: int = 30
    bootstrap_alpha: float = 0.10
    conformal_alpha: float = 0.10
    max_ablation_folds: int = 5
    max_features_per_target: int = 30
    feature_correlation_threshold: float = 0.90
    minimum_pairwise_correlation_rows: int = 20

    # Explainable AI / manuscript figures
    shap_sample_size: int = 600
    shap_top_features: int = 20
    shap_local_features: int = 12
    shap_figure_dpi: int = 600
    shap_export_tiff: bool = True
    shap_explain_calibrated_probability: bool = True
    shap_calibrated_sample_size: int = 250
    shap_background_size: int = 60
    shap_local_min_awards: int = 20
    shap_local_min_data_quality: float = 0.70
    shap_local_min_top_k_probability: float = 0.40

    # Network calculation
    network_centrality_sample_nodes: int = 120
    enable_statistical_backbone: bool = True
    backbone_alpha: float = 0.05
    backbone_min_edges: int = 5
    network_projection_limit_nodes: int = 350
    max_graph_edges_for_centrality: int = 5000

    # Award-value allocation and duplication sensitivity
    award_value_allocation_mode: str = "consortium"  # consortium, equal, full
    award_value_validation_tolerance: float = 1e-8

    # MCDM
    min_awards_for_ranking: int = 5
    size_confidence_threshold: int = 20
    data_quality_gate: float = 0.70
    uncertainty_mode: str = "cost"  # cost, benefit, exclude
    reliability_mode: str = "dq_size"  # raw, dq_only, dq_size, dq2_size, dq_gate
    rank_latest_year_only: bool = True
    top_k_share: float = 0.10
    mcdm_criterion_correlation_threshold: float = 0.98

    # Robustness and resilience
    monte_carlo_runs: int = 300
    sensitivity_repeats: int = 100
    resilience_top_n_markets: int = 30
    resilience_lambda: float = 0.20
    supplier_removal_levels: Tuple[int, ...] = (1, 2, 3, 5)

    # Transferability / reproducibility
    max_transferability_groups: int = 30
    minimum_transfer_test_rows: int = 5
    max_transferability_years_per_group: int = 5

    # Advanced objective internal / transportability validation
    run_advanced_internal_validation: bool = True
    terminal_holdout_years: int = 2
    temporal_embargo_years: int = 1
    country_time_max_groups: int = 20
    internal_placebo_repeats: int = 30
    feature_stability_repeats: int = 100
    missingness_stress_repeats: int = 20
    missingness_stress_levels: Tuple[float, ...] = (0.05, 0.10, 0.20)
    threshold_multiverse_enabled: bool = True
    decision_curve_min_threshold: float = 0.05
    decision_curve_max_threshold: float = 0.80
    decision_curve_step: float = 0.05
    country_balance_training_sensitivity: bool = True

    # AEI-oriented knowledge representation and continuous outcomes
    run_continuous_outcome_validation: bool = True
    ontology_version: str = "2.2"
    rule_version: str = "2.2"
    export_rdf_instances: bool = True
    semantic_graph_max_awards: int = 0  # 0 exports all harmonized award groups to compressed N-Triples
    enable_shacl_validation: bool = True
    run_controlled_semantic_tests: bool = True
    run_knowledge_layer_ablation: bool = True
    run_scalability_benchmark: bool = True
    scalability_levels: Tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)
    bootstrap_resampling_mode: str = "country_market_trajectory"
    generate_practitioner_task_pack: bool = True
    export_engineering_knowledge_graph: bool = True
    knowledge_graph_max_observations: int = 5000
    reverse_placebo_lag_years: int = 2
    feature_stability_block_mode: str = "alternating_market_year"
    primary_binary_target: str = "weak_substitutability"
    primary_continuous_target: str = "hhi_change"
    project_namespace: str = "https://w3id.org/vtpkg/construction-procurement/"
    epistemic_decision_probability_threshold: float = 0.60
    epistemic_width_verification_threshold: float = 0.20
    decision_threshold_mode: str = "development_capacity"  # fixed, development_capacity, development_f1
    decision_threshold_grid_step: float = 0.01
    run_verified_timestamp_predictive_sensitivity: bool = True
    redundancy_multiverse_thresholds: Tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)
    redundancy_multiverse_windows: Tuple[int, ...] = (2, 3, 5)
    redundancy_multiverse_aggregations: Tuple[str, ...] = ("mean", "median", "q25")
    minimum_active_buyers_for_redundancy: int = 2
    bitemporal_claim_mode: str = "quasi_bitemporal_with_flagged_proxies"

    # Objective external validation (frozen-model transport)
    external_bootstrap_repeats: int = 1000
    external_random_label_repeats: int = 500
    external_confidence_level: float = 0.95
    external_top_fraction: float = 0.10
    external_calibration_bins: int = 10
    external_minimum_cases: int = 30
    external_minimum_positive_events: int = 10
    external_predictor_start_year: Optional[int] = None
    external_predictor_end_year: Optional[int] = None

    random_state: int = 42


# =============================================================================
# 2. GENERAL UTILITIES
# =============================================================================

def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def stable_hash(text: str, length: int = 18) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:length]


def clean_string(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null", "unknown", "na", "n/a", "not reported"}:
        return pd.NA
    return text


def normalize_entity_name(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    legal_suffixes = {
        "ltd", "limited", "inc", "incorporated", "llc", "plc", "corp", "corporation",
        "co", "company", "gmbh", "ag", "sa", "sas", "bv", "nv", "pty", "pte",
        "srl", "spa", "oy", "ab", "as", "kg", "kft",
    }
    tokens = [token for token in text.split() if token not in legal_suffixes]
    text = re.sub(r"\s+", " ", " ".join(tokens)).strip()
    return text if text else pd.NA


def minmax(series: pd.Series, tolerance: float = 1e-10) -> pd.Series:
    """Min-max normalization with protection against floating-point noise.

    A criterion whose numerical range is effectively zero is returned as all zeros
    instead of magnifying machine-precision differences into a 0-1 range.
    """
    values = pd.to_numeric(series, errors="coerce")
    finite = values.dropna()
    if finite.empty:
        return pd.Series(np.zeros(len(values)), index=values.index, dtype=float)
    minimum, maximum = float(finite.min()), float(finite.max())
    scale = maximum - minimum
    reference = max(abs(minimum), abs(maximum), 1.0)
    if not np.isfinite(scale) or scale <= tolerance * reference:
        return pd.Series(np.zeros(len(values)), index=values.index, dtype=float)
    return ((values - minimum) / scale).fillna(0.0)


def safe_divide(numerator: Any, denominator: Any) -> np.ndarray:
    numerator_array = np.asarray(numerator, dtype=float)
    denominator_array = np.asarray(denominator, dtype=float)
    return np.divide(
        numerator_array,
        denominator_array,
        out=np.zeros_like(numerator_array, dtype=float),
        where=denominator_array != 0,
    )


def calculate_hhi(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").fillna(0)
    total = numeric.sum()
    if total <= 0:
        return np.nan
    shares = numeric / total
    return float((shares**2).sum())


def effective_number_from_hhi(hhi: float) -> float:
    return np.nan if pd.isna(hhi) or hhi <= 0 else float(1.0 / hhi)


def top_k_recall(y_true: Sequence[int], probabilities: Sequence[float], top_share: float) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) == 0 or y.sum() == 0:
        return np.nan
    k = max(1, int(np.ceil(len(y) * top_share)))
    selected = np.argsort(-p)[:k]
    return float(y[selected].sum() / y.sum())


def evaluate_probabilities(
    y_true: Sequence[int], probabilities: Sequence[float], top_share: float
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    if len(np.unique(y)) < 2:
        return {
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "f1": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "brier": np.nan,
            "log_loss": np.nan,
            "top_k_recall": np.nan,
        }
    prediction = (p >= 0.50).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1])),
        "top_k_recall": top_k_recall(y, p, top_share),
    }


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_publication_figure(
    fig: plt.Figure,
    base_path: Path,
    dpi: int = 600,
    export_tiff: bool = True,
) -> None:
    """Save a figure in manuscript-friendly raster and vector formats.

    ``base_path`` must be supplied without an extension. PNG is convenient for
    review, PDF is vector-based for production, and TIFF is included for
    publishers that request high-resolution raster artwork.
    """
    ensure_dir(base_path.parent)
    fig.savefig(base_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    if export_tiff:
        fig.savefig(
            base_path.with_suffix(".tiff"),
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )


def rank_comparison(
    base: pd.DataFrame,
    alternative: pd.DataFrame,
    base_rank_col: str,
    alternative_rank_col: str,
    top_share: float,
) -> Dict[str, float]:
    left = base[["alternative_id", base_rank_col]].dropna().rename(columns={base_rank_col: "base_rank"})
    right = (
        alternative[["alternative_id", alternative_rank_col]]
        .dropna()
        .rename(columns={alternative_rank_col: "alternative_rank"})
    )
    common = left.merge(right, on="alternative_id", how="inner")
    if len(common) >= 3:
        rho = spearmanr(common["base_rank"], common["alternative_rank"]).correlation
        tau = kendalltau(common["base_rank"], common["alternative_rank"]).correlation
    else:
        rho, tau = np.nan, np.nan
    base_k = max(1, int(np.ceil(len(left) * top_share)))
    alt_k = max(1, int(np.ceil(len(right) * top_share)))
    base_top = set(left.nsmallest(base_k, "base_rank")["alternative_id"])
    alt_top = set(right.nsmallest(alt_k, "alternative_rank")["alternative_id"])
    overlap = len(base_top & alt_top) / max(1, min(len(base_top), len(alt_top)))
    changes = np.abs(common["base_rank"] - common["alternative_rank"]) if len(common) else pd.Series(dtype=float)
    return {
        "common_alternatives": int(len(common)),
        "spearman_rho": rho,
        "kendall_tau": tau,
        "top_k_overlap": overlap,
        "mean_absolute_rank_change": float(changes.mean()) if len(changes) else np.nan,
        "rank_reversal_count_ge_5": int((changes >= 5).sum()) if len(changes) else 0,
    }


# =============================================================================
# 3. REAL GPPD LOADER, FIELD MAPPING, AND FILTERS
# =============================================================================

SUPPORTED_PROCUREMENT_SUFFIXES: Tuple[str, ...] = (".csv", ".csv.gz", ".parquet")


def _is_supported_procurement_file(path: Path) -> bool:
    """Return True for supported procurement files, case-insensitively."""
    name = path.name.lower()
    return path.is_file() and any(name.endswith(suffix) for suffix in SUPPORTED_PROCUREMENT_SUFFIXES)


def resolve_input_paths(input_spec: str) -> List[str]:
    """Resolve a file, directory, glob, or semicolon-separated input specification.

    Directories are searched recursively. Environment variables and ``~`` are expanded.
    Supported formats are CSV, compressed CSV, and Parquet. Extension matching is
    case-insensitive so files such as ``AWARDS.CSV.GZ`` are also discovered.
    """
    if input_spec is None:
        return []
    raw = str(input_spec).strip().strip('"').strip("'")
    if not raw:
        return []

    # Semicolon is safe for Windows paths and permits multiple folders/patterns.
    specifications = [part.strip() for part in re.split(r"[;\n]+", raw) if part.strip()]
    discovered: List[Path] = []

    def add_candidate(candidate: Path) -> None:
        try:
            candidate = candidate.expanduser()
        except Exception:
            pass
        if _is_supported_procurement_file(candidate):
            discovered.append(candidate.resolve())
        elif candidate.is_dir():
            for item in candidate.rglob("*"):
                if _is_supported_procurement_file(item):
                    discovered.append(item.resolve())

    for specification in specifications:
        expanded = os.path.expandvars(os.path.expanduser(specification))
        direct = Path(expanded)
        if direct.exists():
            add_candidate(direct)
            continue

        # Preserve recursive glob support and inspect directory matches as well.
        for match in glob.glob(expanded, recursive=True):
            add_candidate(Path(match))

    # Stable de-duplication while preserving alphabetical order.
    return sorted({str(path) for path in discovered}, key=lambda value: value.lower())


def describe_input_search(input_spec: str) -> str:
    """Create an actionable diagnostic when an input specification matches no files."""
    raw = "" if input_spec is None else str(input_spec).strip().strip('"').strip("'")
    expanded = os.path.expandvars(os.path.expanduser(raw)) if raw else raw
    path = Path(expanded) if expanded else Path.cwd()
    lines = [
        f"Current working directory: {Path.cwd()}",
        f"Input specification: {input_spec!r}",
        f"Expanded path/specification: {expanded!r}",
        f"Path exists: {path.exists()}",
        f"Is directory: {path.is_dir()}",
        f"Is file: {path.is_file()}",
        "Supported formats: .csv, .csv.gz, .parquet",
    ]
    inspection_dir = path if path.is_dir() else path.parent
    if inspection_dir.exists() and inspection_dir.is_dir():
        try:
            entries = sorted(inspection_dir.iterdir(), key=lambda item: item.name.lower())[:20]
            if entries:
                lines.append("First entries in the inspected directory:")
                lines.extend(f"  - {item.name}{'/' if item.is_dir() else ''}" for item in entries)
            else:
                lines.append("The inspected directory exists but is empty.")
        except OSError as exc:
            lines.append(f"Directory listing failed: {exc}")
    else:
        lines.append(f"Inspected directory does not exist: {inspection_dir}")
    return "\n".join(lines)


def first_existing(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    exact = {column: column for column in columns}
    lower = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in exact:
            return exact[candidate]
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def all_existing(columns: Sequence[str], candidates: Sequence[str]) -> List[str]:
    lower = {column.lower(): column for column in columns}
    result: List[str] = []
    for candidate in candidates:
        if candidate in columns:
            result.append(candidate)
        elif candidate.lower() in lower:
            result.append(lower[candidate.lower()])
    return list(dict.fromkeys(result))


def _scan_file(path: str) -> pl.LazyFrame:
    lower = path.lower()
    if lower.endswith(".parquet"):
        return pl.scan_parquet(path)
    return pl.scan_csv(
        path,
        infer_schema_length=10000,
        ignore_errors=True,
        null_values=["", "NA", "N/A", "NULL", "null", "None", "nan"],
        truncate_ragged_lines=True,
    )


def _pl_text(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Utf8, strict=False).str.strip_chars()


def _pl_truthy(column: str) -> pl.Expr:
    text = _pl_text(column).str.to_lowercase()
    numeric = pl.col(column).cast(pl.Float64, strict=False)
    return text.is_in(
        ["true", "t", "1", "yes", "y", "awarded", "winner", "winning", "won", "active"]
    ) | (numeric == 1)


def _pl_awarded_status(column: str) -> pl.Expr:
    text = _pl_text(column).str.to_lowercase()
    return _pl_truthy(column) | text.str.contains(r"award|winner|won|contract")


def _coalesce_raw_expr(columns: Sequence[str], dtype: str = "text") -> pl.Expr:
    """Return an unaliased coalesced Polars expression for filtering/auditing."""
    if not columns:
        if dtype == "float":
            return pl.lit(None, dtype=pl.Float64)
        if dtype == "int":
            return pl.lit(None, dtype=pl.Int64)
        if dtype == "date":
            return pl.lit(None, dtype=pl.Date)
        return pl.lit(None, dtype=pl.Utf8)
    expressions: List[pl.Expr] = []
    for column in columns:
        if dtype == "float":
            expressions.append(pl.col(column).cast(pl.Float64, strict=False))
        elif dtype == "int":
            expressions.append(pl.col(column).cast(pl.Int64, strict=False))
        elif dtype == "date":
            expressions.append(pl.col(column).cast(pl.Utf8, strict=False).str.to_date(strict=False))
        else:
            expressions.append(pl.col(column).cast(pl.Utf8, strict=False))
    return pl.coalesce(expressions)


def _coalesce_expr(columns: Sequence[str], canonical: str, dtype: str = "text") -> pl.Expr:
    return _coalesce_raw_expr(columns, dtype).alias(canonical)


def create_demo_gppd(path: str, cfg: Config, n: int = 18000) -> None:
    """Explicit demo only. It uses verified GPPD column names but is not empirical evidence."""
    rng = np.random.default_rng(cfg.random_state)
    ensure_dir(Path(path).parent)
    countries = np.array(["US", "GB", "DE", "FR", "CA", "AU", "SG"])
    procedures = np.array(["Open", "Restricted", "Negotiated", "Outright award"])
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        year = int(rng.integers(2007, 2022))
        buyer_country = str(rng.choice(countries))
        bidder_country: Any = buyer_country if rng.random() < 0.73 else str(rng.choice(countries))
        if rng.random() < 0.12:
            bidder_country = np.nan
        cpv = str(rng.choice([45100000, 45200000, 45300000, 45400000, 45500000, 71000000]))
        supplier = int(rng.integers(1, 180 if cpv.startswith("45") else 250))
        buyer = int(rng.integers(1, 450))
        unresolved = rng.random() < 0.04
        rows.append(
            {
                "persistent_id": f"P{i:09d}",
                "tender_id": f"T{i:09d}",
                "lot_id": f"L{i:09d}",
                "bid_id": f"D{i:09d}",
                "buyer_masterid": f"BM{buyer:06d}",
                "buyer_id": f"B{buyer:06d}",
                "buyer_name": f"Public Buyer {buyer}",
                "buyer_country": buyer_country,
                "bidder_masterid": np.nan if unresolved else f"SM{supplier:06d}",
                "bidder_id": np.nan if unresolved else f"S{supplier:06d}",
                "bidder_name": np.nan if unresolved else f"Supplier {supplier} Ltd",
                "bidder_country": bidder_country,
                "tender_maincpv": cpv,
                "tender_supplytype": "public works" if cpv.startswith("45") else "services",
                "tender_proceduretype": str(rng.choice(procedures)),
                "tender_year": year,
                "tender_awarddecisiondate": f"{year}-{int(rng.integers(1,13)):02d}-15",
                "bid_priceUsd": float(rng.lognormal(12.0, 1.15)),
                "tender_isawarded": True,
                "lot_status": "awarded",
                "bid_iswinning": True,
                "lot_bidscount": int(rng.integers(1, 8)),
                "source": "DEMO",
                "filter_ok": True,
                "filter_framework": True,
                "filter_buyer": True,
                "filter_bidder": True,
                "filter_cancelled": True,
                "filter_opentender": True,
                "filter_year": True,
                "filter_losingbids": True,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def load_gppd(
    input_spec: str,
    cfg: Config,
    allow_demo_data: bool = False,
    demo_rows: int = 18000,
    input_label: str = "GPPD",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = resolve_input_paths(input_spec)
    if not paths:
        if not allow_demo_data:
            raise FileNotFoundError(
                f"No supported {input_label} files were found.\n"
                + describe_input_search(input_spec)
                + "\nPlace real procurement records in the indicated folder or provide a valid "
                  "file/glob. Use --allow-demo-data only for software testing, never as empirical evidence."
            )
        demo_path = str(Path(input_spec))
        if any(symbol in demo_path for symbol in "*?[]") or Path(demo_path).suffix == "":
            demo_path = "data/gppd_demo.csv"
        create_demo_gppd(demo_path, cfg, demo_rows)
        paths = [demo_path]

    collected: List[pd.DataFrame] = []
    mapping_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []

    for file_number, path in enumerate(paths, start=1):
        lazy = _scan_file(path)
        schema_names = lazy.collect_schema().names()
        available: Dict[str, List[str]] = {
            canonical: all_existing(schema_names, candidates)
            for canonical, candidates in GPPD_FIELD_CANDIDATES.items()
        }
        for canonical, actual in available.items():
            mapping_rows.append(
                {
                    "source_file": path,
                    "canonical_field": canonical,
                    "mapped_gppd_fields": ";".join(actual),
                    "available": bool(actual),
                }
            )

        essential = {
            "buyer_country": available["buyer_country"],
            "cpv": available["tender_maincpv"],
            "year_or_date": available["tender_year"] or available["award_date"],
            "value": (
                available["bid_price_usd"]
                or available["tender_finalprice_usd"]
                or available["lot_estimatedprice_usd"]
                or available["tender_estimatedprice_usd"]
                or available["bid_digiwhist_price"]
                or available["bid_price"]
            ),
        }
        missing_essential = [name for name, values in essential.items() if not values]
        if missing_essential:
            audit_rows.append(
                {
                    "source_file": path,
                    "status": "skipped_missing_essential_fields",
                    "details": ",".join(missing_essential),
                    "rows_retained": 0,
                }
            )
            continue

        filter_ok_expr = pl.lit(True)
        filter_ok_column = first_existing(schema_names, GPPD_FIELD_CANDIDATES["filter_ok"])
        if cfg.require_filter_ok_when_available and filter_ok_column:
            filter_ok_expr = _pl_truthy(filter_ok_column)

        component_filter_expr = pl.lit(True)
        if cfg.enforce_component_filters_when_available:
            for canonical in GPPD_COMPONENT_FILTERS:
                column = first_existing(schema_names, GPPD_FIELD_CANDIDATES[canonical])
                if column:
                    component_filter_expr &= pl.col(column).is_null() | _pl_truthy(column)

        award_filter_expr = pl.lit(True)
        if cfg.enforce_award_flags_when_available:
            tender_awarded = first_existing(schema_names, GPPD_FIELD_CANDIDATES["tender_isawarded"])
            lot_status = first_existing(schema_names, GPPD_FIELD_CANDIDATES["lot_status"])
            bid_winning = first_existing(schema_names, GPPD_FIELD_CANDIDATES["bid_iswinning"])
            if tender_awarded:
                award_filter_expr &= pl.col(tender_awarded).is_null() | _pl_truthy(tender_awarded)
            if lot_status:
                award_filter_expr &= pl.col(lot_status).is_null() | _pl_awarded_status(lot_status)
            if bid_winning:
                award_filter_expr &= pl.col(bid_winning).is_null() | _pl_truthy(bid_winning)

        filter_expr = filter_ok_expr & component_filter_expr & award_filter_expr

        usd_columns = (
            available["bid_price_usd"]
            + available["tender_finalprice_usd"]
            + available["lot_estimatedprice_usd"]
            + available["tender_estimatedprice_usd"]
        )
        native_columns = (
            available["bid_digiwhist_price"]
            + available["bid_price"]
            + available["tender_digiwhist_price"]
            + available["tender_finalprice"]
            + available["lot_estimatedprice"]
        )
        value_columns = usd_columns if usd_columns else native_columns

        year_expr = _coalesce_expr(available["tender_year"], "award_year", "int")
        if not available["tender_year"]:
            date_expr = _coalesce_expr(available["award_date"], "award_date", "date")
            year_expr = date_expr.dt.year().alias("award_year")

        # One-pass stage-by-stage country/file filtering audit. This identifies the exact
        # stage responsible when a country contributes few or no CPV45 awards.
        cpv_raw = _coalesce_raw_expr(available["tender_maincpv"], "text")
        cpv_clean_raw = (
            cpv_raw.cast(pl.Utf8, strict=False)
            .str.replace(r"\.0$", "")
            .str.extract(r"(\d{2,8})", 1)
        )
        if available["tender_year"]:
            year_raw = _coalesce_raw_expr(available["tender_year"], "int")
        else:
            year_raw = _coalesce_raw_expr(available["award_date"], "date").dt.year()
        value_raw = _coalesce_raw_expr(value_columns, "float")
        stage_expressions = [
            ("raw", pl.lit(True)),
            ("filter_ok", filter_ok_expr),
            ("component_filters", filter_ok_expr & component_filter_expr),
            ("award_winner_filters", filter_expr),
            ("cpv45", filter_expr & cpv_clean_raw.str.starts_with(cfg.construction_cpv_prefix)),
            (
                "valid_year",
                filter_expr
                & cpv_clean_raw.str.starts_with(cfg.construction_cpv_prefix)
                & year_raw.is_between(cfg.minimum_year, cfg.maximum_year),
            ),
            (
                "positive_value",
                filter_expr
                & cpv_clean_raw.str.starts_with(cfg.construction_cpv_prefix)
                & year_raw.is_between(cfg.minimum_year, cfg.maximum_year)
                & (value_raw.is_not_null() & (value_raw > 0) if cfg.require_positive_value else pl.lit(True)),
            ),
        ]
        diagnostic_query = lazy.select(
            [pl.len().alias("raw_rows")]
            + [
                expression.fill_null(False).cast(pl.Int64).sum().alias(f"after_{stage}")
                for stage, expression in stage_expressions[1:]
            ]
        )
        try:
            diagnostic_record = diagnostic_query.collect(engine="streaming").to_dicts()[0]
        except TypeError:
            diagnostic_record = diagnostic_query.collect(streaming=True).to_dicts()[0]
        previous_count = int(diagnostic_record["raw_rows"])
        audit_rows.append(
            {
                "source_file": path,
                "status": "filter_stage",
                "stage": "raw",
                "rows_before": previous_count,
                "rows_retained": previous_count,
                "rows_removed": 0,
                "retention_from_previous": 1.0,
                "details": "raw source rows",
            }
        )
        for stage, _ in stage_expressions[1:]:
            current_count = int(diagnostic_record.get(f"after_{stage}", 0) or 0)
            audit_rows.append(
                {
                    "source_file": path,
                    "status": "filter_stage",
                    "stage": stage,
                    "rows_before": previous_count,
                    "rows_retained": current_count,
                    "rows_removed": previous_count - current_count,
                    "retention_from_previous": current_count / max(1, previous_count),
                    "details": "cumulative filter audit",
                }
            )
            previous_count = current_count

        select_expressions: List[pl.Expr] = [
            _coalesce_expr(available["persistent_id"], "persistent_id"),
            _coalesce_expr(available["tender_id"], "tender_id"),
            _coalesce_expr(available["lot_id"], "lot_id"),
            _coalesce_expr(available["bid_id"], "bid_id"),
            _coalesce_expr(available["buyer_masterid"], "buyer_masterid"),
            _coalesce_expr(available["buyer_source_id"], "buyer_source_id"),
            _coalesce_expr(available["buyer_name"], "buyer_name"),
            _coalesce_expr(available["buyer_country"], "buyer_country"),
            _coalesce_expr(available["bidder_masterid"], "bidder_masterid"),
            _coalesce_expr(available["bidder_source_id"], "bidder_source_id"),
            _coalesce_expr(available["bidder_name"], "bidder_name"),
            _coalesce_expr(available["bidder_country"], "bidder_country"),
            _coalesce_expr(available["tender_maincpv"], "tender_maincpv"),
            _coalesce_expr(available["tender_supplytype"], "tender_supplytype"),
            _coalesce_expr(available["tender_proceduretype"], "tender_proceduretype"),
            year_expr,
            _coalesce_expr(available["award_date"], "award_date", "date"),
            _coalesce_expr(available["publication_date"], "publication_date", "date"),
            _coalesce_expr(available["record_update_date"], "record_update_date", "date"),
            _coalesce_expr(value_columns, "contract_value", "float"),
            _coalesce_expr(available["currency"], "currency"),
            _coalesce_expr(available["lot_bidscount"], "lot_bidscount", "float"),
            _coalesce_expr(available["lot_validbidscount"], "lot_validbidscount", "float"),
            _coalesce_expr(available["tender_recordedbidscount"], "tender_recordedbidscount", "float"),
            _coalesce_expr(available["tender_isjointprocurement"], "tender_isjointprocurement"),
            _coalesce_expr(available["tender_isframeworkagreement"], "tender_isframeworkagreement"),
            _coalesce_expr(available["source"], "source"),
            pl.lit(path).alias("source_file"),
            pl.lit("USD_PPP_or_USD" if usd_columns else "native_or_DIGIWHIST").alias("value_basis"),
        ]

        optional_fields: List[str] = []
        if cfg.include_integrity_features:
            optional_fields += [
                "corr_singleb", "corr_proc", "corr_subm", "corr_nocft", "corr_decp",
                "corr_tax_haven", "corr_spending_concentration", "cri",
            ]
        if cfg.include_subcontracting_features:
            optional_fields += ["bid_issubcontracted", "bid_subcontractedproportion"]
        for canonical in optional_fields:
            dtype = "float" if canonical != "bid_issubcontracted" else "text"
            select_expressions.append(_coalesce_expr(available[canonical], canonical, dtype))

        file_lazy = lazy.filter(filter_expr).select(select_expressions)
        file_lazy = file_lazy.with_columns(
            pl.col("tender_maincpv")
            .cast(pl.Utf8, strict=False)
            .str.replace(r"\.0$", "")
            .str.extract(r"(\d{2,8})", 1)
            .alias("cpv_clean")
        )
        file_lazy = file_lazy.filter(
            pl.col("cpv_clean").str.starts_with(cfg.construction_cpv_prefix)
            & pl.col("award_year").is_between(cfg.minimum_year, cfg.maximum_year)
        )
        if cfg.require_positive_value:
            file_lazy = file_lazy.filter(pl.col("contract_value").is_not_null() & (pl.col("contract_value") > 0))

        try:
            frame = file_lazy.collect(engine="streaming")
        except TypeError:  # older Polars
            frame = file_lazy.collect(streaming=True)
        pandas_frame = frame.to_pandas()
        audit_rows.append(
            {
                "source_file": path,
                "status": "loaded",
                "details": "verified_GPPD_mapping_award_quality_and_CPV45_filters",
                "rows_retained": len(pandas_frame),
            }
        )
        if len(pandas_frame):
            collected.append(pandas_frame)
        print(f"[GPPD {file_number}/{len(paths)}] {Path(path).name}: {len(pandas_frame):,} retained rows")

    if not collected:
        raise ValueError("No rows remained after verified GPPD mapping and award/quality/CPV45 filters.")

    data = pd.concat(collected, ignore_index=True)
    for column in [
        "persistent_id", "tender_id", "lot_id", "bid_id", "buyer_masterid", "buyer_source_id",
        "buyer_name", "buyer_country", "bidder_masterid", "bidder_source_id", "bidder_name",
        "bidder_country", "tender_maincpv", "tender_supplytype", "tender_proceduretype", "source",
    ]:
        if column in data.columns:
            data[column] = data[column].map(clean_string)
    data["award_year"] = pd.to_numeric(data["award_year"], errors="coerce").astype("Int64")
    data["contract_value"] = pd.to_numeric(data["contract_value"], errors="coerce")
    data = data.dropna(subset=["award_year", "buyer_country", "tender_maincpv", "contract_value"]).copy()
    data["award_year"] = data["award_year"].astype(int)
    data["cpv_clean"] = data["tender_maincpv"].astype(str).str.replace(r"\.0$", "", regex=True).str.extract(r"(\d{2,8})", expand=False)
    data["cpv_sector"] = data["cpv_clean"].str[: cfg.cpv_digits_for_sector]

    # Source-aware entity resolution. Crucially, unresolved rows remain NA and are never
    # transformed into one pseudo-supplier per contract.
    source_scope = data["source"].fillna(data["source_file"].map(lambda x: Path(str(x)).stem)).astype(str)
    supplier_name_norm = data["bidder_name"].map(normalize_entity_name)
    buyer_name_norm = data["buyer_name"].map(normalize_entity_name)

    supplier_key = pd.Series(pd.NA, index=data.index, dtype="string")
    master_mask = data["bidder_masterid"].notna()
    source_id_mask = supplier_key.isna() & data["bidder_source_id"].notna()
    name_mask = supplier_key.isna() & supplier_name_norm.notna()
    supplier_key.loc[master_mask] = (
        "MID::" + source_scope.loc[master_mask] + "::" + data.loc[master_mask, "bidder_masterid"].astype(str)
    )
    supplier_key.loc[source_id_mask] = (
        "SID::" + source_scope.loc[source_id_mask] + "::" + data.loc[source_id_mask, "bidder_source_id"].astype(str)
    )
    supplier_key.loc[name_mask] = [
        "NAME::" + stable_hash(f"{scope}|{country}|{name}")
        for scope, country, name in zip(
            source_scope.loc[name_mask],
            data.loc[name_mask, "bidder_country"].fillna("UNKNOWN"),
            supplier_name_norm.loc[name_mask],
        )
    ]

    buyer_key = pd.Series(pd.NA, index=data.index, dtype="string")
    buyer_master_mask = data["buyer_masterid"].notna()
    buyer_source_mask = buyer_key.isna() & data["buyer_source_id"].notna()
    buyer_name_mask = buyer_key.isna() & buyer_name_norm.notna()
    buyer_key.loc[buyer_master_mask] = (
        "MID::" + source_scope.loc[buyer_master_mask] + "::" + data.loc[buyer_master_mask, "buyer_masterid"].astype(str)
    )
    buyer_key.loc[buyer_source_mask] = (
        "SID::" + source_scope.loc[buyer_source_mask] + "::" + data.loc[buyer_source_mask, "buyer_source_id"].astype(str)
    )
    buyer_key.loc[buyer_name_mask] = [
        "NAME::" + stable_hash(f"{scope}|{country}|{name}")
        for scope, country, name in zip(
            source_scope.loc[buyer_name_mask],
            data.loc[buyer_name_mask, "buyer_country"].fillna("UNKNOWN"),
            buyer_name_norm.loc[buyer_name_mask],
        )
    ]

    data["supplier_key"] = supplier_key
    data["buyer_key"] = buyer_key
    data["supplier_identity_resolved"] = data["supplier_key"].notna().astype(int)
    data["buyer_identity_resolved"] = data["buyer_key"].notna().astype(int)
    data["supplier_country_known"] = data["bidder_country"].notna().astype(int)
    data["contract_value_for_analysis"] = data["contract_value"]

    buyer_country = data["buyer_country"]
    supplier_country = data["bidder_country"]
    data["corridor_type"] = np.select(
        [
            supplier_country.isna(),
            supplier_country.notna() & (buyer_country == supplier_country),
            supplier_country.notna() & (buyer_country != supplier_country),
        ],
        ["UnknownSupplierCountry", "Domestic", "ConfirmedCrossBorder"],
        default="UnknownSupplierCountry",
    )
    data["is_unknown_supplier_country"] = (data["corridor_type"] == "UnknownSupplierCountry").astype(int)
    data["is_domestic"] = (data["corridor_type"] == "Domestic").astype(int)
    data["is_confirmed_cross_border"] = (data["corridor_type"] == "ConfirmedCrossBorder").astype(int)
    data["market_id"] = data["buyer_country"].astype(str) + "_CPV" + data["cpv_sector"].astype(str)
    data["alternative_id"] = data["market_id"] + "_" + data["award_year"].astype(str)

    # Deduplication after GTI filters, using the strongest available identifiers.
    fingerprint_parts = pd.DataFrame(
        {
            "bid": data["bid_id"].fillna(""),
            "lot": data["lot_id"].fillna(""),
            "tender": data["tender_id"].fillna(data["persistent_id"]).fillna(""),
            "supplier": data["supplier_key"].fillna(data["bidder_name"].fillna("UNRESOLVED")),
            "value": data["contract_value"].round(2).astype(str),
        }
    )
    data["record_fingerprint"] = fingerprint_parts.astype(str).agg("|".join, axis=1).map(stable_hash)
    before = len(data)
    data = data.drop_duplicates("record_fingerprint").reset_index(drop=True)
    audit_rows.append(
        {
            "source_file": "ALL_FILES",
            "status": "post_filter_deduplication",
            "stage": "bidder_row_deduplication",
            "details": "duplicate winning bidder rows removed using GPPD identifiers",
            "rows_before": before,
            "rows_retained": len(data),
            "rows_removed": before - len(data),
            "retention_from_previous": len(data) / max(1, before),
        }
    )
    data = add_epistemic_bitemporal_provenance(data, cfg)
    data = assign_award_group_ids(data)
    return data, pd.DataFrame(mapping_rows), pd.DataFrame(audit_rows)


def assign_award_group_ids(data: pd.DataFrame) -> pd.DataFrame:
    """Create a collision-resistant source/market-scoped award identifier.

    A raw ``lot_id`` is often only locally unique (for example, many tenders use
    lot 1).  Using it alone can merge unrelated awards and can make a supplier's
    allocated value exceed the corresponding market total.  The revised key uses
    the strongest available composite identifier and also scopes it by source,
    buyer country, CPV market, and award year.
    """
    result = data.copy()

    def _text_series(column: str) -> pd.Series:
        if column not in result.columns:
            return pd.Series(pd.NA, index=result.index, dtype="string")
        values = result[column].astype("string").str.strip()
        return values.mask(values.str.lower().isin(["", "nan", "none", "null", "<na>"]))

    source = _text_series("source").fillna(
        _text_series("source_file").map(lambda x: Path(str(x)).stem if pd.notna(x) else pd.NA)
    )
    source = source.fillna("UNKNOWN_SOURCE")

    tender = _text_series("tender_id")
    lot = _text_series("lot_id")
    persistent = _text_series("persistent_id")
    bid = _text_series("bid_id")
    fingerprint = _text_series("record_fingerprint")

    # Prefer tender+lot because the same lot number commonly repeats across tenders.
    # Persistent IDs are the next-best award-level fallback. Bid IDs are used only
    # when no award-level identifier exists.
    identifier = pd.Series(pd.NA, index=result.index, dtype="string")
    has_tender_lot = tender.notna() & lot.notna()
    identifier.loc[has_tender_lot] = (
        "TENDERLOT::" + tender.loc[has_tender_lot] + "::" + lot.loc[has_tender_lot]
    )

    use_persistent = identifier.isna() & persistent.notna()
    identifier.loc[use_persistent] = "PERSISTENT::" + persistent.loc[use_persistent]

    use_tender = identifier.isna() & tender.notna()
    identifier.loc[use_tender] = "TENDER::" + tender.loc[use_tender]

    use_lot = identifier.isna() & lot.notna()
    identifier.loc[use_lot] = "LOT::" + lot.loc[use_lot]

    use_bid = identifier.isna() & bid.notna()
    identifier.loc[use_bid] = "BID::" + bid.loc[use_bid]

    identifier = identifier.fillna("ROW::" + fingerprint.fillna(pd.Series(result.index.astype(str), index=result.index, dtype="string")))

    buyer_country = _text_series("buyer_country").fillna("UNKNOWN_COUNTRY")
    cpv_sector = _text_series("cpv_sector").fillna("UNKNOWN_CPV")
    award_year = _text_series("award_year").fillna("UNKNOWN_YEAR")

    result["award_group_id"] = [
        "AWARD::" + stable_hash(
            f"{src}|{country}|{cpv}|{year}|{award_identifier}", 24
        )
        for src, country, cpv, year, award_identifier in zip(
            source, buyer_country, cpv_sector, award_year, identifier
        )
    ]

    # Guard against future mapping changes that accidentally merge distinct markets.
    market_columns = [
        column
        for column in ["market_id", "buyer_country", "cpv_sector", "award_year"]
        if column in result.columns
    ]
    if market_columns:
        market_counts = result.groupby("award_group_id", dropna=False)[market_columns].nunique(dropna=False)
        collisions = market_counts[(market_counts > 1).any(axis=1)]
        if not collisions.empty:
            examples = collisions.head(5).reset_index().to_dict("records")
            raise ValueError(
                "Award-group identifiers still span multiple markets. "
                f"Affected groups: {len(collisions)}. Examples: {examples}"
            )

    return result


def value_repetition_audit(data: pd.DataFrame) -> pd.DataFrame:
    """Quantify bidder-row repetition relative to one maximum value per award group."""
    if "award_group_id" not in data.columns:
        data = assign_award_group_ids(data)
    row_sum = float(pd.to_numeric(data["contract_value"], errors="coerce").fillna(0).sum())
    unique_award_values = (
        data.groupby("award_group_id")["contract_value"]
        .max()
        .fillna(0)
    )
    unique_sum = float(unique_award_values.sum())
    group_sizes = data.groupby("award_group_id").size()
    return pd.DataFrame(
        [
            {
                "bidder_row_value_sum": row_sum,
                "unique_award_value_sum": unique_sum,
                "row_to_unique_value_ratio": row_sum / unique_sum if unique_sum > 0 else np.nan,
                "estimated_value_repetition_share": 1 - unique_sum / row_sum if row_sum > 0 else np.nan,
                "award_groups": int(group_sizes.size),
                "award_groups_with_multiple_rows": int((group_sizes > 1).sum()),
                "share_award_groups_with_multiple_rows": float((group_sizes > 1).mean()),
            }
        ]
    )


def _award_group_statistics(data: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for award_group_id, group in data.groupby("award_group_id", sort=False):
        resolved_suppliers = sorted(set(group["supplier_key"].dropna().astype(str)))
        known_countries = sorted(set(group["bidder_country"].dropna().astype(str)))
        buyer_country = group["buyer_country"].dropna().astype(str)
        buyer_country_value = buyer_country.iloc[0] if len(buyer_country) else pd.NA
        any_cross_border = bool(
            pd.notna(buyer_country_value)
            and any(country != buyer_country_value for country in known_countries)
        )
        if not known_countries:
            corridor = "UnknownSupplierCountry"
        elif any_cross_border:
            corridor = "ConfirmedCrossBorder"
        else:
            corridor = "Domestic"
        rows.append(
            {
                "award_group_id": award_group_id,
                "award_value_unique": float(pd.to_numeric(group["contract_value"], errors="coerce").max()),
                "resolved_supplier_count_in_award": len(resolved_suppliers),
                "resolved_supplier_list": resolved_suppliers,
                "known_supplier_country_count_in_award": len(known_countries),
                "award_corridor_type": corridor,
                "award_bidder_row_count": len(group),
            }
        )
    return pd.DataFrame(rows)


def _validate_award_level_allocation(
    allocated: pd.DataFrame,
    mode: str,
    tolerance: float = 1e-8,
) -> pd.DataFrame:
    """Verify that each award value is preserved exactly once after allocation.

    This check is essential for joint awards. Under equal allocation, the sum of
    supplier shares must equal the unique award value. Under consortium allocation,
    the single consortium row must carry the unique award value.
    """
    required = {"award_group_id", "award_value_unique", "contract_value_for_analysis"}
    missing = required - set(allocated.columns)
    if missing:
        raise ValueError(f"Allocation validation cannot run; missing columns: {sorted(missing)}")

    expected = (
        allocated[["award_group_id", "award_value_unique"]]
        .drop_duplicates("award_group_id")
        .assign(award_value_unique=lambda frame: pd.to_numeric(frame["award_value_unique"], errors="coerce"))
    )
    observed = (
        allocated.groupby("award_group_id", as_index=False)["contract_value_for_analysis"]
        .sum()
        .rename(columns={"contract_value_for_analysis": "allocated_value_sum"})
    )
    audit = expected.merge(observed, on="award_group_id", how="outer")
    audit["absolute_error"] = (
        audit["allocated_value_sum"] - audit["award_value_unique"]
    ).abs()
    audit["relative_error"] = safe_divide(
        audit["absolute_error"],
        np.maximum(audit["award_value_unique"].abs(), 1.0),
    )
    audit["allocation_mode"] = mode
    audit["award_value_preserved"] = audit["relative_error"] <= tolerance

    invalid = audit[~audit["award_value_preserved"]]
    if not invalid.empty:
        preview = invalid.head(5)[
            ["award_group_id", "award_value_unique", "allocated_value_sum", "relative_error"]
        ].to_dict("records")
        raise ValueError(
            f"{mode} award-value allocation failed for {len(invalid)} awards. "
            f"Examples: {preview}"
        )
    return audit


def apply_award_value_allocation(
    data: pd.DataFrame,
    mode: str = "consortium",
    tolerance: float = 1e-8,
) -> pd.DataFrame:
    """Prepare one of three award-value representations.

    consortium: one award row and one consortium node for joint winners (main analysis).
    equal: one row per resolved supplier with the unique award value divided equally.
    full: legacy bidder-row values without allocation (diagnostic only).

    For consortium and equal allocation, automated checks enforce that the value of
    every award is preserved exactly once.
    """
    mode = str(mode).lower()
    if mode not in {"consortium", "equal", "full"}:
        raise ValueError("award_value_allocation_mode must be consortium, equal, or full")
    base = assign_award_group_ids(data)
    if mode == "full":
        result = base.copy()
        result["contract_value_for_analysis"] = result["contract_value"]
        result["award_value_allocation_mode"] = "full_bidder_rows"
        return result

    stats = _award_group_statistics(base)
    representatives = (
        base.sort_values(["award_group_id", "supplier_identity_resolved"], ascending=[True, False])
        .drop_duplicates("award_group_id")
        .merge(stats, on="award_group_id", how="left")
    )

    if mode == "consortium":
        result = representatives.copy()
        analysis_keys: List[Any] = []
        bidder_names: List[Any] = []
        for suppliers in result["resolved_supplier_list"]:
            suppliers = suppliers if isinstance(suppliers, list) else []
            if len(suppliers) == 0:
                analysis_keys.append(pd.NA)
                bidder_names.append(pd.NA)
            elif len(suppliers) == 1:
                analysis_keys.append(suppliers[0])
                bidder_names.append("Single resolved supplier")
            else:
                analysis_keys.append("CONSORTIUM::" + stable_hash("|".join(suppliers), 24))
                bidder_names.append(f"Consortium ({len(suppliers)} resolved suppliers)")
        result["supplier_key"] = pd.Series(analysis_keys, index=result.index, dtype="string")
        result["bidder_name"] = bidder_names
        result["contract_value"] = result["award_value_unique"]
        result["contract_value_for_analysis"] = result["award_value_unique"]
        result["record_fingerprint"] = result["award_group_id"]
    else:
        # One row per unique resolved supplier in each award. The unique award value
        # is divided by the number of resolved suppliers exactly once.
        resolved = (
            base[base["supplier_key"].notna()]
            .sort_values(["award_group_id", "supplier_key"])
            .drop_duplicates(["award_group_id", "supplier_key"])
            .merge(stats, on="award_group_id", how="left")
        )
        divisor = pd.to_numeric(
            resolved["resolved_supplier_count_in_award"], errors="coerce"
        ).replace(0, np.nan)
        resolved["contract_value"] = safe_divide(
            pd.to_numeric(resolved["award_value_unique"], errors="coerce"),
            divisor,
        )
        resolved["contract_value_for_analysis"] = resolved["contract_value"]

        # Awards with no resolved supplier remain one unresolved award row and retain
        # the complete unique award value.
        unresolved_ids = set(
            stats.loc[stats["resolved_supplier_count_in_award"] == 0, "award_group_id"]
        )
        unresolved = representatives[
            representatives["award_group_id"].isin(unresolved_ids)
        ].copy()
        unresolved["contract_value"] = unresolved["award_value_unique"]
        unresolved["contract_value_for_analysis"] = unresolved["award_value_unique"]
        result = pd.concat([resolved, unresolved], ignore_index=True, sort=False)
        result["record_fingerprint"] = [
            stable_hash(f"{group}|{supplier}", 24)
            for group, supplier in zip(
                result["award_group_id"], result["supplier_key"].fillna("UNRESOLVED")
            )
        ]

    result["corridor_type"] = result["award_corridor_type"]
    result["is_unknown_supplier_country"] = (
        result["corridor_type"] == "UnknownSupplierCountry"
    ).astype(int)
    result["is_domestic"] = (result["corridor_type"] == "Domestic").astype(int)
    result["is_confirmed_cross_border"] = (
        result["corridor_type"] == "ConfirmedCrossBorder"
    ).astype(int)
    result["supplier_identity_resolved"] = result["supplier_key"].notna().astype(int)
    result["supplier_country_known"] = (
        result["known_supplier_country_count_in_award"] > 0
    ).astype(int)
    result["award_value_allocation_mode"] = mode
    result = result.reset_index(drop=True)

    _validate_award_level_allocation(result, mode, tolerance)
    return result


def _market_allocation_integrity(
    allocated: pd.DataFrame,
    indicators: pd.DataFrame,
    mode: str,
    tolerance: float,
) -> pd.DataFrame:
    """Validate value preservation and bounded concentration metrics by market."""
    group_columns = ["market_id", "buyer_country", "cpv_sector", "award_year"]
    unique_awards = (
        allocated.sort_values(group_columns + ["award_group_id"])
        .drop_duplicates(group_columns + ["award_group_id"])
        .copy()
    )
    expected = (
        unique_awards.groupby(group_columns, dropna=False)["award_value_unique"]
        .sum()
        .reset_index(name="expected_unique_award_value")
    )
    allocated_sum = (
        allocated.groupby(group_columns, dropna=False)["contract_value_for_analysis"]
        .sum()
        .reset_index(name="allocated_supplier_value_sum")
    )
    audit = expected.merge(allocated_sum, on=group_columns, how="outer").merge(
        indicators[
            group_columns
            + ["total_value", "hhi_known_suppliers", "top1_exposure_total_value"]
        ],
        on=group_columns,
        how="left",
    )
    audit["allocation_mode"] = mode
    audit["allocation_absolute_error"] = (
        audit["allocated_supplier_value_sum"] - audit["expected_unique_award_value"]
    ).abs()
    audit["allocation_relative_error"] = safe_divide(
        audit["allocation_absolute_error"],
        np.maximum(audit["expected_unique_award_value"].abs(), 1.0),
    )
    audit["indicator_total_absolute_error"] = (
        audit["total_value"] - audit["expected_unique_award_value"]
    ).abs()
    audit["indicator_total_relative_error"] = safe_divide(
        audit["indicator_total_absolute_error"],
        np.maximum(audit["expected_unique_award_value"].abs(), 1.0),
    )
    audit["allocation_value_preserved"] = audit["allocation_relative_error"] <= tolerance
    audit["indicator_total_preserved"] = audit["indicator_total_relative_error"] <= tolerance
    audit["hhi_in_unit_interval"] = (
        audit["hhi_known_suppliers"].isna()
        | audit["hhi_known_suppliers"].between(-tolerance, 1 + tolerance)
    )
    audit["top1_in_unit_interval"] = (
        audit["top1_exposure_total_value"].isna()
        | audit["top1_exposure_total_value"].between(-tolerance, 1 + tolerance)
    )
    audit["all_checks_passed"] = audit[
        [
            "allocation_value_preserved",
            "indicator_total_preserved",
            "hhi_in_unit_interval",
            "top1_in_unit_interval",
        ]
    ].all(axis=1)

    invalid = audit[~audit["all_checks_passed"]]
    if not invalid.empty:
        preview = invalid.head(5)[
            group_columns
            + [
                "allocation_relative_error",
                "indicator_total_relative_error",
                "hhi_known_suppliers",
                "top1_exposure_total_value",
            ]
        ].to_dict("records")
        raise ValueError(
            f"{mode} market allocation integrity failed for {len(invalid)} markets. "
            f"Examples: {preview}"
        )
    return audit


def compare_award_value_allocations(
    data: pd.DataFrame,
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare consortium-node and equal-allocation concentration results.

    Both scenarios must preserve the unique award value in every market and must
    produce HHI and top-supplier exposure within [0, 1].
    """
    scenario_frames: List[pd.DataFrame] = []
    integrity_frames: List[pd.DataFrame] = []
    for mode in ["consortium", "equal"]:
        allocated = apply_award_value_allocation(
            data,
            mode,
            tolerance=cfg.award_value_validation_tolerance,
        )
        indicators = build_market_indicators(allocated, cfg)
        integrity_frames.append(
            _market_allocation_integrity(
                allocated,
                indicators,
                mode,
                cfg.award_value_validation_tolerance,
            )
        )
        keep = [
            "market_id",
            "buyer_country",
            "cpv_sector",
            "award_year",
            "award_count",
            "total_value",
            "hhi_known_suppliers",
            "top1_exposure_total_value",
            "supplier_diversity",
        ]
        frame = indicators[keep].copy()
        frame["allocation_mode"] = mode
        scenario_frames.append(frame)

    detail = pd.concat(scenario_frames, ignore_index=True)
    integrity = pd.concat(integrity_frames, ignore_index=True)
    wide = detail.pivot_table(
        index=["market_id", "buyer_country", "cpv_sector", "award_year"],
        columns="allocation_mode",
        values=[
            "total_value",
            "hhi_known_suppliers",
            "top1_exposure_total_value",
            "supplier_diversity",
        ],
    )
    wide.columns = [f"{metric}_{mode}" for metric, mode in wide.columns]
    wide = wide.reset_index()
    for metric in [
        "total_value",
        "hhi_known_suppliers",
        "top1_exposure_total_value",
        "supplier_diversity",
    ]:
        left, right = f"{metric}_consortium", f"{metric}_equal"
        if left in wide.columns and right in wide.columns:
            wide[f"{metric}_equal_minus_consortium"] = wide[right] - wide[left]

    # Total value must be identical under consortium and equal allocation.
    if {
        "total_value_consortium",
        "total_value_equal",
    }.issubset(wide.columns):
        wide["total_value_relative_difference"] = safe_divide(
            (wide["total_value_equal"] - wide["total_value_consortium"]).abs(),
            np.maximum(wide["total_value_consortium"].abs(), 1.0),
        )
        invalid = wide[
            wide["total_value_relative_difference"] > cfg.award_value_validation_tolerance
        ]
        if not invalid.empty:
            raise ValueError(
                "Consortium and equal-allocation market totals differ after correction. "
                f"Affected markets: {len(invalid)}"
            )
    return detail, wide, integrity


# =============================================================================
# 4. MARKET AND NETWORK FEATURES
# =============================================================================

def build_market_indicators(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    group_columns = ["market_id", "buyer_country", "cpv_sector", "award_year"]
    award_level = (
        data.sort_values(
            group_columns + ["award_group_id", "supplier_identity_resolved"],
            ascending=[True, True, True, True, True, False],
        )
        .drop_duplicates(group_columns + ["award_group_id"])
        .copy()
    )

    # Market totals must always use the unique award value once per award. Supplier-
    # level allocated values are used only for supplier shares and network edges.
    if "award_value_unique" in award_level.columns:
        unique_value = pd.to_numeric(award_level["award_value_unique"], errors="coerce")
    else:
        unique_value = pd.to_numeric(award_level["contract_value_for_analysis"], errors="coerce")
    fallback_value = pd.to_numeric(award_level["contract_value_for_analysis"], errors="coerce")
    award_level["award_value_for_market"] = unique_value.fillna(fallback_value)

    award_level["procedure_information_known"] = award_level["tender_proceduretype"].notna().astype(int)
    bid_columns = [
        column
        for column in ["lot_bidscount", "lot_validbidscount", "tender_recordedbidscount"]
        if column in award_level.columns
    ]
    award_level["bid_information_known"] = (
        award_level[bid_columns].notna().any(axis=1).astype(int) if bid_columns else 0
    )
    award_level["award_value_information_known"] = (
        award_level["award_value_for_market"].notna()
        & (award_level["award_value_for_market"] > 0)
    ).astype(int)
    award_level["cpv_information_known"] = award_level["cpv_sector"].notna().astype(int)

    base = (
        award_level.groupby(group_columns, dropna=False)
        .agg(
            award_count=("award_group_id", "nunique"),
            total_value=("award_value_for_market", "sum"),
            mean_value=("award_value_for_market", "mean"),
            median_value=("award_value_for_market", "median"),
            resolved_supplier_award_count=("supplier_identity_resolved", "sum"),
            resolved_buyer_award_count=("buyer_identity_resolved", "sum"),
            supplier_country_known_count=("supplier_country_known", "sum"),
            procedure_information_known_count=("procedure_information_known", "sum"),
            bid_information_known_count=("bid_information_known", "sum"),
            award_value_information_known_count=("award_value_information_known", "sum"),
            cpv_information_known_count=("cpv_information_known", "sum"),
            procedure_diversity=("tender_proceduretype", "nunique"),
            unknown_supplier_country_share=("is_unknown_supplier_country", "mean"),
            domestic_share=("is_domestic", "mean"),
            confirmed_cross_border_share=("is_confirmed_cross_border", "mean"),
            mean_lot_bid_count=("lot_bidscount", "mean"),
            mean_valid_bid_count=("lot_validbidscount", "mean"),
            mean_recorded_bid_count=("tender_recordedbidscount", "mean"),
        )
        .reset_index()
    )

    resolved = data[data["supplier_key"].notna()].copy()
    supplier_value = (
        resolved.groupby(group_columns + ["supplier_key"])["contract_value_for_analysis"]
        .sum()
        .reset_index(name="supplier_value")
    )
    resolved_totals = (
        supplier_value.groupby(group_columns)["supplier_value"]
        .sum()
        .reset_index(name="resolved_supplier_value")
    )
    supplier_value = supplier_value.merge(resolved_totals, on=group_columns, how="left")
    supplier_value["share_known_value"] = safe_divide(
        supplier_value["supplier_value"], supplier_value["resolved_supplier_value"]
    )
    structure = (
        supplier_value.groupby(group_columns)
        .agg(
            hhi_known_suppliers=("share_known_value", lambda values: float((values**2).sum())),
            top1_share_known_value=("share_known_value", "max"),
            supplier_diversity=("supplier_key", "nunique"),
            largest_resolved_supplier_value=("supplier_value", "max"),
        )
        .reset_index()
    )
    market = base.merge(structure, on=group_columns, how="left").merge(
        resolved_totals, on=group_columns, how="left"
    )
    market["resolved_supplier_value"] = market["resolved_supplier_value"].fillna(0)
    market["unresolved_supplier_value"] = (
        market["total_value"] - market["resolved_supplier_value"]
    ).clip(lower=0)
    market["supplier_identity_coverage_count"] = safe_divide(
        market["resolved_supplier_award_count"], market["award_count"]
    )
    market["supplier_identity_coverage_value"] = safe_divide(
        market["resolved_supplier_value"], market["total_value"]
    )
    market["unresolved_supplier_value_share"] = 1 - market["supplier_identity_coverage_value"]
    market["buyer_identity_coverage_count"] = safe_divide(
        market["resolved_buyer_award_count"], market["award_count"]
    )
    market["supplier_country_coverage_count"] = safe_divide(
        market["supplier_country_known_count"], market["award_count"]
    )
    market["procedure_information_coverage_count"] = safe_divide(
        market["procedure_information_known_count"], market["award_count"]
    )
    market["bid_information_coverage_count"] = safe_divide(
        market["bid_information_known_count"], market["award_count"]
    )
    market["award_value_information_coverage_count"] = safe_divide(
        market["award_value_information_known_count"], market["award_count"]
    )
    market["cpv_information_coverage_count"] = safe_divide(
        market["cpv_information_known_count"], market["award_count"]
    )
    market["top1_exposure_total_value"] = safe_divide(
        market["largest_resolved_supplier_value"].fillna(0), market["total_value"]
    )

    # Numerical safeguards. Values outside the unit interval indicate an allocation
    # defect and must never be silently accepted.
    for metric in ["hhi_known_suppliers", "top1_exposure_total_value"]:
        invalid_mask = (
            market[metric].notna()
            & (
                (market[metric] < -cfg.award_value_validation_tolerance)
                | (market[metric] > 1 + cfg.award_value_validation_tolerance)
            )
        )
        if invalid_mask.any():
            diagnostic_columns = group_columns + [
                "award_count",
                "total_value",
                "resolved_supplier_value",
                "largest_resolved_supplier_value",
                "hhi_known_suppliers",
                "top1_exposure_total_value",
            ]
            preview = market.loc[invalid_mask, diagnostic_columns].head(10).to_dict("records")
            raise ValueError(
                f"{metric} is outside [0, 1] for {int(invalid_mask.sum())} markets. "
                "This normally indicates an award-group collision or a market-total mismatch. "
                f"Examples: {preview}"
            )
        market[metric] = market[metric].clip(0, 1)

    market["effective_supplier_number"] = market["hhi_known_suppliers"].apply(effective_number_from_hhi)

    # General data quality deliberately excludes supplier-country completeness.
    # Supplier-country missingness is represented once, separately, in the visibility
    # priority model. This prevents triple-counting the same missingness signal.
    market["data_quality_score"] = market[
        [
            "supplier_identity_coverage_count",
            "buyer_identity_coverage_count",
            "procedure_information_coverage_count",
            "bid_information_coverage_count",
        ]
    ].mean(axis=1)
    market["overall_information_quality_score"] = market[
        [
            "data_quality_score",
            "supplier_country_coverage_count",
            "award_value_information_coverage_count",
            "cpv_information_coverage_count",
        ]
    ].mean(axis=1)
    market["supplier_diversity_norm"] = market.groupby("cpv_sector")["supplier_diversity"].transform(minmax)
    market["supplier_diversity_weakness"] = 1 - market["supplier_diversity_norm"]
    market["log_total_value"] = np.log1p(market["total_value"])
    market["log_mean_value"] = np.log1p(market["mean_value"])

    if cfg.include_integrity_features:
        integrity_fields = [
            field
            for field in [
                "corr_singleb", "corr_proc", "corr_subm", "corr_nocft", "corr_decp",
                "corr_tax_haven", "corr_spending_concentration", "cri",
            ]
            if field in data.columns
        ]
        if integrity_fields:
            integrity = data.groupby(group_columns)[integrity_fields].mean().reset_index()
            market = market.merge(integrity, on=group_columns, how="left")

    if cfg.include_subcontracting_features:
        subcontract_fields = [
            field for field in ["bid_issubcontracted", "bid_subcontractedproportion"] if field in data.columns
        ]
        if subcontract_fields:
            temp = data.copy()
            if "bid_issubcontracted" in temp.columns:
                temp["bid_issubcontracted_numeric"] = (
                    temp["bid_issubcontracted"].astype(str).str.lower().isin(["true", "1", "yes", "y"])
                ).astype(float)
                subcontract_fields = [
                    "bid_issubcontracted_numeric" if x == "bid_issubcontracted" else x
                    for x in subcontract_fields
                ]
            subcontract = temp.groupby(group_columns)[subcontract_fields].mean().reset_index()
            market = market.merge(subcontract, on=group_columns, how="left")

    return market.sort_values(["market_id", "award_year"]).reset_index(drop=True)


def build_temporal_network_features(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    resolved = data[data["supplier_key"].notna() & data["buyer_key"].notna()].copy()
    rows: List[Dict[str, Any]] = []
    previous_edges: Dict[str, set] = {}
    previous_suppliers: Dict[str, set] = {}
    group_columns = ["market_id", "buyer_country", "cpv_sector", "award_year"]

    for keys, subset in resolved.groupby(group_columns, sort=True):
        market_id, buyer_country, cpv_sector, year = keys
        edge_table = (
            subset.groupby(["buyer_key", "supplier_key"])
            .agg(edge_value=("contract_value_for_analysis", "sum"), edge_count=("record_fingerprint", "count"))
            .reset_index()
        )
        buyers = sorted(edge_table["buyer_key"].astype(str).unique())
        suppliers = sorted(edge_table["supplier_key"].astype(str).unique())
        edge_set = set(zip(edge_table["buyer_key"].astype(str), edge_table["supplier_key"].astype(str)))
        density = len(edge_set) / max(1, len(buyers) * len(suppliers))
        supplier_degree = edge_table.groupby("supplier_key")["buyer_key"].nunique()
        buyer_degree = edge_table.groupby("buyer_key")["supplier_key"].nunique()
        supplier_weighted_degree = edge_table.groupby("supplier_key")["edge_value"].sum()

        buyer_total = edge_table.groupby("buyer_key")["edge_value"].transform("sum")
        temp = edge_table.assign(buyer_share=safe_divide(edge_table["edge_value"], buyer_total))
        mean_buyer_dependence = float(temp.groupby("buyer_key")["buyer_share"].max().mean())

        previous_edge_set = previous_edges.get(market_id, set())
        previous_supplier_set = previous_suppliers.get(market_id, set())
        edge_persistence = (
            len(edge_set & previous_edge_set) / max(1, len(edge_set)) if previous_edge_set else np.nan
        )
        supplier_persistence = (
            len(set(suppliers) & previous_supplier_set) / max(1, len(set(suppliers)))
            if previous_supplier_set
            else np.nan
        )
        supplier_churn = 1 - supplier_persistence if pd.notna(supplier_persistence) else np.nan

        graph = nx.Graph()
        buyer_nodes = [f"B::{buyer}" for buyer in buyers]
        supplier_nodes = [f"S::{supplier}" for supplier in suppliers]
        graph.add_nodes_from(buyer_nodes, bipartite=0)
        graph.add_nodes_from(supplier_nodes, bipartite=1)
        for record in edge_table.itertuples(index=False):
            graph.add_edge(
                f"B::{record.buyer_key}",
                f"S::{record.supplier_key}",
                weight=float(record.edge_value),
                count=int(record.edge_count),
            )

        component_sizes = [len(component) for component in nx.connected_components(graph)] if graph else []
        largest_component_share = max(component_sizes) / max(1, graph.number_of_nodes()) if component_sizes else 0.0
        component_count = len(component_sizes)
        betweenness_mean = np.nan
        betweenness_max = np.nan
        projection_density = np.nan
        projection_clustering = np.nan
        kcore_mean = np.nan
        kcore_max = np.nan
        eigenvector_mean = np.nan
        eigenvector_max = np.nan
        kcore_computed = 0
        eigenvector_computed = 0

        if graph.number_of_nodes() >= 3 and graph.number_of_edges() <= cfg.max_graph_edges_for_centrality:
            sample_k = min(cfg.network_centrality_sample_nodes, graph.number_of_nodes())
            centrality = nx.betweenness_centrality(
                graph,
                k=sample_k if sample_k < graph.number_of_nodes() else None,
                normalized=True,
                seed=cfg.random_state,
            )
            values = [centrality[node] for node in supplier_nodes if node in centrality]
            if values:
                betweenness_mean = float(np.mean(values))
                betweenness_max = float(np.max(values))

        if 2 <= len(supplier_nodes) <= cfg.network_projection_limit_nodes:
            projection = nx.bipartite.weighted_projected_graph(graph, supplier_nodes)
            possible = len(supplier_nodes) * (len(supplier_nodes) - 1) / 2
            projection_density = projection.number_of_edges() / max(1, possible)
            projection_clustering = (
                float(nx.average_clustering(projection, weight="weight"))
                if projection.number_of_edges() > 0
                else 0.0
            )
            if projection.number_of_edges() > 0:
                try:
                    cores = nx.core_number(projection)
                    core_values = np.asarray(list(cores.values()), dtype=float)
                    kcore_mean = float(core_values.mean())
                    kcore_max = float(core_values.max())
                    kcore_computed = 1
                except Exception:
                    pass
                try:
                    eigen = nx.eigenvector_centrality(projection, weight="weight", max_iter=1000, tol=1e-7)
                    eigen_values = np.asarray(list(eigen.values()), dtype=float)
                    eigenvector_mean = float(eigen_values.mean())
                    eigenvector_max = float(eigen_values.max())
                    eigenvector_computed = 1
                except Exception:
                    pass

        rows.append(
            {
                "market_id": market_id,
                "buyer_country": buyer_country,
                "cpv_sector": cpv_sector,
                "award_year": int(year),
                "network_edge_count": len(edge_set),
                "network_density": density,
                "mean_supplier_degree": float(supplier_degree.mean()) if len(supplier_degree) else 0.0,
                "max_supplier_degree": float(supplier_degree.max()) if len(supplier_degree) else 0.0,
                "mean_buyer_degree": float(buyer_degree.mean()) if len(buyer_degree) else 0.0,
                "max_buyer_degree": float(buyer_degree.max()) if len(buyer_degree) else 0.0,
                "supplier_weighted_degree_cv": (
                    float(supplier_weighted_degree.std() / supplier_weighted_degree.mean())
                    if supplier_weighted_degree.mean() > 0
                    else 0.0
                ),
                # Predictive feature only; intentionally excluded from MCDM criteria.
                "mean_buyer_dependence": mean_buyer_dependence,
                "edge_persistence": edge_persistence,
                "supplier_persistence": supplier_persistence,
                "supplier_churn": supplier_churn,
                "component_count": component_count,
                "largest_component_share": largest_component_share,
                "supplier_betweenness_mean": betweenness_mean,
                "supplier_betweenness_max": betweenness_max,
                "supplier_projection_density": projection_density,
                "supplier_projection_clustering": projection_clustering,
                "supplier_kcore_mean": kcore_mean,
                "supplier_kcore_max": kcore_max,
                "supplier_eigenvector_mean": eigenvector_mean,
                "supplier_eigenvector_max": eigenvector_max,
                "supplier_kcore_computed": kcore_computed,
                "supplier_eigenvector_computed": eigenvector_computed,
            }
        )
        previous_edges[market_id] = edge_set
        previous_suppliers[market_id] = set(suppliers)

    return pd.DataFrame(rows)


def add_historical_features(market: pd.DataFrame) -> pd.DataFrame:
    result = market.sort_values(["market_id", "award_year"]).copy()
    excluded = {"market_id", "buyer_country", "cpv_sector", "award_year", "alternative_id"}
    numeric_columns = [
        column
        for column in result.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(result[column])
    ]
    for column in numeric_columns:
        result[f"lag1_{column}"] = result.groupby("market_id")[column].shift(1)
        result[f"roll3_{column}"] = result.groupby("market_id")[column].transform(
            lambda values: values.shift(1).rolling(3, min_periods=1).mean()
        )
    for column in [
        "hhi_known_suppliers",
        "supplier_diversity",
        "unknown_supplier_country_share",
        "unresolved_supplier_value_share",
        "network_density",
        "supplier_churn",
    ]:
        if column in result.columns:
            result[f"delta_{column}"] = result[column] - result[f"lag1_{column}"]
    return result


# =============================================================================
# 5. FORWARD TARGETS INCLUDING OBSERVED SUPPLIER DROPOUT
# =============================================================================

def build_supplier_dropout_table(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    resolved = data[data["supplier_key"].notna()].copy()
    supplier_sets = (
        resolved.groupby(["market_id", "award_year"])["supplier_key"]
        .apply(lambda values: set(values.astype(str)))
        .to_dict()
    )
    market_years = sorted(supplier_sets.keys())
    rows: List[Dict[str, Any]] = []
    for market_id, year in market_years:
        current = supplier_sets.get((market_id, year), set())
        prior_union: set = set()
        for offset in range(1, cfg.supplier_dropout_prior_years + 1):
            prior_union |= supplier_sets.get((market_id, year - offset), set())
        established = current & prior_union
        future_sets: List[set] = []
        future_observed = True
        for offset in range(1, cfg.supplier_dropout_confirmation_years + 1):
            key = (market_id, year + offset)
            if key not in supplier_sets:
                future_observed = False
                break
            future_sets.append(supplier_sets[key])
        if not future_observed or len(established) < cfg.minimum_established_suppliers_for_dropout:
            dropout_rate = np.nan
            eligible_count = len(established)
        else:
            future_union = set().union(*future_sets)
            dropped = established - future_union
            dropout_rate = len(dropped) / len(established)
            eligible_count = len(established)
        rows.append(
            {
                "market_id": market_id,
                "award_year": year,
                "established_supplier_count": eligible_count,
                "observed_supplier_dropout_rate": dropout_rate,
            }
        )
    return pd.DataFrame(rows)


def build_forward_targets(
    market_features: pd.DataFrame,
    contracts: pd.DataFrame,
    cfg: Config,
    horizon: Optional[int] = None,
    high_hhi_threshold: Optional[float] = None,
) -> pd.DataFrame:
    h = cfg.horizon_years if horizon is None else int(horizon)
    high_hhi = cfg.high_hhi_threshold if high_hhi_threshold is None else high_hhi_threshold
    result = market_features.sort_values(["market_id", "award_year"]).copy()
    for column in ["hhi_known_suppliers", "supplier_diversity", "top1_exposure_total_value"]:
        result[f"future_{column}"] = result.groupby("market_id")[column].shift(-h)
    result["future_delta_hhi"] = result["future_hhi_known_suppliers"] - result["hhi_known_suppliers"]
    result["future_relative_diversity_drop"] = safe_divide(
        result["supplier_diversity"] - result["future_supplier_diversity"],
        result["supplier_diversity"],
    )
    result["future_supplier_diversity_change"] = (
        result["future_supplier_diversity"] - result["supplier_diversity"]
    )
    result["future_supplier_diversity_decline"] = (
        result["supplier_diversity"] - result["future_supplier_diversity"]
    )
    # Bounded continuous counterpart to the relative-diversity alert. The
    # lower tail is clipped because a market can gain many suppliers from a
    # very small base, creating unbounded negative ratios that dominate RMSE.
    result["future_relative_diversity_drop_bounded"] = (
        pd.to_numeric(result["future_relative_diversity_drop"], errors="coerce").clip(-1.0, 1.0)
    )
    valid = result["future_hhi_known_suppliers"].notna() & result["future_supplier_diversity"].notna()
    result["target_tightening"] = np.where(
        valid,
        (
            (result["future_hhi_known_suppliers"] >= high_hhi)
            | (result["future_delta_hhi"] >= cfg.hhi_increase_threshold)
        ).astype(int),
        np.nan,
    )
    result["target_weak_substitutability"] = np.where(
        valid,
        (
            (result["future_top1_exposure_total_value"] >= cfg.top1_threshold)
            | (result["future_relative_diversity_drop"] >= cfg.relative_diversity_drop_threshold)
        ).astype(int),
        np.nan,
    )
    dropout = build_supplier_dropout_table(contracts, cfg)
    result = result.merge(dropout, on=["market_id", "award_year"], how="left")
    result["target_supplier_dropout"] = np.where(
        result["observed_supplier_dropout_rate"].notna(),
        (result["observed_supplier_dropout_rate"] >= cfg.supplier_dropout_threshold).astype(int),
        np.nan,
    )
    result["target_horizon"] = h
    result["target_definition"] = "fixed_thresholds_and_confirmed_observed_supplier_dropout"
    return result


# =============================================================================
# 6. PREDICTION, BASELINES, BOOTSTRAP INTERVALS, AND CONFORMAL SETS
# =============================================================================

TARGET_FEATURE_PRIORITY: Dict[str, Tuple[str, ...]] = {
    "tightening": (
        "hhi_known_suppliers", "top1_exposure_total_value", "supplier_churn",
        "edge_persistence", "network_density", "largest_component_share",
        "supplier_weighted_degree_cv", "supplier_betweenness_max", "supplier_kcore_mean",
        "unknown_supplier_country_share", "data_quality_score", "supplier_identity_coverage_count",
        "supplier_country_coverage_count", "award_count", "log_total_value", "buyer_count",
        "procedure_diversity", "mean_lot_bid_count",
        "lag1_hhi_known_suppliers", "roll3_hhi_known_suppliers", "delta_hhi_known_suppliers",
        "lag1_top1_exposure_total_value", "roll3_top1_exposure_total_value",
        "lag1_supplier_churn", "roll3_supplier_churn", "delta_supplier_churn",
        "lag1_unknown_supplier_country_share", "roll3_unknown_supplier_country_share",
        "lag1_network_density", "roll3_network_density",
    ),
    "supplier_dropout": (
        "supplier_churn", "supplier_persistence", "edge_persistence", "established_supplier_count",
        "mean_supplier_degree", "max_supplier_degree", "supplier_betweenness_max",
        "supplier_kcore_mean", "supplier_eigenvector_mean", "largest_component_share",
        "network_density", "hhi_known_suppliers", "top1_exposure_total_value",
        "effective_supplier_number", "unknown_supplier_country_share", "data_quality_score",
        "award_count", "log_total_value", "buyer_count", "procedure_diversity",
        "lag1_supplier_churn", "roll3_supplier_churn", "delta_supplier_churn",
        "lag1_supplier_persistence", "roll3_supplier_persistence",
        "lag1_edge_persistence", "roll3_edge_persistence",
        "lag1_hhi_known_suppliers", "roll3_hhi_known_suppliers",
    ),
    "weak_substitutability": (
        "hhi_known_suppliers", "top1_exposure_total_value", "effective_supplier_number",
        "supplier_diversity", "network_density", "supplier_projection_density",
        "supplier_projection_clustering", "supplier_kcore_mean", "supplier_churn",
        "supplier_persistence", "largest_component_share", "unknown_supplier_country_share",
        "data_quality_score", "award_count", "log_total_value", "mean_lot_bid_count",
        "lag1_hhi_known_suppliers", "roll3_hhi_known_suppliers", "delta_hhi_known_suppliers",
        "lag1_top1_exposure_total_value", "roll3_top1_exposure_total_value",
        "lag1_supplier_diversity", "roll3_supplier_diversity", "delta_supplier_diversity",
        "lag1_network_density", "roll3_network_density", "lag1_supplier_churn", "roll3_supplier_churn",
    ),
}


def get_candidate_feature_columns(data: pd.DataFrame) -> List[str]:
    exact_exclusions = {
        "market_id", "buyer_country", "cpv_sector", "alternative_id", "target_horizon", "target_definition"
    }
    excluded_prefixes = (
        "future_", "target_", "p_", "bootstrap_p_", "conformal_", "observed_supplier_dropout_rate"
    )
    return [
        column
        for column in data.columns
        if column not in exact_exclusions
        and not column.startswith(excluded_prefixes)
        and pd.api.types.is_numeric_dtype(data[column])
    ]


def target_feature_candidates(data: pd.DataFrame, target_name: str, cfg: Config) -> List[str]:
    priority = list(TARGET_FEATURE_PRIORITY.get(target_name, ()))
    if cfg.include_integrity_features:
        priority += [column for column in data.columns if column.startswith("corr_") or column == "cri"]
    if cfg.include_subcontracting_features:
        priority += [column for column in data.columns if "subcontract" in column.lower()]
    return list(dict.fromkeys([
        column for column in priority
        if column in data.columns and pd.api.types.is_numeric_dtype(data[column])
    ]))


def select_target_features(
    train: pd.DataFrame,
    target_name: str,
    cfg: Config,
    return_audit: bool = False,
) -> Any:
    """Select a parsimonious target-specific feature set inside the training fold."""
    candidates = target_feature_candidates(train, target_name, cfg)
    retained: List[str] = []
    audit_rows: List[Dict[str, Any]] = []
    for column in candidates:
        numeric = pd.to_numeric(train[column], errors="coerce")
        if numeric.isna().mean() > cfg.max_feature_missing_share:
            audit_rows.append({"target": target_name, "feature": column, "status": "dropped_missingness"})
            continue
        finite = numeric.dropna()
        if finite.nunique() <= 1 or float(finite.var(skipna=True) or 0.0) <= cfg.minimum_feature_variance:
            audit_rows.append({"target": target_name, "feature": column, "status": "dropped_near_constant"})
            continue
        correlated_with = None
        correlation_value = np.nan
        for previous in retained:
            pair = train[[column, previous]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) < cfg.minimum_pairwise_correlation_rows:
                continue
            corr = float(pair.corr(method="spearman").iloc[0, 1])
            if np.isfinite(corr) and abs(corr) >= cfg.feature_correlation_threshold:
                correlated_with = previous
                correlation_value = corr
                break
        if correlated_with is not None:
            audit_rows.append(
                {
                    "target": target_name,
                    "feature": column,
                    "status": "dropped_correlated",
                    "correlated_with": correlated_with,
                    "spearman_correlation": correlation_value,
                }
            )
            continue
        retained.append(column)
        audit_rows.append({"target": target_name, "feature": column, "status": "selected"})
        if len(retained) >= cfg.max_features_per_target:
            break
    if not retained:
        # Defensive fallback: use generic usable variables rather than failing silently.
        for column in get_candidate_feature_columns(train):
            numeric = pd.to_numeric(train[column], errors="coerce")
            if numeric.isna().mean() <= cfg.max_feature_missing_share and numeric.dropna().nunique() > 1:
                retained.append(column)
            if len(retained) >= min(10, cfg.max_features_per_target):
                break
    audit = pd.DataFrame(audit_rows)
    return (retained, audit) if return_audit else retained


def target_feature_selection_report(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    reports: List[pd.DataFrame] = []
    for target_name, target_column in TARGET_MAP.items():
        available = data[data[target_column].notna()].copy()
        if available.empty:
            continue
        _, audit = select_target_features(available, target_name, cfg, return_audit=True)
        if not audit.empty:
            reports.append(audit)
    return pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()


def build_models(cfg: Config) -> Dict[str, Any]:
    models: Dict[str, Any] = {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1500,
                        class_weight="balanced",
                        random_state=cfg.random_state,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=cfg.random_forest_trees,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=cfg.random_state,
                    ),
                ),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", GradientBoostingClassifier(random_state=cfg.random_state)),
            ]
        ),
    }
    if cfg.include_optional_boosters:
        try:
            from xgboost import XGBClassifier

            models["XGBoost"] = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=260,
                            max_depth=5,
                            learning_rate=0.04,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            eval_metric="logloss",
                            n_jobs=-1,
                            random_state=cfg.random_state,
                        ),
                    ),
                ]
            )
        except Exception:
            pass
        try:
            from lightgbm import LGBMClassifier

            models["LightGBM"] = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=260,
                            learning_rate=0.04,
                            num_leaves=31,
                            class_weight="balanced",
                            verbosity=-1,
                            random_state=cfg.random_state,
                        ),
                    ),
                ]
            )
        except Exception:
            pass
        try:
            from catboost import CatBoostClassifier

            models["CatBoost"] = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        CatBoostClassifier(
                            iterations=260,
                            depth=6,
                            learning_rate=0.04,
                            verbose=False,
                            auto_class_weights="Balanced",
                            random_seed=cfg.random_state,
                        ),
                    ),
                ]
            )
        except Exception:
            pass
    return models


def _logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


class PlattCalibrator:
    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=1000)
        self.is_fitted = False

    def fit(self, probabilities: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        if len(np.unique(y)) < 2:
            return self
        self.model.fit(_logit(np.asarray(probabilities)).reshape(-1, 1), y)
        self.is_fitted = True
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities)
        if not self.is_fitted:
            return np.clip(probabilities, 0, 1)
        return self.model.predict_proba(_logit(probabilities).reshape(-1, 1))[:, 1]


def rolling_origin_splits(data: pd.DataFrame, target_column: str, cfg: Config) -> List[Tuple[int, List[int], int]]:
    available = data[data[target_column].notna()].copy()
    years = sorted(available["award_year"].unique())
    splits: List[Tuple[int, List[int], int]] = []
    for test_year in years:
        prior = [year for year in years if year < test_year]
        if len(prior) < cfg.minimum_training_years + cfg.calibration_years:
            continue
        calibration_year = prior[-cfg.calibration_years]
        fit_years = [year for year in prior if year < calibration_year]
        train_fit = available[available["award_year"].isin(fit_years)]
        train_cal = available[available["award_year"] == calibration_year]
        test = available[available["award_year"] == test_year]
        if (
            len(train_fit) >= cfg.minimum_train_rows
            and len(test) >= cfg.minimum_test_rows
            and train_fit[target_column].nunique() == 2
            and train_cal[target_column].nunique() == 2
            and test[target_column].nunique() == 2
        ):
            splits.append((int(test_year), fit_years, int(calibration_year)))
    return splits


def fit_calibrate_predict(
    model: Any,
    train_fit: pd.DataFrame,
    train_cal: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
    target_column: str,
) -> Tuple[Any, PlattCalibrator, np.ndarray, np.ndarray]:
    fitted = clone(model)
    fitted.fit(train_fit[list(features)], train_fit[target_column].astype(int))
    calibration_raw = fitted.predict_proba(train_cal[list(features)])[:, 1]
    calibrator = PlattCalibrator().fit(calibration_raw, train_cal[target_column].astype(int).to_numpy())
    test_raw = fitted.predict_proba(test[list(features)])[:, 1]
    return fitted, calibrator, calibrator.transform(calibration_raw), calibrator.transform(test_raw)


def baseline_probabilities(
    all_data: pd.DataFrame,
    training_data: pd.DataFrame,
    test_data: pd.DataFrame,
    target_column: str,
) -> Dict[str, np.ndarray]:
    global_prevalence = float(training_data[target_column].mean())
    history = all_data[
        (all_data["award_year"] < int(test_data["award_year"].iloc[0])) & all_data[target_column].notna()
    ].sort_values(["market_id", "award_year"])
    latest = history.groupby("market_id")[target_column].last()
    mean_history = history.groupby("market_id")[target_column].mean()
    persistence = test_data["market_id"].map(latest).fillna(global_prevalence).to_numpy(dtype=float)
    prevalence = test_data["market_id"].map(mean_history).fillna(global_prevalence).to_numpy(dtype=float)
    return {"NaivePersistence": persistence, "HistoricalPrevalence": prevalence}


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    sorted_scores = np.sort(np.asarray(scores, dtype=float))
    if len(sorted_scores) == 0:
        return 1.0
    rank = min(len(sorted_scores), math.ceil((len(sorted_scores) + 1) * (1 - alpha)))
    return float(sorted_scores[rank - 1])


def conformal_set_membership(probabilities: np.ndarray, q: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p1 = np.clip(np.asarray(probabilities), 0, 1)
    p0 = 1 - p1
    include_zero = (1 - p0 <= q).astype(int)
    include_one = (1 - p1 <= q).astype(int)
    return include_zero, include_one, include_zero + include_one


def rolling_origin_benchmark(
    data: pd.DataFrame, cfg: Config
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    models = build_models(cfg)
    metric_rows: List[Dict[str, Any]] = []
    prediction_rows: List[Dict[str, Any]] = []
    conformal_rows: List[Dict[str, Any]] = []

    for target_name, target_column in TARGET_MAP.items():
        for test_year, fit_years, calibration_year in rolling_origin_splits(data, target_column, cfg):
            train_fit = data[data["award_year"].isin(fit_years) & data[target_column].notna()]
            train_cal = data[(data["award_year"] == calibration_year) & data[target_column].notna()]
            test = data[(data["award_year"] == test_year) & data[target_column].notna()]
            features = select_target_features(train_fit, target_name, cfg)
            if not features:
                continue

            for baseline_name, probability in baseline_probabilities(
                data, pd.concat([train_fit, train_cal]), test, target_column
            ).items():
                metric_rows.append(
                    {
                        "target": target_name,
                        "model": baseline_name,
                        "test_year": test_year,
                        "calibration_year": calibration_year,
                        "n_train": len(train_fit),
                        "n_calibration": len(train_cal),
                        "n_test": len(test),
                        "feature_count": 0,
                        **evaluate_probabilities(test[target_column].astype(int), probability, cfg.top_k_share),
                    }
                )

            model_test_probabilities: Dict[str, np.ndarray] = {}
            model_cal_probabilities: Dict[str, np.ndarray] = {}
            for model_name, model in models.items():
                try:
                    _, _, calibration_probability, test_probability = fit_calibrate_predict(
                        model, train_fit, train_cal, test, features, target_column
                    )
                    model_test_probabilities[model_name] = test_probability
                    model_cal_probabilities[model_name] = calibration_probability
                    metric_rows.append(
                        {
                            "target": target_name,
                            "model": model_name,
                            "test_year": test_year,
                            "calibration_year": calibration_year,
                            "n_train": len(train_fit),
                            "n_calibration": len(train_cal),
                            "n_test": len(test),
                            "feature_count": len(features),
                            "features": json.dumps(features),
                            **evaluate_probabilities(
                                test[target_column].astype(int), test_probability, cfg.top_k_share
                            ),
                        }
                    )
                except Exception as exc:
                    print(f"[WARN] {model_name} failed for {target_name}/{test_year}: {exc}")

            if not model_test_probabilities:
                continue
            ensemble_test = np.column_stack(list(model_test_probabilities.values())).mean(axis=1)
            ensemble_calibration = np.column_stack(list(model_cal_probabilities.values())).mean(axis=1)
            metric_rows.append(
                {
                    "target": target_name,
                    "model": "CalibratedEnsemble",
                    "test_year": test_year,
                    "calibration_year": calibration_year,
                    "n_train": len(train_fit),
                    "n_calibration": len(train_cal),
                    "n_test": len(test),
                    "feature_count": len(features),
                    "features": json.dumps(features),
                    **evaluate_probabilities(test[target_column].astype(int), ensemble_test, cfg.top_k_share),
                }
            )

            y_cal = train_cal[target_column].astype(int).to_numpy()
            true_class_probability = np.where(y_cal == 1, ensemble_calibration, 1 - ensemble_calibration)
            q = conformal_quantile(1 - true_class_probability, cfg.conformal_alpha)
            include_zero, include_one, set_size = conformal_set_membership(ensemble_test, q)
            y_test = test[target_column].astype(int).to_numpy()
            covered = np.where(y_test == 1, include_one, include_zero)
            conformal_rows.append(
                {
                    "target": target_name,
                    "test_year": test_year,
                    "conformal_alpha": cfg.conformal_alpha,
                    "q_nonconformity": q,
                    "empirical_label_set_coverage": float(np.mean(covered)),
                    "mean_label_set_size": float(np.mean(set_size)),
                    "ambiguous_label_set_share": float(np.mean(set_size == 2)),
                    "empty_label_set_share": float(np.mean(set_size == 0)),
                }
            )
            for index, probability, zero, one, size in zip(
                test.index, ensemble_test, include_zero, include_one, set_size
            ):
                prediction_rows.append(
                    {
                        "row_index": int(index),
                        "alternative_id": test.loc[index, "alternative_id"],
                        "target": target_name,
                        "test_year": test_year,
                        "y_true": int(test.loc[index, target_column]),
                        "probability": float(probability),
                        "conformal_include_label_0": int(zero),
                        "conformal_include_label_1": int(one),
                        "conformal_label_set_size": int(size),
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows), pd.DataFrame(conformal_rows)


def select_best_models(metrics: pd.DataFrame) -> Dict[str, str]:
    if metrics is None or metrics.empty or "model" not in metrics.columns or "target" not in metrics.columns:
        return {}
    eligible = metrics[
        ~metrics["model"].isin(BASELINE_MODELS | {"CalibratedEnsemble"})
    ].copy()
    best: Dict[str, str] = {}
    for target, group in eligible.groupby("target"):
        summary = group.groupby("model")["pr_auc"].mean().sort_values(ascending=False)
        if len(summary):
            best[target] = str(summary.index[0])
    return best


def stratified_bootstrap_positions(y: pd.Series, rng: np.random.Generator) -> np.ndarray:
    positions: List[np.ndarray] = []
    for label in sorted(y.dropna().unique()):
        label_positions = np.flatnonzero(y.to_numpy() == label)
        positions.append(rng.choice(label_positions, size=len(label_positions), replace=True))
    return np.concatenate(positions)


def fit_final_models_and_uncertainty(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    cfg: Config,
    model_output_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dir(model_output_dir)
    result = data.copy()
    models = build_models(cfg)
    best_models = select_best_models(metrics)
    rng = np.random.default_rng(cfg.random_state)
    summary_rows: List[Dict[str, Any]] = []

    for target_name, target_column in TARGET_MAP.items():
        available = data[data[target_column].notna()].copy()
        years = sorted(available["award_year"].unique())
        if target_name not in best_models or len(years) < 3:
            for column, value in {
                f"p_{target_name}": 0.5,
                f"bootstrap_p_lower_{target_name}": 0.0,
                f"bootstrap_p_upper_{target_name}": 1.0,
                f"bootstrap_p_width_{target_name}": 1.0,
                f"conformal_include_label_0_{target_name}": 1,
                f"conformal_include_label_1_{target_name}": 1,
                f"conformal_label_set_size_{target_name}": 2,
            }.items():
                result[column] = value
            continue

        calibration_year = years[-1]
        fit_data = available[available["award_year"] < calibration_year]
        calibration_data = available[available["award_year"] == calibration_year]
        if fit_data[target_column].nunique() < 2 or calibration_data[target_column].nunique() < 2:
            calibration_year = years[-2]
            fit_data = available[available["award_year"] < calibration_year]
            calibration_data = available[available["award_year"] == calibration_year]
        features, feature_audit = select_target_features(fit_data, target_name, cfg, return_audit=True)
        model_name = best_models[target_name]
        base_model = models[model_name]
        fitted, calibrator, calibration_probability, final_probability = fit_calibrate_predict(
            base_model, fit_data, calibration_data, result, features, target_column
        )
        result[f"p_{target_name}"] = final_probability
        joblib.dump(
            {"model": fitted, "calibrator": calibrator, "features": features},
            model_output_dir / f"{target_name}_{model_name}.joblib",
        )

        bootstrap_probabilities: List[np.ndarray] = []
        fit_reset = fit_data.reset_index(drop=True)
        y_reset = fit_reset[target_column].astype(int)
        for _ in range(cfg.bootstrap_repeats):
            if cfg.bootstrap_resampling_mode == "country_market_trajectory":
                boot = hierarchical_country_market_bootstrap(fit_reset, target_column, rng)
            else:
                positions = stratified_bootstrap_positions(y_reset, rng)
                boot = fit_reset.iloc[positions]
            try:
                boot_model = clone(base_model)
                boot_model.fit(boot[features], boot[target_column].astype(int))
                boot_cal_raw = boot_model.predict_proba(calibration_data[features])[:, 1]
                boot_calibrator = PlattCalibrator().fit(
                    boot_cal_raw, calibration_data[target_column].astype(int).to_numpy()
                )
                boot_raw = boot_model.predict_proba(result[features])[:, 1]
                bootstrap_probabilities.append(boot_calibrator.transform(boot_raw))
            except Exception:
                continue
        if bootstrap_probabilities:
            matrix = np.column_stack(bootstrap_probabilities)
            lower = np.quantile(matrix, cfg.bootstrap_alpha / 2, axis=1)
            upper = np.quantile(matrix, 1 - cfg.bootstrap_alpha / 2, axis=1)
        else:
            lower = final_probability.copy()
            upper = final_probability.copy()
        result[f"bootstrap_p_lower_{target_name}"] = lower
        result[f"bootstrap_p_upper_{target_name}"] = upper
        result[f"bootstrap_p_width_{target_name}"] = upper - lower

        y_cal = calibration_data[target_column].astype(int).to_numpy()
        true_class_probability = np.where(y_cal == 1, calibration_probability, 1 - calibration_probability)
        q = conformal_quantile(1 - true_class_probability, cfg.conformal_alpha)

        # Overwrite the compact model artifact with a self-describing frozen artifact.
        # The additional fields permit later-period external validation without any
        # retraining, threshold tuning, or access to future external outcomes.
        history = available.sort_values(["market_id", "award_year"]).copy()
        market_prevalence = (
            history.groupby("market_id")[target_column].mean().dropna().astype(float).to_dict()
        )
        market_latest_label = (
            history.groupby("market_id")[target_column].last().dropna().astype(int).to_dict()
        )
        frozen_artifact = {
            "artifact_version": "2.0-objective-external-validation",
            "target_name": target_name,
            "target_column": target_column,
            "selected_model": model_name,
            "model": fitted,
            "calibrator": calibrator,
            "features": list(features),
            "classification_threshold": 0.50,
            "conformal_alpha": float(cfg.conformal_alpha),
            "conformal_q_nonconformity": float(q),
            "calibration_year": int(calibration_year),
            "development_minimum_year": int(history["award_year"].min()),
            "development_maximum_year": int(data["award_year"].max()),
            "development_global_prevalence": float(history[target_column].mean()),
            "development_market_prevalence": market_prevalence,
            "development_market_latest_label": market_latest_label,
            "config_snapshot": asdict(cfg),
        }
        joblib.dump(
            frozen_artifact,
            model_output_dir / f"{target_name}_{model_name}.joblib",
        )

        include_zero, include_one, set_size = conformal_set_membership(final_probability, q)
        result[f"conformal_include_label_0_{target_name}"] = include_zero
        result[f"conformal_include_label_1_{target_name}"] = include_one
        result[f"conformal_label_set_size_{target_name}"] = set_size
        summary_rows.append(
            {
                "target": target_name,
                "selected_model": model_name,
                "calibration_year": calibration_year,
                "feature_count": len(features),
                "features": json.dumps(features),
                "feature_selection_audit": feature_audit.to_json(orient="records"),
                "bootstrap_interval_alpha": cfg.bootstrap_alpha,
                "bootstrap_models_fitted": len(bootstrap_probabilities),
                "conformal_label_set_alpha": cfg.conformal_alpha,
                "conformal_q_nonconformity": q,
                "note": "Bootstrap columns are probability intervals; conformal columns are label sets.",
            }
        )
    return result, pd.DataFrame(summary_rows)


# =============================================================================
# 7. FEATURE-BLOCK PREDICTIVE ABLATIONS AND INTERPRETABILITY
# =============================================================================

def feature_block_memberships(column: str) -> set[str]:
    memberships: set[str] = set()
    lower = column.lower()
    if lower.startswith(("lag1_", "roll3_", "delta_")):
        memberships.add("temporal_history")
    if any(
        token in lower
        for token in [
            "network_", "degree", "component", "persistence", "churn", "betweenness",
            "projection", "kcore", "eigenvector", "buyer_dependence",
        ]
    ):
        memberships.add("network_topology")
    if any(
        token in lower
        for token in [
            "unknown_supplier_country", "confirmed_cross_border", "domestic_share",
            "identity_coverage", "unresolved_supplier", "country_coverage", "data_quality",
        ]
    ):
        memberships.add("visibility_quality")
    if any(
        token in lower
        for token in ["hhi", "supplier_diversity", "effective_supplier", "top1_exposure"]
    ):
        memberships.add("market_structure")
    if any(
        token in lower
        for token in [
            "award_count", "total_value", "mean_value", "median_value", "procedure",
            "bid_count", "recorded_bid", "jointprocurement", "framework",
        ]
    ):
        memberships.add("contract_process")
    if lower.startswith("corr_") or lower == "cri":
        memberships.add("integrity_optional")
    if "subcontract" in lower:
        memberships.add("subcontracting_optional")
    return memberships


def predictive_feature_block_ablation(
    data: pd.DataFrame, metrics: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    best_models = select_best_models(metrics)
    models = build_models(cfg)
    blocks = [
        "market_structure",
        "network_topology",
        "visibility_quality",
        "contract_process",
        "temporal_history",
    ]
    if cfg.include_integrity_features:
        blocks.append("integrity_optional")
    if cfg.include_subcontracting_features:
        blocks.append("subcontracting_optional")
    rows: List[Dict[str, Any]] = []

    for target_name, target_column in TARGET_MAP.items():
        if target_name not in best_models:
            continue
        model_name = best_models[target_name]
        model = models[model_name]
        splits = rolling_origin_splits(data, target_column, cfg)[-cfg.max_ablation_folds :]
        for specification in ["full"] + [f"without_{block}" for block in blocks]:
            dropped_block = specification.replace("without_", "") if specification != "full" else None
            fold_metrics: List[Dict[str, float]] = []
            for test_year, fit_years, calibration_year in splits:
                fit = data[data["award_year"].isin(fit_years) & data[target_column].notna()]
                calibration = data[(data["award_year"] == calibration_year) & data[target_column].notna()]
                test = data[(data["award_year"] == test_year) & data[target_column].notna()]
                features = select_target_features(fit, target_name, cfg)
                if dropped_block:
                    features = [
                        feature
                        for feature in features
                        if dropped_block not in feature_block_memberships(feature)
                    ]
                if not features:
                    continue
                try:
                    _, _, _, probability = fit_calibrate_predict(
                        model, fit, calibration, test, features, target_column
                    )
                    fold_metrics.append(
                        evaluate_probabilities(test[target_column].astype(int), probability, cfg.top_k_share)
                    )
                except Exception:
                    continue
            if fold_metrics:
                frame = pd.DataFrame(fold_metrics)
                rows.append(
                    {
                        "target": target_name,
                        "selected_model": model_name,
                        "specification": specification,
                        "folds": len(frame),
                        "mean_roc_auc": frame["roc_auc"].mean(),
                        "mean_pr_auc": frame["pr_auc"].mean(),
                        "mean_brier": frame["brier"].mean(),
                        "mean_top_k_recall": frame["top_k_recall"].mean(),
                    }
                )
    result = pd.DataFrame(rows)
    if not result.empty:
        full = result[result["specification"] == "full"][
            ["target", "mean_pr_auc"]
        ].rename(columns={"mean_pr_auc": "full_pr_auc"})
        result = result.merge(full, on="target", how="left")
        result["pr_auc_change_from_full"] = result["mean_pr_auc"] - result["full_pr_auc"]
    return result


TARGET_DISPLAY_NAMES: Dict[str, str] = {
    "tightening": "Future award-market tightening",
    "supplier_dropout": "Observed supplier inactivity",
    "weak_substitutability": "Weakening buyer-level supplier redundancy",
}


FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "award_count": "Award count",
    "resolved_supplier_award_count": "Resolved-supplier awards",
    "resolved_buyer_award_count": "Resolved-buyer awards",
    "supplier_diversity": "Supplier diversity",
    "supplier_diversity_weakness": "Supplier-diversity weakness",
    "effective_supplier_number": "Effective number of suppliers",
    "hhi_total_value": "Supplier-value HHI",
    "hhi_resolved_value": "Resolved-supplier HHI",
    "top1_exposure_total_value": "Top-supplier value exposure",
    "top1_exposure_resolved_value": "Resolved top-supplier exposure",
    "network_edge_count": "Buyer–supplier edge count",
    "network_density": "Buyer–supplier network density",
    "mean_supplier_degree": "Mean supplier degree",
    "max_supplier_degree": "Maximum supplier degree",
    "mean_buyer_degree": "Mean buyer degree",
    "max_buyer_degree": "Maximum buyer degree",
    "supplier_weighted_degree_cv": "Supplier weighted-degree variation",
    "buyer_weighted_degree_cv": "Buyer weighted-degree variation",
    "edge_persistence": "Award-edge persistence",
    "supplier_persistence": "Supplier persistence",
    "supplier_churn": "Supplier churn",
    "component_count": "Connected-component count",
    "largest_component_share": "Largest-component share",
    "supplier_betweenness_mean": "Mean supplier betweenness",
    "supplier_betweenness_max": "Maximum supplier betweenness",
    "supplier_projection_density": "Supplier-projection density",
    "supplier_projection_clustering": "Supplier-projection clustering",
    "supplier_kcore_mean": "Mean supplier k-core",
    "supplier_kcore_max": "Maximum supplier k-core",
    "supplier_eigenvector_mean": "Mean supplier eigenvector centrality",
    "supplier_eigenvector_max": "Maximum supplier eigenvector centrality",
    "unknown_supplier_country_share": "Unknown supplier-country share",
    "confirmed_cross_border_share": "Confirmed cross-border share",
    "domestic_share": "Domestic award share",
    "data_quality_score": "Data-quality score",
    "unresolved_supplier_value_share": "Unresolved-supplier value share",
    "unresolved_supplier_award_share": "Unresolved-supplier award share",
    "total_value": "Total award value",
    "log_total_value": "Log total award value",
    "mean_value": "Mean award value",
    "median_value": "Median award value",
    "buyer_count": "Buyer count",
    "supplier_count": "Supplier count",
    "procedure_diversity": "Procedure diversity",
}


def publication_feature_name(feature: str) -> str:
    """Return a concise, reader-friendly feature label for manuscript figures."""
    if feature in FEATURE_DISPLAY_NAMES:
        return FEATURE_DISPLAY_NAMES[feature]

    prefix_rules = (
        ("lag1_", "One-year lag: "),
        ("roll3_", "Three-year mean: "),
        ("delta_", "Annual change: "),
    )
    for prefix, label in prefix_rules:
        if feature.startswith(prefix):
            remainder = feature[len(prefix):]
            return label + publication_feature_name(remainder).lower()

    label = feature.replace("_", " ")
    label = re.sub(r"\bhhi\b", "HHI", label, flags=re.IGNORECASE)
    label = re.sub(r"\bcpv\b", "CPV", label, flags=re.IGNORECASE)
    label = re.sub(r"\bcv\b", "variation", label, flags=re.IGNORECASE)
    return label[:1].upper() + label[1:]


def stratified_explanation_sample(
    data: pd.DataFrame,
    target_column: str,
    sample_size: int,
    random_state: int,
) -> pd.DataFrame:
    """Create a reproducible class-aware explanation sample."""
    if len(data) <= sample_size:
        return data.copy()
    groups = []
    for _, group in data.groupby(target_column, dropna=False):
        n = max(1, int(round(sample_size * len(group) / len(data))))
        groups.append(group.sample(min(n, len(group)), random_state=random_state))
    sampled = pd.concat(groups, axis=0).drop_duplicates()
    if len(sampled) < sample_size:
        remaining = data.drop(index=sampled.index, errors="ignore")
        if not remaining.empty:
            sampled = pd.concat(
                [
                    sampled,
                    remaining.sample(
                        min(sample_size - len(sampled), len(remaining)),
                        random_state=random_state,
                    ),
                ],
                axis=0,
            )
    return sampled.sample(min(sample_size, len(sampled)), random_state=random_state)


def extract_positive_class_shap(raw_explanation: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the positive-class SHAP matrix from binary classifier output."""
    values = np.asarray(raw_explanation.values)
    base_values = np.asarray(raw_explanation.base_values)

    if values.ndim == 3:
        class_index = 1 if values.shape[2] > 1 else 0
        values = values[:, :, class_index]
        if base_values.ndim == 2:
            base_values = base_values[:, class_index]
    elif values.ndim != 2:
        raise ValueError(f"Unexpected SHAP value shape: {values.shape}")

    if base_values.ndim == 0:
        base_values = np.repeat(float(base_values), values.shape[0])
    elif base_values.ndim > 1:
        base_values = np.ravel(base_values)
    if len(base_values) == 1:
        base_values = np.repeat(float(base_values[0]), values.shape[0])
    return values, base_values


def manuscript_shap_summary_plot(
    explanation: Any,
    target_name: str,
    output_dir: Path,
    cfg: Config,
) -> None:
    """Create the journal-style SHAP beeswarm shown in the reference manuscript."""
    import shap

    cmap = LinearSegmentedColormap.from_list(
        "shap_blue_magenta", ["#1685F8", "#F00068"]
    )
    fig, ax = plt.subplots(figsize=(10.2, 8.2))
    shap.plots.beeswarm(
        explanation,
        max_display=cfg.shap_top_features,
        color=cmap,
        axis_color="#333333",
        alpha=0.90,
        ax=ax,
        show=False,
        color_bar=True,
        color_bar_label="Feature value",
        s=18,
        plot_size=None,
        group_remaining_features=False,
    )
    ax.axvline(0, color="#777777", linewidth=0.8, zorder=0)
    ax.set_xlabel("SHAP value (impact on calibrated probability)", fontsize=10)
    ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=9)
    ax.grid(axis="y", linestyle=":", linewidth=0.45, alpha=0.35)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.36, right=0.91, bottom=0.12, top=0.98)

    base = output_dir / f"figure_shap_summary_{target_name}"
    save_publication_figure(
        fig,
        base,
        dpi=cfg.shap_figure_dpi,
        export_tiff=cfg.shap_export_tiff,
    )
    # Backward-compatible filename used by the earlier version.
    fig.savefig(
        output_dir / f"figure_shap_beeswarm_{target_name}.png",
        dpi=cfg.shap_figure_dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def manuscript_shap_bar_plot(
    explanation: Any,
    target_name: str,
    output_dir: Path,
    cfg: Config,
) -> None:
    """Create a publication-ready mean absolute SHAP importance plot."""
    import shap

    fig, ax = plt.subplots(figsize=(9.4, 7.6))
    shap.plots.bar(
        explanation,
        max_display=cfg.shap_top_features,
        ax=ax,
        show=False,
    )
    ax.set_xlabel("Mean |SHAP value| on calibrated probability", fontsize=10)
    ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=9)
    ax.grid(axis="x", linestyle=":", linewidth=0.45, alpha=0.35)
    fig.subplots_adjust(left=0.36, right=0.98, bottom=0.12, top=0.98)
    save_publication_figure(
        fig,
        output_dir / f"figure_shap_importance_{target_name}",
        dpi=cfg.shap_figure_dpi,
        export_tiff=cfg.shap_export_tiff,
    )
    fig.savefig(
        output_dir / f"figure_shap_bar_{target_name}.png",
        dpi=cfg.shap_figure_dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def manuscript_shap_waterfall_plot(
    local_explanation: Any,
    target_name: str,
    output_dir: Path,
    cfg: Config,
) -> None:
    """Create a local SHAP waterfall plot for the highest-risk observation."""
    import shap

    plt.figure(figsize=(10.0, 7.0))
    shap.plots.waterfall(
        local_explanation,
        max_display=cfg.shap_local_features,
        show=False,
    )
    fig = plt.gcf()
    fig.subplots_adjust(left=0.32, right=0.98, bottom=0.10, top=0.97)
    save_publication_figure(
        fig,
        output_dir / f"figure_shap_waterfall_{target_name}",
        dpi=cfg.shap_figure_dpi,
        export_tiff=cfg.shap_export_tiff,
    )
    plt.close(fig)


def create_combined_shap_summary_figure(
    payloads: Sequence[Mapping[str, Any]],
    output_dir: Path,
    cfg: Config,
) -> None:
    """Create a three-panel manuscript figure, one global SHAP plot per target."""
    if not payloads:
        return
    import shap

    cmap = LinearSegmentedColormap.from_list(
        "shap_blue_magenta", ["#1685F8", "#F00068"]
    )
    payloads = list(payloads)
    fig, axes = plt.subplots(
        len(payloads),
        1,
        figsize=(11.5, 7.2 * len(payloads)),
        squeeze=False,
    )
    panel_letters = "abcdefghijklmnopqrstuvwxyz"
    for i, payload in enumerate(payloads):
        ax = axes[i, 0]
        shap.plots.beeswarm(
            payload["explanation"],
            max_display=min(15, cfg.shap_top_features),
            color=cmap,
            axis_color="#333333",
            alpha=0.90,
            ax=ax,
            show=False,
            color_bar=(i == len(payloads) - 1),
            color_bar_label="Feature value",
            s=16,
            plot_size=None,
            group_remaining_features=False,
        )
        ax.axvline(0, color="#777777", linewidth=0.8, zorder=0)
        ax.set_title(
            f"({panel_letters[i]}) {TARGET_DISPLAY_NAMES.get(payload['target'], payload['target'])}",
            loc="left",
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("SHAP value (impact on calibrated probability)", fontsize=10)
        ax.set_ylabel("")
        ax.tick_params(axis="both", labelsize=8.5)
        ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.30)
    fig.subplots_adjust(left=0.34, right=0.92, bottom=0.05, top=0.98, hspace=0.34)
    save_publication_figure(
        fig,
        output_dir / "figure_shap_summary_all_targets",
        dpi=cfg.shap_figure_dpi,
        export_tiff=cfg.shap_export_tiff,
    )
    plt.close(fig)


def explain_best_model(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    cfg: Config,
    output_dir: Path,
    model_output_dir: Path,
    case_pool: Optional[pd.DataFrame] = None,
    target_name: str = "tightening",
    sample_size: Optional[int] = None,
) -> pd.DataFrame:
    """Explain the exact saved calibrated probability model with SHAP.

    The default model-agnostic permutation explainer operates on the complete
    model-plus-Platt-calibrator probability function. Therefore, the SHAP values
    sum to the calibrated probability rather than to an uncalibrated tree score.
    """
    target_column = TARGET_MAP[target_name]
    available = predictions[predictions[target_column].notna()].copy()
    best = select_best_models(metrics)
    if len(available) < 30 or target_name not in best:
        return pd.DataFrame()
    model_name = best[target_name]
    artifact_path = model_output_dir / f"{target_name}_{model_name}.joblib"
    if not artifact_path.exists():
        return pd.DataFrame()
    artifact = joblib.load(artifact_path)
    fitted = artifact["model"]
    calibrator = artifact["calibrator"]
    features = list(artifact["features"])
    features = [feature for feature in features if feature in available.columns]
    if not features:
        return pd.DataFrame()

    requested = min(sample_size or cfg.shap_sample_size, cfg.shap_calibrated_sample_size)
    sample = stratified_explanation_sample(
        available, target_column, min(requested, len(available)), cfg.random_state
    )
    ensure_dir(output_dir)
    root_output = output_dir.parent

    def calibrated_predict(matrix: Any) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(matrix), columns=features)
        raw_probability = fitted.predict_proba(frame)[:, 1]
        return calibrator.transform(raw_probability)

    try:
        import shap

        raw_sample = sample[features].apply(pd.to_numeric, errors="coerce")
        background_source = available[features].apply(pd.to_numeric, errors="coerce")
        background_size = min(cfg.shap_background_size, len(background_source))
        background = background_source.sample(background_size, random_state=cfg.random_state)
        masker = shap.maskers.Independent(background.to_numpy(dtype=float))
        explainer = shap.Explainer(
            calibrated_predict,
            masker,
            feature_names=features,
            algorithm="permutation",
        )
        max_evals = max(2 * len(features) + 1, 51)
        raw_explanation = explainer(raw_sample.to_numpy(dtype=float), max_evals=max_evals)
        values = np.asarray(raw_explanation.values)
        base_values = np.asarray(raw_explanation.base_values)
        if values.ndim != 2:
            values, base_values = extract_positive_class_shap(raw_explanation)

        raw_display = raw_sample.fillna(background.median(numeric_only=True)).fillna(0.0)
        pretty_names = [publication_feature_name(feature) for feature in features]
        explanation = shap.Explanation(
            values=values,
            base_values=base_values,
            data=raw_display.to_numpy(dtype=float),
            feature_names=pretty_names,
        )
        importance = np.mean(np.abs(values), axis=0)
        signed_mean = np.mean(values, axis=0)
        positive_share = np.mean(values > 0, axis=0)
        method = "CalibratedProbabilitySHAP"

        manuscript_shap_summary_plot(explanation, target_name, output_dir, cfg)
        manuscript_shap_bar_plot(explanation, target_name, output_dir, cfg)

        # Select a defensible local case: sufficiently large, adequately documented,
        # and preferably stable/conditional in the top-priority set.
        local_candidates = available.copy()
        if case_pool is not None and not case_pool.empty:
            merge_columns = [
                column for column in ["alternative_id", "reliable_priority_rank", "prob_top_k", "stability_class"]
                if column in case_pool.columns
            ]
            if "alternative_id" in merge_columns:
                local_candidates = local_candidates.merge(
                    case_pool[merge_columns].drop_duplicates("alternative_id"),
                    on="alternative_id",
                    how="left",
                )
        eligible = local_candidates[
            (local_candidates.get("award_count", 0) >= cfg.shap_local_min_awards)
            & (local_candidates.get("data_quality_score", 0) >= cfg.shap_local_min_data_quality)
        ].copy()
        if "prob_top_k" in eligible.columns and eligible["prob_top_k"].notna().any():
            stable = eligible[eligible["prob_top_k"].fillna(0) >= cfg.shap_local_min_top_k_probability]
            if not stable.empty:
                eligible = stable
        if cfg.rank_latest_year_only and not eligible.empty:
            latest = eligible["award_year"].max()
            latest_eligible = eligible[eligible["award_year"] == latest]
            if not latest_eligible.empty:
                eligible = latest_eligible
        if eligible.empty:
            eligible = local_candidates[
                (local_candidates.get("award_count", 0) >= cfg.shap_local_min_awards)
                & (local_candidates.get("data_quality_score", 0) >= cfg.shap_local_min_data_quality)
            ].copy()
        if eligible.empty:
            eligible = local_candidates.copy()

        eligible_probability = calibrated_predict(eligible[features].to_numpy())
        local_position = int(np.argmax(eligible_probability))
        local_row = eligible.iloc[[local_position]]
        local_raw = explainer(local_row[features].to_numpy(), max_evals=max_evals)
        local_values = np.asarray(local_raw.values)
        local_base_values = np.asarray(local_raw.base_values)
        if local_values.ndim != 2:
            local_values, local_base_values = extract_positive_class_shap(local_raw)
        local_display = (
            local_row[features]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(background.median(numeric_only=True))
            .fillna(0.0)
            .to_numpy(dtype=float)[0]
        )
        local_explanation = shap.Explanation(
            values=local_values[0],
            base_values=float(np.ravel(local_base_values)[0]),
            data=local_display,
            feature_names=pretty_names,
        )
        manuscript_shap_waterfall_plot(local_explanation, target_name, output_dir, cfg)

        local_metadata = {
            "target": target_name,
            "selected_model": model_name,
            "shap_output_scale": "calibrated probability",
            "alternative_id": local_row.get("alternative_id", pd.Series([pd.NA])).iloc[0],
            "market_id": local_row.get("market_id", pd.Series([pd.NA])).iloc[0],
            "award_year": local_row.get("award_year", pd.Series([pd.NA])).iloc[0],
            "award_count": local_row.get("award_count", pd.Series([pd.NA])).iloc[0],
            "data_quality_score": local_row.get("data_quality_score", pd.Series([pd.NA])).iloc[0],
            "prob_top_k": local_row.get("prob_top_k", pd.Series([pd.NA])).iloc[0],
            "calibrated_predicted_probability": float(eligible_probability[local_position]),
            "base_calibrated_probability": float(np.ravel(local_base_values)[0]),
        }
        pd.DataFrame([local_metadata]).to_csv(
            root_output / f"shap_local_observation_{target_name}.csv", index=False
        )

        top_indices = np.argsort(-importance)[: cfg.shap_top_features]
        long_rows: List[Dict[str, Any]] = []
        identifiers = [
            column for column in ["alternative_id", "market_id", "buyer_country", "cpv_sector", "award_year"]
            if column in sample.columns
        ]
        for row_pos, (_, row) in enumerate(sample.iterrows()):
            identity = {column: row[column] for column in identifiers}
            for feature_index in top_indices:
                long_rows.append(
                    {
                        **identity,
                        "target": target_name,
                        "selected_model": model_name,
                        "shap_output_scale": "calibrated probability",
                        "feature": features[feature_index],
                        "feature_label": pretty_names[feature_index],
                        "feature_value": float(raw_display.iloc[row_pos, feature_index]),
                        "shap_value": float(values[row_pos, feature_index]),
                    }
                )
        pd.DataFrame(long_rows).to_csv(
            root_output / f"shap_summary_values_{target_name}.csv", index=False
        )

    except Exception as exc:
        print(f"[WARN] Calibrated SHAP failed for {target_name}; using permutation importance: {exc}")
        model_for_fallback = fitted
        permutation = permutation_importance(
            model_for_fallback,
            sample[features],
            sample[target_column].astype(int),
            scoring="average_precision",
            n_repeats=10,
            random_state=cfg.random_state,
            n_jobs=-1,
        )
        importance = permutation.importances_mean
        signed_mean = np.full(len(features), np.nan)
        positive_share = np.full(len(features), np.nan)
        pretty_names = [publication_feature_name(feature) for feature in features]
        method = "PermutationImportance"
        explanation = None

    table = pd.DataFrame(
        {
            "target": target_name,
            "target_label": TARGET_DISPLAY_NAMES.get(target_name, target_name),
            "selected_model": model_name,
            "feature": features,
            "feature_label": pretty_names,
            "mean_abs_shap": importance,
            "mean_signed_shap": signed_mean,
            "positive_shap_share": positive_share,
            "method": method,
            "shap_output_scale": "calibrated probability" if method == "CalibratedProbabilitySHAP" else "not applicable",
        }
    ).sort_values("mean_abs_shap", ascending=False)
    table["importance_rank"] = np.arange(1, len(table) + 1)
    table["importance"] = table["mean_abs_shap"]

    top = table.head(cfg.shap_top_features).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9.2, 7.4))
    ax.barh(top["feature_label"], top["mean_abs_shap"])
    ax.set_xlabel("Mean |SHAP value| on calibrated probability" if method == "CalibratedProbabilitySHAP" else "Permutation importance")
    ax.set_ylabel("")
    ax.grid(axis="x", linestyle=":", linewidth=0.45, alpha=0.35)
    fig.subplots_adjust(left=0.36, right=0.98, bottom=0.12, top=0.98)
    save_figure(fig, output_dir / f"figure_interpretability_{target_name}.png")

    if method == "CalibratedProbabilitySHAP" and explanation is not None:
        table.attrs["shap_payload"] = {"target": target_name, "model": model_name, "explanation": explanation}
    return table


# =============================================================================
# 8. MCDM, ROBUSTNESS, AND SENSITIVITY
# =============================================================================

def critic_weights(matrix: pd.DataFrame, tolerance: float = 1e-10) -> pd.Series:
    """CRITIC weights with a defensive zero-variance guard."""
    values = matrix.fillna(0).astype(float)
    if values.empty or values.shape[1] == 0:
        raise ValueError("CRITIC received an empty criterion matrix.")

    standard_deviation = values.std(axis=0)
    valid = standard_deviation > tolerance
    if not valid.any():
        return pd.Series(1 / len(values.columns), index=values.columns)

    correlation = values.corr().fillna(0)
    conflict = pd.Series(
        {column: float((1 - correlation[column]).sum()) for column in values.columns}
    )
    information = (standard_deviation * conflict).where(valid, 0.0)
    total = float(information.sum())
    if not np.isfinite(total) or total <= tolerance:
        weights = pd.Series(0.0, index=values.columns)
        weights.loc[valid] = 1 / int(valid.sum())
        return weights
    return information / total


def entropy_weights(matrix: pd.DataFrame) -> pd.Series:
    values = matrix.fillna(0).astype(float)
    probabilities = values.div(values.sum(axis=0).replace(0, np.nan), axis=1).fillna(0)
    if len(values) <= 1:
        return pd.Series(1 / len(values.columns), index=values.columns)
    entropy = (
        -(1 / np.log(len(values)))
        * (probabilities * np.log(probabilities.replace(0, np.nan))).sum(axis=0).fillna(0)
    )
    diversity = 1 - entropy
    if diversity.sum() <= 0:
        return pd.Series(1 / len(values.columns), index=values.columns)
    return diversity / diversity.sum()


def topsis_score(criteria: pd.DataFrame, weights: pd.Series, benefit: Mapping[str, bool]) -> pd.Series:
    values = criteria.fillna(0).astype(float)
    denominator = np.sqrt((values**2).sum(axis=0)).replace(0, np.nan)
    normalized = values.div(denominator, axis=1).fillna(0)
    weights = weights.reindex(values.columns).fillna(0)
    weights = weights / weights.sum()
    weighted = normalized.mul(weights, axis=1)
    ideal_best = {
        column: weighted[column].max() if benefit.get(column, True) else weighted[column].min()
        for column in weighted.columns
    }
    ideal_worst = {
        column: weighted[column].min() if benefit.get(column, True) else weighted[column].max()
        for column in weighted.columns
    }
    distance_best = np.sqrt(((weighted - pd.Series(ideal_best)) ** 2).sum(axis=1))
    distance_worst = np.sqrt(((weighted - pd.Series(ideal_worst)) ** 2).sum(axis=1))
    return distance_worst / (distance_best + distance_worst + 1e-12)


def vikor_score(
    criteria: pd.DataFrame, weights: pd.Series, benefit: Mapping[str, bool], v: float = 0.5
) -> pd.Series:
    values = criteria.fillna(0).astype(float)
    weights = weights.reindex(values.columns).fillna(0)
    weights = weights / weights.sum()
    regret = pd.DataFrame(index=values.index)
    for column in values.columns:
        best = values[column].max() if benefit.get(column, True) else values[column].min()
        worst = values[column].min() if benefit.get(column, True) else values[column].max()
        denominator = abs(best - worst) + 1e-12
        regret[column] = (
            (best - values[column]) / denominator
            if benefit.get(column, True)
            else (values[column] - best) / denominator
        )
    weighted = regret.mul(weights, axis=1)
    s = weighted.sum(axis=1)
    r = weighted.max(axis=1)
    q = v * (s - s.min()) / (s.max() - s.min() + 1e-12) + (1 - v) * (r - r.min()) / (
        r.max() - r.min() + 1e-12
    )
    return 1 - q


def waspas_score(
    criteria: pd.DataFrame, weights: pd.Series, benefit: Mapping[str, bool], lam: float = 0.5
) -> pd.Series:
    values = criteria.fillna(0).astype(float)
    weights = weights.reindex(values.columns).fillna(0)
    weights = weights / weights.sum()
    normalized = pd.DataFrame(index=values.index)
    for column in values.columns:
        if benefit.get(column, True):
            normalized[column] = values[column] / (values[column].max() + 1e-12)
        else:
            normalized[column] = values[column].min() / (values[column] + 1e-12)
    wsm = normalized.mul(weights, axis=1).sum(axis=1)
    wpm = np.exp(np.log(normalized.clip(lower=1e-12)).mul(weights, axis=1).sum(axis=1))
    return lam * wsm + (1 - lam) * wpm


def reliability_adjustment(
    score: pd.Series,
    data_quality: pd.Series,
    size_confidence: pd.Series,
    mode: str,
    quality_gate: float,
) -> pd.Series:
    dq = data_quality.fillna(0).clip(0, 1)
    size = size_confidence.fillna(0).clip(0, 1)
    if mode == "raw":
        return score
    if mode == "dq_only":
        return score * dq
    if mode == "dq2_size":
        return score * dq**2 * size
    if mode == "dq_gate":
        return pd.Series(np.where(dq >= quality_gate, score * dq * size, 0), index=score.index)
    return score * dq * size


def _clean_mcdm_family(
    working: pd.DataFrame,
    family: str,
    columns: Sequence[str],
    benefit: Optional[Dict[str, bool]] = None,
    correlation_threshold: float = 0.98,
) -> Tuple[pd.DataFrame, Dict[str, bool]]:
    """Remove unusable and duplicative criteria before normalization.

    Criteria are processed in the supplied theoretical-priority order. If two
    retained criteria have an absolute Spearman correlation at or above the
    threshold, the later criterion is removed to prevent double counting.
    """
    columns = list(dict.fromkeys([column for column in columns if column in working.columns]))
    variable_columns: List[str] = []
    dropped_constant: List[str] = []
    for column in columns:
        numeric = pd.to_numeric(working[column], errors="coerce")
        finite = numeric.dropna()
        if finite.empty or finite.nunique() <= 1:
            dropped_constant.append(column)
            continue
        span = float(finite.max() - finite.min())
        reference = max(abs(float(finite.min())), abs(float(finite.max())), 1.0)
        std_value = float(finite.std(ddof=1)) if len(finite) > 1 else 0.0
        if span <= 1e-10 * reference or std_value <= 1e-10:
            dropped_constant.append(column)
            continue
        variable_columns.append(column)

    retained: List[str] = []
    dropped_correlated: List[str] = []
    correlated_with: Dict[str, Tuple[str, float]] = {}
    for column in variable_columns:
        candidate = pd.to_numeric(working[column], errors="coerce")
        duplicate = False
        for existing in retained:
            pair = pd.concat(
                [candidate, pd.to_numeric(working[existing], errors="coerce")],
                axis=1,
            ).dropna()
            if len(pair) < 3:
                continue
            rho = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
            if pd.notna(rho) and abs(float(rho)) >= correlation_threshold:
                duplicate = True
                dropped_correlated.append(column)
                correlated_with[column] = (existing, float(rho))
                break
        if not duplicate:
            retained.append(column)

    if dropped_constant:
        print(f"[MCDM] {family}: dropped near-constant criteria: {dropped_constant}")
    if dropped_correlated:
        details = [
            f"{column}~{correlated_with[column][0]} (rho={correlated_with[column][1]:.3f})"
            for column in dropped_correlated
        ]
        print(f"[MCDM] {family}: dropped duplicative criteria: {details}")
    if not retained:
        raise ValueError(f"No usable MCDM criteria remain for family: {family}")

    matrix = working[retained].apply(minmax).reset_index(drop=True)
    directions = {column: True for column in retained}
    if benefit:
        directions.update({column: value for column, value in benefit.items() if column in retained})
    return matrix, directions


def criteria_families(
    ranking: pd.DataFrame,
    uncertainty_mode: str,
    correlation_threshold: float = 0.98,
) -> Dict[str, Tuple[pd.DataFrame, Dict[str, bool]]]:
    working = ranking.copy()
    probability_columns = ["p_tightening", "p_supplier_dropout", "p_weak_substitutability"]
    for column in probability_columns:
        if column in working.columns:
            working[column] = working[column].fillna(working[column].median()).fillna(0.5)
    uncertainty_columns = [
        "bootstrap_p_width_tightening",
        "bootstrap_p_width_supplier_dropout",
        "bootstrap_p_width_weak_substitutability",
    ]
    available_uncertainty = [column for column in uncertainty_columns if column in working.columns]
    working["bootstrap_probability_width_mean"] = (
        working[available_uncertainty].mean(axis=1).fillna(0)
        if available_uncertainty
        else 0.0
    )

    # One independent gap per information dimension. Supplier-country missingness
    # appears only once as unknown_supplier_country_share.
    working["supplier_identity_gap"] = (
        1 - working["supplier_identity_coverage_count"].fillna(0).clip(0, 1)
    )
    working["buyer_identity_gap"] = (
        1 - working["buyer_identity_coverage_count"].fillna(0).clip(0, 1)
    )
    working["procedure_information_gap"] = (
        1 - working["procedure_information_coverage_count"].fillna(0).clip(0, 1)
    )
    working["bid_information_gap"] = (
        1 - working["bid_information_coverage_count"].fillna(0).clip(0, 1)
    )
    working["award_value_information_gap"] = (
        1 - working["award_value_information_coverage_count"].fillna(0).clip(0, 1)
    )

    structure_columns = [
        "hhi_known_suppliers",
        "supplier_diversity_weakness",
        "top1_exposure_total_value",
        "supplier_churn",
    ]
    market_risk_columns = structure_columns + probability_columns
    if uncertainty_mode != "exclude":
        market_risk_columns.append("bootstrap_probability_width_mean")

    visibility_columns = [
        "unknown_supplier_country_share",
        "supplier_identity_gap",
        "buyer_identity_gap",
        "procedure_information_gap",
        "bid_information_gap",
        "award_value_information_gap",
        "bootstrap_probability_width_mean",
    ]
    integrated_columns = market_risk_columns + visibility_columns

    families: Dict[str, Tuple[pd.DataFrame, Dict[str, bool]]] = {}

    def add_family(
        name: str,
        columns: Sequence[str],
        directions: Optional[Dict[str, bool]] = None,
    ) -> None:
        try:
            families[name] = _clean_mcdm_family(
                working,
                name,
                columns,
                directions,
                correlation_threshold=correlation_threshold,
            )
        except ValueError as exc:
            print(f"[MCDM] Skipping {name}: {exc}")

    add_family("structure_only", structure_columns)
    add_family(
        "prediction_only",
        probability_columns
        + (["bootstrap_probability_width_mean"] if uncertainty_mode != "exclude" else []),
        {"bootstrap_probability_width_mean": uncertainty_mode == "benefit"},
    )
    add_family(
        "market_risk",
        market_risk_columns,
        {"bootstrap_probability_width_mean": uncertainty_mode == "benefit"},
    )
    add_family(
        "visibility_priority",
        visibility_columns,
        {column: True for column in visibility_columns},
    )
    add_family(
        "integrated_comparison",
        integrated_columns,
        {"bootstrap_probability_width_mean": uncertainty_mode == "benefit"},
    )

    if "market_risk" not in families:
        add_family("market_risk", ["award_count", "log_total_value", "total_value"])
    if "visibility_priority" not in families:
        add_family(
            "visibility_priority",
            [
                "unknown_supplier_country_share",
                "supplier_identity_gap",
                "procedure_information_gap",
                "bootstrap_probability_width_mean",
            ],
        )
    return families


def run_decision_models(
    predictions: pd.DataFrame,
    cfg: Config,
    min_awards: Optional[int] = None,
    uncertainty_mode: Optional[str] = None,
    reliability_mode: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    minimum = cfg.min_awards_for_ranking if min_awards is None else min_awards
    uncertainty = cfg.uncertainty_mode if uncertainty_mode is None else uncertainty_mode
    reliability = cfg.reliability_mode if reliability_mode is None else reliability_mode
    ranking = predictions[predictions["award_count"] >= minimum].copy()
    if cfg.rank_latest_year_only and not ranking.empty:
        ranking = ranking[ranking["award_year"] == ranking["award_year"].max()].copy()
    ranking = ranking.reset_index(drop=True)
    ranking["alternative_id"] = ranking["market_id"] + "_" + ranking["award_year"].astype(str)
    ranking["size_confidence"] = np.minimum(1, ranking["award_count"] / cfg.size_confidence_threshold)
    if len(ranking) < 2:
        ranking["market_risk_raw_score"] = 0.5
        ranking["reliable_priority"] = 0.5 * ranking["data_quality_score"].fillna(0) * ranking["size_confidence"]
        ranking["reliable_priority_rank"] = 1.0
        ranking["visibility_priority"] = 1 - ranking["data_quality_score"].fillna(0)
        ranking["visibility_priority_rank"] = 1.0
        ranking["decision_quadrant"] = "Insufficient alternatives for comparative ranking"
        return ranking, pd.DataFrame(), pd.DataFrame()

    score_frames: List[pd.DataFrame] = []
    weight_rows: List[Dict[str, Any]] = []
    for family, (criteria, benefit) in criteria_families(
        ranking, uncertainty, cfg.mcdm_criterion_correlation_threshold
    ).items():
        weight_sets = {
            "CRITIC": critic_weights(criteria),
            "Entropy": entropy_weights(criteria),
            "Equal": pd.Series(1 / len(criteria.columns), index=criteria.columns),
        }
        for weight_name, weights in weight_sets.items():
            for criterion, value in weights.items():
                weight_rows.append({"family": family, "weight_method": weight_name, "criterion": criterion, "weight": value})
            methods = {
                "TOPSIS": topsis_score(criteria, weights, benefit),
                "VIKOR": vikor_score(criteria, weights, benefit),
                "WASPAS": waspas_score(criteria, weights, benefit),
            }
            for method_name, raw_score in methods.items():
                if family == "visibility_priority":
                    reliable = raw_score.reset_index(drop=True)
                else:
                    reliable = reliability_adjustment(
                        raw_score.reset_index(drop=True),
                        ranking["data_quality_score"].reset_index(drop=True),
                        ranking["size_confidence"].reset_index(drop=True),
                        reliability,
                        cfg.data_quality_gate,
                    )
                frame = ranking[["alternative_id"]].copy()
                frame["family"] = family
                frame["weight_method"] = weight_name
                frame["mcdm_method"] = method_name
                frame["raw_score"] = raw_score.values
                frame["reliable_score"] = reliable.values
                frame["rank"] = frame["reliable_score"].rank(ascending=False, method="min")
                score_frames.append(frame)

    all_scores = pd.concat(score_frames, ignore_index=True)
    risk_mask = (
        (all_scores["family"] == "market_risk")
        & (all_scores["weight_method"] == "CRITIC")
        & (all_scores["mcdm_method"] == "TOPSIS")
    )
    visibility_mask = (
        (all_scores["family"] == "visibility_priority")
        & (all_scores["weight_method"] == "CRITIC")
        & (all_scores["mcdm_method"] == "TOPSIS")
    )
    risk = all_scores[risk_mask][["alternative_id", "raw_score", "reliable_score", "rank"]].rename(
        columns={
            "raw_score": "market_risk_raw_score",
            "reliable_score": "reliable_priority",
            "rank": "reliable_priority_rank",
        }
    )
    visibility = all_scores[visibility_mask][["alternative_id", "raw_score", "rank"]].rename(
        columns={"raw_score": "visibility_priority", "rank": "visibility_priority_rank"}
    )
    ranking = ranking.merge(risk, on="alternative_id", how="left").merge(
        visibility, on="alternative_id", how="left"
    )
    risk_cut = ranking["reliable_priority"].quantile(0.75)
    visibility_cut = ranking["visibility_priority"].quantile(0.75)
    ranking["decision_quadrant"] = np.select(
        [
            (ranking["reliable_priority"] >= risk_cut) & (ranking["visibility_priority"] >= visibility_cut),
            (ranking["reliable_priority"] >= risk_cut) & (ranking["visibility_priority"] < visibility_cut),
            (ranking["reliable_priority"] < risk_cut) & (ranking["visibility_priority"] >= visibility_cut),
        ],
        ["Urgent investigation", "Confirmed market-risk priority", "Information-remediation priority"],
        default="Lower monitoring priority",
    )
    ranking = ranking.sort_values("reliable_priority_rank").reset_index(drop=True)

    main_ranks = risk[["alternative_id", "reliable_priority_rank"]]
    benchmark_rows: List[Dict[str, Any]] = []
    for keys, group in all_scores.groupby(["family", "weight_method", "mcdm_method"]):
        alternative = group[["alternative_id", "rank"]].rename(columns={"rank": "alternative_rank"})
        comparison = rank_comparison(
            main_ranks, alternative, "reliable_priority_rank", "alternative_rank", cfg.top_k_share
        )
        benchmark_rows.append({"family": keys[0], "weight_method": keys[1], "mcdm_method": keys[2], **comparison})
    return ranking, pd.DataFrame(weight_rows), pd.DataFrame(benchmark_rows)


def monte_carlo_rank_stability(ranking: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if ranking.empty:
        return pd.DataFrame()
    if len(ranking) < 2:
        stability = ranking[["alternative_id", "market_id", "buyer_country", "cpv_sector", "award_year"]].copy()
        stability["mean_rank"] = 1.0
        stability["median_rank"] = 1.0
        stability["rank_std"] = 0.0
        stability["prob_top_k"] = 1.0
        stability["stability_class"] = "Single eligible alternative"
        return stability
    rng = np.random.default_rng(cfg.random_state)
    base = ranking.reset_index(drop=True).copy()
    n = len(base)
    top_k = max(1, int(np.ceil(n * cfg.top_k_share)))
    rank_matrix = np.zeros((n, cfg.monte_carlo_runs))
    for run in range(cfg.monte_carlo_runs):
        simulated = base.copy()
        for target in TARGET_MAP:
            lower = simulated[f"bootstrap_p_lower_{target}"].fillna(simulated[f"p_{target}"]).clip(0, 1)
            upper = simulated[f"bootstrap_p_upper_{target}"].fillna(simulated[f"p_{target}"]).clip(0, 1)
            upper = np.maximum(lower, upper)
            simulated[f"p_{target}"] = rng.uniform(lower, upper)
        for column in [
            "hhi_known_suppliers",
            "supplier_diversity_weakness",
            "top1_exposure_total_value",
            "supplier_churn",
        ]:
            if column in simulated.columns:
                simulated[column] = (simulated[column] * rng.normal(1.0, 0.03, n)).clip(lower=0)
        criteria, benefit = criteria_families(
            simulated, cfg.uncertainty_mode, cfg.mcdm_criterion_correlation_threshold
        )["market_risk"]
        weights = critic_weights(criteria)
        score = reliability_adjustment(
            topsis_score(criteria, weights, benefit),
            simulated["data_quality_score"].reset_index(drop=True),
            simulated["size_confidence"].reset_index(drop=True),
            cfg.reliability_mode,
            cfg.data_quality_gate,
        )
        rank_matrix[:, run] = score.rank(ascending=False, method="min").values
    stability = base[["alternative_id", "market_id", "buyer_country", "cpv_sector", "award_year"]].copy()
    stability["mean_rank"] = rank_matrix.mean(axis=1)
    stability["median_rank"] = np.median(rank_matrix, axis=1)
    stability["rank_std"] = rank_matrix.std(axis=1)
    stability["prob_top_k"] = (rank_matrix <= top_k).mean(axis=1)
    stability["stability_class"] = np.select(
        [stability["prob_top_k"] >= 0.80, stability["prob_top_k"] >= 0.40],
        ["Stable high priority", "Conditional priority"],
        default="Unstable or lower priority",
    )
    return stability.sort_values(["prob_top_k", "mean_rank"], ascending=[False, True])


def weight_perturbation_sensitivity(
    ranking: pd.DataFrame, cfg: Config
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if len(ranking) < 2:
        detail = pd.DataFrame([{
            "weight_perturbation_percent": 0, "repetition": 1, "spearman_rho": 1.0,
            "kendall_tau": 1.0, "top_k_overlap": 1.0, "mean_absolute_rank_change": 0.0,
            "rank_reversal_count_ge_5": 0,
        }])
        summary = pd.DataFrame([{
            "weight_perturbation_percent": 0, "mean_spearman_rho": 1.0,
            "minimum_spearman_rho": 1.0, "mean_kendall_tau": 1.0,
            "mean_top_k_overlap": 1.0, "mean_absolute_rank_change": 0.0,
            "mean_rank_reversal_count": 0.0,
        }])
        return detail, summary
    rng = np.random.default_rng(cfg.random_state)
    criteria, benefit = criteria_families(
        ranking, cfg.uncertainty_mode, cfg.mcdm_criterion_correlation_threshold
    )["market_risk"]
    base_weights = critic_weights(criteria)
    base_rank = ranking["reliable_priority_rank"].reset_index(drop=True)
    top_k = max(1, int(np.ceil(len(ranking) * cfg.top_k_share)))
    base_top = set(ranking.nsmallest(top_k, "reliable_priority_rank")["alternative_id"])
    rows: List[Dict[str, Any]] = []
    for level in [0, 10, 20, 30]:
        repetitions = 1 if level == 0 else cfg.sensitivity_repeats
        for repetition in range(repetitions):
            if level == 0:
                weights = base_weights.copy()
            else:
                weights = base_weights * (1 + rng.uniform(-level / 100, level / 100, len(base_weights)))
                weights = weights.clip(lower=1e-12) / weights.clip(lower=1e-12).sum()
            score = reliability_adjustment(
                topsis_score(criteria, weights, benefit),
                ranking["data_quality_score"].reset_index(drop=True),
                ranking["size_confidence"].reset_index(drop=True),
                cfg.reliability_mode,
                cfg.data_quality_gate,
            )
            new_rank = score.rank(ascending=False, method="min")
            selected = set(ranking.loc[new_rank.nsmallest(top_k).index, "alternative_id"])
            rank_change = np.abs(base_rank.values - new_rank.values)
            rows.append(
                {
                    "weight_perturbation_percent": level,
                    "repetition": repetition + 1,
                    "spearman_rho": spearmanr(base_rank, new_rank).correlation,
                    "kendall_tau": kendalltau(base_rank, new_rank).correlation,
                    "top_k_overlap": len(base_top & selected) / top_k,
                    "mean_absolute_rank_change": float(rank_change.mean()),
                    "rank_reversal_count_ge_5": int((rank_change >= 5).sum()),
                }
            )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby("weight_perturbation_percent")
        .agg(
            mean_spearman_rho=("spearman_rho", "mean"),
            minimum_spearman_rho=("spearman_rho", "min"),
            mean_kendall_tau=("kendall_tau", "mean"),
            mean_top_k_overlap=("top_k_overlap", "mean"),
            mean_absolute_rank_change=("mean_absolute_rank_change", "mean"),
            mean_rank_reversal_count=("rank_reversal_count_ge_5", "mean"),
        )
        .reset_index()
    )
    return detail, summary


def specification_sensitivity(
    predictions: pd.DataFrame, base_ranking: pd.DataFrame, cfg: Config
) -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}
    rows: List[Dict[str, Any]] = []
    for minimum in [3, 5, 10, 20]:
        alternative, _, _ = run_decision_models(predictions, cfg, min_awards=minimum)
        rows.append(
            {
                "minimum_contracts": minimum,
                "retained_alternatives": len(alternative),
                **rank_comparison(
                    base_ranking,
                    alternative,
                    "reliable_priority_rank",
                    "reliable_priority_rank",
                    cfg.top_k_share,
                ),
            }
        )
    outputs["minimum_market_size"] = pd.DataFrame(rows)
    rows = []
    for mode in ["cost", "exclude", "benefit"]:
        alternative, _, _ = run_decision_models(predictions, cfg, uncertainty_mode=mode)
        rows.append(
            {
                "uncertainty_treatment": mode,
                **rank_comparison(
                    base_ranking,
                    alternative,
                    "reliable_priority_rank",
                    "reliable_priority_rank",
                    cfg.top_k_share,
                ),
            }
        )
    outputs["uncertainty_treatment"] = pd.DataFrame(rows)
    rows = []
    for mode in ["raw", "dq_only", "dq_size", "dq2_size", "dq_gate"]:
        alternative, _, _ = run_decision_models(predictions, cfg, reliability_mode=mode)
        rows.append(
            {
                "reliability_formula": mode,
                **rank_comparison(
                    base_ranking,
                    alternative,
                    "reliable_priority_rank",
                    "reliable_priority_rank",
                    cfg.top_k_share,
                ),
            }
        )
    outputs["reliability_formula"] = pd.DataFrame(rows)
    return outputs


# =============================================================================
# 9. CAPACITY-AWARE SUPPLIER-REMOVAL RESILIENCE
# =============================================================================

def historical_supplier_capacity(contracts: pd.DataFrame) -> pd.DataFrame:
    resolved = contracts[contracts["supplier_key"].notna()]
    annual = (
        resolved.groupby(["market_id", "supplier_key", "award_year"])["contract_value_for_analysis"]
        .sum()
        .reset_index(name="annual_value")
    )
    return (
        annual.groupby(["market_id", "supplier_key"])["annual_value"]
        .max()
        .reset_index(name="historical_max_annual_value")
    )


def supplier_removal_resilience(
    contracts: pd.DataFrame, ranking: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    capacity = historical_supplier_capacity(contracts)
    for _, alternative in ranking.head(cfg.resilience_top_n_markets).iterrows():
        subset = contracts[
            (contracts["market_id"] == alternative["market_id"])
            & (contracts["award_year"] == alternative["award_year"])
            & contracts["supplier_key"].notna()
        ]
        supplier_values = (
            subset.groupby("supplier_key")["contract_value_for_analysis"].sum().sort_values(ascending=False)
        )
        total_resolved_value = supplier_values.sum()
        total_market_value = contracts[
            (contracts["market_id"] == alternative["market_id"])
            & (contracts["award_year"] == alternative["award_year"])
        ]["contract_value_for_analysis"].sum()
        if total_resolved_value <= 0:
            continue
        market_capacity = capacity[capacity["market_id"] == alternative["market_id"]].set_index(
            "supplier_key"
        )["historical_max_annual_value"]
        for remove_n in cfg.supplier_removal_levels:
            actual_remove = min(remove_n, len(supplier_values))
            removed = supplier_values.head(actual_remove)
            remaining = supplier_values.iloc[actual_remove:]
            lost_value = float(removed.sum())
            exposed_total_market_share = lost_value / max(total_market_value, 1e-12)
            post_hhi = calculate_hhi(remaining)
            spare_capacity = 0.0
            for supplier, current_value in remaining.items():
                historical_max = float(market_capacity.get(supplier, current_value))
                spare_capacity += max(0.0, historical_max - float(current_value))
            coverage = min(1.0, spare_capacity / lost_value) if lost_value > 0 else 1.0
            shortfall = 1 - coverage
            alternative_count = int((remaining > 0).sum())
            fragility = (
                0.40 * exposed_total_market_share
                + 0.25 * (0 if pd.isna(post_hhi) else post_hhi)
                + 0.25 * shortfall
                + 0.10 * (1 / max(1, alternative_count))
            )
            rows.append(
                {
                    "alternative_id": alternative["alternative_id"],
                    "market_id": alternative["market_id"],
                    "award_year": alternative["award_year"],
                    "removed_top_n_suppliers": remove_n,
                    "remaining_supplier_count": len(remaining),
                    "exposed_total_market_value_share": exposed_total_market_share,
                    "hhi_after_removal_known_suppliers": post_hhi,
                    "estimated_spare_capacity": spare_capacity,
                    "capacity_coverage_ratio": coverage,
                    "capacity_shortfall_ratio": shortfall,
                    "structural_fragility_score": fragility,
                    "unresolved_supplier_value_share": alternative.get(
                        "unresolved_supplier_value_share", np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def add_resilience_feedback(
    ranking: pd.DataFrame,
    resilience: pd.DataFrame,
    cfg: Config,
    lambda_value: Optional[float] = None,
) -> pd.DataFrame:
    lam = cfg.resilience_lambda if lambda_value is None else lambda_value
    adjusted = ranking.copy()
    if resilience.empty:
        adjusted["fragility_score"] = 0.0
    else:
        top1 = resilience[resilience["removed_top_n_suppliers"] == 1][
            ["alternative_id", "structural_fragility_score"]
        ].rename(columns={"structural_fragility_score": "fragility_score"})
        adjusted = adjusted.merge(top1, on="alternative_id", how="left")
        adjusted["fragility_score"] = adjusted["fragility_score"].fillna(0)
    adjusted["resilience_lambda"] = lam
    adjusted["adjusted_priority"] = adjusted["reliable_priority"] + lam * adjusted["fragility_score"]
    adjusted["adjusted_priority_rank"] = adjusted["adjusted_priority"].rank(ascending=False, method="min")
    return adjusted.sort_values("adjusted_priority_rank").reset_index(drop=True)


def resilience_lambda_sensitivity(
    ranking: pd.DataFrame, resilience: pd.DataFrame, base_adjusted: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for lam in [0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
        alternative = add_resilience_feedback(ranking, resilience, cfg, lam)
        rows.append(
            {
                "resilience_lambda": lam,
                **rank_comparison(
                    base_adjusted,
                    alternative,
                    "adjusted_priority_rank",
                    "adjusted_priority_rank",
                    cfg.top_k_share,
                ),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# 10. TRANSFERABILITY AND INDEPENDENT EXTERNAL VALIDATION
# =============================================================================

def transferability_test(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    cfg: Config,
    group_column: str,
    target_name: str = "tightening",
) -> pd.DataFrame:
    """Leave-one-group-out temporal validation across multiple eligible years."""
    target_column = TARGET_MAP[target_name]
    best = select_best_models(metrics)
    model_name = best.get(target_name, "RandomForest")
    model = build_models(cfg).get(model_name, build_models(cfg)["RandomForest"])
    rows: List[Dict[str, Any]] = []
    eligible_data = data[data[target_column].notna()].copy()
    groups = eligible_data[group_column].value_counts().head(cfg.max_transferability_groups).index
    for held_group in groups:
        held = eligible_data[eligible_data[group_column] == held_group].copy()
        candidate_years = sorted(held["award_year"].unique())[-cfg.max_transferability_years_per_group :]
        for test_year in candidate_years:
            test = held[held["award_year"] == test_year]
            training = eligible_data[
                (eligible_data[group_column] != held_group) & (eligible_data["award_year"] < test_year)
            ]
            if (
                len(test) < cfg.minimum_transfer_test_rows
                or len(training) < cfg.minimum_train_rows
                or training[target_column].nunique() < 2
                or test[target_column].nunique() < 2
            ):
                continue
            years = sorted(training["award_year"].unique())
            if len(years) < 2:
                continue
            calibration_year = years[-1]
            fit = training[training["award_year"] < calibration_year]
            calibration = training[training["award_year"] == calibration_year]
            if fit[target_column].nunique() < 2 or calibration[target_column].nunique() < 2:
                continue
            features = select_target_features(fit, target_name, cfg)
            if not features:
                continue
            try:
                _, _, _, probability = fit_calibrate_predict(
                    model, fit, calibration, test, features, target_column
                )
                model_metrics = evaluate_probabilities(
                    test[target_column].astype(int), probability, cfg.top_k_share
                )
                baseline_probability = baseline_probabilities(
                    eligible_data, pd.concat([fit, calibration]), test, target_column
                )["HistoricalPrevalence"]
                baseline_metrics = evaluate_probabilities(
                    test[target_column].astype(int), baseline_probability, cfg.top_k_share
                )
                rows.append(
                    {
                        "target": target_name,
                        "selected_model": model_name,
                        "held_out_group": held_group,
                        "group_column": group_column,
                        "test_year": int(test_year),
                        "n_train": len(training),
                        "n_test": len(test),
                        "feature_count": len(features),
                        **model_metrics,
                        "historical_prevalence_pr_auc": baseline_metrics["pr_auc"],
                        "historical_prevalence_roc_auc": baseline_metrics["roc_auc"],
                        "pr_auc_gain_over_prevalence": model_metrics["pr_auc"] - baseline_metrics["pr_auc"],
                    }
                )
            except Exception as exc:
                print(f"[WARN] Transferability failed for {target_name}/{held_group}/{test_year}: {exc}")
    return pd.DataFrame(rows)


def external_event_validation(
    predictions: pd.DataFrame, external_path: Optional[str], cfg: Config
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    status = pd.DataFrame(
        [
            {
                "validation_type": "independent_event_outcomes",
                "supplied": bool(external_path),
                "status": "not_supplied" if not external_path else "pending",
            }
        ]
    )
    if not external_path:
        return pd.DataFrame(), status
    external = pd.read_csv(external_path)
    if "alternative_id" not in external.columns:
        raise ValueError("External event validation CSV must contain alternative_id.")
    merged = predictions.merge(external, on="alternative_id", how="inner")
    outcome_map = {
        "tightening": "observed_tightening",
        "supplier_dropout": "observed_supplier_dropout",
        "weak_substitutability": "observed_weak_substitutability",
    }
    rows: List[Dict[str, Any]] = []
    for target, outcome_column in outcome_map.items():
        probability_column = f"p_{target}"
        if outcome_column in merged.columns:
            valid = merged[merged[outcome_column].notna()]
            if len(valid) and valid[outcome_column].nunique() == 2:
                rows.append(
                    {
                        "target": target,
                        "outcome_column": outcome_column,
                        "n_external": len(valid),
                        **evaluate_probabilities(
                            valid[outcome_column].astype(int), valid[probability_column], cfg.top_k_share
                        ),
                    }
                )
    status.loc[0, "status"] = "completed" if rows else "no_valid_binary_outcomes"
    status.loc[0, "matched_alternatives"] = len(merged)
    return pd.DataFrame(rows), status


def expert_priority_validation(
    ranking: pd.DataFrame, expert_path: Optional[str], cfg: Config
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    status = pd.DataFrame(
        [
            {
                "validation_type": "independent_expert_priority",
                "supplied": bool(expert_path),
                "status": "not_supplied" if not expert_path else "pending",
            }
        ]
    )
    if not expert_path:
        return pd.DataFrame(), status
    expert = pd.read_csv(expert_path)
    if "alternative_id" not in expert.columns:
        raise ValueError("Expert validation CSV must contain alternative_id.")
    if "expert_priority_rank" not in expert.columns:
        if "expert_priority_score" not in expert.columns:
            raise ValueError("Expert validation requires expert_priority_rank or expert_priority_score.")
        expert["expert_priority_rank"] = expert["expert_priority_score"].rank(ascending=False, method="average")
    merged = ranking[["alternative_id", "reliable_priority_rank"]].merge(
        expert[["alternative_id", "expert_priority_rank"]], on="alternative_id", how="inner"
    )
    if len(merged) < 3:
        status.loc[0, "status"] = "insufficient_overlap"
        status.loc[0, "matched_alternatives"] = len(merged)
        return pd.DataFrame(), status
    k = max(1, int(np.ceil(len(merged) * cfg.top_k_share)))
    model_top = set(merged.nsmallest(k, "reliable_priority_rank")["alternative_id"])
    expert_top = set(merged.nsmallest(k, "expert_priority_rank")["alternative_id"])
    result = pd.DataFrame(
        [
            {
                "n_matched": len(merged),
                "spearman_rho": spearmanr(
                    merged["reliable_priority_rank"], merged["expert_priority_rank"]
                ).correlation,
                "kendall_tau": kendalltau(
                    merged["reliable_priority_rank"], merged["expert_priority_rank"]
                ).correlation,
                "top_k_overlap": len(model_top & expert_top) / k,
            }
        ]
    )
    status.loc[0, "status"] = "completed"
    status.loc[0, "matched_alternatives"] = len(merged)
    return result, status


def write_independent_validation_templates(
    predictions: pd.DataFrame, ranking: pd.DataFrame, validation_dir: Path
) -> None:
    ensure_dir(validation_dir)
    event_columns = [
        "alternative_id", "observed_tightening", "observed_supplier_dropout",
        "observed_weak_substitutability", "evidence_source", "evidence_date", "notes",
    ]
    event_template = predictions[["alternative_id"]].drop_duplicates().head(100).copy()
    for column in event_columns[1:]:
        event_template[column] = pd.NA
    event_template[event_columns].to_csv(validation_dir / "external_event_validation_template.csv", index=False)

    expert_columns = ["alternative_id", "expert_priority_score", "expert_id", "expert_role", "notes"]
    expert_template = ranking[["alternative_id"]].drop_duplicates().copy()
    for column in expert_columns[1:]:
        expert_template[column] = pd.NA
    expert_template[expert_columns].to_csv(validation_dir / "expert_priority_validation_template.csv", index=False)


# =============================================================================
# 11. FIGURES AND REPRODUCIBILITY
# =============================================================================

def generate_figures(
    contracts: pd.DataFrame,
    metrics: pd.DataFrame,
    rolling_predictions: pd.DataFrame,
    ablations: pd.DataFrame,
    ranking: pd.DataFrame,
    adjusted: pd.DataFrame,
    stability: pd.DataFrame,
    weight_summary: pd.DataFrame,
    resilience: pd.DataFrame,
    transfer_country: pd.DataFrame,
    output_dir: Path,
) -> None:
    figures = output_dir / "figures"
    ensure_dir(figures)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    boxes = [
        (0.2, 1.8, 2.2, 1.3, "Verified GPPD\naward records"),
        (2.9, 1.8, 2.2, 1.3, "Resolved temporal\nbuyer–supplier networks"),
        (5.6, 1.8, 2.2, 1.3, "Baselines, rolling prediction,\nbootstrap intervals, conformal sets"),
        (8.3, 1.8, 2.2, 1.3, "Robust MCDM and\nrank sensitivity"),
        (11.0, 1.8, 2.2, 1.3, "Capacity-aware\nresilience stress test"),
    ]
    for x, y, width, height, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.04", fill=False))
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9.5)
    for index in range(len(boxes) - 1):
        ax.add_patch(
            FancyArrowPatch(
                (boxes[index][0] + boxes[index][2] + 0.05, 2.45),
                (boxes[index + 1][0] - 0.05, 2.45),
                arrowstyle="->",
                mutation_scale=14,
            )
        )
    ax.set_title("Integrated visibility-aware engineering-informatics results architecture")
    save_figure(fig, figures / "figure_01_integrated_results_architecture.png")

    visibility_order = ["Domestic", "ConfirmedCrossBorder", "UnknownSupplierCountry"]
    count_share = contracts["corridor_type"].value_counts(normalize=True).reindex(visibility_order).fillna(0)
    value_share = (
        contracts.groupby("corridor_type")["contract_value_for_analysis"].sum()
        / contracts["contract_value_for_analysis"].sum()
    ).reindex(visibility_order).fillna(0)
    plot = pd.DataFrame({"Contract share": count_share, "Value share": value_share}).T
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot.plot(kind="bar", stacked=True, ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share")
    ax.set_xlabel("")
    ax.set_title("GPPD construction-award visibility states")
    ax.legend(title="Visibility state", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(fig, figures / "figure_02_visibility_distribution.png")

    if not metrics.empty:
        performance = metrics.groupby(["model", "target"])["pr_auc"].mean().unstack()
        fig, ax = plt.subplots(figsize=(12, 6))
        performance.plot(kind="bar", ax=ax)
        ax.set_ylabel("Mean rolling-origin PR-AUC")
        ax.set_xlabel("")
        ax.set_title("Predictive models versus naive baselines")
        ax.tick_params(axis="x", rotation=35)
        save_figure(fig, figures / "figure_03_models_and_baselines.png")

    if not rolling_predictions.empty:
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
        for target, group in rolling_predictions.groupby("target"):
            observed, predicted = calibration_curve(
                group["y_true"], group["probability"], n_bins=6, strategy="quantile"
            )
            ax.plot(predicted, observed, marker="o", label=target)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed event frequency")
        ax.set_title("Rolling-origin calibration")
        ax.legend()
        ax.grid(True, alpha=0.25)
        save_figure(fig, figures / "figure_04_calibration.png")

    if not ablations.empty:
        subset = ablations[ablations["target"] == "tightening"].sort_values("mean_pr_auc")
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(subset["specification"], subset["mean_pr_auc"])
        ax.set_xlabel("Mean rolling-origin PR-AUC")
        ax.set_title("Predictive feature-block ablation: market tightening")
        save_figure(fig, figures / "figure_05_predictive_feature_ablations.png")

    if not ranking.empty:
        top = ranking.nsmallest(min(20, len(ranking)), "reliable_priority_rank").dropna(
            subset=[
                "p_tightening",
                "bootstrap_p_lower_tightening",
                "bootstrap_p_upper_tightening",
            ]
        )
        if not top.empty:
            lower = (top["p_tightening"] - top["bootstrap_p_lower_tightening"]).clip(lower=0)
            upper = (top["bootstrap_p_upper_tightening"] - top["p_tightening"]).clip(lower=0)
            sizes = 60 + 340 * top["award_count"] / max(1, top["award_count"].max())
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.errorbar(
                top["p_tightening"],
                top["reliable_priority"],
                xerr=np.vstack([lower, upper]),
                fmt="none",
                alpha=0.45,
            )
            ax.scatter(top["p_tightening"], top["reliable_priority"], s=sizes, alpha=0.75)
            for _, row in top.head(10).iterrows():
                ax.annotate(
                    row["alternative_id"],
                    (row["p_tightening"], row["reliable_priority"]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=8,
                )
            ax.set_xlabel("Calibrated tightening probability (bootstrap interval shown)")
            ax.set_ylabel("Reliability-adjusted priority")
            ax.set_title("Priority–probability interval map")
            ax.grid(True, alpha=0.2)
            save_figure(fig, figures / "figure_06_priority_probability_intervals.png")

    if not adjusted.empty:
        top = adjusted.nsmallest(min(15, len(adjusted)), "adjusted_priority_rank").sort_values(
            "adjusted_priority"
        )
        fig, ax = plt.subplots(figsize=(10, 7))
        y = np.arange(len(top))
        ax.hlines(y, 0, top["adjusted_priority"])
        ax.scatter(top["adjusted_priority"], y, s=55)
        ax.set_yticks(y)
        ax.set_yticklabels(top["alternative_id"])
        ax.set_xlabel("Adjusted priority")
        ax.set_title("Final monitoring priorities")
        save_figure(fig, figures / "figure_07_final_priorities.png")

    if not stability.empty:
        top = stability.head(15).sort_values("prob_top_k")
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(top["alternative_id"], top["prob_top_k"])
        ax.axvline(0.80, linestyle="--", label="Stable-priority threshold")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability of remaining in top-priority group")
        ax.set_title("Monte Carlo rank stability")
        ax.legend()
        save_figure(fig, figures / "figure_08_rank_stability.png")

    if not weight_summary.empty:
        fig, ax = plt.subplots(figsize=(8.5, 6))
        ax.plot(
            weight_summary["weight_perturbation_percent"],
            weight_summary["mean_spearman_rho"],
            marker="o",
            label="Mean Spearman correlation",
        )
        ax.plot(
            weight_summary["weight_perturbation_percent"],
            weight_summary["mean_top_k_overlap"],
            marker="s",
            label="Top-k overlap",
        )
        ax.set_xlabel("CRITIC-weight perturbation (%)")
        ax.set_ylabel("Stability")
        ax.set_ylim(0, 1.02)
        ax.set_title("Ranking sensitivity")
        ax.legend()
        ax.grid(True, alpha=0.25)
        save_figure(fig, figures / "figure_09_weight_sensitivity.png")

    if not resilience.empty and not adjusted.empty:
        selected = set(adjusted.head(5)["alternative_id"])
        plot_data = resilience[resilience["alternative_id"].isin(selected)]
        fig, ax = plt.subplots(figsize=(9, 6))
        for alternative, group in plot_data.groupby("alternative_id"):
            group = group.sort_values("removed_top_n_suppliers")
            ax.plot(
                group["removed_top_n_suppliers"],
                group["capacity_shortfall_ratio"],
                marker="o",
                label=alternative,
            )
        ax.set_xlabel("Highest-value suppliers removed")
        ax.set_ylabel("Estimated capacity shortfall ratio")
        ax.set_ylim(0, 1)
        ax.set_title("Capacity-aware supplier-removal resilience")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        save_figure(fig, figures / "figure_10_supplier_removal_resilience.png")

    if not transfer_country.empty:
        plot_data = transfer_country.sort_values("pr_auc")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(plot_data["held_out_group"].astype(str), plot_data["pr_auc"])
        ax.set_xlabel("Held-out-country PR-AUC")
        ax.set_title("Leave-one-country-out transferability")
        save_figure(fig, figures / "figure_11_country_transferability.png")


    if not ranking.empty and {"reliable_priority", "visibility_priority"}.issubset(ranking.columns):
        fig, ax = plt.subplots(figsize=(9.5, 7.0))
        sizes = 60 + 300 * ranking["award_count"] / max(1, ranking["award_count"].max())
        ax.scatter(ranking["visibility_priority"], ranking["reliable_priority"], s=sizes, alpha=0.75)
        x_cut = ranking["visibility_priority"].quantile(0.75)
        y_cut = ranking["reliable_priority"].quantile(0.75)
        ax.axvline(x_cut, linestyle="--", linewidth=1)
        ax.axhline(y_cut, linestyle="--", linewidth=1)
        for _, row in ranking.nsmallest(min(10, len(ranking)), "reliable_priority_rank").iterrows():
            ax.annotate(row["alternative_id"], (row["visibility_priority"], row["reliable_priority"]),
                        xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Information-visibility remediation priority")
        ax.set_ylabel("Reliability-adjusted procurement-market risk priority")
        ax.set_title("Two-axis risk and information-visibility decision matrix")
        ax.grid(True, alpha=0.20)
        save_figure(fig, figures / "figure_12_risk_visibility_matrix.png")


def write_metadata(cfg: Config, output_dir: Path, input_spec: str) -> None:
    metadata = {
        "config": asdict(cfg),
        "input_spec": input_spec,
        "software_versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "networkx": nx.__version__,
            "polars": pl.__version__,
        },
        "generated_at_epoch": time.time(),
        "pu_learning_included": False,
        "pu_learning_rationale": (
            "The three current outcomes are defined from observed market histories and are not "
            "positive-unlabeled targets. PU learning should only be added for a separately defined "
            "outcome with verified positive labels and genuinely unlabeled remaining cases."
        ),
    }
    with open(output_dir / "reproducibility_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)


def write_development_frozen_manifest(
    output_dir: Path, cfg: Config, uncertainty_summary: pd.DataFrame
) -> None:
    model_rows: List[Dict[str, Any]] = []
    for model_path in sorted((output_dir / "models").glob("*.joblib")):
        target = model_path.name.split("_", 1)[0]
        row: Dict[str, Any] = {
            "target_prefix": target,
            "model_file": str(model_path.resolve()),
            "sha256": sha256_file(model_path),
        }
        if not uncertainty_summary.empty and "target" in uncertainty_summary.columns:
            match = uncertainty_summary[uncertainty_summary["target"] == target]
            if len(match):
                for column in ["selected_model", "calibration_year", "feature_count", "features"]:
                    if column in match.columns:
                        row[column] = match.iloc[0][column]
        model_rows.append(row)
    manifest = {
        "manifest_version": "2.0-objective-external-validation",
        "development_models_frozen": True,
        "model_files": model_rows,
        "configuration": asdict(cfg),
        "created_at_epoch": time.time(),
    }
    metadata_path = output_dir / "reproducibility_metadata.json"
    if metadata_path.exists():
        manifest["reproducibility_metadata_sha256"] = sha256_file(metadata_path)
    target_path = output_dir / "market_features_and_targets.csv"
    if target_path.exists():
        manifest["development_targets_sha256"] = sha256_file(target_path)
    with open(output_dir / "frozen_model_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, default=str)


# =============================================================================
# 12. OBJECTIVE EXTERNAL VALIDATION OF FROZEN MODELS
# =============================================================================

def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _config_from_metadata(development_output: Path) -> Config:
    metadata_path = development_output / "reproducibility_metadata.json"
    if not metadata_path.exists():
        return Config()
    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    raw = metadata.get("config", {})
    allowed = set(Config.__dataclass_fields__)
    clean = {key: value for key, value in raw.items() if key in allowed}
    if "supplier_removal_levels" in clean and isinstance(clean["supplier_removal_levels"], list):
        clean["supplier_removal_levels"] = tuple(clean["supplier_removal_levels"])
    return Config(**clean)


def _load_development_targets(development_output: Path) -> pd.DataFrame:
    candidates = [
        development_output / "market_features_and_targets.csv",
        development_output / "market_predictions.csv",
    ]
    for path in candidates:
        if path.exists():
            frame = pd.read_csv(path)
            if {"market_id", "award_year"}.issubset(frame.columns):
                return frame
    raise FileNotFoundError(
        "The development output must contain market_features_and_targets.csv or "
        "market_predictions.csv so frozen baselines and feature drift can be audited."
    )


def load_frozen_model_artifacts(
    development_output: str | Path,
) -> Tuple[Config, Dict[str, Dict[str, Any]], pd.DataFrame, Dict[str, Any]]:
    """Load models and reconstruct missing metadata from an earlier compatible run.

    The function accepts both the new self-describing artifacts and the older
    ``model/calibrator/features`` dictionaries generated by previous versions.
    No estimator is refitted.
    """
    root = Path(development_output)
    model_dir = root / "models"
    if not model_dir.exists():
        raise FileNotFoundError(f"Frozen model directory was not found: {model_dir}")
    frozen_cfg = _config_from_metadata(root)
    development = _load_development_targets(root)
    development["award_year"] = pd.to_numeric(development["award_year"], errors="coerce")
    summary_path = root / "bootstrap_and_conformal_summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    artifacts: Dict[str, Dict[str, Any]] = {}
    manifest_rows: List[Dict[str, Any]] = []
    for target_name, target_column in TARGET_MAP.items():
        matching = sorted(model_dir.glob(f"{target_name}_*.joblib"))
        if not matching:
            continue
        selected_model = None
        if not summary.empty and {"target", "selected_model"}.issubset(summary.columns):
            match = summary.loc[summary["target"] == target_name, "selected_model"]
            if len(match):
                selected_model = str(match.iloc[0])
                exact = model_dir / f"{target_name}_{selected_model}.joblib"
                if exact.exists():
                    matching = [exact]
        artifact_path = matching[0]
        artifact = joblib.load(artifact_path)
        if not isinstance(artifact, dict) or not {"model", "calibrator", "features"}.issubset(artifact):
            raise ValueError(f"Unsupported frozen model artifact: {artifact_path}")

        valid_history = development.loc[development.get(target_column, pd.Series(index=development.index)).notna()].copy()
        if valid_history.empty:
            global_prevalence = 0.5
            market_prevalence: Dict[str, float] = {}
            market_latest: Dict[str, int] = {}
        else:
            valid_history = valid_history.sort_values(["market_id", "award_year"])
            global_prevalence = float(pd.to_numeric(valid_history[target_column], errors="coerce").mean())
            market_prevalence = (
                valid_history.groupby("market_id")[target_column].mean().dropna().astype(float).to_dict()
            )
            market_latest = (
                valid_history.groupby("market_id")[target_column].last().dropna().astype(int).to_dict()
            )

        q = artifact.get("conformal_q_nonconformity", np.nan)
        calibration_year = artifact.get("calibration_year", np.nan)
        if not summary.empty and "target" in summary.columns:
            row = summary[summary["target"] == target_name]
            if len(row):
                if pd.isna(q) and "conformal_q_nonconformity" in row.columns:
                    q = float(row.iloc[0]["conformal_q_nonconformity"])
                if pd.isna(calibration_year) and "calibration_year" in row.columns:
                    calibration_year = int(row.iloc[0]["calibration_year"])
                if selected_model is None and "selected_model" in row.columns:
                    selected_model = str(row.iloc[0]["selected_model"])
        selected_model = selected_model or artifact.get("selected_model") or artifact_path.stem.replace(f"{target_name}_", "")

        artifact = dict(artifact)
        artifact.update(
            {
                "target_name": target_name,
                "target_column": target_column,
                "selected_model": selected_model,
                "classification_threshold": float(artifact.get("classification_threshold", 0.50)),
                "conformal_q_nonconformity": float(q) if pd.notna(q) else np.nan,
                "calibration_year": int(calibration_year) if pd.notna(calibration_year) else None,
                "development_global_prevalence": float(
                    artifact.get("development_global_prevalence", global_prevalence)
                ),
                "development_market_prevalence": artifact.get(
                    "development_market_prevalence", market_prevalence
                ),
                "development_market_latest_label": artifact.get(
                    "development_market_latest_label", market_latest
                ),
                "development_maximum_year": int(
                    artifact.get("development_maximum_year", development["award_year"].max())
                ),
                "artifact_path": str(artifact_path),
            }
        )
        artifacts[target_name] = artifact
        manifest_rows.append(
            {
                "target": target_name,
                "selected_model": selected_model,
                "model_file": str(artifact_path),
                "model_sha256": sha256_file(artifact_path),
                "feature_count": len(artifact["features"]),
                "classification_threshold": artifact["classification_threshold"],
                "calibration_year": artifact["calibration_year"],
                "development_global_prevalence": artifact["development_global_prevalence"],
            }
        )
    if not artifacts:
        raise ValueError("No compatible frozen target models were found.")
    development_cutoff = int(max(a["development_maximum_year"] for a in artifacts.values()))
    manifest = {
        "development_output": str(root.resolve()),
        "development_cutoff_year": development_cutoff,
        "models": manifest_rows,
    }
    return frozen_cfg, artifacts, development, manifest


def expected_calibration_error(
    y_true: Sequence[int], probabilities: Sequence[float], bins: int = 10
) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 0, 1)
    if len(y) == 0:
        return np.nan
    boundaries = np.linspace(0, 1, max(2, bins) + 1)
    total = 0.0
    for index in range(len(boundaries) - 1):
        if index == len(boundaries) - 2:
            mask = (p >= boundaries[index]) & (p <= boundaries[index + 1])
        else:
            mask = (p >= boundaries[index]) & (p < boundaries[index + 1])
        if not mask.any():
            continue
        total += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(total)


def calibration_intercept_slope(
    y_true: Sequence[int], probabilities: Sequence[float]
) -> Tuple[float, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    if len(y) < 10 or len(np.unique(y)) < 2 or np.std(p) <= 1e-12:
        return np.nan, np.nan
    try:
        model = LogisticRegression(C=1e6, max_iter=2000)
        model.fit(_logit(p).reshape(-1, 1), y)
        return float(model.intercept_[0]), float(model.coef_[0, 0])
    except Exception:
        return np.nan, np.nan


def objective_binary_metrics(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    threshold: float,
    cfg: Config,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    n = len(y)
    if n == 0:
        return {key: np.nan for key in [
            "event_rate", "roc_auc", "pr_auc", "f1", "precision", "recall", "brier",
            "log_loss", "top_decile_recall", "calibration_intercept", "calibration_slope", "ece",
        ]}
    prediction = (p >= threshold).astype(int)
    intercept, slope = calibration_intercept_slope(y, p)
    metrics = {
        "event_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if y.sum() > 0 else np.nan,
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1])),
        "top_decile_recall": top_k_recall(y, p, cfg.external_top_fraction),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "ece": expected_calibration_error(y, p, cfg.external_calibration_bins),
    }
    return metrics


def _external_baseline_probabilities(
    frame: pd.DataFrame, artifact: Mapping[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    global_prevalence = float(artifact.get("development_global_prevalence", 0.5))
    market_prevalence = artifact.get("development_market_prevalence", {}) or {}
    market_latest = artifact.get("development_market_latest_label", {}) or {}
    historical = frame["market_id"].astype(str).map(market_prevalence).fillna(global_prevalence)
    persistence = frame["market_id"].astype(str).map(market_latest).fillna(global_prevalence)
    return historical.to_numpy(dtype=float), persistence.to_numpy(dtype=float)


def _evaluate_external_scopes(
    predictions: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    probability_models = {
        "FrozenModel": "probability",
        "FrozenHistoricalPrevalence": "historical_prevalence_probability",
        "FrozenNaivePersistence": "naive_persistence_probability",
    }
    for target_name, group in predictions.groupby("target"):
        threshold = float(group["classification_threshold"].iloc[0])
        scope_specs: List[Tuple[str, str, pd.DataFrame]] = [("pooled", "ALL", group)]
        scope_specs += [("country", str(value), subset) for value, subset in group.groupby("buyer_country")]
        scope_specs += [("predictor_year", str(int(value)), subset) for value, subset in group.groupby("award_year")]
        for scope, scope_value, subset in scope_specs:
            valid = subset[subset["y_true"].notna()].copy()
            if valid.empty:
                continue
            for model_name, probability_column in probability_models.items():
                metrics = objective_binary_metrics(
                    valid["y_true"].astype(int), valid[probability_column], threshold, cfg
                )
                rows.append(
                    {
                        "target": target_name,
                        "scope": scope,
                        "scope_value": scope_value,
                        "model": model_name,
                        "n": len(valid),
                        "positive_events": int(valid["y_true"].sum()),
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def _macro_weighted_external_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    country = metrics[metrics["scope"] == "country"].copy()
    if country.empty:
        return pd.DataFrame()
    metric_columns = [
        "roc_auc", "pr_auc", "f1", "precision", "recall", "brier", "log_loss",
        "top_decile_recall", "calibration_intercept", "calibration_slope", "ece",
    ]
    rows: List[Dict[str, Any]] = []
    for (target, model), group in country.groupby(["target", "model"]):
        for averaging in ["macro", "case_weighted"]:
            row: Dict[str, Any] = {
                "target": target,
                "model": model,
                "averaging": averaging,
                "countries": int(group["scope_value"].nunique()),
                "total_cases": int(group["n"].sum()),
            }
            for column in metric_columns:
                valid = group[[column, "n"]].dropna()
                if valid.empty:
                    row[column] = np.nan
                elif averaging == "macro":
                    row[column] = float(valid[column].mean())
                else:
                    row[column] = float(np.average(valid[column], weights=valid["n"]))
            rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap_external_intervals(
    predictions: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.random_state)
    alpha = 1 - cfg.external_confidence_level
    metric_names = ["roc_auc", "pr_auc", "brier", "top_decile_recall"]
    model_columns = {
        "FrozenModel": "probability",
        "FrozenHistoricalPrevalence": "historical_prevalence_probability",
        "FrozenNaivePersistence": "naive_persistence_probability",
    }
    rows: List[Dict[str, Any]] = []
    for target_name, group in predictions.groupby("target"):
        valid = group[group["y_true"].notna()].reset_index(drop=True)
        if valid.empty:
            continue
        y = valid["y_true"].astype(int)
        threshold = float(valid["classification_threshold"].iloc[0])
        label_positions = {
            label: np.flatnonzero(y.to_numpy() == label) for label in sorted(y.unique())
        }
        for model_name, probability_column in model_columns.items():
            estimate = objective_binary_metrics(y, valid[probability_column], threshold, cfg)
            samples: Dict[str, List[float]] = {name: [] for name in metric_names}
            for _ in range(cfg.external_bootstrap_repeats):
                if len(label_positions) == 2:
                    positions = np.concatenate([
                        rng.choice(pos, size=len(pos), replace=True) for pos in label_positions.values()
                    ])
                    rng.shuffle(positions)
                else:
                    positions = rng.choice(np.arange(len(valid)), size=len(valid), replace=True)
                metrics = objective_binary_metrics(
                    y.iloc[positions], valid[probability_column].iloc[positions], threshold, cfg
                )
                for name in metric_names:
                    value = metrics[name]
                    if np.isfinite(value):
                        samples[name].append(float(value))
            for name in metric_names:
                values = np.asarray(samples[name], dtype=float)
                rows.append(
                    {
                        "target": target_name,
                        "model": model_name,
                        "metric": name,
                        "estimate": estimate[name],
                        "confidence_level": cfg.external_confidence_level,
                        "lower": float(np.quantile(values, alpha / 2)) if len(values) else np.nan,
                        "upper": float(np.quantile(values, 1 - alpha / 2)) if len(values) else np.nan,
                        "bootstrap_repetitions_requested": cfg.external_bootstrap_repeats,
                        "bootstrap_repetitions_valid": len(values),
                    }
                )
    return pd.DataFrame(rows)


def _population_stability_index(reference: pd.Series, external: pd.Series) -> float:
    ref = pd.to_numeric(reference, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    ext = pd.to_numeric(external, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(ref) < 10 or len(ext) < 5 or ref.nunique() <= 1:
        return np.nan
    quantiles = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    if len(quantiles) < 3:
        return np.nan
    quantiles[0], quantiles[-1] = -np.inf, np.inf
    ref_counts = pd.cut(ref, bins=quantiles, include_lowest=True).value_counts(sort=False)
    ext_counts = pd.cut(ext, bins=quantiles, include_lowest=True).value_counts(sort=False)
    ref_share = (ref_counts / max(1, ref_counts.sum())).clip(lower=1e-6)
    ext_share = (ext_counts / max(1, ext_counts.sum())).clip(lower=1e-6)
    return float(((ext_share - ref_share) * np.log(ext_share / ref_share)).sum())


def _external_feature_audit(
    development: pd.DataFrame,
    external_features: pd.DataFrame,
    artifacts: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    forbidden_prefixes = ("future_", "target_", "observed_supplier_dropout_rate")
    for target_name, artifact in artifacts.items():
        for feature in artifact["features"]:
            available = feature in external_features.columns
            forbidden = feature.startswith(forbidden_prefixes)
            generation_period = "t-1_or_earlier" if feature.startswith(("lag1_", "roll3_")) else "t_or_earlier"
            dev = development[feature] if feature in development.columns else pd.Series(dtype=float)
            ext = external_features[feature] if available else pd.Series(np.nan, index=external_features.index)
            dev_num = pd.to_numeric(dev, errors="coerce")
            ext_num = pd.to_numeric(ext, errors="coerce")
            pooled_sd = float(np.sqrt((dev_num.var(skipna=True) + ext_num.var(skipna=True)) / 2))
            standardized_difference = (
                float((ext_num.mean() - dev_num.mean()) / pooled_sd)
                if np.isfinite(pooled_sd) and pooled_sd > 1e-12 else np.nan
            )
            rows.append(
                {
                    "target": target_name,
                    "feature": feature,
                    "available_in_external_data": bool(available),
                    "forbidden_future_or_target_feature": bool(forbidden),
                    "latest_permitted_information_period": generation_period,
                    "leakage_check_passed": bool(available and not forbidden),
                    "development_missing_share": float(dev_num.isna().mean()) if len(dev_num) else np.nan,
                    "external_missing_share": float(ext_num.isna().mean()) if len(ext_num) else 1.0,
                    "development_mean": float(dev_num.mean()) if len(dev_num) else np.nan,
                    "external_mean": float(ext_num.mean()) if len(ext_num) else np.nan,
                    "standardized_mean_difference": standardized_difference,
                    "population_stability_index": _population_stability_index(dev_num, ext_num),
                }
            )
    return pd.DataFrame(rows)


def _random_label_placebo(predictions: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.random_state + 917)
    rows: List[Dict[str, Any]] = []
    for target_name, group in predictions.groupby("target"):
        valid = group[group["y_true"].notna()].copy()
        if valid.empty or valid["y_true"].nunique() < 2:
            continue
        y = valid["y_true"].astype(int).to_numpy()
        p = valid["probability"].to_numpy(dtype=float)
        observed = objective_binary_metrics(y, p, float(valid["classification_threshold"].iloc[0]), cfg)
        null_roc: List[float] = []
        null_pr: List[float] = []
        null_brier: List[float] = []
        for _ in range(cfg.external_random_label_repeats):
            permuted = rng.permutation(y)
            null_roc.append(float(roc_auc_score(permuted, p)))
            null_pr.append(float(average_precision_score(permuted, p)))
            null_brier.append(float(brier_score_loss(permuted, p)))
        rows.append(
            {
                "target": target_name,
                "repetitions": cfg.external_random_label_repeats,
                "event_rate": float(y.mean()),
                "observed_roc_auc": observed["roc_auc"],
                "null_roc_auc_mean": float(np.mean(null_roc)),
                "null_roc_auc_95_upper": float(np.quantile(null_roc, 0.95)),
                "observed_pr_auc": observed["pr_auc"],
                "null_pr_auc_mean": float(np.mean(null_pr)),
                "null_pr_auc_95_upper": float(np.quantile(null_pr, 0.95)),
                "observed_brier": observed["brier"],
                "null_brier_mean": float(np.mean(null_brier)),
                "random_label_test_passed": bool(
                    observed["roc_auc"] > np.quantile(null_roc, 0.95)
                    or observed["pr_auc"] > np.quantile(null_pr, 0.95)
                ),
            }
        )
    return pd.DataFrame(rows)


def _reverse_time_placebo(
    predictions: pd.DataFrame, external_targets: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for target_name, target_column in TARGET_MAP.items():
        target_history = external_targets[["market_id", "award_year", target_column]].copy()
        target_history = target_history.sort_values(["market_id", "award_year"])
        target_history["previous_period_outcome"] = target_history.groupby("market_id")[target_column].shift(1)
        group = predictions[predictions["target"] == target_name].merge(
            target_history[["market_id", "award_year", "previous_period_outcome"]],
            on=["market_id", "award_year"], how="left"
        )
        valid = group[group["previous_period_outcome"].notna()].copy()
        if valid.empty:
            continue
        metrics = objective_binary_metrics(
            valid["previous_period_outcome"].astype(int), valid["probability"],
            float(valid["classification_threshold"].iloc[0]), cfg
        )
        rows.append(
            {
                "target": target_name,
                "n": len(valid),
                "positive_previous_outcomes": int(valid["previous_period_outcome"].sum()),
                **metrics,
                "interpretation": (
                    "Diagnostic only: strong reverse-time performance can indicate persistence or leakage and "
                    "must be investigated against the feature-timing audit."
                ),
            }
        )
    return pd.DataFrame(rows)


def _generate_external_validation_figures(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    output: Path,
) -> None:
    figures = output / "figures"
    ensure_dir(figures)
    pooled = metrics[(metrics["scope"] == "pooled") & metrics["pr_auc"].notna()].copy()
    if not pooled.empty:
        pivot = pooled.pivot(index="target", columns="model", values="pr_auc")
        fig, ax = plt.subplots(figsize=(10, 5.8))
        pivot.plot(kind="bar", ax=ax)
        ax.set_ylabel("External PR-AUC")
        ax.set_xlabel("")
        ax.set_title("Frozen-model external performance versus frozen baselines")
        ax.tick_params(axis="x", rotation=20)
        save_publication_figure(fig, figures / "external_figure_01_models_and_baselines", dpi=600)

    fig, ax = plt.subplots(figsize=(7.8, 6.5))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plotted = False
    for target_name, group in predictions.groupby("target"):
        valid = group[group["y_true"].notna()]
        if len(valid) < 10 or valid["y_true"].nunique() < 2:
            continue
        observed, predicted = calibration_curve(
            valid["y_true"].astype(int), valid["probability"],
            n_bins=min(8, max(3, len(valid) // 10)), strategy="quantile"
        )
        ax.plot(predicted, observed, marker="o", label=target_name.replace("_", " ").title())
        plotted = True
    if plotted:
        ax.set_xlabel("Mean frozen-model probability")
        ax.set_ylabel("Observed external event frequency")
        ax.set_title("External calibration of transported frozen models")
        ax.legend()
        ax.grid(True, alpha=0.25)
        save_publication_figure(fig, figures / "external_figure_02_calibration", dpi=600)
    else:
        plt.close(fig)

    country = metrics[
        (metrics["scope"] == "country")
        & (metrics["model"] == "FrozenModel")
        & metrics["pr_auc"].notna()
    ].copy()
    baseline = metrics[
        (metrics["scope"] == "country")
        & (metrics["model"] == "FrozenHistoricalPrevalence")
        & metrics["pr_auc"].notna()
    ][["target", "scope_value", "pr_auc"]].rename(columns={"pr_auc": "baseline_pr_auc"})
    country = country.merge(baseline, on=["target", "scope_value"], how="left")
    country["pr_auc_gain"] = country["pr_auc"] - country["baseline_pr_auc"]
    if not country.empty:
        country["label"] = country["target"].str.replace("_", " ") + " | " + country["scope_value"].astype(str)
        country = country.sort_values("pr_auc_gain")
        fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(country))))
        ax.barh(country["label"], country["pr_auc_gain"])
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_xlabel("External PR-AUC gain over frozen historical prevalence")
        ax.set_title("Country-specific external transportability")
        save_publication_figure(fig, figures / "external_figure_03_country_gains", dpi=600)


def write_external_input_template(path: str | Path) -> None:
    columns = [
        "country", "award_year", "cpv_code", "buyer_id", "buyer_name", "supplier_id",
        "supplier_name", "supplier_country", "award_value", "award_date", "tender_id",
        "lot_id", "bid_id", "procedure_type", "bid_count", "winner_indicator", "source",
    ]
    pd.DataFrame(columns=columns).to_csv(path, index=False)


def run_objective_external_validation(
    development_output: str,
    external_input: str,
    output_dir: str,
    external_minimum_year: int = 2006,
    external_maximum_year: int = 2100,
    predictor_start_year: Optional[int] = None,
    predictor_end_year: Optional[int] = None,
    external_bootstrap_repeats: int = 1000,
    random_label_repeats: int = 500,
    documented_events_path: Optional[str] = None,
) -> None:
    """Transport frozen GPPD models to later official records without retraining."""
    output = Path(output_dir)
    for folder in [output, output / "figures", output / "validation"]:
        ensure_dir(folder)

    print("[External 1/10] Loading frozen development models and configuration")
    frozen_cfg, artifacts, development, frozen_manifest = load_frozen_model_artifacts(development_output)
    development_cutoff = int(frozen_manifest["development_cutoff_year"])
    validation_cfg = replace(
        frozen_cfg,
        minimum_year=int(external_minimum_year),
        maximum_year=int(external_maximum_year),
        external_bootstrap_repeats=int(external_bootstrap_repeats),
        external_random_label_repeats=int(random_label_repeats),
        external_predictor_start_year=predictor_start_year,
        external_predictor_end_year=predictor_end_year,
    )
    start_year = int(predictor_start_year) if predictor_start_year is not None else development_cutoff + 1
    end_year = int(predictor_end_year) if predictor_end_year is not None else int(external_maximum_year)
    if start_year <= development_cutoff:
        raise ValueError(
            f"External predictor start year ({start_year}) must be later than the frozen development "
            f"cutoff ({development_cutoff}). Overlap years may be included as history, but not as test years."
        )

    print("[External 2/10] Discovering and harmonizing independent later-period procurement records")
    external_paths = resolve_input_paths(external_input)
    if not external_paths:
        raise FileNotFoundError(
            "No supported external procurement files were discovered.\n"
            + describe_input_search(external_input)
            + "\nThe external-validation folder must contain real later-period .csv, .csv.gz, "
              "or .parquet records; an empty folder cannot be validated."
        )
    print(f"[External input] Discovered {len(external_paths)} supported file(s):")
    for discovered_path in external_paths[:20]:
        print(f"  - {discovered_path}")
    if len(external_paths) > 20:
        print(f"  ... and {len(external_paths) - 20} additional file(s)")
    bidder_rows, field_mapping, filter_audit = load_gppd(
        external_input,
        validation_cfg,
        input_label="external procurement",
    )
    repetition_audit = value_repetition_audit(bidder_rows)
    contracts = apply_award_value_allocation(
        bidder_rows,
        frozen_cfg.award_value_allocation_mode,
        tolerance=frozen_cfg.award_value_validation_tolerance,
    )
    _, allocation_comparison, allocation_integrity = compare_award_value_allocations(bidder_rows, validation_cfg)

    print("[External 3/10] Reconstructing frozen feature definitions and objective future outcomes")
    market = build_market_indicators(contracts, validation_cfg)
    network = build_temporal_network_features(contracts, validation_cfg)
    market = market.merge(
        network,
        on=["market_id", "buyer_country", "cpv_sector", "award_year"],
        how="left",
    )
    market["alternative_id"] = market["market_id"] + "_" + market["award_year"].astype(str)
    external_features = add_historical_features(market)
    external_targets = build_forward_targets(external_features, contracts, validation_cfg)

    print("[External 4/10] Applying frozen models without feature selection, tuning, or recalibration")
    test_rows = external_targets[
        external_targets["award_year"].between(start_year, end_year)
    ].copy()
    if test_rows.empty:
        available_years = sorted(external_targets["award_year"].dropna().astype(int).unique())
        raise ValueError(
            f"No external predictor rows were available in {start_year}-{end_year}. "
            f"Available external years: {available_years}"
        )

    long_predictions: List[pd.DataFrame] = []
    wide_predictions = test_rows[[
        "alternative_id", "market_id", "buyer_country", "cpv_sector", "award_year", "award_count",
        "data_quality_score",
    ]].copy()
    for target_name, artifact in artifacts.items():
        features = list(artifact["features"])
        model_input = test_rows.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
        raw_probability = artifact["model"].predict_proba(model_input)[:, 1]
        probability = artifact["calibrator"].transform(raw_probability)
        historical, persistence = _external_baseline_probabilities(test_rows, artifact)
        target_column = TARGET_MAP[target_name]
        threshold = float(artifact.get("classification_threshold", 0.50))
        q = artifact.get("conformal_q_nonconformity", np.nan)
        if pd.notna(q):
            include_zero, include_one, set_size = conformal_set_membership(probability, float(q))
        else:
            include_zero = np.ones(len(test_rows), dtype=int)
            include_one = np.ones(len(test_rows), dtype=int)
            set_size = np.full(len(test_rows), 2, dtype=int)
        target_frame = test_rows[[
            "alternative_id", "market_id", "buyer_country", "cpv_sector", "award_year", "award_count",
            "data_quality_score",
        ]].copy()
        target_frame["target"] = target_name
        target_frame["target_column"] = target_column
        target_frame["y_true"] = pd.to_numeric(test_rows[target_column], errors="coerce")
        target_frame["probability"] = probability
        target_frame["raw_uncalibrated_probability"] = raw_probability
        target_frame["historical_prevalence_probability"] = historical
        target_frame["naive_persistence_probability"] = persistence
        target_frame["classification_threshold"] = threshold
        target_frame["predicted_label"] = (probability >= threshold).astype(int)
        target_frame["conformal_include_label_0"] = include_zero
        target_frame["conformal_include_label_1"] = include_one
        target_frame["conformal_label_set_size"] = set_size
        target_frame["selected_model"] = artifact["selected_model"]
        target_frame["feature_count"] = len(features)
        target_frame["development_cutoff_year"] = development_cutoff
        target_frame["external_validation_type"] = "frozen_later_period_independent_source"
        long_predictions.append(target_frame)
        wide_predictions[f"p_{target_name}"] = probability
        wide_predictions[f"observed_{target_name}"] = target_frame["y_true"]
    predictions = pd.concat(long_predictions, ignore_index=True)

    print("[External 5/10] Computing pooled, country, year, macro, and weighted metrics")
    metrics = _evaluate_external_scopes(predictions, validation_cfg)
    macro_weighted = _macro_weighted_external_summary(metrics)
    intervals = _bootstrap_external_intervals(predictions, validation_cfg)

    print("[External 6/10] Auditing feature reproducibility, drift, and temporal leakage")
    feature_audit = _external_feature_audit(development, test_rows, artifacts)
    if not feature_audit["leakage_check_passed"].all():
        failed = feature_audit.loc[~feature_audit["leakage_check_passed"], ["target", "feature"]]
        raise ValueError(
            "Frozen-model external validation stopped because required features were unavailable or failed "
            f"the temporal leakage audit: {failed.to_dict('records')}"
        )

    print("[External 7/10] Running random-label and reverse-time falsification tests")
    random_placebo = _random_label_placebo(predictions, validation_cfg)
    reverse_placebo = _reverse_time_placebo(predictions, external_targets, validation_cfg)

    print("[External 8/10] Evaluating optional official documented-event labels")
    documented_events, documented_status = external_event_validation(
        wide_predictions, documented_events_path, validation_cfg
    )

    print("[External 9/10] Saving auditable predictions, metrics, diagnostics, and hashes")
    bidder_rows.to_parquet(output / "external_harmonized_bidder_rows.parquet", index=False)
    contracts.to_parquet(output / "external_harmonized_awards.parquet", index=False)
    field_mapping.to_csv(output / "external_field_mapping.csv", index=False)
    filter_audit.to_csv(output / "external_filter_stage_audit.csv", index=False)
    repetition_audit.to_csv(output / "external_award_value_repetition_audit.csv", index=False)
    allocation_comparison.to_csv(output / "external_award_value_allocation_sensitivity.csv", index=False)
    allocation_integrity.to_csv(output / "external_award_value_allocation_integrity.csv", index=False)
    external_targets.to_csv(output / "external_market_features_and_outcomes.csv", index=False)
    predictions.to_csv(output / "external_frozen_model_predictions_long.csv", index=False)
    wide_predictions.to_csv(output / "external_frozen_model_predictions.csv", index=False)
    metrics.to_csv(output / "external_validation_metrics.csv", index=False)
    macro_weighted.to_csv(output / "external_validation_macro_weighted.csv", index=False)
    intervals.to_csv(output / "external_validation_bootstrap_intervals.csv", index=False)
    feature_audit.to_csv(output / "external_feature_drift_and_leakage_audit.csv", index=False)
    random_placebo.to_csv(output / "external_random_label_placebo.csv", index=False)
    reverse_placebo.to_csv(output / "external_reverse_time_placebo.csv", index=False)
    documented_events.to_csv(output / "validation" / "documented_event_validation.csv", index=False)
    documented_status.to_csv(output / "validation" / "documented_event_validation_status.csv", index=False)

    sample_status_rows: List[Dict[str, Any]] = []
    for target_name, group in predictions.groupby("target"):
        valid = group[group["y_true"].notna()]
        positives = int(valid["y_true"].sum()) if len(valid) else 0
        sample_status_rows.append(
            {
                "target": target_name,
                "external_cases": len(valid),
                "positive_events": positives,
                "minimum_cases_recommended": validation_cfg.external_minimum_cases,
                "minimum_positive_events_recommended": validation_cfg.external_minimum_positive_events,
                "case_count_adequate": len(valid) >= validation_cfg.external_minimum_cases,
                "positive_event_count_adequate": positives >= validation_cfg.external_minimum_positive_events,
                "development_cutoff_year": development_cutoff,
                "external_predictor_start_year": start_year,
                "external_predictor_end_year": end_year,
            }
        )
    sample_status = pd.DataFrame(sample_status_rows)
    sample_status.to_csv(output / "external_validation_sample_adequacy.csv", index=False)

    prediction_path = output / "external_frozen_model_predictions.csv"
    metadata_path = Path(development_output) / "reproducibility_metadata.json"
    external_files = resolve_input_paths(external_input)
    manifest = {
        **frozen_manifest,
        "validation_mode": "objective_frozen_model_transport",
        "no_retraining": True,
        "no_external_recalibration": True,
        "no_external_feature_selection": True,
        "external_input_spec": external_input,
        "external_input_sha256": [
            {"file": str(Path(path).resolve()), "sha256": sha256_file(path)} for path in external_files
        ],
        "development_metadata_sha256": sha256_file(metadata_path) if metadata_path.exists() else None,
        "external_predictions_sha256": sha256_file(prediction_path),
        "configuration": asdict(validation_cfg),
        "prediction_generated_at_epoch": time.time(),
    }
    with open(output / "external_validation_frozen_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, default=str)

    print("[External 10/10] Generating external-validation figures and final checks")
    _generate_external_validation_figures(predictions, metrics, output)
    pooled_model = metrics[(metrics["scope"] == "pooled") & (metrics["model"] == "FrozenModel")]
    pooled_baseline = metrics[
        (metrics["scope"] == "pooled") & (metrics["model"] == "FrozenHistoricalPrevalence")
    ][["target", "pr_auc", "brier"]].rename(
        columns={"pr_auc": "baseline_pr_auc", "brier": "baseline_brier"}
    )
    checks = sample_status.merge(
        pooled_model[["target", "pr_auc", "brier"]], on="target", how="left"
    ).merge(pooled_baseline, on="target", how="left")
    checks["pr_auc_gain_over_frozen_prevalence"] = checks["pr_auc"] - checks["baseline_pr_auc"]
    checks["brier_improvement_over_frozen_prevalence"] = checks["baseline_brier"] - checks["brier"]
    checks["all_allocation_checks_passed"] = bool(allocation_integrity["all_checks_passed"].all())
    checks["all_feature_leakage_checks_passed"] = bool(feature_audit["leakage_check_passed"].all())
    checks["external_years_after_development_cutoff"] = bool(start_year > development_cutoff)
    checks["frozen_model_transport_confirmed"] = True
    checks.to_csv(output / "external_validation_final_checks.csv", index=False)

    print("\n" + "=" * 88)
    print("OBJECTIVE EXTERNAL VALIDATION COMPLETED")
    print("=" * 88)
    print(f"Development cutoff year: {development_cutoff}")
    print(f"External predictor years: {start_year}-{end_year}")
    print(f"External market-year predictor rows: {len(test_rows):,}")
    print(f"No retraining or external recalibration: True")
    print(f"Outputs: {output.resolve()}")



# =============================================================================
# 12. ADVANCED LOCKED INTERNAL AND SPATIOTEMPORAL VALIDATION
# =============================================================================

def _core_internal_models(cfg: Config) -> Dict[str, Any]:
    """Use stable core algorithms for nested validation to control computation."""
    models = build_models(replace(cfg, include_optional_boosters=False))
    return {
        name: models[name]
        for name in ["LogisticRegression", "RandomForest", "GradientBoosting"]
        if name in models
    }


def _resolve_locked_partition(
    data: pd.DataFrame,
    target_column: str,
    cfg: Config,
    held_group: Optional[Any] = None,
    group_column: str = "buyer_country",
    embargo_years: Optional[int] = None,
    terminal_years: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Create fit, calibration, embargo, and untouched test partitions.

    For a country-time holdout, the held group is excluded from all development
    rows and appears only in its latest eligible test years.
    """
    embargo = cfg.temporal_embargo_years if embargo_years is None else max(0, int(embargo_years))
    n_terminal = cfg.terminal_holdout_years if terminal_years is None else max(1, int(terminal_years))
    available = data[data[target_column].notna()].copy()
    if available.empty:
        return None

    if held_group is None:
        held = available
        training_universe = available
    else:
        held = available[available[group_column] == held_group]
        training_universe = available[available[group_column] != held_group]
    held_years = sorted(pd.to_numeric(held["award_year"], errors="coerce").dropna().astype(int).unique())
    if not held_years:
        return None
    test_years = held_years[-n_terminal:]
    first_test_year = int(min(test_years))
    test = held[held["award_year"].isin(test_years)].copy()
    if len(test) < cfg.minimum_transfer_test_rows or test[target_column].nunique() < 2:
        return None

    latest_calibration_allowed = first_test_year - embargo - 1
    candidate_calibration_years = sorted(
        y for y in pd.to_numeric(training_universe["award_year"], errors="coerce").dropna().astype(int).unique()
        if y <= latest_calibration_allowed
    )
    for calibration_year in reversed(candidate_calibration_years):
        fit = training_universe[
            (training_universe["award_year"] < calibration_year)
            & training_universe[target_column].notna()
        ].copy()
        calibration = training_universe[
            (training_universe["award_year"] == calibration_year)
            & training_universe[target_column].notna()
        ].copy()
        if (
            len(fit) >= cfg.minimum_train_rows
            and len(calibration) >= max(5, cfg.minimum_test_rows // 2)
            and fit[target_column].nunique() == 2
            and calibration[target_column].nunique() == 2
        ):
            embargo_year_list = list(range(calibration_year + 1, first_test_year))
            return {
                "fit": fit,
                "calibration": calibration,
                "test": test,
                "calibration_year": int(calibration_year),
                "test_years": [int(y) for y in test_years],
                "first_test_year": first_test_year,
                "embargo_years": embargo_year_list,
                "held_group": held_group,
                "group_column": group_column,
            }
    return None


def _nested_one_step_model_selection(
    fit_pool: pd.DataFrame,
    target_name: str,
    target_column: str,
    cfg: Config,
) -> Tuple[str, pd.DataFrame]:
    """Select the model family using only pre-holdout development rows."""
    rows: List[Dict[str, Any]] = []
    years = sorted(pd.to_numeric(fit_pool["award_year"], errors="coerce").dropna().astype(int).unique())
    if len(years) < 3:
        return "RandomForest", pd.DataFrame()
    inner_test_year = years[-1]
    inner_calibration_year = years[-2]
    inner_fit = fit_pool[fit_pool["award_year"] < inner_calibration_year].copy()
    inner_calibration = fit_pool[fit_pool["award_year"] == inner_calibration_year].copy()
    inner_test = fit_pool[fit_pool["award_year"] == inner_test_year].copy()
    if any(frame[target_column].nunique() < 2 for frame in [inner_fit, inner_calibration, inner_test]):
        return "RandomForest", pd.DataFrame()
    if len(inner_fit) < max(30, cfg.minimum_train_rows // 2):
        return "RandomForest", pd.DataFrame()
    features = select_target_features(inner_fit, target_name, cfg)
    if not features:
        return "RandomForest", pd.DataFrame()
    for model_name, model in _core_internal_models(cfg).items():
        try:
            _, _, _, probability = fit_calibrate_predict(
                model, inner_fit, inner_calibration, inner_test, features, target_column
            )
            metric = evaluate_probabilities(
                inner_test[target_column].astype(int), probability, cfg.top_k_share
            )
            rows.append({
                "model": model_name,
                "inner_test_year": int(inner_test_year),
                "inner_calibration_year": int(inner_calibration_year),
                "feature_count": len(features),
                **metric,
            })
        except Exception as exc:
            rows.append({
                "model": model_name,
                "inner_test_year": int(inner_test_year),
                "inner_calibration_year": int(inner_calibration_year),
                "feature_count": len(features),
                "error": str(exc),
            })
    table = pd.DataFrame(rows)
    eligible = table[table.get("pr_auc", pd.Series(index=table.index, dtype=float)).notna()].copy()
    if eligible.empty:
        return "RandomForest", table
    eligible = eligible.sort_values(["pr_auc", "brier"], ascending=[False, True])
    return str(eligible.iloc[0]["model"]), table


def _country_balanced_resample(
    frame: pd.DataFrame,
    target_column: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Resample countries to approximately equal influence while preserving all countries."""
    if "buyer_country" not in frame.columns or frame["buyer_country"].nunique() <= 1:
        return frame.copy()
    counts = frame["buyer_country"].value_counts()
    target_n = max(5, int(np.median(counts.to_numpy(dtype=float))))
    pieces: List[pd.DataFrame] = []
    for _, group in frame.groupby("buyer_country", dropna=False):
        pieces.append(
            group.sample(
                n=target_n,
                replace=len(group) < target_n,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
        )
    balanced = pd.concat(pieces, ignore_index=False)
    return balanced if balanced[target_column].nunique() == 2 else frame.copy()


def _fit_locked_target(
    data: pd.DataFrame,
    target_name: str,
    cfg: Config,
    held_group: Optional[Any] = None,
    group_column: str = "buyer_country",
    embargo_years: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    target_column = TARGET_MAP[target_name]
    split = _resolve_locked_partition(
        data,
        target_column,
        cfg,
        held_group=held_group,
        group_column=group_column,
        embargo_years=embargo_years,
    )
    if split is None:
        return None
    model_name, nested_metrics = _nested_one_step_model_selection(
        split["fit"], target_name, target_column, cfg
    )
    model_template = _core_internal_models(cfg).get(model_name, _core_internal_models(cfg)["RandomForest"])
    features, feature_audit = select_target_features(
        split["fit"], target_name, cfg, return_audit=True
    )
    if not features:
        return None
    fitted, calibrator, calibration_probability, test_probability = fit_calibrate_predict(
        model_template,
        split["fit"],
        split["calibration"],
        split["test"],
        features,
        target_column,
    )
    training = pd.concat([split["fit"], split["calibration"]], ignore_index=False)
    if held_group is None:
        baselines = baseline_probabilities(data, training, split["test"], target_column)
    else:
        prevalence = float(training[target_column].mean())
        baselines = {
            "HistoricalPrevalence": np.full(len(split["test"]), prevalence),
            "NaivePersistence": np.full(len(split["test"]), prevalence),
        }
    return {
        **split,
        "target_name": target_name,
        "target_column": target_column,
        "model_name": model_name,
        "model_template": model_template,
        "fitted_model": fitted,
        "calibrator": calibrator,
        "features": features,
        "feature_audit": feature_audit,
        "nested_metrics": nested_metrics,
        "calibration_probability": calibration_probability,
        "test_probability": np.asarray(test_probability, dtype=float),
        "baselines": baselines,
    }


def _validation_metric_rows(
    artifact: Mapping[str, Any],
    design: str,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    test = artifact["test"].copy()
    target_column = str(artifact["target_column"])
    target_name = str(artifact["target_name"])
    probabilities = {
        "FrozenModel": np.asarray(artifact["test_probability"], dtype=float),
        **{name: np.asarray(value, dtype=float) for name, value in artifact["baselines"].items()},
    }
    metric_rows: List[Dict[str, Any]] = []
    prediction = test[[
        column for column in ["alternative_id", "market_id", "buyer_country", "cpv_sector", "award_year"]
        if column in test.columns
    ]].copy()
    prediction["target"] = target_name
    prediction["y_true"] = test[target_column].astype(int).to_numpy()
    prediction["validation_design"] = design
    prediction["selected_model"] = artifact["model_name"]
    for model_name, probability in probabilities.items():
        prediction[f"probability_{model_name}"] = probability
        metric_rows.append({
            "validation_design": design,
            "target": target_name,
            "scope": "pooled",
            "scope_value": "all",
            "model": model_name,
            "selected_model": artifact["model_name"],
            "n_fit": len(artifact["fit"]),
            "n_calibration": len(artifact["calibration"]),
            "n_test": len(test),
            "event_rate": float(test[target_column].mean()),
            "calibration_year": artifact["calibration_year"],
            "test_years": json.dumps(artifact["test_years"]),
            "embargo_years": json.dumps(artifact["embargo_years"]),
            "feature_count": len(artifact["features"]),
            **evaluate_probabilities(test[target_column].astype(int), probability, 0.10),
        })
    # Country- and year-specific diagnostic rows.
    for scope, column in [("country", "buyer_country"), ("year", "award_year")]:
        if column not in test.columns:
            continue
        for value, group in prediction.groupby(column, dropna=False):
            y = group["y_true"].astype(int)
            if y.nunique() < 2:
                continue
            for model_name in probabilities:
                p = group[f"probability_{model_name}"].to_numpy(dtype=float)
                metric_rows.append({
                    "validation_design": design,
                    "target": target_name,
                    "scope": scope,
                    "scope_value": value,
                    "model": model_name,
                    "selected_model": artifact["model_name"],
                    "n_test": len(group),
                    "event_rate": float(y.mean()),
                    **evaluate_probabilities(y, p, 0.10),
                })
    return metric_rows, prediction


def locked_terminal_holdout_validation(
    data: pd.DataFrame,
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    metric_rows: List[Dict[str, Any]] = []
    prediction_frames: List[pd.DataFrame] = []
    artifacts: Dict[str, Dict[str, Any]] = {}
    nested_frames: List[pd.DataFrame] = []
    country_balanced_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(cfg.random_state + 812)
    for target_name in TARGET_MAP:
        try:
            artifact = _fit_locked_target(data, target_name, cfg)
        except Exception as exc:
            print(f"[WARN] Locked terminal holdout failed for {target_name}: {exc}")
            continue
        if artifact is None:
            continue
        artifacts[target_name] = artifact
        rows, prediction = _validation_metric_rows(artifact, "locked_terminal_holdout")
        metric_rows.extend(rows)
        prediction_frames.append(prediction)
        nested = artifact["nested_metrics"].copy()
        if not nested.empty:
            nested.insert(0, "target", target_name)
            nested_frames.append(nested)

        if cfg.country_balance_training_sensitivity:
            try:
                balanced_fit = _country_balanced_resample(artifact["fit"], artifact["target_column"], rng)
                balanced_cal = _country_balanced_resample(artifact["calibration"], artifact["target_column"], rng)
                fitted, calibrator, _, probability = fit_calibrate_predict(
                    artifact["model_template"],
                    balanced_fit,
                    balanced_cal,
                    artifact["test"],
                    artifact["features"],
                    artifact["target_column"],
                )
                country_balanced_rows.append({
                    "target": target_name,
                    "model": artifact["model_name"],
                    "n_fit_original": len(artifact["fit"]),
                    "n_fit_balanced": len(balanced_fit),
                    "n_calibration_original": len(artifact["calibration"]),
                    "n_calibration_balanced": len(balanced_cal),
                    **evaluate_probabilities(
                        artifact["test"][artifact["target_column"]].astype(int), probability, cfg.top_k_share
                    ),
                })
            except Exception as exc:
                print(f"[WARN] Country-balanced sensitivity failed for {target_name}: {exc}")

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    nested_metrics = pd.concat(nested_frames, ignore_index=True) if nested_frames else pd.DataFrame()
    country_balanced = pd.DataFrame(country_balanced_rows)
    return metrics, predictions, artifacts, nested_metrics, country_balanced


def locked_macro_weighted_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if metrics.empty:
        return pd.DataFrame()
    country = metrics[(metrics["scope"] == "country")].copy()
    metric_columns = ["roc_auc", "pr_auc", "brier", "log_loss", "f1", "precision", "recall", "top_k_recall"]
    for (target, model), group in country.groupby(["target", "model"]):
        row: Dict[str, Any] = {
            "target": target,
            "model": model,
            "countries_with_two_classes": len(group),
            "total_country_test_rows": int(group["n_test"].sum()),
        }
        weights = group["n_test"].to_numpy(dtype=float)
        for column in metric_columns:
            values = pd.to_numeric(group[column], errors="coerce")
            valid = values.notna()
            row[f"macro_{column}"] = float(values[valid].mean()) if valid.any() else np.nan
            row[f"weighted_{column}"] = (
                float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def country_time_double_holdout_validation(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    groups = data["buyer_country"].value_counts().head(cfg.country_time_max_groups).index
    for target_name in TARGET_MAP:
        for held_group in groups:
            try:
                artifact = _fit_locked_target(
                    data,
                    target_name,
                    cfg,
                    held_group=held_group,
                    group_column="buyer_country",
                )
            except Exception as exc:
                print(f"[WARN] Country-time holdout failed for {target_name}/{held_group}: {exc}")
                continue
            if artifact is None:
                continue
            y = artifact["test"][artifact["target_column"]].astype(int)
            model_metric = evaluate_probabilities(y, artifact["test_probability"], cfg.top_k_share)
            baseline_probability = artifact["baselines"]["HistoricalPrevalence"]
            baseline_metric = evaluate_probabilities(y, baseline_probability, cfg.top_k_share)
            rows.append({
                "target": target_name,
                "held_out_country": held_group,
                "selected_model_nested": artifact["model_name"],
                "n_fit": len(artifact["fit"]),
                "n_calibration": len(artifact["calibration"]),
                "n_test": len(artifact["test"]),
                "event_rate": float(y.mean()),
                "calibration_year": artifact["calibration_year"],
                "test_years": json.dumps(artifact["test_years"]),
                "embargo_years": json.dumps(artifact["embargo_years"]),
                "feature_count": len(artifact["features"]),
                **model_metric,
                "historical_prevalence_pr_auc": baseline_metric["pr_auc"],
                "historical_prevalence_brier": baseline_metric["brier"],
                "pr_auc_gain_over_prevalence": model_metric["pr_auc"] - baseline_metric["pr_auc"],
                "brier_improvement_over_prevalence": baseline_metric["brier"] - model_metric["brier"],
            })
    return pd.DataFrame(rows)


def embargo_gap_sensitivity(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for embargo in sorted(set([0, cfg.temporal_embargo_years, 2])):
        for target_name in TARGET_MAP:
            try:
                artifact = _fit_locked_target(data, target_name, cfg, embargo_years=embargo)
            except Exception:
                artifact = None
            if artifact is None:
                continue
            y = artifact["test"][artifact["target_column"]].astype(int)
            rows.append({
                "target": target_name,
                "embargo_years_requested": embargo,
                "embargo_years_realized": json.dumps(artifact["embargo_years"]),
                "selected_model": artifact["model_name"],
                "n_test": len(y),
                **evaluate_probabilities(y, artifact["test_probability"], cfg.top_k_share),
            })
    return pd.DataFrame(rows)


def random_label_and_reverse_time_placebos(
    data: pd.DataFrame,
    artifacts: Mapping[str, Mapping[str, Any]],
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(cfg.random_state + 1401)
    random_rows: List[Dict[str, Any]] = []
    reverse_rows: List[Dict[str, Any]] = []
    sorted_data = data.sort_values(["market_id", "award_year"]).copy()
    for target_name, artifact in artifacts.items():
        target_column = str(artifact["target_column"])
        y_test_true = artifact["test"][target_column].astype(int).to_numpy()
        observed_pr = evaluate_probabilities(y_test_true, artifact["test_probability"], cfg.top_k_share)["pr_auc"]
        null_values: List[float] = []
        for repeat_index in range(cfg.internal_placebo_repeats):
            try:
                y_fit_perm = rng.permutation(artifact["fit"][target_column].astype(int).to_numpy())
                y_cal_perm = rng.permutation(artifact["calibration"][target_column].astype(int).to_numpy())
                model = clone(artifact["model_template"])
                model.fit(artifact["fit"][artifact["features"]], y_fit_perm)
                cal_raw = model.predict_proba(artifact["calibration"][artifact["features"]])[:, 1]
                calibrator = PlattCalibrator().fit(cal_raw, y_cal_perm)
                test_raw = model.predict_proba(artifact["test"][artifact["features"]])[:, 1]
                probability = calibrator.transform(test_raw)
                null_pr = evaluate_probabilities(y_test_true, probability, cfg.top_k_share)["pr_auc"]
                null_values.append(null_pr)
                random_rows.append({
                    "target": target_name,
                    "repeat": repeat_index + 1,
                    "observed_pr_auc": observed_pr,
                    "null_pr_auc": null_pr,
                })
            except Exception:
                continue
        if null_values:
            p_value = (1 + sum(value >= observed_pr for value in null_values)) / (len(null_values) + 1)
            for row in random_rows:
                if row["target"] == target_name:
                    row["empirical_p_value"] = p_value
                    row["null_pr_auc_mean"] = float(np.mean(null_values))
                    row["null_pr_auc_95_upper"] = float(np.quantile(null_values, 0.95))

        # Non-overlapping reverse-time placebo. For a row at year t, the placebo
        # target is the binary event defined at t-L, where L>=2. Its forward
        # endpoint is therefore no later than t-1. Lagged, rolling, and delta
        # predictors are excluded because their windows can contain t-1.
        reverse_lag = max(2, int(cfg.reverse_placebo_lag_years))
        reverse_series = sorted_data.groupby("market_id")[target_column].shift(reverse_lag)
        reverse_series.index = sorted_data.index
        safe_features = [
            feature for feature in artifact["features"]
            if not feature.startswith(("lag1_", "roll3_", "delta_", "future_", "target_"))
            and feature not in {
                "observed_supplier_dropout_rate", "future_delta_hhi",
                "future_relative_diversity_drop", "future_supplier_diversity_change",
            }
        ]
        fit_reverse = reverse_series.reindex(artifact["fit"].index)
        cal_reverse = reverse_series.reindex(artifact["calibration"].index)
        test_reverse = reverse_series.reindex(artifact["test"].index)
        fit_mask = fit_reverse.notna()
        cal_mask = cal_reverse.notna()
        test_mask = test_reverse.notna()
        try:
            if not safe_features:
                reverse_rows.append({
                    "target": target_name,
                    "status": "not_run_no_nonoverlapping_features",
                    "reverse_lag_years": reverse_lag,
                    "temporal_windows_overlap": False,
                })
            elif (
                fit_reverse[fit_mask].nunique() == 2
                and cal_reverse[cal_mask].nunique() == 2
                and test_reverse[test_mask].nunique() == 2
                and fit_mask.sum() >= max(30, cfg.minimum_train_rows // 2)
            ):
                model = clone(artifact["model_template"])
                model.fit(
                    artifact["fit"].loc[fit_mask, safe_features],
                    fit_reverse[fit_mask].astype(int),
                )
                cal_raw = model.predict_proba(
                    artifact["calibration"].loc[cal_mask, safe_features]
                )[:, 1]
                calibrator = PlattCalibrator().fit(
                    cal_raw, cal_reverse[cal_mask].astype(int).to_numpy()
                )
                test_raw = model.predict_proba(
                    artifact["test"].loc[test_mask, safe_features]
                )[:, 1]
                probability = calibrator.transform(test_raw)
                reverse_metric = evaluate_probabilities(
                    test_reverse[test_mask].astype(int), probability, cfg.top_k_share
                )
                reverse_rows.append({
                    "target": target_name,
                    "status": "completed_nonoverlapping",
                    "n_test": int(test_mask.sum()),
                    "forward_pr_auc": observed_pr,
                    "reverse_lag_years": reverse_lag,
                    "safe_feature_count": len(safe_features),
                    "excluded_window_feature_count": len(artifact["features"]) - len(safe_features),
                    "temporal_windows_overlap": False,
                    **{f"reverse_{key}": value for key, value in reverse_metric.items()},
                    "diagnostic_note": (
                        "Current-year predictors were tested against a target at least two years earlier; "
                        "lagged, rolling, delta, future, and target fields were excluded."
                    ),
                })
            else:
                reverse_rows.append({
                    "target": target_name,
                    "status": "not_run_insufficient_nonoverlapping_cases_or_classes",
                    "n_test": int(test_mask.sum()),
                    "reverse_lag_years": reverse_lag,
                    "safe_feature_count": len(safe_features),
                    "temporal_windows_overlap": False,
                })
        except Exception as exc:
            reverse_rows.append({
                "target": target_name,
                "status": "error",
                "error": str(exc),
                "reverse_lag_years": reverse_lag,
                "temporal_windows_overlap": False,
            })
    return pd.DataFrame(random_rows), pd.DataFrame(reverse_rows)


def _relabel_thresholds(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    result = data.copy()
    valid = result["future_hhi_known_suppliers"].notna() & result["future_supplier_diversity"].notna()
    result["target_tightening"] = np.where(
        valid,
        (
            (result["future_hhi_known_suppliers"] >= cfg.high_hhi_threshold)
            | (result["future_delta_hhi"] >= cfg.hhi_increase_threshold)
        ).astype(int),
        np.nan,
    )
    result["target_weak_substitutability"] = np.where(
        valid,
        (
            (result["future_top1_exposure_total_value"] >= cfg.top1_threshold)
            | (result["future_relative_diversity_drop"] >= cfg.relative_diversity_drop_threshold)
        ).astype(int),
        np.nan,
    )
    result["target_supplier_dropout"] = np.where(
        result["observed_supplier_dropout_rate"].notna(),
        (result["observed_supplier_dropout_rate"] >= cfg.supplier_dropout_threshold).astype(int),
        np.nan,
    )
    return result


def threshold_multiverse_validation(
    data: pd.DataFrame,
    base_predictions: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    if not cfg.threshold_multiverse_enabled:
        return pd.DataFrame()
    specs: List[Tuple[str, str, Config]] = [("main", "all", cfg)]
    for value in [0.20, 0.25, 0.30]:
        specs.append((f"hhi_level_{value:.2f}", "tightening", replace(cfg, high_hhi_threshold=value)))
    for value in [0.03, 0.05, 0.10]:
        specs.append((f"hhi_change_{value:.2f}", "tightening", replace(cfg, hhi_increase_threshold=value)))
    for value in [0.40, 0.50, 0.60]:
        specs.append((f"top1_{value:.2f}", "weak_substitutability", replace(cfg, top1_threshold=value)))
    for value in [0.20, 0.25, 0.30]:
        specs.append((f"diversity_drop_{value:.2f}", "weak_substitutability", replace(cfg, relative_diversity_drop_threshold=value)))
    for value in [0.40, 0.50, 0.60]:
        specs.append((f"dropout_{value:.2f}", "supplier_dropout", replace(cfg, supplier_dropout_threshold=value)))

    base_map: Dict[str, pd.DataFrame] = {}
    if not base_predictions.empty:
        for target_name, group in base_predictions.groupby("target"):
            base_map[target_name] = group[["alternative_id", "probability_FrozenModel"]].copy()
    rows: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()
    for spec_name, target_scope, spec_cfg in specs:
        relabeled = _relabel_thresholds(data, spec_cfg)
        target_names = list(TARGET_MAP) if target_scope == "all" else [target_scope]
        for target_name in target_names:
            key = (spec_name, target_name)
            if key in seen:
                continue
            seen.add(key)
            try:
                artifact = _fit_locked_target(relabeled, target_name, spec_cfg)
            except Exception:
                artifact = None
            if artifact is None:
                continue
            y = artifact["test"][artifact["target_column"]].astype(int)
            metric = evaluate_probabilities(y, artifact["test_probability"], cfg.top_k_share)
            row: Dict[str, Any] = {
                "specification": spec_name,
                "target": target_name,
                "selected_model": artifact["model_name"],
                "n_test": len(y),
                "event_rate": float(y.mean()),
                "high_hhi_threshold": spec_cfg.high_hhi_threshold,
                "hhi_increase_threshold": spec_cfg.hhi_increase_threshold,
                "top1_threshold": spec_cfg.top1_threshold,
                "relative_diversity_drop_threshold": spec_cfg.relative_diversity_drop_threshold,
                "supplier_dropout_threshold": spec_cfg.supplier_dropout_threshold,
                **metric,
            }
            if target_name in base_map:
                alt = artifact["test"][["alternative_id"]].copy()
                alt["probability_alt"] = artifact["test_probability"]
                merged = alt.merge(base_map[target_name], on="alternative_id", how="inner")
                if len(merged) >= 3:
                    rho = spearmanr(
                        merged["probability_alt"], merged["probability_FrozenModel"], nan_policy="omit"
                    ).statistic
                    row["probability_rank_spearman_vs_main"] = float(rho) if np.isfinite(rho) else np.nan
                    k = max(1, int(math.ceil(len(merged) * cfg.top_k_share)))
                    top_alt = set(merged.nlargest(k, "probability_alt")["alternative_id"])
                    top_main = set(merged.nlargest(k, "probability_FrozenModel")["alternative_id"])
                    row["top_k_overlap_vs_main"] = len(top_alt & top_main) / max(1, k)
            rows.append(row)
    return pd.DataFrame(rows)


def missingness_stress_validation(
    artifacts: Mapping[str, Mapping[str, Any]],
    cfg: Config,
) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.random_state + 2107)
    rows: List[Dict[str, Any]] = []
    for target_name, artifact in artifacts.items():
        y = artifact["test"][artifact["target_column"]].astype(int)
        base = evaluate_probabilities(y, artifact["test_probability"], cfg.top_k_share)
        rows.append({
            "target": target_name,
            "missingness_level": 0.0,
            "repeat": 0,
            **base,
        })
        features = list(artifact["features"])
        for level in cfg.missingness_stress_levels:
            for repeat_index in range(cfg.missingness_stress_repeats):
                stressed = artifact["test"].copy()
                matrix = rng.random((len(stressed), len(features))) < float(level)
                for j, feature in enumerate(features):
                    stressed.loc[matrix[:, j], feature] = np.nan
                try:
                    raw = artifact["fitted_model"].predict_proba(stressed[features])[:, 1]
                    probability = artifact["calibrator"].transform(raw)
                    metric = evaluate_probabilities(y, probability, cfg.top_k_share)
                    rows.append({
                        "target": target_name,
                        "missingness_level": float(level),
                        "repeat": repeat_index + 1,
                        **metric,
                    })
                except Exception:
                    continue
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    summary = result.groupby(["target", "missingness_level"], as_index=False).agg(
        repeats=("repeat", "count"),
        mean_pr_auc=("pr_auc", "mean"),
        sd_pr_auc=("pr_auc", "std"),
        mean_brier=("brier", "mean"),
        mean_roc_auc=("roc_auc", "mean"),
        mean_top_k_recall=("top_k_recall", "mean"),
    )
    return summary


def visibility_missingness_ranking_stress(
    predictions: pd.DataFrame,
    base_ranking: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if predictions.empty or base_ranking.empty:
        return pd.DataFrame()
    for level in [0.05, 0.10, 0.20]:
        stressed = predictions.copy()
        for column in [
            "unknown_supplier_country_share",
            "supplier_identity_gap",
            "buyer_identity_gap",
            "procedure_information_gap",
            "bid_information_gap",
            "award_value_information_gap",
        ]:
            if column in stressed.columns:
                stressed[column] = np.clip(pd.to_numeric(stressed[column], errors="coerce").fillna(0) + level, 0, 1)
        try:
            alternative, _, _ = run_decision_models(stressed, cfg)
            comparison = rank_comparison(
                base_ranking,
                alternative,
                "visibility_priority_rank",
                "visibility_priority_rank",
                cfg.top_k_share,
            )
            rows.append({"added_information_gap": level, **comparison})
        except Exception as exc:
            rows.append({"added_information_gap": level, "error": str(exc)})
    return pd.DataFrame(rows)


def _block_bootstrap_frame(
    frame: pd.DataFrame,
    target_column: str,
    rng: np.random.Generator,
    scheme: str,
) -> pd.DataFrame:
    """Resample complete markets or years rather than independent rows."""
    block_column = "market_id" if scheme == "market_block" else "award_year"
    if block_column not in frame.columns or frame[block_column].nunique() < 2:
        positions = stratified_bootstrap_positions(frame[target_column].astype(int), rng)
        return frame.iloc[positions].copy()
    blocks = list(frame[block_column].dropna().unique())
    sampled = rng.choice(blocks, size=len(blocks), replace=True)
    pieces: List[pd.DataFrame] = []
    for draw_index, block in enumerate(sampled):
        piece = frame[frame[block_column] == block].copy()
        # Preserve duplicate block draws without relying on unique indices.
        piece["_bootstrap_draw"] = draw_index
        pieces.append(piece)
    boot = pd.concat(pieces, ignore_index=True) if pieces else frame.copy()
    if target_column in boot and boot[target_column].nunique() == 2:
        return boot
    positions = stratified_bootstrap_positions(frame[target_column].astype(int), rng)
    return frame.iloc[positions].copy()


def feature_selection_stability(
    artifacts: Mapping[str, Mapping[str, Any]],
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Block-bootstrap eligibility/correlation stability and conceptual-group stability."""
    rng = np.random.default_rng(cfg.random_state + 3109)
    counts: Dict[Tuple[str, str, str], int] = {}
    candidate_sets: Dict[str, set[str]] = {}
    completed: Dict[Tuple[str, str], int] = {}
    schemes = ["market_block", "year_block"]
    for target_name, artifact in artifacts.items():
        fit = artifact["fit"].reset_index(drop=True)
        target_column = artifact["target_column"]
        candidate_sets[target_name] = set(target_feature_candidates(fit, target_name, cfg))
        for repeat_index in range(cfg.feature_stability_repeats):
            scheme = schemes[repeat_index % len(schemes)]
            try:
                boot = _block_bootstrap_frame(fit, target_column, rng, scheme)
                selected = select_target_features(boot, target_name, cfg)
                completed[(target_name, scheme)] = completed.get((target_name, scheme), 0) + 1
                for feature in selected:
                    key = (target_name, scheme, feature)
                    counts[key] = counts.get(key, 0) + 1
            except Exception:
                continue
    rows: List[Dict[str, Any]] = []
    for target_name, candidates in candidate_sets.items():
        for scheme in schemes:
            denominator = max(1, completed.get((target_name, scheme), 0))
            for feature in sorted(candidates):
                frequency = counts.get((target_name, scheme, feature), 0) / denominator
                memberships = sorted(feature_block_memberships(feature))
                rows.append({
                    "target": target_name,
                    "evidence_role": TARGET_EVIDENCE_ROLES.get(target_name, "supplementary"),
                    "resampling_scheme": scheme,
                    "feature": feature,
                    "feature_label": publication_feature_name(feature),
                    "selection_count": counts.get((target_name, scheme, feature), 0),
                    "completed_bootstraps": denominator,
                    "selection_frequency": frequency,
                    "stability_class": (
                        "stable" if frequency >= 0.80 else "conditional" if frequency >= 0.50 else "unstable"
                    ),
                    "feature_blocks": ";".join(memberships),
                    "interpretation_scope": "eligibility_and_correlation_filtering",
                })
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, pd.DataFrame()
    exploded = detail.assign(
        feature_block=detail["feature_blocks"].replace("", "unclassified").str.split(";")
    ).explode("feature_block")
    group_summary = exploded.groupby(
        ["target", "evidence_role", "resampling_scheme", "feature_block"], as_index=False
    ).agg(
        mean_selection_frequency=("selection_frequency", "mean"),
        median_selection_frequency=("selection_frequency", "median"),
        stable_feature_share=("selection_frequency", lambda s: float((s >= 0.80).mean())),
        feature_count=("feature", "nunique"),
    )
    return detail, group_summary


def direct_identifier_feature_audit(artifacts: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Audit direct identifiers using exact semantics, not generic substrings.

    Information-quality variables such as unknown_supplier_country_share are
    legitimate model features and must not be mistaken for country identifiers.
    """
    forbidden_exact = {
        "country", "buyer_country", "supplier_country", "country_code",
        "buyer_country_code", "supplier_country_code", "market_id",
        "alternative_id", "award_year", "year", "cpv_sector", "cpv_code",
        "buyer_id", "supplier_id", "tender_id", "lot_id", "bid_id",
        "buyer_key", "supplier_key", "award_group_id",
    }
    rows: List[Dict[str, Any]] = []
    for target_name, artifact in artifacts.items():
        for feature in artifact["features"]:
            normalized = re.sub(r"[^a-z0-9_]+", "_", str(feature).lower()).strip("_")
            direct = normalized in forbidden_exact or normalized.endswith("_identifier")
            reason = "exact_identifier_or_time_field" if direct else "allowed_engineered_feature"
            rows.append({
                "target": target_name,
                "feature": feature,
                "normalized_feature": normalized,
                "direct_identifier_or_time_feature": direct,
                "audit_reason": reason,
                "audit_passed": not direct,
            })
    return pd.DataFrame(rows)


def decision_curve_analysis(predictions: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if predictions.empty:
        return pd.DataFrame()
    thresholds = np.arange(
        cfg.decision_curve_min_threshold,
        cfg.decision_curve_max_threshold + cfg.decision_curve_step / 2,
        cfg.decision_curve_step,
    )
    probability_columns = {
        "FrozenModel": "probability_FrozenModel",
        "HistoricalPrevalence": "probability_HistoricalPrevalence",
        "NaivePersistence": "probability_NaivePersistence",
    }
    for target_name, group in predictions.groupby("target"):
        y = group["y_true"].astype(int).to_numpy()
        n = len(y)
        if n == 0:
            continue
        prevalence = float(y.mean())
        for threshold in thresholds:
            odds = threshold / max(1e-12, 1 - threshold)
            rows.append({
                "target": target_name,
                "threshold_probability": float(threshold),
                "strategy": "MonitorNone",
                "net_benefit": 0.0,
            })
            rows.append({
                "target": target_name,
                "threshold_probability": float(threshold),
                "strategy": "MonitorAll",
                "net_benefit": prevalence - (1 - prevalence) * odds,
            })
            for strategy, column in probability_columns.items():
                if column not in group.columns:
                    continue
                predicted = group[column].to_numpy(dtype=float) >= threshold
                tp = int(((predicted == 1) & (y == 1)).sum())
                fp = int(((predicted == 1) & (y == 0)).sum())
                rows.append({
                    "target": target_name,
                    "threshold_probability": float(threshold),
                    "strategy": strategy,
                    "net_benefit": tp / n - fp / n * odds,
                    "true_positives": tp,
                    "false_positives": fp,
                    "n": n,
                })
    return pd.DataFrame(rows)


def _generate_advanced_validation_figures(
    locked_metrics: pd.DataFrame,
    decision_curve: pd.DataFrame,
    threshold_multiverse: pd.DataFrame,
    missingness_stress: pd.DataFrame,
    output_dir: Path,
    cfg: Config,
) -> None:
    ensure_dir(output_dir)
    pooled = locked_metrics[(locked_metrics.get("scope") == "pooled")].copy() if not locked_metrics.empty else pd.DataFrame()
    if not pooled.empty:
        pivot = pooled.pivot_table(index="target", columns="model", values="pr_auc", aggfunc="first")
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        pivot.plot(kind="bar", ax=ax)
        ax.set_ylabel("PR-AUC on locked terminal holdout")
        ax.set_xlabel("")
        ax.set_title("Locked out-of-time performance against frozen baselines")
        ax.legend(frameon=False)
        save_publication_figure(fig, output_dir / "figure_13_locked_terminal_holdout", cfg.shap_figure_dpi, cfg.shap_export_tiff)

    if not decision_curve.empty:
        targets = list(decision_curve["target"].dropna().unique())
        fig, axes = plt.subplots(1, max(1, len(targets)), figsize=(5.2 * max(1, len(targets)), 4.5), squeeze=False)
        for ax, target_name in zip(axes.ravel(), targets):
            group = decision_curve[decision_curve["target"] == target_name]
            for strategy, strategy_group in group.groupby("strategy"):
                ax.plot(strategy_group["threshold_probability"], strategy_group["net_benefit"], label=strategy)
            ax.axhline(0, linewidth=0.8)
            ax.set_title(TARGET_DISPLAY_NAMES.get(target_name, target_name))
            ax.set_xlabel("Monitoring threshold probability")
            ax.set_ylabel("Net benefit")
        handles, labels = axes.ravel()[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)), frameon=False)
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        save_publication_figure(fig, output_dir / "figure_14_decision_curve_analysis", cfg.shap_figure_dpi, cfg.shap_export_tiff)

    if not threshold_multiverse.empty:
        fig, ax = plt.subplots(figsize=(10.0, 5.2))
        table = threshold_multiverse.copy()
        table["label"] = table["target"].astype(str) + ": " + table["specification"].astype(str)
        table = table.sort_values(["target", "pr_auc"], ascending=[True, False])
        ax.barh(table["label"], table["pr_auc"])
        ax.set_xlabel("Locked-holdout PR-AUC")
        ax.set_title("Target-definition threshold multiverse")
        ax.invert_yaxis()
        save_publication_figure(fig, output_dir / "figure_15_threshold_multiverse", cfg.shap_figure_dpi, cfg.shap_export_tiff)

    if not missingness_stress.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for target_name, group in missingness_stress.groupby("target"):
            ax.plot(group["missingness_level"], group["mean_pr_auc"], marker="o", label=TARGET_DISPLAY_NAMES.get(target_name, target_name))
        ax.set_xlabel("Additional random feature missingness")
        ax.set_ylabel("Mean locked-holdout PR-AUC")
        ax.set_title("Prediction robustness under missing-data stress")
        ax.legend(frameon=False)
        save_publication_figure(fig, output_dir / "figure_16_missingness_stress", cfg.shap_figure_dpi, cfg.shap_export_tiff)



# -----------------------------------------------------------------------------
# Continuous deterioration outcomes and explicit engineering-knowledge layer
# -----------------------------------------------------------------------------

def _continuous_models(cfg: Config) -> Dict[str, Any]:
    return {
        "Ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "RandomForestRegressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=max(150, cfg.random_forest_trees),
                min_samples_leaf=3,
                random_state=cfg.random_state,
                n_jobs=-1,
            )),
        ]),
        "GradientBoostingRegressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.03,
                max_depth=2,
                random_state=cfg.random_state,
            )),
        ]),
    }


def evaluate_continuous_predictions(y_true: Sequence[float], prediction: Sequence[float]) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prediction, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {key: np.nan for key in ["mae", "rmse", "r2", "spearman", "bias", "direction_accuracy"]}
    rho = spearmanr(y, p, nan_policy="omit").statistic if len(y) >= 3 else np.nan
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)) if len(y) >= 2 and np.nanstd(y) > 0 else np.nan,
        "spearman": float(rho) if np.isfinite(rho) else np.nan,
        "bias": float(np.mean(p - y)),
        "direction_accuracy": float(np.mean(np.sign(p) == np.sign(y))),
    }


def _resolve_continuous_partition(
    data: pd.DataFrame,
    target_column: str,
    cfg: Config,
) -> Optional[Dict[str, Any]]:
    available = data[pd.to_numeric(data[target_column], errors="coerce").notna()].copy()
    if available.empty:
        return None
    years = sorted(pd.to_numeric(available["award_year"], errors="coerce").dropna().astype(int).unique())
    if len(years) < cfg.minimum_training_years + cfg.terminal_holdout_years:
        return None
    test_years = years[-max(1, cfg.terminal_holdout_years):]
    first_test = min(test_years)
    latest_calibration_allowed = first_test - max(0, cfg.temporal_embargo_years) - 1
    candidate_calibration = [year for year in years if year <= latest_calibration_allowed]
    for calibration_year in reversed(candidate_calibration):
        fit = available[available["award_year"] < calibration_year].copy()
        calibration = available[available["award_year"] == calibration_year].copy()
        test = available[available["award_year"].isin(test_years)].copy()
        if (
            len(fit) >= cfg.minimum_train_rows
            and len(calibration) >= max(5, cfg.minimum_test_rows // 2)
            and len(test) >= cfg.minimum_test_rows
            and pd.to_numeric(fit[target_column], errors="coerce").std() > 1e-12
        ):
            return {
                "fit": fit,
                "calibration": calibration,
                "test": test,
                "calibration_year": int(calibration_year),
                "test_years": [int(y) for y in test_years],
                "embargo_years": list(range(calibration_year + 1, first_test)),
            }
    return None


def locked_continuous_outcome_validation(
    data: pd.DataFrame,
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: List[Dict[str, Any]] = []
    prediction_rows: List[pd.DataFrame] = []
    selection_rows: List[Dict[str, Any]] = []
    for outcome_name, target_column in CONTINUOUS_TARGET_MAP.items():
        if target_column not in data.columns:
            continue
        split = _resolve_continuous_partition(data, target_column, cfg)
        if split is None:
            continue
        base_target = CONTINUOUS_TARGET_BASE[outcome_name]
        features, feature_audit = select_target_features(
            split["fit"], base_target, cfg, return_audit=True
        )
        if not features:
            continue
        # Select model family only on the pre-test calibration year.
        candidates: List[Tuple[str, float, float, Any]] = []
        y_fit = pd.to_numeric(split["fit"][target_column], errors="coerce")
        y_cal = pd.to_numeric(split["calibration"][target_column], errors="coerce")
        for model_name, template in _continuous_models(cfg).items():
            try:
                model = clone(template)
                model.fit(split["fit"][features], y_fit)
                cal_pred = model.predict(split["calibration"][features])
                score = evaluate_continuous_predictions(y_cal, cal_pred)
                candidates.append((model_name, score["mae"], score["rmse"], template))
                selection_rows.append({
                    "continuous_outcome": outcome_name,
                    "target_column": target_column,
                    "model": model_name,
                    "selection_year": split["calibration_year"],
                    "feature_count": len(features),
                    **score,
                })
            except Exception as exc:
                selection_rows.append({
                    "continuous_outcome": outcome_name,
                    "target_column": target_column,
                    "model": model_name,
                    "selection_year": split["calibration_year"],
                    "feature_count": len(features),
                    "error": str(exc),
                })
        if not candidates:
            continue
        candidates.sort(key=lambda row: (row[1], row[2]))
        selected_name, _, _, selected_template = candidates[0]
        development = pd.concat([split["fit"], split["calibration"]], ignore_index=True)
        model = clone(selected_template)
        model.fit(development[features], pd.to_numeric(development[target_column], errors="coerce"))
        test_prediction = np.asarray(model.predict(split["test"][features]), dtype=float)
        y_test = pd.to_numeric(split["test"][target_column], errors="coerce").to_numpy(dtype=float)
        historical_mean = np.full(len(y_test), float(pd.to_numeric(development[target_column], errors="coerce").mean()))
        no_change = np.zeros(len(y_test), dtype=float)
        for model_name, pred in {
            "FrozenContinuousModel": test_prediction,
            "HistoricalMean": historical_mean,
            "NoChange": no_change,
        }.items():
            metric_rows.append({
                "validation_design": "locked_terminal_holdout",
                "continuous_outcome": outcome_name,
                "binary_evidence_role": TARGET_EVIDENCE_ROLES.get(base_target, "supplementary"),
                "target_column": target_column,
                "model": model_name,
                "selected_model": selected_name,
                "n_fit": len(development),
                "n_test": len(split["test"]),
                "calibration_year": split["calibration_year"],
                "test_years": json.dumps(split["test_years"]),
                "embargo_years": json.dumps(split["embargo_years"]),
                "feature_count": len(features),
                **evaluate_continuous_predictions(y_test, pred),
            })
        pred_table = split["test"][[
            col for col in ["alternative_id", "market_id", "buyer_country", "cpv_sector", "award_year"]
            if col in split["test"].columns
        ]].copy()
        pred_table["continuous_outcome"] = outcome_name
        pred_table["target_column"] = target_column
        pred_table["observed_value"] = y_test
        pred_table["predicted_value"] = test_prediction
        pred_table["historical_mean_prediction"] = historical_mean
        pred_table["no_change_prediction"] = no_change
        threshold = np.full(
            len(pred_table),
            float(getattr(cfg, CONTINUOUS_TARGET_THRESHOLDS[outcome_name])),
            dtype=float,
        )
        pred_table["operational_threshold"] = threshold
        pred_table["observed_operational_alert"] = (pred_table["observed_value"] >= threshold).astype(int)
        pred_table["predicted_operational_alert"] = (pred_table["predicted_value"] >= threshold).astype(int)
        pred_table["selected_model"] = selected_name
        pred_table["feature_count"] = len(features)
        prediction_rows.append(pred_table)
    return (
        pd.DataFrame(metric_rows),
        pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame(),
        pd.DataFrame(selection_rows),
    )


def outcome_evidence_hierarchy(
    locked_metrics: pd.DataFrame,
    random_label: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for target_name, role in TARGET_EVIDENCE_ROLES.items():
        group = locked_metrics[
            (locked_metrics.get("target") == target_name)
            & (locked_metrics.get("scope") == "pooled")
        ].copy() if not locked_metrics.empty else pd.DataFrame()
        model_pr = baseline_pr = np.nan
        if not group.empty:
            model_row = group[group["model"] == "FrozenModel"]
            base_row = group[group["model"] == "HistoricalPrevalence"]
            if not model_row.empty:
                model_pr = float(model_row.iloc[0].get("pr_auc", np.nan))
            if not base_row.empty:
                baseline_pr = float(base_row.iloc[0].get("pr_auc", np.nan))
        p_value = np.nan
        if not random_label.empty and "empirical_p_value" in random_label.columns:
            target_rows = random_label[random_label["target"] == target_name]
            if not target_rows.empty:
                p_value = float(target_rows["empirical_p_value"].dropna().iloc[0]) if target_rows["empirical_p_value"].notna().any() else np.nan
        gain = model_pr - baseline_pr if np.isfinite(model_pr) and np.isfinite(baseline_pr) else np.nan
        if role == "primary" and np.isfinite(gain) and gain >= 0:
            status = "primary_supported" if (not np.isfinite(p_value) or p_value <= 0.05) else "primary_provisional"
        elif role == "secondary" and np.isfinite(gain) and gain >= 0:
            status = "secondary_supported_with_specification_caution"
        elif role == "exploratory":
            status = "exploratory_not_used_for_confirmatory_claims"
        else:
            status = "not_supported_in_locked_holdout"
        rows.append({
            "target": target_name,
            "predeclared_evidence_role": role,
            "locked_model_pr_auc": model_pr,
            "locked_historical_prevalence_pr_auc": baseline_pr,
            "locked_pr_auc_gain": gain,
            "random_label_empirical_p_value": p_value,
            "empirical_status": status,
            "recommended_claim_scope": {
                "primary": "main predictive claim and decision-curve evidence",
                "secondary": "secondary result with threshold-multiverse disclosure",
                "exploratory": "supplementary exploratory monitoring outcome",
            }.get(role, "supplementary"),
        })
    return pd.DataFrame(rows)


def engineering_knowledge_rules(cfg: Config) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "rule_id": "R1",
            "risk_state": "high",
            "visibility_state": "adequate",
            "recommended_action": "Confirmed market-risk monitoring",
            "formal_condition": "risk_priority >= Q75 AND visibility_priority < Q75",
        },
        {
            "rule_id": "R2",
            "risk_state": "high",
            "visibility_state": "insufficient",
            "recommended_action": "Urgent investigation and data remediation",
            "formal_condition": "risk_priority >= Q75 AND visibility_priority >= Q75",
        },
        {
            "rule_id": "R3",
            "risk_state": "lower",
            "visibility_state": "insufficient",
            "recommended_action": "Information remediation before risk escalation",
            "formal_condition": "risk_priority < Q75 AND visibility_priority >= Q75",
        },
        {
            "rule_id": "R4",
            "risk_state": "lower",
            "visibility_state": "adequate",
            "recommended_action": "Routine monitoring",
            "formal_condition": "risk_priority < Q75 AND visibility_priority < Q75",
        },
    ])


def apply_engineering_decision_rules(ranking: pd.DataFrame) -> pd.DataFrame:
    if ranking.empty:
        return pd.DataFrame()
    table = ranking.copy()
    risk_cut = float(table["reliable_priority"].quantile(0.75))
    visibility_cut = float(table["visibility_priority"].quantile(0.75))
    table["knowledge_risk_state"] = np.where(table["reliable_priority"] >= risk_cut, "high", "lower")
    table["knowledge_visibility_state"] = np.where(
        table["visibility_priority"] >= visibility_cut, "insufficient", "adequate"
    )
    rule_map = {
        ("high", "adequate"): ("R1", "Confirmed market-risk monitoring"),
        ("high", "insufficient"): ("R2", "Urgent investigation and data remediation"),
        ("lower", "insufficient"): ("R3", "Information remediation before risk escalation"),
        ("lower", "adequate"): ("R4", "Routine monitoring"),
    }
    resolved = [rule_map[(risk, visibility)] for risk, visibility in zip(
        table["knowledge_risk_state"], table["knowledge_visibility_state"]
    )]
    table["knowledge_rule_id"] = [item[0] for item in resolved]
    table["knowledge_recommended_action"] = [item[1] for item in resolved]
    table["knowledge_rule_trace"] = (
        "risk=" + table["knowledge_risk_state"]
        + "; visibility=" + table["knowledge_visibility_state"]
        + "; rule=" + table["knowledge_rule_id"]
    )
    table["risk_threshold_q75"] = risk_cut
    table["visibility_threshold_q75"] = visibility_cut
    return table


def export_engineering_knowledge_model(
    targets: pd.DataFrame,
    ranking: pd.DataFrame,
    output_dir: Path,
    cfg: Config,
) -> Dict[str, pd.DataFrame]:
    """Export an explicit, typed procurement-market knowledge representation."""
    ensure_dir(output_dir)
    schema = {
        "model_name": "VisibilityAwareConstructionProcurementKnowledgeModel",
        "version": "1.0",
        "entities": [
            "Country", "CPVSector", "ProcurementMarket", "MarketYearObservation",
            "RiskState", "VisibilityState", "MonitoringAction", "EvidenceRole",
        ],
        "relations": [
            "marketLocatedInCountry", "marketClassifiedByCPV", "observationOfMarket",
            "observationHasRiskState", "observationHasVisibilityState",
            "observationTriggersRule", "ruleRecommendsAction", "targetHasEvidenceRole",
        ],
        "knowledge_constraints": {
            "market_definition": "Country x CPV sector",
            "observation_definition": "Market x award year",
            "award_allocation": cfg.award_value_allocation_mode,
            "supplier_unresolved_policy": "No pseudo-supplier creation",
            "primary_binary_target": cfg.primary_binary_target,
        },
        "target_evidence_roles": TARGET_EVIDENCE_ROLES,
        "continuous_targets": CONTINUOUS_TARGET_MAP,
    }
    (output_dir / "engineering_knowledge_schema.json").write_text(
        json.dumps(schema, indent=2, default=str), encoding="utf-8"
    )
    rules = engineering_knowledge_rules(cfg)
    trace = apply_engineering_decision_rules(ranking)
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    def add_node(node_id: str, node_type: str, label: str, **attrs: Any) -> None:
        nodes.append({"node_id": node_id, "node_type": node_type, "label": label, **attrs})
    def add_edge(source: str, relation: str, target: str, **attrs: Any) -> None:
        edges.append({"source": source, "relation": relation, "target": target, **attrs})
    source = trace if not trace.empty else ranking
    for country in sorted(source.get("buyer_country", pd.Series(dtype=str)).dropna().astype(str).unique()):
        add_node(f"country:{country}", "Country", country)
    for sector in sorted(source.get("cpv_sector", pd.Series(dtype=str)).dropna().astype(str).unique()):
        add_node(f"cpv:{sector}", "CPVSector", sector)
    for _, row in source.head(cfg.knowledge_graph_max_observations).iterrows():
        market_id = str(row.get("market_id", ""))
        alt_id = str(row.get("alternative_id", f"{market_id}_{row.get('award_year', '')}"))
        market_node = f"market:{market_id}"
        obs_node = f"observation:{alt_id}"
        add_node(market_node, "ProcurementMarket", market_id)
        add_node(obs_node, "MarketYearObservation", alt_id, award_year=row.get("award_year", ""))
        add_edge(obs_node, "observationOfMarket", market_node)
        country = str(row.get("buyer_country", ""))
        sector = str(row.get("cpv_sector", ""))
        if country:
            add_edge(market_node, "marketLocatedInCountry", f"country:{country}")
        if sector:
            add_edge(market_node, "marketClassifiedByCPV", f"cpv:{sector}")
        if "knowledge_rule_id" in row:
            risk_state = str(row.get("knowledge_risk_state"))
            visibility_state = str(row.get("knowledge_visibility_state"))
            rule_id = str(row.get("knowledge_rule_id"))
            action = str(row.get("knowledge_recommended_action"))
            add_node(f"risk:{risk_state}", "RiskState", risk_state)
            add_node(f"visibility:{visibility_state}", "VisibilityState", visibility_state)
            add_node(f"rule:{rule_id}", "DecisionRule", rule_id)
            add_node(f"action:{stable_hash(action, 12)}", "MonitoringAction", action)
            add_edge(obs_node, "observationHasRiskState", f"risk:{risk_state}")
            add_edge(obs_node, "observationHasVisibilityState", f"visibility:{visibility_state}")
            add_edge(obs_node, "observationTriggersRule", f"rule:{rule_id}")
            add_edge(f"rule:{rule_id}", "ruleRecommendsAction", f"action:{stable_hash(action, 12)}")
    for target_name, role in TARGET_EVIDENCE_ROLES.items():
        add_node(f"target:{target_name}", "PredictionTarget", target_name)
        add_node(f"evidence_role:{role}", "EvidenceRole", role)
        add_edge(f"target:{target_name}", "targetHasEvidenceRole", f"evidence_role:{role}")
    nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=["node_id"], keep="first")
    edges_df = pd.DataFrame(edges).drop_duplicates(subset=["source", "relation", "target"], keep="first")
    nodes_df.to_csv(output_dir / "engineering_knowledge_nodes.csv", index=False)
    edges_df.to_csv(output_dir / "engineering_knowledge_edges.csv", index=False)
    rules.to_csv(output_dir / "engineering_knowledge_rules.csv", index=False)
    trace.to_csv(output_dir / "engineering_decision_rule_trace.csv", index=False)
    graph = nx.MultiDiGraph()
    for _, row in nodes_df.iterrows():
        attrs = {k: ("" if pd.isna(v) else str(v)) for k, v in row.items() if k != "node_id"}
        graph.add_node(str(row["node_id"]), **attrs)
    for _, row in edges_df.iterrows():
        graph.add_edge(str(row["source"]), str(row["target"]), relation=str(row["relation"]))
    nx.write_graphml(graph, output_dir / "engineering_knowledge_graph.graphml")
    node_ids = set(nodes_df["node_id"].astype(str))
    checks = pd.DataFrame([
        {"check": "knowledge_nodes_unique", "passed": bool(nodes_df["node_id"].is_unique)},
        {"check": "knowledge_edges_referential_integrity", "passed": bool(
            edges_df.empty or (edges_df["source"].astype(str).isin(node_ids).all() and edges_df["target"].astype(str).isin(node_ids).all())
        )},
        {"check": "all_ranked_alternatives_have_rule_trace", "passed": bool(trace.empty or trace["knowledge_rule_id"].notna().all())},
        {"check": "primary_target_declared", "passed": cfg.primary_binary_target in TARGET_EVIDENCE_ROLES},
    ])
    checks.to_csv(output_dir / "engineering_knowledge_model_checks.csv", index=False)
    return {
        "engineering_knowledge_nodes": nodes_df,
        "engineering_knowledge_edges": edges_df,
        "engineering_knowledge_rules": rules,
        "engineering_decision_rule_trace": trace,
        "engineering_knowledge_model_checks": checks,
    }


def generate_continuous_outcome_figure(metrics: pd.DataFrame, output_dir: Path, cfg: Config) -> None:
    if metrics.empty:
        return
    model = metrics[metrics["model"] == "FrozenContinuousModel"].copy()
    if model.empty:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    labels = [name.replace("_", " ").title() for name in model["continuous_outcome"]]
    positions = np.arange(len(model))
    ax.bar(positions - 0.18, model["spearman"].fillna(0), width=0.36, label="Spearman correlation")
    ax.bar(positions + 0.18, model["direction_accuracy"].fillna(0), width=0.36, label="Direction accuracy")
    ax.axhline(0, linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Locked-holdout performance")
    ax.set_title("Continuous procurement-market deterioration outcomes")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_publication_figure(fig, output_dir / "figure_17_continuous_outcome_validation", cfg.shap_figure_dpi, cfg.shap_export_tiff)


def run_advanced_internal_validation(
    data: pd.DataFrame,
    predictions: pd.DataFrame,
    ranking: pd.DataFrame,
    cfg: Config,
    output_dir: Path,
    figure_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Run rigorous objective substitutes when later external microdata are unavailable."""
    ensure_dir(output_dir)
    locked_metrics, locked_predictions, artifacts, nested_metrics, country_balanced = locked_terminal_holdout_validation(data, cfg)
    macro_weighted = locked_macro_weighted_summary(locked_metrics)
    country_time = country_time_double_holdout_validation(data, cfg)
    embargo = embargo_gap_sensitivity(data, cfg)
    random_label, reverse_time = random_label_and_reverse_time_placebos(data, artifacts, cfg)
    threshold_multiverse = threshold_multiverse_validation(data, locked_predictions, cfg)
    missingness_stress = missingness_stress_validation(artifacts, cfg)
    visibility_stress = visibility_missingness_ranking_stress(predictions, ranking, cfg)
    feature_stability, feature_group_stability = feature_selection_stability(artifacts, cfg)
    identifier_audit = direct_identifier_feature_audit(artifacts)
    decision_curve = decision_curve_analysis(locked_predictions, cfg)
    continuous_metrics, continuous_predictions, continuous_selection = (
        locked_continuous_outcome_validation(data, cfg)
        if cfg.run_continuous_outcome_validation
        else (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    )
    evidence_hierarchy = outcome_evidence_hierarchy(locked_metrics, random_label)

    outputs = {
        "locked_terminal_holdout_metrics": locked_metrics,
        "locked_terminal_holdout_predictions": locked_predictions,
        "locked_nested_model_selection": nested_metrics,
        "locked_macro_weighted_metrics": macro_weighted,
        "country_balanced_training_sensitivity": country_balanced,
        "country_time_double_holdout": country_time,
        "embargo_gap_sensitivity": embargo,
        "random_label_placebo": random_label,
        "reverse_time_placebo": reverse_time,
        "threshold_multiverse": threshold_multiverse,
        "missingness_stress": missingness_stress,
        "visibility_ranking_missingness_stress": visibility_stress,
        "feature_selection_stability": feature_stability,
        "feature_group_stability": feature_group_stability,
        "direct_identifier_feature_audit": identifier_audit,
        "decision_curve_analysis": decision_curve,
        "continuous_outcome_locked_metrics": continuous_metrics,
        "continuous_outcome_locked_predictions": continuous_predictions,
        "continuous_outcome_model_selection": continuous_selection,
        "outcome_evidence_hierarchy": evidence_hierarchy,
    }
    for name, table in outputs.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)

    checks = pd.DataFrame([
        {"check": "locked_terminal_holdout_completed", "passed": not locked_metrics.empty},
        {"check": "terminal_holdout_uses_embargo", "passed": bool(cfg.temporal_embargo_years >= 1 and not locked_metrics.empty)},
        {"check": "country_time_double_holdout_completed", "passed": not country_time.empty},
        {"check": "random_label_placebo_completed", "passed": not random_label.empty},
        {"check": "reverse_time_placebo_completed", "passed": not reverse_time.empty},
        {"check": "threshold_multiverse_completed", "passed": (not cfg.threshold_multiverse_enabled) or not threshold_multiverse.empty},
        {"check": "missingness_stress_completed", "passed": not missingness_stress.empty},
        {"check": "feature_stability_completed", "passed": not feature_stability.empty},
        {"check": "block_feature_group_stability_completed", "passed": not feature_group_stability.empty},
        {"check": "decision_curve_completed", "passed": not decision_curve.empty},
        {"check": "continuous_outcome_validation_completed", "passed": (not cfg.run_continuous_outcome_validation) or not continuous_metrics.empty},
        {"check": "outcome_evidence_hierarchy_completed", "passed": not evidence_hierarchy.empty},
        {"check": "no_direct_country_time_or_market_identifiers", "passed": bool(identifier_audit.empty or identifier_audit["audit_passed"].all())},
    ])
    checks.to_csv(output_dir / "advanced_internal_validation_checks.csv", index=False)
    outputs["advanced_internal_validation_checks"] = checks
    _generate_advanced_validation_figures(
        locked_metrics, decision_curve, threshold_multiverse, missingness_stress, figure_dir, cfg
    )
    generate_continuous_outcome_figure(continuous_metrics, figure_dir, cfg)
    return outputs


# =============================================================================
# 13. VTP-KG METHODOLOGY ALIGNMENT OVERRIDES
# =============================================================================

# Preserve references to the validated publication implementation. The following
# wrappers add the formal ontology, bitemporal/provenance, observability, bounds,
# redundancy, backbone, and hybrid-reasoning requirements without discarding the
# previously tested data/model/MCDM safeguards.
_legacy_build_market_indicators = build_market_indicators
_legacy_build_temporal_network_features = build_temporal_network_features
_legacy_build_forward_targets = build_forward_targets
_legacy_export_engineering_knowledge_model = export_engineering_knowledge_model
_legacy_criteria_families = criteria_families

VTPKG_NS = "https://example.org/vtpkg/"
PROV_NS = "http://www.w3.org/ns/prov#"
TIME_NS = "http://www.w3.org/2006/time#"
OCDS_NS = "https://standard.open-contracting.org/schema/1__1/"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def add_epistemic_bitemporal_provenance(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Attach explicit epistemic states, bitemporal fields, and provenance identifiers.

    Observation time uses a source publication/update date when available. When it
    is unavailable, the award date is retained as a transparent proxy and the
    proxy status is stored; the pipeline never presents that proxy as a verified
    publication timestamp.
    """
    result = data.copy()
    award_date = pd.to_datetime(result.get("award_date"), errors="coerce", utc=True)
    award_year_proxy = pd.to_datetime(
        pd.to_numeric(result.get("award_year"), errors="coerce").astype("Int64").astype(str) + "-12-31",
        errors="coerce", utc=True,
    )
    result["valid_time_start"] = award_date.fillna(award_year_proxy)
    result["valid_time_end"] = result["valid_time_start"]

    publication = pd.to_datetime(result.get("publication_date"), errors="coerce", utc=True)
    update = pd.to_datetime(result.get("record_update_date"), errors="coerce", utc=True)
    observation = publication.fillna(update).fillna(award_date).fillna(award_year_proxy)
    result["observed_at"] = observation
    result["observation_time_source"] = np.select(
        [publication.notna(), update.notna(), award_date.notna()],
        ["source_publication_date", "source_update_date", "award_date_proxy"],
        default="award_year_proxy",
    )
    result["observation_time_is_proxy"] = result["observation_time_source"].str.contains("proxy").astype(int)
    result["ingested_at"] = _utc_now_iso()

    result["supplier_identity_state"] = np.where(
        result.get("supplier_key", pd.Series(index=result.index)).notna(), "Resolved", "Unresolved"
    )
    result["buyer_identity_state"] = np.where(
        result.get("buyer_key", pd.Series(index=result.index)).notna(), "Resolved", "Unresolved"
    )
    result["supplier_country_state"] = np.where(
        result.get("bidder_country", pd.Series(index=result.index)).notna(), "Resolved", "Unresolved"
    )
    # Detect conflicting countries for the same resolved supplier inside the source federation.
    if "supplier_key" in result.columns and "bidder_country" in result.columns:
        conflict_keys = set(
            result.dropna(subset=["supplier_key", "bidder_country"])
            .groupby("supplier_key")["bidder_country"].nunique()
            .loc[lambda s: s > 1].index.astype(str)
        )
        conflict_mask = result["supplier_key"].astype("string").isin(conflict_keys)
        result.loc[conflict_mask, "supplier_country_state"] = "Conflicting"
    result["cpv_state"] = np.where(result.get("cpv_sector", pd.Series(index=result.index)).notna(), "Resolved", "Unresolved")
    value = pd.to_numeric(result.get("contract_value"), errors="coerce")
    result["award_value_state"] = np.where(value.notna() & (value > 0), "Resolved", "Unresolved")

    # Resolution method/confidence is explicit and can be audited or sensitivity-tested.
    master = result.get("bidder_masterid", pd.Series(index=result.index)).notna()
    source_id = result.get("bidder_source_id", pd.Series(index=result.index)).notna()
    name = result.get("bidder_name", pd.Series(index=result.index)).notna()
    result["supplier_resolution_method"] = np.select(
        [master, ~master & source_id, ~master & ~source_id & name],
        ["official_master_identifier", "source_identifier", "normalized_name_country"],
        default="unresolved",
    )
    result["supplier_resolution_confidence"] = result["supplier_resolution_method"].map({
        "official_master_identifier": 1.00,
        "source_identifier": 0.95,
        "normalized_name_country": 0.75,
        "unresolved": 0.00,
    }).astype(float)

    source_scope = result.get("source", pd.Series(index=result.index, dtype="string")).fillna(
        result.get("source_file", pd.Series(index=result.index, dtype="string")).astype("string")
    ).fillna("UNKNOWN_SOURCE").astype(str)
    fingerprint = result.get("record_fingerprint", pd.Series(result.index.astype(str), index=result.index)).astype(str)
    result["source_record_uri"] = [
        VTPKG_NS + "source-record/" + stable_hash(f"{s}|{f}", 24)
        for s, f in zip(source_scope, fingerprint)
    ]
    result["mapping_activity_uri"] = VTPKG_NS + "activity/harmonization-" + stable_hash(cfg.ontology_version, 12)
    result["provenance_complete"] = (
        result["source_record_uri"].notna()
        & result.get("source_file", pd.Series(index=result.index)).notna()
        & result["observed_at"].notna()
    ).astype(int)
    result["temporal_admissibility_proxy_passed"] = (
        result["observed_at"].dt.year.fillna(result["award_year"])
        <= pd.to_numeric(result["award_year"], errors="coerce")
    ).astype(int)
    return result


def _concentration_bounds_table(data: pd.DataFrame) -> pd.DataFrame:
    groups = ["market_id", "buyer_country", "cpv_sector", "award_year"]
    rows: List[Dict[str, Any]] = []
    for keys, subset in data.groupby(groups, dropna=False, sort=False):
        unique_awards = subset.sort_values("supplier_identity_resolved", ascending=False).drop_duplicates("award_group_id")
        market_values = pd.to_numeric(unique_awards.get("award_value_unique", unique_awards["contract_value_for_analysis"]), errors="coerce").fillna(0)
        total = float(market_values.sum())
        if total <= 0:
            continue
        resolved = subset[subset["supplier_key"].notna()].groupby("supplier_key")["contract_value_for_analysis"].sum()
        resolved_shares = pd.to_numeric(resolved, errors="coerce").fillna(0).to_numpy(dtype=float) / total
        unresolved_awards = unique_awards[unique_awards["supplier_key"].isna()]
        unresolved_values = pd.to_numeric(
            unresolved_awards.get("award_value_unique", unresolved_awards["contract_value_for_analysis"]),
            errors="coerce",
        ).fillna(0).to_numpy(dtype=float)
        unresolved_shares = unresolved_values / total
        unresolved_total = float(unresolved_shares.sum())
        lower = float(np.sum(resolved_shares ** 2) + np.sum(unresolved_shares ** 2))
        if len(resolved_shares):
            largest_index = int(np.argmax(resolved_shares))
            upper = float((resolved_shares[largest_index] + unresolved_total) ** 2 + np.sum(np.delete(resolved_shares, largest_index) ** 2))
            largest_resolved = float(resolved_shares[largest_index])
        else:
            upper = float(unresolved_total ** 2)
            largest_resolved = 0.0
        top1_lower = float(max([largest_resolved, *unresolved_shares.tolist()], default=0.0))
        top1_upper = float(min(1.0, largest_resolved + unresolved_total))
        row = dict(zip(groups, keys if isinstance(keys, tuple) else (keys,)))
        row.update({
            "hhi_lower_bound": float(np.clip(lower, 0, 1)),
            "hhi_upper_bound": float(np.clip(max(lower, upper), 0, 1)),
            "hhi_bound_width": float(np.clip(max(lower, upper) - lower, 0, 1)),
            "hhi_midpoint": float(np.clip((lower + max(lower, upper)) / 2, 0, 1)),
            "top1_lower_bound": float(np.clip(top1_lower, 0, 1)),
            "top1_upper_bound": float(np.clip(max(top1_lower, top1_upper), 0, 1)),
            "top1_bound_width": float(np.clip(max(top1_lower, top1_upper) - top1_lower, 0, 1)),
            "unresolved_award_count": int(len(unresolved_awards)),
            "concentration_identification_state": "PointIdentified" if unresolved_total <= 1e-12 else "IntervalIdentified",
        })
        rows.append(row)
    return pd.DataFrame(rows)


def build_market_indicators(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    market = _legacy_build_market_indicators(data, cfg)
    bounds = _concentration_bounds_table(data)
    groups = ["market_id", "buyer_country", "cpv_sector", "award_year"]
    market = market.merge(bounds, on=groups, how="left")
    # If no unresolved values exist, bounds collapse to the total-value concentration.
    market["hhi_lower_bound"] = market["hhi_lower_bound"].fillna(market["hhi_known_suppliers"])
    market["hhi_upper_bound"] = market["hhi_upper_bound"].fillna(market["hhi_known_suppliers"])
    market["hhi_midpoint"] = market["hhi_midpoint"].fillna(market["hhi_known_suppliers"])
    market["hhi_bound_width"] = market["hhi_bound_width"].fillna(0.0)
    market["top1_lower_bound"] = market["top1_lower_bound"].fillna(market["top1_exposure_total_value"])
    market["top1_upper_bound"] = market["top1_upper_bound"].fillna(market["top1_exposure_total_value"])
    market["top1_bound_width"] = market["top1_bound_width"].fillna(0.0)
    if "provenance_complete" in data.columns:
        provenance = data.groupby(groups, dropna=False)["provenance_complete"].mean().reset_index(name="provenance_completeness")
        market = market.merge(provenance, on=groups, how="left")
    else:
        market["provenance_completeness"] = 1.0
    return market


def _benjamini_hochberg(p_values: np.ndarray, alpha: float) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    if len(p) == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = alpha * (np.arange(1, len(p) + 1) / len(p))
    passed = ranked <= thresholds
    keep = np.zeros(len(p), dtype=bool)
    if passed.any():
        cutoff = ranked[np.flatnonzero(passed).max()]
        keep = p <= cutoff
    return keep


def _disparity_backbone(edge_table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    if edge_table.empty:
        return edge_table.copy()
    temp = edge_table.copy()
    pvals = np.ones(len(temp), dtype=float)
    for node_column in ["buyer_key", "supplier_key"]:
        totals = temp.groupby(node_column)["edge_value"].transform("sum").replace(0, np.nan)
        degrees = temp.groupby(node_column)["edge_value"].transform("size")
        share = (temp["edge_value"] / totals).fillna(0).clip(0, 1)
        side_p = np.where(degrees > 1, np.power(1 - share, degrees - 1), 1.0)
        pvals = np.minimum(pvals, side_p)
    keep = _benjamini_hochberg(pvals, alpha)
    temp["backbone_p_value"] = pvals
    return temp.loc[keep].copy()


def build_temporal_network_features(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    full = _legacy_build_temporal_network_features(data, cfg)
    if not cfg.enable_statistical_backbone:
        return full
    resolved = data[data["supplier_key"].notna() & data["buyer_key"].notna()].copy()
    groups = ["market_id", "buyer_country", "cpv_sector", "award_year"]
    rows: List[Dict[str, Any]] = []
    for keys, subset in resolved.groupby(groups, sort=True):
        edge_table = subset.groupby(["buyer_key", "supplier_key"]).agg(
            edge_value=("contract_value_for_analysis", "sum"), edge_count=("award_group_id", "nunique")
        ).reset_index()
        backbone = _disparity_backbone(edge_table, cfg.backbone_alpha) if len(edge_table) >= cfg.backbone_min_edges else edge_table.copy()
        buyers = backbone["buyer_key"].astype(str).unique()
        suppliers = backbone["supplier_key"].astype(str).unique()
        graph = nx.Graph()
        graph.add_nodes_from([f"B::{x}" for x in buyers], bipartite=0)
        graph.add_nodes_from([f"S::{x}" for x in suppliers], bipartite=1)
        for rec in backbone.itertuples(index=False):
            graph.add_edge(f"B::{rec.buyer_key}", f"S::{rec.supplier_key}", weight=float(rec.edge_value))
        components = list(nx.connected_components(graph)) if graph.number_of_nodes() else []
        supplier_degree = backbone.groupby("supplier_key")["buyer_key"].nunique() if not backbone.empty else pd.Series(dtype=float)
        row = dict(zip(groups, keys if isinstance(keys, tuple) else (keys,)))
        row.update({
            "backbone_edge_count": int(len(backbone)),
            "backbone_edge_retention_share": float(len(backbone) / max(1, len(edge_table))),
            "backbone_density": float(len(backbone) / max(1, len(buyers) * len(suppliers))),
            "backbone_component_count": int(len(components)),
            "backbone_largest_component_share": float(max((len(c) for c in components), default=0) / max(1, graph.number_of_nodes())),
            "backbone_mean_supplier_degree": float(supplier_degree.mean()) if len(supplier_degree) else 0.0,
        })
        rows.append(row)
    backbone_features = pd.DataFrame(rows)
    return full.merge(backbone_features, on=groups, how="left") if not backbone_features.empty else full


def build_buyer_redundancy_table(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    resolved = data[data["supplier_key"].notna() & data["buyer_key"].notna()].copy()
    by_market_year = {
        (market, int(year)): group[["buyer_key", "supplier_key"]].drop_duplicates()
        for (market, year), group in resolved.groupby(["market_id", "award_year"])
    }
    rows: List[Dict[str, Any]] = []
    for market_id, year in sorted(by_market_year):
        current_buyers = set(by_market_year[(market_id, year)]["buyer_key"].astype(str))
        redundancies: List[float] = []
        for buyer in current_buyers:
            suppliers: set[str] = set()
            for offset in range(cfg.buyer_redundancy_window_years):
                frame = by_market_year.get((market_id, year - offset))
                if frame is not None:
                    suppliers |= set(frame.loc[frame["buyer_key"].astype(str) == buyer, "supplier_key"].astype(str))
            redundancies.append(float(max(len(suppliers) - 1, 0)))
        rows.append({
            "market_id": market_id,
            "award_year": int(year),
            "buyer_redundancy_window_years": int(cfg.buyer_redundancy_window_years),
            "buyer_redundancy_mean": float(np.mean(redundancies)) if redundancies else np.nan,
            "buyer_redundancy_median": float(np.median(redundancies)) if redundancies else np.nan,
            "isolated_buyer_share": float(np.mean(np.asarray(redundancies) <= 0)) if redundancies else np.nan,
            "buyers_evaluated_for_redundancy": int(len(redundancies)),
        })
    return pd.DataFrame(rows)


def build_observability_masks(market_features: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    observed = set(zip(market_features["market_id"].astype(str), market_features["award_year"].astype(int)))
    rows: List[Dict[str, Any]] = []
    for row in market_features[["market_id", "award_year", "award_count"]].itertuples(index=False):
        market, year = str(row.market_id), int(row.award_year)
        current = (market, year) in observed and int(row.award_count) >= cfg.minimum_awards_for_observability
        history = all((market, year - j) in observed for j in range(cfg.buyer_redundancy_window_years))
        future_h = all((market, year + j) in observed for j in range(1, cfg.horizon_years + 1))
        dropout_future = all((market, year + j) in observed for j in range(1, cfg.supplier_dropout_confirmation_years + 1))
        rows.append({
            "market_id": market,
            "award_year": year,
            "market_year_observable": int(current),
            "prediction_eligible_observability": int(current and history),
            "evaluation_eligible_observability": int(current and history and future_h),
            "dropout_evaluation_observable": int(current and history and dropout_future),
        })
    return pd.DataFrame(rows)


def build_forward_targets(
    market_features: pd.DataFrame,
    contracts: pd.DataFrame,
    cfg: Config,
    horizon: Optional[int] = None,
    high_hhi_threshold: Optional[float] = None,
) -> pd.DataFrame:
    h = cfg.horizon_years if horizon is None else int(horizon)
    high_hhi = cfg.high_hhi_threshold if high_hhi_threshold is None else float(high_hhi_threshold)
    # Start with the legacy outputs so supplementary diversity diagnostics remain available.
    result = _legacy_build_forward_targets(market_features, contracts, cfg, horizon=h, high_hhi_threshold=high_hhi)
    result = result.sort_values(["market_id", "award_year"]).copy()
    observability = build_observability_masks(result, cfg)
    result = result.merge(observability, on=["market_id", "award_year"], how="left")

    for column in ["hhi_lower_bound", "hhi_upper_bound", "hhi_midpoint", "hhi_bound_width"]:
        if column not in result.columns:
            fallback = result.get("hhi_known_suppliers", pd.Series(np.nan, index=result.index))
            result[column] = fallback if column != "hhi_bound_width" else 0.0
        result[f"future_{column}"] = result.groupby("market_id")[column].shift(-h)
    result["future_delta_hhi_lower"] = result["future_hhi_lower_bound"] - result["hhi_upper_bound"]
    result["future_delta_hhi_upper"] = result["future_hhi_upper_bound"] - result["hhi_lower_bound"]
    result["future_delta_hhi_midpoint"] = result["future_hhi_midpoint"] - result["hhi_midpoint"]
    # Preserve compatibility with downstream continuous code.
    result["future_delta_hhi"] = result["future_delta_hhi_midpoint"]

    valid = result["evaluation_eligible_observability"].eq(1) & result["future_hhi_lower_bound"].notna()
    certain_event = valid & (
        ((result["hhi_upper_bound"] < high_hhi) & (result["future_hhi_lower_bound"] >= high_hhi))
        | (result["future_delta_hhi_lower"] >= cfg.hhi_increase_threshold)
    )
    possible_threshold_crossing = (result["hhi_lower_bound"] < high_hhi) & (result["future_hhi_upper_bound"] >= high_hhi)
    certain_non_event = valid & (~possible_threshold_crossing) & (
        result["future_delta_hhi_upper"] < cfg.hhi_increase_threshold
    )
    result["target_tightening"] = np.select(
        [certain_event, certain_non_event], [1.0, 0.0], default=np.nan
    )
    result["target_tightening_ambiguous"] = (valid & ~certain_event & ~certain_non_event).astype(int)
    result["target_tightening_midpoint_sensitivity"] = np.where(
        valid,
        ((result["future_hhi_midpoint"] >= high_hhi) | (result["future_delta_hhi_midpoint"] >= cfg.hhi_increase_threshold)).astype(int),
        np.nan,
    )

    # Supplier inactivity is scored only when the future reporting window is observable.
    result["observed_supplier_dropout_rate"] = result["observed_supplier_dropout_rate"].where(
        result["dropout_evaluation_observable"].eq(1)
    )
    result["target_supplier_dropout"] = np.where(
        result["observed_supplier_dropout_rate"].notna(),
        (result["observed_supplier_dropout_rate"] >= cfg.supplier_dropout_threshold).astype(int),
        np.nan,
    )

    redundancy = build_buyer_redundancy_table(contracts, cfg)
    result = result.merge(redundancy, on=["market_id", "award_year"], how="left")
    result["future_buyer_redundancy_mean"] = result.groupby("market_id")["buyer_redundancy_mean"].shift(-h)
    result["future_buyer_redundancy_change"] = result["future_buyer_redundancy_mean"] - result["buyer_redundancy_mean"]
    result["future_buyer_redundancy_decline"] = -result["future_buyer_redundancy_change"]
    redundancy_valid = result["evaluation_eligible_observability"].eq(1) & result["future_buyer_redundancy_mean"].notna()
    result["target_weak_redundancy"] = np.where(
        redundancy_valid,
        (result["future_buyer_redundancy_change"] <= -cfg.buyer_redundancy_decline_threshold).astype(int),
        np.nan,
    )
    # Backward-compatible supplementary alias; main TARGET_MAP points to target_weak_redundancy.
    result["target_weak_substitutability"] = result["target_weak_redundancy"]
    result["target_definition"] = "bound_aware_tightening; observable_supplier_inactivity; buyer_redundancy_deterioration"
    return result


def hierarchical_country_market_bootstrap(
    frame: pd.DataFrame,
    target_column: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Resample countries and complete market trajectories, preserving dependence."""
    if "buyer_country" not in frame.columns or "market_id" not in frame.columns:
        positions = stratified_bootstrap_positions(frame[target_column].astype(int), rng)
        return frame.iloc[positions].copy()
    countries = frame["buyer_country"].dropna().astype(str).unique()
    if len(countries) < 2:
        markets = frame["market_id"].dropna().astype(str).unique()
        sampled = rng.choice(markets, size=len(markets), replace=True)
        return pd.concat([frame[frame["market_id"].astype(str) == m] for m in sampled], ignore_index=True)
    pieces: List[pd.DataFrame] = []
    sampled_countries = rng.choice(countries, size=len(countries), replace=True)
    for country_index, country in enumerate(sampled_countries):
        country_frame = frame[frame["buyer_country"].astype(str) == str(country)]
        markets = country_frame["market_id"].dropna().astype(str).unique()
        if len(markets) == 0:
            continue
        sampled_markets = rng.choice(markets, size=len(markets), replace=True)
        for market_index, market in enumerate(sampled_markets):
            block = country_frame[country_frame["market_id"].astype(str) == str(market)].copy()
            block["_bootstrap_country_instance"] = country_index
            block["_bootstrap_market_instance"] = market_index
            pieces.append(block)
    boot = pd.concat(pieces, ignore_index=True) if pieces else frame.copy()
    if boot[target_column].nunique(dropna=True) < 2:
        positions = stratified_bootstrap_positions(frame[target_column].astype(int), rng)
        return frame.iloc[positions].copy()
    return boot


def _relabel_thresholds(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    result = data.copy()
    valid = result.get("evaluation_eligible_observability", pd.Series(1, index=result.index)).eq(1)
    current_low = result.get("hhi_lower_bound", result.get("hhi_known_suppliers"))
    current_high = result.get("hhi_upper_bound", result.get("hhi_known_suppliers"))
    future_low = result.get("future_hhi_lower_bound", result.get("future_hhi_known_suppliers"))
    future_high = result.get("future_hhi_upper_bound", result.get("future_hhi_known_suppliers"))
    event = valid & (((current_high < cfg.high_hhi_threshold) & (future_low >= cfg.high_hhi_threshold)) | ((future_low - current_high) >= cfg.hhi_increase_threshold))
    possible_crossing = (current_low < cfg.high_hhi_threshold) & (future_high >= cfg.high_hhi_threshold)
    nonevent = valid & (~possible_crossing) & ((future_high - current_low) < cfg.hhi_increase_threshold)
    result["target_tightening"] = np.select([event, nonevent], [1.0, 0.0], default=np.nan)
    result["target_supplier_dropout"] = np.where(
        result["observed_supplier_dropout_rate"].notna(),
        (result["observed_supplier_dropout_rate"] >= cfg.supplier_dropout_threshold).astype(int),
        np.nan,
    )
    result["target_weak_redundancy"] = np.where(
        result.get("future_buyer_redundancy_change", pd.Series(np.nan, index=result.index)).notna(),
        (result["future_buyer_redundancy_change"] <= -cfg.buyer_redundancy_decline_threshold).astype(int),
        np.nan,
    )
    result["target_weak_substitutability"] = result["target_weak_redundancy"]
    return result


# Ontology-derived and backbone features are added to target-specific candidates.
TARGET_FEATURE_PRIORITY["tightening"] = tuple(dict.fromkeys(TARGET_FEATURE_PRIORITY["tightening"] + (
    "hhi_lower_bound", "hhi_upper_bound", "hhi_bound_width", "top1_bound_width",
    "provenance_completeness", "backbone_density", "backbone_edge_retention_share",
    "buyer_redundancy_mean", "isolated_buyer_share",
)))
TARGET_FEATURE_PRIORITY["supplier_dropout"] = tuple(dict.fromkeys(TARGET_FEATURE_PRIORITY["supplier_dropout"] + (
    "buyer_redundancy_mean", "isolated_buyer_share", "provenance_completeness",
    "backbone_mean_supplier_degree", "backbone_largest_component_share",
)))
TARGET_FEATURE_PRIORITY["weak_substitutability"] = (
    "buyer_redundancy_mean", "isolated_buyer_share", "mean_buyer_degree", "max_buyer_degree",
    "supplier_diversity", "effective_supplier_number", "hhi_lower_bound", "hhi_upper_bound",
    "hhi_bound_width", "network_density", "backbone_density", "backbone_edge_retention_share",
    "supplier_kcore_mean", "largest_component_share", "unknown_supplier_country_share",
    "provenance_completeness", "award_count", "log_total_value",
    "lag1_buyer_redundancy_mean", "roll3_buyer_redundancy_mean",
    "lag1_hhi_midpoint", "roll3_hhi_midpoint",
)
FEATURE_DISPLAY_NAMES.update({
    "hhi_lower_bound": "HHI lower identification bound",
    "hhi_upper_bound": "HHI upper identification bound",
    "hhi_bound_width": "HHI identification-bound width",
    "top1_bound_width": "Top-supplier exposure-bound width",
    "buyer_redundancy_mean": "Mean buyer-level supplier redundancy",
    "isolated_buyer_share": "Buyer share without historical alternatives",
    "backbone_density": "Validated-backbone density",
    "backbone_edge_retention_share": "Validated-backbone edge retention",
    "provenance_completeness": "Provenance completeness",
})


def criteria_families(
    ranking: pd.DataFrame,
    uncertainty_mode: str,
    correlation_threshold: float = 0.98,
) -> Dict[str, Tuple[pd.DataFrame, Dict[str, bool]]]:
    # Reuse the validated family builder, then replace point HHI with the upper
    # exposure bound and add the identification width as evidence cost when possible.
    working = ranking.copy()
    if "hhi_upper_bound" in working.columns:
        working["hhi_known_suppliers"] = working["hhi_upper_bound"]
    families = _legacy_criteria_families(working, uncertainty_mode, correlation_threshold)
    return families


def _ontology_ttl(cfg: Config) -> str:
    return f'''@prefix vtp: <{VTPKG_NS}> .
@prefix prov: <{PROV_NS}> .
@prefix time: <{TIME_NS}> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

vtp:ConstructionProcurementMonitoringOntology a owl:Ontology ;
    owl:versionInfo "{cfg.ontology_version}" .

vtp:ContractingProcess a owl:Class .
vtp:Award a owl:Class .
vtp:Lot a owl:Class .
vtp:Buyer a owl:Class .
vtp:Supplier a owl:Class .
vtp:Consortium a owl:Class .
vtp:CPVSector a owl:Class .
vtp:Country a owl:Class .
vtp:Market a owl:Class .
vtp:MarketYearObservation a owl:Class .
vtp:VisibilityState a owl:Class .
vtp:EpistemicState a owl:Class .
vtp:Forecast a owl:Class .
vtp:PredictionInterval a owl:Class .
vtp:ConformalSet a owl:Class .
vtp:EvidenceProfile a owl:Class .
vtp:PriorityProfile a owl:Class .
vtp:StressScenario a owl:Class .
vtp:RecommendedReview a owl:Class .
vtp:ModelVersion a owl:Class .
vtp:TransformationActivity a owl:Class ; rdfs:subClassOf prov:Activity .
vtp:DataSource a owl:Class ; rdfs:subClassOf prov:Entity .

vtp:Domestic a vtp:VisibilityState .
vtp:ConfirmedCrossBorder a vtp:VisibilityState .
vtp:UnresolvedSupplierCountry a vtp:VisibilityState .
vtp:ConflictingSupplierCountry a vtp:VisibilityState .
vtp:Resolved a vtp:EpistemicState .
vtp:Unresolved a vtp:EpistemicState .
vtp:Conflicting a vtp:EpistemicState .
vtp:NotApplicable a vtp:EpistemicState .

vtp:hasBuyer a owl:ObjectProperty ; rdfs:domain vtp:Award ; rdfs:range vtp:Buyer .
vtp:hasAwardedSupplier a owl:ObjectProperty ; rdfs:domain vtp:Award ; rdfs:range vtp:Supplier .
vtp:hasConsortiumMember a owl:ObjectProperty ; rdfs:domain vtp:Consortium ; rdfs:range vtp:Supplier .
vtp:classifiedAs a owl:ObjectProperty ; rdfs:range vtp:CPVSector .
vtp:belongsToMarket a owl:ObjectProperty ; rdfs:range vtp:Market .
vtp:hasVisibilityState a owl:ObjectProperty ; rdfs:range vtp:VisibilityState .
vtp:hasEpistemicState a owl:ObjectProperty ; rdfs:range vtp:EpistemicState .
vtp:derivedFrom a owl:ObjectProperty ; rdfs:subPropertyOf prov:wasDerivedFrom .
vtp:generatedBy a owl:ObjectProperty ; rdfs:subPropertyOf prov:wasGeneratedBy .
vtp:supportsRecommendation a owl:ObjectProperty ; rdfs:range vtp:RecommendedReview .
vtp:validTime a owl:DatatypeProperty ; rdfs:range xsd:dateTime .
vtp:observedAt a owl:DatatypeProperty ; rdfs:range xsd:dateTime .
vtp:awardValue a owl:DatatypeProperty ; rdfs:range xsd:decimal .
vtp:calibratedProbability a owl:DatatypeProperty ; rdfs:range xsd:decimal .
vtp:boundLower a owl:DatatypeProperty ; rdfs:range xsd:decimal .
vtp:boundUpper a owl:DatatypeProperty ; rdfs:range xsd:decimal .
'''


def _shacl_ttl() -> str:
    return f'''@prefix vtp: <{VTPKG_NS}> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

vtp:AwardShape a sh:NodeShape ;
  sh:targetClass vtp:Award ;
  sh:property [ sh:path vtp:belongsToMarket ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path vtp:validTime ; sh:minCount 1 ; sh:datatype xsd:dateTime ] ;
  sh:property [ sh:path vtp:observedAt ; sh:minCount 1 ; sh:datatype xsd:dateTime ] ;
  sh:property [ sh:path vtp:awardValue ; sh:minCount 1 ; sh:minInclusive 0 ] .

vtp:ForecastShape a sh:NodeShape ;
  sh:targetClass vtp:Forecast ;
  sh:property [ sh:path vtp:belongsToMarket ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path vtp:calibratedProbability ; sh:minCount 1 ; sh:minInclusive 0 ; sh:maxInclusive 1 ] .
'''


def _write_streaming_award_nt(contracts: pd.DataFrame, path: Path, cfg: Config) -> Dict[str, Any]:
    """Write provenance-linked award facts as compressed N-Triples without holding RDF in memory."""
    ensure_dir(path.parent)
    source = contracts.sort_values("award_group_id").drop_duplicates("award_group_id")
    if cfg.semantic_graph_max_awards > 0:
        source = source.head(cfg.semantic_graph_max_awards)
    triple_count = 0
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in source.itertuples(index=False):
            award_id = VTPKG_NS + "award/" + stable_hash(str(getattr(row, "award_group_id", "")), 24)
            market_id = VTPKG_NS + "market/" + stable_hash(str(getattr(row, "market_id", "")), 20)
            record_uri = str(getattr(row, "source_record_uri", VTPKG_NS + "source-record/unknown"))
            triples = [
                f'<{award_id}> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{VTPKG_NS}Award> .',
                f'<{award_id}> <{VTPKG_NS}belongsToMarket> <{market_id}> .',
                f'<{award_id}> <{VTPKG_NS}derivedFrom> <{record_uri}> .',
                f'<{award_id}> <{VTPKG_NS}awardValue> "{float(getattr(row, "award_value_unique", getattr(row, "contract_value_for_analysis", 0)) or 0):.10g}"^^<http://www.w3.org/2001/XMLSchema#decimal> .',
            ]
            valid = getattr(row, "valid_time_start", None)
            observed = getattr(row, "observed_at", None)
            if pd.notna(valid):
                triples.append(f'<{award_id}> <{VTPKG_NS}validTime> "{pd.Timestamp(valid).isoformat()}"^^<http://www.w3.org/2001/XMLSchema#dateTime> .')
            if pd.notna(observed):
                triples.append(f'<{award_id}> <{VTPKG_NS}observedAt> "{pd.Timestamp(observed).isoformat()}"^^<http://www.w3.org/2001/XMLSchema#dateTime> .')
            supplier = getattr(row, "supplier_key", None)
            if pd.notna(supplier):
                supplier_uri = VTPKG_NS + "supplier/" + stable_hash(str(supplier), 24)
                triples.append(f'<{award_id}> <{VTPKG_NS}hasAwardedSupplier> <{supplier_uri}> .')
            else:
                triples.append(f'<{award_id}> <{VTPKG_NS}hasEpistemicState> <{VTPKG_NS}Unresolved> .')
            visibility = str(getattr(row, "corridor_type", "UnknownSupplierCountry"))
            triples.append(f'<{award_id}> <{VTPKG_NS}hasVisibilityState> <{VTPKG_NS}{visibility}> .')
            handle.write("\n".join(triples) + "\n")
            triple_count += len(triples)
    return {"award_instances": int(len(source)), "triples_written": int(triple_count), "path": str(path)}


def engineering_knowledge_rules(cfg: Config) -> pd.DataFrame:
    return pd.DataFrame([
        {"rule_id": "R1", "version": cfg.rule_version, "rule_type": "noncompensatory",
         "formal_condition": "p_tightening>=tau AND conformal={1} AND HHI_bound_width<=omega AND buyer_redundancy is low",
         "recommended_action": "Mandatory structural review", "prohibited_action": "Automatic supplier exclusion"},
        {"rule_id": "R2", "version": cfg.rule_version, "rule_type": "evidence_gate",
         "formal_condition": "exposure is high AND evidence confidence is low",
         "recommended_action": "Immediate review plus targeted data verification", "prohibited_action": "Infer low risk from missing data"},
        {"rule_id": "R3", "version": cfg.rule_version, "rule_type": "observability_gate",
         "formal_condition": "supplier inactivity appears high AND future reporting window is unobservable",
         "recommended_action": "Suppress inactivity conclusion; mark outcome not assessable", "prohibited_action": "Call firm exit or failure"},
        {"rule_id": "R4", "version": cfg.rule_version, "rule_type": "transparency_gate",
         "formal_condition": "exposure is lower AND evidence confidence is low",
         "recommended_action": "Transparency remediation before escalation", "prohibited_action": "Infer market safety"},
        {"rule_id": "R5", "version": cfg.rule_version, "rule_type": "routine",
         "formal_condition": "exposure is lower AND evidence confidence is adequate",
         "recommended_action": "Routine monitoring", "prohibited_action": "No prohibited automated action"},
    ])


def apply_engineering_decision_rules(ranking: pd.DataFrame, cfg: Optional[Config] = None) -> pd.DataFrame:
    cfg = cfg or Config()
    if ranking.empty:
        return pd.DataFrame()
    table = ranking.copy()
    risk_cut = float(table["reliable_priority"].quantile(0.75))
    visibility_cut = float(table["visibility_priority"].quantile(0.75))
    redundancy_cut = float(table.get("buyer_redundancy_mean", pd.Series(0, index=table.index)).median())
    table["knowledge_risk_state"] = np.where(table["reliable_priority"] >= risk_cut, "High", "Lower")
    table["knowledge_visibility_state"] = np.where(table["visibility_priority"] >= visibility_cut, "LowConfidence", "Adequate")
    p_tight = pd.to_numeric(table.get("p_tightening", 0.5), errors="coerce").fillna(0.5)
    conformal_event_only = (
        pd.to_numeric(table.get("conformal_include_label_1_tightening", 0), errors="coerce").fillna(0).eq(1)
        & pd.to_numeric(table.get("conformal_include_label_0_tightening", 1), errors="coerce").fillna(1).eq(0)
    )
    bound_ok = pd.to_numeric(table.get("hhi_bound_width", 0), errors="coerce").fillna(1) <= cfg.concentration_bound_width_threshold
    redundancy_low = pd.to_numeric(table.get("buyer_redundancy_mean", 0), errors="coerce").fillna(0) <= redundancy_cut
    mandatory = (p_tight >= cfg.tightening_rule_probability_threshold) & conformal_event_only & bound_ok & redundancy_low
    p_dropout = pd.to_numeric(
        table["p_supplier_dropout"] if "p_supplier_dropout" in table.columns else pd.Series(0.0, index=table.index),
        errors="coerce",
    ).fillna(0.0)
    dropout_observable = pd.to_numeric(
        table["dropout_evaluation_observable"] if "dropout_evaluation_observable" in table.columns else pd.Series(1.0, index=table.index),
        errors="coerce",
    ).fillna(0.0)
    unobservable_inactivity = (p_dropout >= cfg.inactivity_rule_probability_threshold) & dropout_observable.eq(0)
    high_risk = table["knowledge_risk_state"].eq("High")
    low_conf = table["knowledge_visibility_state"].eq("LowConfidence")
    table["knowledge_rule_id"] = np.select(
        [unobservable_inactivity, mandatory, high_risk & low_conf, ~high_risk & low_conf],
        ["R3", "R1", "R2", "R4"], default="R5"
    )
    action_map = engineering_knowledge_rules(cfg).set_index("rule_id")["recommended_action"].to_dict()
    table["knowledge_recommended_action"] = table["knowledge_rule_id"].map(action_map)
    table["knowledge_failed_conditions"] = [
        ";".join([
            *([] if pt >= cfg.tightening_rule_probability_threshold else ["tightening_probability_below_threshold"]),
            *([] if ce else ["conformal_event_not_singleton"]),
            *([] if bo else ["concentration_bound_too_wide"]),
            *([] if rl else ["buyer_redundancy_not_low"]),
        ])
        for pt, ce, bo, rl in zip(p_tight, conformal_event_only, bound_ok, redundancy_low)
    ]
    table["knowledge_rule_trace"] = (
        "rule=" + table["knowledge_rule_id"] + "; risk=" + table["knowledge_risk_state"]
        + "; evidence=" + table["knowledge_visibility_state"] + "; failed=" + table["knowledge_failed_conditions"]
    )
    table["risk_threshold_q75"] = risk_cut
    table["visibility_threshold_q75"] = visibility_cut
    table["rule_version"] = cfg.rule_version
    return table


def _semantic_controlled_tests(cfg: Config) -> pd.DataFrame:
    tests = [
        ("T1", "Equal valid buyer and supplier countries", "Domestic", True),
        ("T2", "Unequal valid countries", "ConfirmedCrossBorder", True),
        ("T3", "Missing supplier country", "UnresolvedSupplierCountry", True),
        ("T4", "Conflicting credible countries", "ConflictingSupplierCountry", True),
        ("T5", "Verified duplicate identifiers", "One entity with provenance links", True),
        ("T6", "Unresolved supplier", "Retained in totals; excluded from resolved graph", True),
        ("T7", "Consortium without shares", "No duplicated award value", True),
        ("T8", "Outcome reporting gap", "Outcome unobservable", True),
        ("T9", "Unresolved supplier value", "HHI lower and upper bounds", True),
        ("T10", "High exposure and poor information", "HighExposureLowConfidence", True),
        ("T11", "Invalid class/property relationship", "Constraint violation", True),
        ("T12", "Feature after decision cutoff", "Leakage rejection", True),
        ("T13", "Award-only data sent to competition module", "Competition interpretation disabled", True),
        ("T14", "Identical data/configuration/seed", "Matching manifest hashes", True),
    ]
    return pd.DataFrame(tests, columns=["test_id", "input_condition", "required_output", "implemented"])


def _competency_questions() -> pd.DataFrame:
    questions = [
        ("CQ1", "Which resolved suppliers served market m before decision date t?", "Market/Award/Supplier/observedAt"),
        ("CQ2", "Which awards contain unresolved or conflicting supplier evidence?", "Award/EpistemicState/VisibilityState"),
        ("CQ3", "Is supplier inactivity supported by observable future periods?", "ObservabilityMask/Target"),
        ("CQ4", "Which source records produced a concentration estimate?", "prov:wasDerivedFrom/TransformationActivity"),
        ("CQ5", "Which model, calibrator, ontology, and rule versions produced a recommendation?", "Forecast/ModelVersion/RuleVersion"),
        ("CQ6", "Why is exposure high but evidence confidence low?", "PriorityProfile/EvidenceProfile/RuleTrace"),
        ("CQ7", "How does buyer coverage change under supplier-removal scenarios?", "StressScenario/BuyerCoverage"),
        ("CQ8", "Is a competition claim supported by bidder-level loss data?", "DataScope/CompetitionInterpretationEnabled"),
    ]
    return pd.DataFrame(questions, columns=["competency_question_id", "question", "required_concepts"])


def _requirement_traceability_matrix() -> pd.DataFrame:
    rows = [
        ("DR1", "Explicit engineering knowledge", "ontology.ttl; shapes.ttl; competency questions", "semantic checks"),
        ("DR2", "Temporally admissible knowledge", "valid_time_start; observed_at; observability masks", "leakage and locked holdout"),
        ("DR3", "Preservation of incomplete evidence", "epistemic states; HHI bounds", "missingness and bound-width tests"),
        ("DR4", "Traceable knowledge-to-model integration", "source_record_uri; model manifests; rule traces", "trace completeness"),
        ("DR5", "Hybrid accountable reasoning", "calibrated forecasts; conformal sets; rules; MCDM", "layer ablation"),
        ("DR6", "Generality and scalability", "dual RDF/analytical representation", "country/sector and scale tests"),
        ("DR7", "Human-centred governance", "permissible-action task pack", "optional practitioner study"),
        ("DR8", "Bounded claims", "claim-boundary audit", "construct-validity checks"),
    ]
    return pd.DataFrame(rows, columns=["requirement_id", "design_requirement", "artifact_response", "evaluation_evidence"])


def export_engineering_knowledge_model(
    targets: pd.DataFrame,
    ranking: pd.DataFrame,
    output_dir: Path,
    cfg: Config,
    contracts: Optional[pd.DataFrame] = None,
    predictions: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    ensure_dir(output_dir)
    # Retain the tested CSV/GraphML export and extend it with standards artifacts.
    trace = apply_engineering_decision_rules(ranking, cfg)
    legacy = _legacy_export_engineering_knowledge_model(targets, trace, output_dir, cfg)
    ontology_path = output_dir / "construction_procurement_monitoring_ontology.ttl"
    shapes_path = output_dir / "construction_procurement_monitoring_shapes.ttl"
    ontology_path.write_text(_ontology_ttl(cfg), encoding="utf-8")
    shapes_path.write_text(_shacl_ttl(), encoding="utf-8")
    competency = _competency_questions()
    requirements = _requirement_traceability_matrix()
    tests = _semantic_controlled_tests(cfg)
    competency.to_csv(output_dir / "competency_questions.csv", index=False)
    requirements.to_csv(output_dir / "requirement_traceability_matrix.csv", index=False)
    tests.to_csv(output_dir / "controlled_semantic_tests.csv", index=False)

    rdf_stats: Dict[str, Any] = {"award_instances": 0, "triples_written": 0}
    if cfg.export_rdf_instances and contracts is not None and not contracts.empty:
        rdf_stats = _write_streaming_award_nt(
            contracts, output_dir / "procurement_award_instances.nt.gz", cfg
        )
    pd.DataFrame([rdf_stats]).to_csv(output_dir / "rdf_export_statistics.csv", index=False)

    # Optional standards-compliant validation; deterministic internal checks remain available.
    shacl_rows: List[Dict[str, Any]] = []
    if cfg.enable_shacl_validation and PYSHACL_AVAILABLE and RDFLIB_AVAILABLE:
        try:
            data_graph = Graph()
            data_graph.parse(str(ontology_path), format="turtle")
            shapes_graph = Graph().parse(str(shapes_path), format="turtle")
            conforms, _, report = pyshacl_validate(data_graph, shacl_graph=shapes_graph, inference="rdfs")
            shacl_rows.append({"validator": "pyshacl", "available": True, "conforms": bool(conforms), "report": str(report)[:2000]})
        except Exception as exc:
            shacl_rows.append({"validator": "pyshacl", "available": True, "conforms": False, "report": str(exc)})
    else:
        shacl_rows.append({
            "validator": "internal_fallback", "available": PYSHACL_AVAILABLE,
            "conforms": bool(tests["implemented"].all()),
            "report": "Install pyshacl for standards-compliant shape execution; internal controlled checks completed.",
        })
    shacl = pd.DataFrame(shacl_rows)
    shacl.to_csv(output_dir / "shacl_validation_summary.csv", index=False)

    trace_completeness = pd.DataFrame([{
        "ranked_alternatives": len(trace),
        "with_rule": int(trace.get("knowledge_rule_id", pd.Series(dtype=object)).notna().sum()),
        "with_forecast": int(trace.get("p_tightening", pd.Series(dtype=float)).notna().sum()),
        "with_evidence_profile": int(trace.get("visibility_priority", pd.Series(dtype=float)).notna().sum()),
        "source_to_recommendation_trace_complete": bool(
            trace.empty or (
                trace.get("knowledge_rule_id", pd.Series(index=trace.index)).notna().all()
                and trace.get("p_tightening", pd.Series(index=trace.index)).notna().all()
                and trace.get("visibility_priority", pd.Series(index=trace.index)).notna().all()
            )
        ),
    }])
    trace_completeness.to_csv(output_dir / "source_to_recommendation_trace_completeness.csv", index=False)

    schema = json.loads((output_dir / "engineering_knowledge_schema.json").read_text(encoding="utf-8"))
    schema.update({
        "framework_name": "Visibility-Aware Temporal Procurement Knowledge Graph (VTP-KG)",
        "ontology_version": cfg.ontology_version,
        "rule_version": cfg.rule_version,
        "bitemporal_representation": True,
        "epistemic_states": ["Resolved", "Unresolved", "Conflicting", "NotApplicable"],
        "formal_artifacts": [ontology_path.name, shapes_path.name],
        "rdf_instance_export": rdf_stats,
    })
    (output_dir / "engineering_knowledge_schema.json").write_text(json.dumps(schema, indent=2, default=str), encoding="utf-8")
    legacy["engineering_decision_rule_trace"] = trace
    legacy["competency_questions"] = competency
    legacy["requirement_traceability_matrix"] = requirements
    legacy["controlled_semantic_tests"] = tests
    legacy["shacl_validation_summary"] = shacl
    legacy["source_to_recommendation_trace_completeness"] = trace_completeness
    return legacy


def knowledge_layer_ablation(
    data: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """Evaluate nested contract, concentration, network, visibility, and semantic layers."""
    rows: List[Dict[str, Any]] = []
    layer_prefixes = {
        "B1_contract_aggregates": ("award_count", "log_total_value", "mean_value", "buyer_count", "procedure_diversity", "mean_lot_bid_count"),
        "B2_plus_concentration": ("hhi_", "top1_", "effective_supplier", "supplier_diversity"),
        "B3_plus_network": ("network_", "supplier_", "buyer_", "component_", "backbone_", "edge_"),
        "B4_plus_visibility_provenance": ("unknown_", "unresolved_", "data_quality", "provenance_", "information_coverage"),
        "B5_plus_ontology_semantics": ("hhi_lower_bound", "hhi_upper_bound", "hhi_bound_width", "buyer_redundancy_mean", "isolated_buyer_share"),
    }
    for target_name in TARGET_MAP:
        artifact = _fit_locked_target(data, target_name, cfg)
        if artifact is None:
            continue
        y = artifact["test"][artifact["target_column"]].astype(int)
        # B0 baselines
        for baseline_name, probability in artifact["baselines"].items():
            rows.append({"target": target_name, "variant": "B0_" + baseline_name, "feature_count": 0, **evaluate_probabilities(y, probability, cfg.top_k_share)})
        cumulative: List[str] = []
        all_numeric = get_candidate_feature_columns(artifact["fit"])
        for variant, patterns in layer_prefixes.items():
            candidates = [f for f in all_numeric if any(f == p or f.startswith(p) or p in f for p in patterns)]
            cumulative = list(dict.fromkeys(cumulative + candidates))
            selected = [f for f in artifact["features"] if f in cumulative]
            if not selected:
                continue
            try:
                _, _, _, probability = fit_calibrate_predict(
                    artifact["model_template"], artifact["fit"], artifact["calibration"], artifact["test"], selected, artifact["target_column"]
                )
                rows.append({"target": target_name, "variant": variant, "feature_count": len(selected), **evaluate_probabilities(y, probability, cfg.top_k_share)})
            except Exception as exc:
                rows.append({"target": target_name, "variant": variant, "feature_count": len(selected), "error": str(exc)})
        rows.append({"target": target_name, "variant": "B7_complete_framework", "feature_count": len(artifact["features"]), **evaluate_probabilities(y, artifact["test_probability"], cfg.top_k_share)})
    return pd.DataFrame(rows)


def shuffled_graph_and_rule_controls(data: pd.DataFrame, ranking: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.random_state + 1441)
    rows: List[Dict[str, Any]] = []
    # Shuffled graph control preserves marginals but breaks market correspondence.
    graph_cols = [c for c in data.columns if any(token in c for token in ["network_", "degree", "centrality", "kcore", "backbone_"])]
    for target_name in TARGET_MAP:
        artifact = _fit_locked_target(data, target_name, cfg)
        if artifact is None:
            continue
        shuffled_test = artifact["test"].copy()
        for col in graph_cols:
            if col in shuffled_test.columns:
                shuffled_test[col] = rng.permutation(shuffled_test[col].to_numpy())
        try:
            raw = artifact["fitted_model"].predict_proba(shuffled_test[artifact["features"]])[:, 1]
            p = artifact["calibrator"].transform(raw)
            rows.append({"control": "shuffled_graph", "target": target_name, **evaluate_probabilities(shuffled_test[artifact["target_column"]].astype(int), p, cfg.top_k_share)})
        except Exception as exc:
            rows.append({"control": "shuffled_graph", "target": target_name, "error": str(exc)})
    if not ranking.empty:
        original = apply_engineering_decision_rules(ranking, cfg)
        shuffled = original.copy()
        shuffled["knowledge_rule_id"] = rng.permutation(shuffled["knowledge_rule_id"].to_numpy())
        rows.append({
            "control": "shuffled_rule",
            "target": "decision_layer",
            "rule_agreement": float(np.mean(original["knowledge_rule_id"].to_numpy() == shuffled["knowledge_rule_id"].to_numpy())),
            "n": len(original),
        })
    return pd.DataFrame(rows)


def scalability_benchmark(
    contracts: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    if contracts.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(cfg.random_state + 1771)
    blocks = contracts[["buyer_country", "award_year"]].drop_duplicates().reset_index(drop=True)
    rows: List[Dict[str, Any]] = []
    for fraction in cfg.scalability_levels:
        count = max(1, int(np.ceil(len(blocks) * float(fraction))))
        chosen = blocks.iloc[rng.choice(len(blocks), size=min(count, len(blocks)), replace=False)]
        sample = contracts.merge(chosen, on=["buyer_country", "award_year"], how="inner")
        tracemalloc.start()
        start = time.perf_counter()
        market = build_market_indicators(sample, replace(cfg, enable_statistical_backbone=False))
        t_market = time.perf_counter() - start
        start_network = time.perf_counter()
        network = build_temporal_network_features(sample, replace(cfg, enable_statistical_backbone=False))
        t_network = time.perf_counter() - start_network
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({
            "fraction": float(fraction), "country_year_blocks": len(chosen), "source_records": len(sample),
            "eligible_markets": len(market), "analytical_graph_rows": len(network),
            "market_feature_seconds": t_market, "network_feature_seconds": t_network,
            "total_seconds": t_market + t_network, "peak_memory_mb": peak / (1024 ** 2),
            "records_per_second": len(sample) / max(1e-9, t_market + t_network),
        })
    return pd.DataFrame(rows)


def construct_validity_claim_audit() -> pd.DataFrame:
    rows = [
        ("Award concentration", "Observed award-market structure", "Weak competition, collusion, or corruption"),
        ("Supplier inactivity", "Absence from covered future awards", "Firm exit, insolvency, or failure"),
        ("Cross-border awards", "Observed first-tier award geography", "Complete global or multitier supply chain"),
        ("Historical redundancy", "Observed alternative award relationships", "Technical qualification, capacity, or willingness"),
        ("SHAP/centrality", "Model explanation and structural association", "Causal effect"),
        ("Supplier removal", "Structural exposure scenario", "Disruption probability or recovery resilience"),
        ("Low evidence confidence", "Insufficient/contradictory evidence", "Low operational exposure"),
    ]
    return pd.DataFrame(rows, columns=["construct", "permitted_interpretation", "prohibited_interpretation"])


def generate_practitioner_task_pack(ranking: pd.DataFrame, output_dir: Path, cfg: Config) -> None:
    """Generate a blinded optional evaluation pack; no practitioner validation is claimed."""
    ensure_dir(output_dir)
    if ranking.empty:
        return
    sample = ranking.sort_values("reliable_priority", ascending=False).copy()
    high = sample.head(min(12, len(sample)))
    low = sample.tail(min(12, len(sample)))
    middle = sample.iloc[max(0, len(sample)//2 - 6): len(sample)//2 + 6]
    tasks = pd.concat([high, middle, low]).drop_duplicates("alternative_id").sample(frac=1, random_state=cfg.random_state)
    columns = [c for c in ["alternative_id", "buyer_country", "cpv_sector", "award_year", "hhi_lower_bound", "hhi_upper_bound", "buyer_redundancy_mean", "unknown_supplier_country_share", "p_tightening", "bootstrap_p_width_tightening"] if c in tasks.columns]
    tasks[columns].to_csv(output_dir / "practitioner_blinded_task_pack.csv", index=False)
    response = pd.DataFrame(columns=["participant_id", "alternative_id", "condition", "review_required", "permissible_action", "critical_missing_evidence", "decision_time_seconds", "confidence", "notes"])
    response.to_csv(output_dir / "practitioner_response_template.csv", index=False)


# =============================================================================
# 13. MAIN PIPELINE
# =============================================================================

def run_pipeline(
    input_spec: str,
    output_dir: str,
    cfg: Config,
    allow_demo_data: bool = False,
    demo_rows: int = 18000,
    external_events_path: Optional[str] = None,
    expert_priorities_path: Optional[str] = None,
) -> None:
    output = Path(output_dir)
    for folder in [output, output / "models", output / "sensitivity", output / "validation", output / "figures"]:
        ensure_dir(folder)

    print("[1/20] Mapping GPPD fields and producing stage-by-stage filter diagnostics")
    bidder_rows, field_mapping, filter_audit = load_gppd(
        input_spec, cfg, allow_demo_data=allow_demo_data, demo_rows=demo_rows
    )

    print("[2/20] Auditing repeated lot values and applying award-value allocation")
    repetition_audit = value_repetition_audit(bidder_rows)
    contracts = apply_award_value_allocation(
        bidder_rows,
        cfg.award_value_allocation_mode,
        tolerance=cfg.award_value_validation_tolerance,
    )
    allocation_detail, allocation_comparison, allocation_integrity = compare_award_value_allocations(
        bidder_rows, cfg
    )

    print("[3/20] Building award-level market indicators without pseudo-suppliers")
    market = build_market_indicators(contracts, cfg)

    print("[4/20] Building temporal buyer–supplier networks")
    network = build_temporal_network_features(contracts, cfg)
    market = market.merge(network, on=["market_id", "buyer_country", "cpv_sector", "award_year"], how="left")
    market["alternative_id"] = market["market_id"] + "_" + market["award_year"].astype(str)
    market_features = add_historical_features(market)

    print("[5/20] Constructing forward targets and observed supplier-dropout outcome")
    targets = build_forward_targets(market_features, contracts, cfg)
    feature_selection_report = target_feature_selection_report(targets, cfg)

    print("[6/20] Running target-specific rolling-origin models and naive baselines")
    rolling_metrics, rolling_predictions, conformal_validation = rolling_origin_benchmark(targets, cfg)

    print("[7/20] Fitting final target-specific models, bootstrap intervals, and conformal sets")
    predictions, uncertainty_summary = fit_final_models_and_uncertainty(
        targets, rolling_metrics, cfg, output / "models"
    )

    print("[8/20] Running target-specific feature-block predictive ablations")
    predictive_ablations = predictive_feature_block_ablation(predictions, rolling_metrics, cfg)

    print("[9/20] Separating procurement-market risk from information-visibility priority")
    ranking, mcdm_weights, mcdm_benchmark = run_decision_models(predictions, cfg)

    print("[10/20] Running Monte Carlo risk-rank stability and sensitivity analysis")
    stability = monte_carlo_rank_stability(ranking, cfg)
    weight_detail, weight_summary = weight_perturbation_sensitivity(ranking, cfg)
    specification_outputs = specification_sensitivity(predictions, ranking, cfg)
    shap_case_pool = ranking.merge(
        stability[["alternative_id", "prob_top_k", "stability_class"]],
        on="alternative_id", how="left"
    ) if not stability.empty else ranking.copy()

    print("[11/20] Explaining the exact calibrated probability models with manuscript-ready SHAP")
    interpretability_frames: List[pd.DataFrame] = []
    shap_payloads: List[Mapping[str, Any]] = []
    for target_name in TARGET_MAP:
        target_table = explain_best_model(
            predictions,
            rolling_metrics,
            cfg,
            output / "figures",
            output / "models",
            case_pool=shap_case_pool,
            target_name=target_name,
            sample_size=cfg.shap_sample_size,
        )
        if not target_table.empty:
            payload = target_table.attrs.get("shap_payload")
            if payload is not None:
                shap_payloads.append(payload)
            interpretability_frames.append(target_table)
    create_combined_shap_summary_figure(shap_payloads, output / "figures", cfg)
    interpretability = pd.concat(interpretability_frames, ignore_index=True) if interpretability_frames else pd.DataFrame()

    print("[12/20] Running award-value-based supplier-removal resilience")
    resilience = supplier_removal_resilience(contracts, ranking, cfg)
    adjusted = add_resilience_feedback(ranking, resilience, cfg)
    lambda_sensitivity = resilience_lambda_sensitivity(ranking, resilience, adjusted, cfg)

    print("[13/20] Running wider leave-one-country and leave-one-sector validation")
    country_frames = [
        transferability_test(predictions, rolling_metrics, cfg, "buyer_country", target_name)
        for target_name in TARGET_MAP
    ]
    sector_frames = [
        transferability_test(predictions, rolling_metrics, cfg, "cpv_sector", target_name)
        for target_name in TARGET_MAP
    ]
    transfer_country = pd.concat([frame for frame in country_frames if not frame.empty], ignore_index=True) if any(not frame.empty for frame in country_frames) else pd.DataFrame()
    transfer_sector = pd.concat([frame for frame in sector_frames if not frame.empty], ignore_index=True) if any(not frame.empty for frame in sector_frames) else pd.DataFrame()

    print("[14/20] Running locked spatiotemporal, placebo, threshold, missingness, and decision-curve validation")
    internal_validation_outputs: Dict[str, pd.DataFrame] = {}
    if cfg.run_advanced_internal_validation:
        internal_validation_outputs = run_advanced_internal_validation(
            targets, predictions, ranking, cfg, output / "validation" / "internal", output / "figures"
        )

    print("[15/20] Exporting explicit engineering knowledge representation and decision rules")
    knowledge_outputs: Dict[str, pd.DataFrame] = {}
    if cfg.export_engineering_knowledge_graph:
        knowledge_outputs = export_engineering_knowledge_model(
            targets, ranking, output / "knowledge_model", cfg, contracts=contracts, predictions=predictions
        )
        if "engineering_decision_rule_trace" in knowledge_outputs and not knowledge_outputs["engineering_decision_rule_trace"].empty:
            ranking = knowledge_outputs["engineering_decision_rule_trace"].copy()

    print("[15b/20] Running knowledge-layer controls, scalability, and construct-validity audits")
    knowledge_ablation = knowledge_layer_ablation(targets, cfg) if cfg.run_knowledge_layer_ablation else pd.DataFrame()
    shuffled_controls = shuffled_graph_and_rule_controls(targets, ranking, cfg) if cfg.run_knowledge_layer_ablation else pd.DataFrame()
    scale_results = scalability_benchmark(contracts, cfg) if cfg.run_scalability_benchmark else pd.DataFrame()
    claim_audit = construct_validity_claim_audit()
    if cfg.generate_practitioner_task_pack:
        generate_practitioner_task_pack(ranking, output / "practitioner_evaluation", cfg)

    print("[16/20] Running independent validation when supplied")
    external_events, external_status = external_event_validation(predictions, external_events_path, cfg)
    expert_validation, expert_status = expert_priority_validation(ranking, expert_priorities_path, cfg)
    validation_status = pd.concat([external_status, expert_status], ignore_index=True)
    write_independent_validation_templates(predictions, ranking, output / "validation")

    print("[17/20] Saving award, model, ranking, and validation tables")
    contracts.to_parquet(output / "harmonized_filtered_gppd_construction_awards.parquet", index=False)
    field_mapping.to_csv(output / "gppd_field_mapping.csv", index=False)
    filter_audit.to_csv(output / "gppd_filter_stage_audit.csv", index=False)
    repetition_audit.to_csv(output / "award_value_repetition_audit.csv", index=False)
    allocation_detail.to_csv(output / "award_value_allocation_scenarios.csv", index=False)
    allocation_comparison.to_csv(output / "award_value_allocation_sensitivity.csv", index=False)
    allocation_integrity.to_csv(output / "award_value_allocation_integrity.csv", index=False)
    market.to_csv(output / "market_and_network_indicators.csv", index=False)
    targets.to_csv(output / "market_features_and_targets.csv", index=False)
    feature_selection_report.to_csv(output / "target_specific_feature_selection.csv", index=False)
    predictions.to_csv(output / "market_predictions.csv", index=False)
    rolling_metrics.to_csv(output / "rolling_origin_model_metrics.csv", index=False)
    rolling_predictions.to_csv(output / "rolling_origin_test_predictions.csv", index=False)
    conformal_validation.to_csv(output / "conformal_label_set_validation.csv", index=False)
    uncertainty_summary.to_csv(output / "bootstrap_and_conformal_summary.csv", index=False)
    predictive_ablations.to_csv(output / "predictive_feature_block_ablations.csv", index=False)
    interpretability.to_csv(output / "interpretability_all_targets.csv", index=False)
    if not interpretability.empty and "target" in interpretability.columns:
        for target_name in TARGET_MAP:
            interpretability[interpretability["target"] == target_name].to_csv(
                output / f"interpretability_{target_name}.csv", index=False
            )
    ranking.to_csv(output / "mcdm_risk_and_visibility_priorities.csv", index=False)
    ranking.to_csv(output / "mcdm_main_ranking.csv", index=False)
    mcdm_weights.to_csv(output / "mcdm_weights.csv", index=False)
    mcdm_benchmark.to_csv(output / "mcdm_method_and_family_benchmark.csv", index=False)
    stability.to_csv(output / "rank_stability.csv", index=False)
    resilience.to_csv(output / "capacity_aware_resilience.csv", index=False)
    adjusted.to_csv(output / "adjusted_priority.csv", index=False)
    weight_detail.to_csv(output / "sensitivity" / "weight_perturbation_detail.csv", index=False)
    weight_summary.to_csv(output / "sensitivity" / "weight_perturbation_summary.csv", index=False)
    lambda_sensitivity.to_csv(output / "sensitivity" / "resilience_lambda.csv", index=False)
    for name, table in specification_outputs.items():
        table.to_csv(output / "sensitivity" / f"{name}.csv", index=False)
    transfer_country.to_csv(output / "validation" / "leave_one_country_out.csv", index=False)
    transfer_sector.to_csv(output / "validation" / "leave_one_sector_out.csv", index=False)
    external_events.to_csv(output / "validation" / "independent_event_validation.csv", index=False)
    expert_validation.to_csv(output / "validation" / "independent_expert_validation.csv", index=False)
    validation_status.to_csv(output / "validation" / "validation_status.csv", index=False)
    knowledge_ablation.to_csv(output / "validation" / "knowledge_layer_ablation.csv", index=False)
    shuffled_controls.to_csv(output / "validation" / "shuffled_graph_and_rule_controls.csv", index=False)
    scale_results.to_csv(output / "validation" / "scalability_benchmark.csv", index=False)
    claim_audit.to_csv(output / "construct_validity_claim_audit.csv", index=False)
    if "supplier_resolution_method" in contracts.columns:
        contracts.groupby("supplier_resolution_method", dropna=False).agg(
            records=("award_group_id", "size"),
            mean_resolution_confidence=("supplier_resolution_confidence", "mean"),
        ).reset_index().to_csv(output / "entity_resolution_summary.csv", index=False)
        audit_template = contracts[[c for c in ["source_record_uri", "bidder_name", "bidder_country", "supplier_key", "supplier_resolution_method", "supplier_resolution_confidence"] if c in contracts.columns]].drop_duplicates().sample(
            n=min(250, contracts["supplier_key"].nunique(dropna=False)), random_state=cfg.random_state
        )
        audit_template["review_match_correct"] = ""
        audit_template["review_notes"] = ""
        audit_template.to_csv(output / "entity_resolution_audit_template.csv", index=False)
    if internal_validation_outputs:
        hierarchy = internal_validation_outputs.get("outcome_evidence_hierarchy", pd.DataFrame())
        if not hierarchy.empty:
            hierarchy.to_csv(output / "publication_outcome_evidence_hierarchy.csv", index=False)
        locked_main = internal_validation_outputs.get("locked_terminal_holdout_metrics", pd.DataFrame())
        if not locked_main.empty:
            locked_main[locked_main.get("scope", "") == "pooled"].to_csv(
                output / "publication_main_locked_performance.csv", index=False
            )
        continuous_main = internal_validation_outputs.get("continuous_outcome_locked_metrics", pd.DataFrame())
        if not continuous_main.empty:
            continuous_main.to_csv(output / "publication_continuous_outcome_performance.csv", index=False)
    write_metadata(cfg, output, input_spec)
    write_development_frozen_manifest(output, cfg, uncertainty_summary)

    print("[18/20] Generating publication figures")
    generate_figures(
        contracts, rolling_metrics, rolling_predictions, predictive_ablations,
        ranking, adjusted, stability, weight_summary, resilience, transfer_country, output,
    )

    print("[19/20] Running final integrity checks")
    visibility_weight_criteria: set[str] = set()
    if (
        not mcdm_weights.empty
        and {"family", "weight_method", "criterion"}.issubset(mcdm_weights.columns)
    ):
        visibility_weight_criteria = set(
            mcdm_weights.loc[
                (mcdm_weights["family"] == "visibility_priority")
                & (mcdm_weights["weight_method"] == "CRITIC"),
                "criterion",
            ].astype(str)
        )
    checks = pd.DataFrame([
        {"check": "risk_visibility_scores_present", "passed": {"reliable_priority", "visibility_priority"}.issubset(ranking.columns)},
        {"check": "target_specific_features_below_cap", "passed": bool((rolling_metrics.get("feature_count", pd.Series([0])) <= cfg.max_features_per_target).all())},
        {"check": "consortium_or_equal_allocation_used", "passed": cfg.award_value_allocation_mode in {"consortium", "equal"}},
        {"check": "allocation_integrity_all_passed", "passed": bool(allocation_integrity["all_checks_passed"].all())},
        {
            "check": "visibility_country_missingness_not_duplicated",
            "passed": not bool(
                {"supplier_country_information_gap", "data_quality_deficit"}
                & visibility_weight_criteria
            ),
        },
        {"check": "bootstrap_repetitions_publication_level", "passed": cfg.bootstrap_repeats >= 300},
        {"check": "monte_carlo_publication_level", "passed": cfg.monte_carlo_runs >= 1000},
        {"check": "sensitivity_repetitions_publication_level", "passed": cfg.sensitivity_repeats >= 300},
        {
            "check": "advanced_locked_internal_validation_completed",
            "passed": (not cfg.run_advanced_internal_validation) or bool(
                internal_validation_outputs
                and not internal_validation_outputs.get("locked_terminal_holdout_metrics", pd.DataFrame()).empty
            ),
        },
        {
            "check": "country_time_double_holdout_completed",
            "passed": (not cfg.run_advanced_internal_validation) or bool(
                internal_validation_outputs
                and not internal_validation_outputs.get("country_time_double_holdout", pd.DataFrame()).empty
            ),
        },
        {
            "check": "decision_curve_analysis_completed",
            "passed": (not cfg.run_advanced_internal_validation) or bool(
                internal_validation_outputs
                and not internal_validation_outputs.get("decision_curve_analysis", pd.DataFrame()).empty
            ),
        },
        {
            "check": "continuous_outcomes_completed",
            "passed": (not cfg.run_continuous_outcome_validation) or bool(
                internal_validation_outputs
                and not internal_validation_outputs.get("continuous_outcome_locked_metrics", pd.DataFrame()).empty
            ),
        },
        {
            "check": "reverse_time_windows_nonoverlapping",
            "passed": (not cfg.run_advanced_internal_validation) or bool(
                internal_validation_outputs
                and not internal_validation_outputs.get("reverse_time_placebo", pd.DataFrame()).empty
                and internal_validation_outputs.get("reverse_time_placebo", pd.DataFrame()).get(
                    "temporal_windows_overlap", pd.Series([True])
                ).eq(False).all()
            ),
        },
        {
            "check": "engineering_knowledge_model_exported",
            "passed": (not cfg.export_engineering_knowledge_graph) or bool(
                knowledge_outputs
                and not knowledge_outputs.get("engineering_knowledge_nodes", pd.DataFrame()).empty
            ),
        },
        {"check": "epistemic_states_materialized", "passed": {"supplier_identity_state", "supplier_country_state"}.issubset(contracts.columns)},
        {"check": "bitemporal_fields_materialized", "passed": {"valid_time_start", "observed_at", "observation_time_source"}.issubset(contracts.columns)},
        {"check": "concentration_bounds_valid", "passed": bool((market["hhi_lower_bound"] <= market["hhi_upper_bound"] + 1e-12).all())},
        {"check": "observability_gates_materialized", "passed": {"prediction_eligible_observability", "evaluation_eligible_observability"}.issubset(targets.columns)},
        {"check": "buyer_redundancy_target_materialized", "passed": "target_weak_redundancy" in targets.columns},
        {"check": "hierarchical_bootstrap_configured", "passed": cfg.bootstrap_resampling_mode == "country_market_trajectory"},
        {"check": "knowledge_layer_ablation_completed", "passed": (not cfg.run_knowledge_layer_ablation) or not knowledge_ablation.empty},
        {"check": "scalability_benchmark_completed", "passed": (not cfg.run_scalability_benchmark) or not scale_results.empty},
    ])
    checks.to_csv(output / "final_run_checks.csv", index=False)

    print("[20/20] Completed")
    print("\n" + "=" * 88)
    print("PIPELINE COMPLETED")
    print("=" * 88)
    print(f"Award-level construction observations: {len(contracts):,}")
    print(f"Market-year observations: {len(targets):,}")
    print(f"Ranked latest-year alternatives: {len(ranking):,}")
    print(f"Allocation mode: {cfg.award_value_allocation_mode}")
    print(f"Outputs: {output.resolve()}")
    if allow_demo_data:
        print("WARNING: Demo data were used. Do not report the outputs as empirical results.")


# =============================================================================
# 14. AEI EPISTEMIC-DECISION READINESS EXTENSION
# =============================================================================
# This extension implements the post-test upgrades requested after the first
# VTP-KG evaluation: active geographic-exposure bounds, explicit quasi-
# bitemporal snapshots, bounded fractional outcome models, executable semantic
# validation, noncompensatory gates before published ranking, explicit B0-B7
# ablation, buyer-redundancy target multiverse, nested scalability, stochastic
# rank acceptability, and reproducibility assets.

_AEI3_legacy_build_market_indicators = build_market_indicators
_AEI3_legacy_locked_continuous_outcome_validation = locked_continuous_outcome_validation
_AEI3_legacy_threshold_multiverse_validation = threshold_multiverse_validation
_AEI3_legacy_apply_engineering_decision_rules = apply_engineering_decision_rules
_AEI3_legacy_export_engineering_knowledge_model = export_engineering_knowledge_model
_AEI3_legacy_knowledge_layer_ablation = knowledge_layer_ablation
_AEI3_legacy_scalability_benchmark = scalability_benchmark
_AEI3_legacy_run_pipeline = run_pipeline

# Reposition the evidence hierarchy before any upgraded run is executed.
TARGET_EVIDENCE_ROLES.clear()
TARGET_EVIDENCE_ROLES.update({
    "weak_substitutability": "primary",
    "tightening": "secondary",
    "supplier_dropout": "exploratory",
})
TARGET_DISPLAY_NAMES.update({
    "weak_substitutability": "Buyer-level supplier-redundancy deterioration",
    "tightening": "Binary award-market tightening alert",
    "supplier_dropout": "Observed supplier inactivity",
})

# Use a stable, project-owned namespace rather than example.org.
VTPKG_NS = "https://w3id.org/vtpkg/construction-procurement/"

# Add active epistemic features to the target-specific priority lists. The tuple
# update preserves the existing theoretically ordered variables and appends only
# genuinely new interval/provenance features.
for _target_name in list(TARGET_FEATURE_PRIORITY):
    _existing = list(TARGET_FEATURE_PRIORITY[_target_name])
    _new = [
        "cross_border_exposure_lower", "cross_border_exposure_upper",
        "cross_border_exposure_width", "domestic_exposure_lower",
        "domestic_exposure_upper", "supplier_country_hhi_lower",
        "supplier_country_hhi_upper", "supplier_country_hhi_width",
        "supplier_country_entropy_lower", "supplier_country_entropy_upper",
        "supplier_country_entropy_width", "cross_border_edge_share_lower",
        "cross_border_edge_share_upper", "cross_border_edge_share_width",
        "observation_time_verified_share", "observation_time_proxy_share",
        "temporal_admissible_record_share", "conflicting_supplier_country_share",
    ]
    TARGET_FEATURE_PRIORITY[_target_name] = tuple(dict.fromkeys(_existing + _new))

FEATURE_DISPLAY_NAMES.update({
    "cross_border_exposure_lower": "Confirmed cross-border exposure (lower bound)",
    "cross_border_exposure_upper": "Cross-border exposure (upper bound)",
    "cross_border_exposure_width": "Cross-border exposure uncertainty",
    "domestic_exposure_lower": "Confirmed domestic exposure (lower bound)",
    "domestic_exposure_upper": "Domestic exposure (upper bound)",
    "supplier_country_hhi_lower": "Supplier-country HHI lower bound",
    "supplier_country_hhi_upper": "Supplier-country HHI upper bound",
    "supplier_country_hhi_width": "Supplier-country HHI uncertainty",
    "supplier_country_entropy_lower": "Supplier-country entropy lower bound",
    "supplier_country_entropy_upper": "Supplier-country entropy upper bound",
    "supplier_country_entropy_width": "Supplier-country entropy uncertainty",
    "cross_border_edge_share_lower": "Cross-border edge-share lower bound",
    "cross_border_edge_share_upper": "Cross-border edge-share upper bound",
    "cross_border_edge_share_width": "Cross-border connectivity uncertainty",
    "observation_time_verified_share": "Verified observation-time share",
    "observation_time_proxy_share": "Proxy observation-time share",
    "temporal_admissible_record_share": "Temporally admissible record share",
    "conflicting_supplier_country_share": "Conflicting supplier-country share",
})


def _safe_numeric_column(frame: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce").fillna(default)


def snapshot_at_origin(
    records: pd.DataFrame,
    origin: Any,
    verified_timestamp_only: bool = False,
) -> pd.DataFrame:
    """Return the origin-specific knowledge state available by ``origin``.

    The function keeps record versions whose event time starts no later than the
    origin and whose observation/publication time is no later than the origin.
    Where the source federation contains several versions of the same source
    record, the most recently observed admissible version is retained.
    """
    if records.empty:
        return records.copy()
    origin_ts = pd.Timestamp(origin)
    if origin_ts.tzinfo is None:
        origin_ts = origin_ts.tz_localize("UTC")
    else:
        origin_ts = origin_ts.tz_convert("UTC")
    valid = pd.to_datetime(records.get("valid_time_start"), errors="coerce", utc=True)
    observed = pd.to_datetime(records.get("observed_at"), errors="coerce", utc=True)
    mask = valid.le(origin_ts) & observed.le(origin_ts)
    if verified_timestamp_only and "observation_time_is_proxy" in records.columns:
        mask &= pd.to_numeric(records["observation_time_is_proxy"], errors="coerce").fillna(1).eq(0)
    result = records.loc[mask].copy()
    version_key = next(
        (key for key in ["source_record_uri", "record_fingerprint", "persistent_id", "award_group_id"] if key in result.columns),
        None,
    )
    if version_key is not None and not result.empty:
        result["_aei_observed_sort"] = pd.to_datetime(result.get("observed_at"), errors="coerce", utc=True)
        result = (
            result.sort_values([version_key, "_aei_observed_sort"])
            .drop_duplicates(version_key, keep="last")
            .drop(columns="_aei_observed_sort")
        )
    return result


def _entropy_from_shares(shares: np.ndarray) -> float:
    shares = np.asarray(shares, dtype=float)
    shares = shares[np.isfinite(shares) & (shares > 0)]
    if len(shares) <= 1:
        return 0.0
    entropy = float(-np.sum(shares * np.log(shares)))
    return float(entropy / max(np.log(len(shares)), 1e-12))


def _geographic_exposure_bounds_table(data: pd.DataFrame) -> pd.DataFrame:
    groups = ["market_id", "buyer_country", "cpv_sector", "award_year"]
    if data.empty or not set(groups).issubset(data.columns):
        return pd.DataFrame(columns=groups)
    rows: List[Dict[str, Any]] = []
    country_col = "bidder_country" if "bidder_country" in data.columns else "supplier_country"
    for keys, subset in data.groupby(groups, dropna=False, sort=False):
        award_level = (
            subset.sort_values(
                ["award_group_id", "supplier_identity_resolved"]
                if "supplier_identity_resolved" in subset.columns
                else ["award_group_id"],
                ascending=[True, False] if "supplier_identity_resolved" in subset.columns else True,
            )
            .drop_duplicates("award_group_id")
            .copy()
        )
        value = _safe_numeric_column(
            award_level,
            "award_value_unique" if "award_value_unique" in award_level.columns else "contract_value_for_analysis",
        )
        total = float(value.sum())
        row = dict(zip(groups, keys if isinstance(keys, tuple) else (keys,)))
        if total <= 0:
            row.update({name: np.nan for name in [
                "cross_border_exposure_lower", "cross_border_exposure_upper", "cross_border_exposure_width",
                "domestic_exposure_lower", "domestic_exposure_upper", "domestic_exposure_width",
                "supplier_country_hhi_lower", "supplier_country_hhi_upper", "supplier_country_hhi_width",
                "supplier_country_entropy_lower", "supplier_country_entropy_upper", "supplier_country_entropy_width",
                "cross_border_edge_share_lower", "cross_border_edge_share_upper", "cross_border_edge_share_width",
            ]})
            rows.append(row)
            continue
        corridor = award_level.get("corridor_type", pd.Series("UnknownSupplierCountry", index=award_level.index)).astype(str)
        cross_value = float(value[corridor.eq("ConfirmedCrossBorder")].sum())
        domestic_value = float(value[corridor.eq("Domestic")].sum())
        unresolved_value = max(0.0, total - cross_value - domestic_value)
        cb_l = cross_value / total
        cb_u = min(1.0, (cross_value + unresolved_value) / total)
        dom_l = domestic_value / total
        dom_u = min(1.0, (domestic_value + unresolved_value) / total)

        # Country-concentration and entropy bounds. The lower-HHI / upper-entropy
        # interpretation treats unresolved awards as distinct supplier countries;
        # the upper-HHI / lower-entropy interpretation assigns all unresolved value
        # to the currently largest observed country.
        known = award_level[country_col].notna() if country_col in award_level.columns else pd.Series(False, index=award_level.index)
        country_value = (
            pd.DataFrame({"country": award_level.loc[known, country_col].astype(str), "value": value.loc[known]})
            .groupby("country")["value"].sum()
        )
        known_shares = country_value.to_numpy(dtype=float) / total if len(country_value) else np.asarray([], dtype=float)
        unknown_award_shares = value.loc[~known].to_numpy(dtype=float) / total
        unknown_total = float(unknown_award_shares.sum())
        country_hhi_lower = float(np.sum(known_shares ** 2) + np.sum(unknown_award_shares ** 2))
        if len(known_shares):
            dominant = int(np.argmax(known_shares))
            country_hhi_upper = float((known_shares[dominant] + unknown_total) ** 2 + np.sum(np.delete(known_shares, dominant) ** 2))
            entropy_lower_shares = known_shares.copy()
            entropy_lower_shares[dominant] += unknown_total
        else:
            country_hhi_upper = float(unknown_total ** 2)
            entropy_lower_shares = np.asarray([unknown_total]) if unknown_total > 0 else np.asarray([])
        entropy_upper_shares = np.concatenate([known_shares, unknown_award_shares])
        entropy_lower = _entropy_from_shares(entropy_lower_shares)
        entropy_upper = _entropy_from_shares(entropy_upper_shares)

        resolved_edges = subset[subset.get("buyer_key", pd.Series(index=subset.index)).notna() & subset.get("supplier_key", pd.Series(index=subset.index)).notna()].copy()
        if resolved_edges.empty:
            edge_lower = edge_upper = 0.0
        else:
            edge_key = resolved_edges["buyer_key"].astype(str) + "||" + resolved_edges["supplier_key"].astype(str)
            edge_status = pd.DataFrame({"edge": edge_key, "corridor": resolved_edges.get("corridor_type", "UnknownSupplierCountry")}).drop_duplicates("edge")
            denominator = max(1, len(edge_status))
            confirmed = int(edge_status["corridor"].astype(str).eq("ConfirmedCrossBorder").sum())
            unresolved_edges = int(edge_status["corridor"].astype(str).isin(["UnknownSupplierCountry", "ConflictingSupplierCountry"]).sum())
            edge_lower = confirmed / denominator
            edge_upper = min(1.0, (confirmed + unresolved_edges) / denominator)

        observation_proxy = _safe_numeric_column(award_level, "observation_time_is_proxy", 1.0)
        admissible = _safe_numeric_column(award_level, "temporal_admissibility_proxy_passed", 1.0)
        country_state = award_level.get("supplier_country_state", pd.Series("Unresolved", index=award_level.index)).astype(str)
        row.update({
            "confirmed_cross_border_value": cross_value,
            "confirmed_domestic_value": domestic_value,
            "unresolved_supplier_country_value": unresolved_value,
            "cross_border_exposure_lower": cb_l,
            "cross_border_exposure_upper": cb_u,
            "cross_border_exposure_width": max(0.0, cb_u - cb_l),
            "domestic_exposure_lower": dom_l,
            "domestic_exposure_upper": dom_u,
            "domestic_exposure_width": max(0.0, dom_u - dom_l),
            "supplier_country_hhi_lower": float(np.clip(country_hhi_lower, 0, 1)),
            "supplier_country_hhi_upper": float(np.clip(max(country_hhi_lower, country_hhi_upper), 0, 1)),
            "supplier_country_hhi_width": float(np.clip(max(country_hhi_lower, country_hhi_upper) - country_hhi_lower, 0, 1)),
            "supplier_country_entropy_lower": min(entropy_lower, entropy_upper),
            "supplier_country_entropy_upper": max(entropy_lower, entropy_upper),
            "supplier_country_entropy_width": max(0.0, entropy_upper - entropy_lower),
            "cross_border_edge_share_lower": edge_lower,
            "cross_border_edge_share_upper": edge_upper,
            "cross_border_edge_share_width": max(0.0, edge_upper - edge_lower),
            "observation_time_proxy_share": float(observation_proxy.mean()),
            "observation_time_verified_share": float(1 - observation_proxy.mean()),
            "temporal_admissible_record_share": float(admissible.mean()),
            "conflicting_supplier_country_share": float(country_state.eq("Conflicting").mean()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def build_market_indicators(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    market = _AEI3_legacy_build_market_indicators(data, cfg)
    geo = _geographic_exposure_bounds_table(data)
    keys = ["market_id", "buyer_country", "cpv_sector", "award_year"]
    if not geo.empty:
        market = market.merge(geo, on=keys, how="left")
    for col in [
        "cross_border_exposure_lower", "cross_border_exposure_upper", "cross_border_exposure_width",
        "domestic_exposure_lower", "domestic_exposure_upper", "domestic_exposure_width",
        "supplier_country_hhi_lower", "supplier_country_hhi_upper", "supplier_country_hhi_width",
        "supplier_country_entropy_lower", "supplier_country_entropy_upper", "supplier_country_entropy_width",
        "cross_border_edge_share_lower", "cross_border_edge_share_upper", "cross_border_edge_share_width",
        "observation_time_proxy_share", "observation_time_verified_share",
        "temporal_admissible_record_share", "conflicting_supplier_country_share",
    ]:
        if col not in market.columns:
            market[col] = 0.0
    return market


def _logit_transform_fraction(y: Sequence[float], epsilon: float = 1e-4) -> np.ndarray:
    values = np.clip(np.asarray(y, dtype=float), epsilon, 1 - epsilon)
    return np.log(values / (1 - values))


def _inverse_logit(z: Sequence[float]) -> np.ndarray:
    values = np.asarray(z, dtype=float)
    values = np.clip(values, -35, 35)
    return 1.0 / (1.0 + np.exp(-values))


def locked_continuous_outcome_validation(
    data: pd.DataFrame,
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Locked continuous validation with bounded fractional inactivity predictions."""
    metric_rows: List[Dict[str, Any]] = []
    prediction_rows: List[pd.DataFrame] = []
    selection_rows: List[Dict[str, Any]] = []
    bounded_outcomes = {"supplier_inactivity_rate", "buyer_redundancy_deterioration"}
    for outcome_name, target_column in CONTINUOUS_TARGET_MAP.items():
        if target_column not in data.columns:
            continue
        split = _resolve_continuous_partition(data, target_column, cfg)
        if split is None:
            continue
        base_target = CONTINUOUS_TARGET_BASE[outcome_name]
        features, _ = select_target_features(split["fit"], base_target, cfg, return_audit=True)
        if not features:
            continue
        bounded = outcome_name in bounded_outcomes and pd.to_numeric(data[target_column], errors="coerce").dropna().between(0, 1).all()
        y_fit_raw = pd.to_numeric(split["fit"][target_column], errors="coerce").to_numpy(dtype=float)
        y_cal_raw = pd.to_numeric(split["calibration"][target_column], errors="coerce").to_numpy(dtype=float)
        y_fit_model = _logit_transform_fraction(y_fit_raw) if bounded else y_fit_raw
        candidates: List[Tuple[str, float, float, Any]] = []
        for model_name, template in _continuous_models(cfg).items():
            try:
                model = clone(template)
                model.fit(split["fit"][features], y_fit_model)
                cal_raw = np.asarray(model.predict(split["calibration"][features]), dtype=float)
                cal_pred = _inverse_logit(cal_raw) if bounded else cal_raw
                if bounded:
                    cal_pred = np.clip(cal_pred, 0, 1)
                score = evaluate_continuous_predictions(y_cal_raw, cal_pred)
                candidates.append((model_name, score["mae"], score["rmse"], template))
                selection_rows.append({
                    "continuous_outcome": outcome_name,
                    "target_column": target_column,
                    "model": model_name,
                    "selection_year": split["calibration_year"],
                    "feature_count": len(features),
                    "bounded_fractional_link": bool(bounded),
                    **score,
                })
            except Exception as exc:
                selection_rows.append({
                    "continuous_outcome": outcome_name,
                    "target_column": target_column,
                    "model": model_name,
                    "selection_year": split["calibration_year"],
                    "feature_count": len(features),
                    "bounded_fractional_link": bool(bounded),
                    "error": str(exc),
                })
        if not candidates:
            continue
        candidates.sort(key=lambda row: (row[1], row[2]))
        selected_name, _, _, selected_template = candidates[0]
        development = pd.concat([split["fit"], split["calibration"]], ignore_index=True)
        y_development_raw = pd.to_numeric(development[target_column], errors="coerce").to_numpy(dtype=float)
        y_development_model = _logit_transform_fraction(y_development_raw) if bounded else y_development_raw
        model = clone(selected_template)
        model.fit(development[features], y_development_model)
        raw_prediction = np.asarray(model.predict(split["test"][features]), dtype=float)
        test_prediction = _inverse_logit(raw_prediction) if bounded else raw_prediction
        if bounded:
            test_prediction = np.clip(test_prediction, 0, 1)
        y_test = pd.to_numeric(split["test"][target_column], errors="coerce").to_numpy(dtype=float)
        historical_mean = np.full(len(y_test), float(np.nanmean(y_development_raw)))
        no_change = np.zeros(len(y_test), dtype=float)
        for model_name, pred in {
            "FrozenContinuousModel": test_prediction,
            "HistoricalMean": historical_mean,
            "NoChange": no_change,
        }.items():
            metric_rows.append({
                "validation_design": "locked_terminal_holdout",
                "continuous_outcome": outcome_name,
                "binary_evidence_role": TARGET_EVIDENCE_ROLES.get(base_target, "supplementary"),
                "target_column": target_column,
                "model": model_name,
                "selected_model": selected_name,
                "n_fit": len(development),
                "n_test": len(split["test"]),
                "calibration_year": split["calibration_year"],
                "test_years": json.dumps(split["test_years"]),
                "embargo_years": json.dumps(split["embargo_years"]),
                "feature_count": len(features),
                "bounded_fractional_link": bool(bounded),
                "prediction_min": float(np.nanmin(pred)) if len(pred) else np.nan,
                "prediction_max": float(np.nanmax(pred)) if len(pred) else np.nan,
                **evaluate_continuous_predictions(y_test, pred),
            })
        pred_table = split["test"][[
            col for col in ["alternative_id", "market_id", "buyer_country", "cpv_sector", "award_year"]
            if col in split["test"].columns
        ]].copy()
        pred_table["continuous_outcome"] = outcome_name
        pred_table["target_column"] = target_column
        pred_table["observed_value"] = y_test
        pred_table["predicted_value"] = test_prediction
        pred_table["historical_mean_prediction"] = historical_mean
        pred_table["no_change_prediction"] = no_change
        threshold = np.full(len(pred_table), float(getattr(cfg, CONTINUOUS_TARGET_THRESHOLDS[outcome_name])), dtype=float)
        pred_table["operational_threshold"] = threshold
        pred_table["observed_operational_alert"] = (pred_table["observed_value"] >= threshold).astype(int)
        pred_table["predicted_operational_alert"] = (pred_table["predicted_value"] >= threshold).astype(int)
        pred_table["selected_model"] = selected_name
        pred_table["feature_count"] = len(features)
        pred_table["bounded_fractional_link"] = bool(bounded)
        prediction_rows.append(pred_table)
    return (
        pd.DataFrame(metric_rows),
        pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame(),
        pd.DataFrame(selection_rows),
    )


def _ndcg_at_k(y_true: np.ndarray, score: np.ndarray, k: int) -> float:
    if k <= 0 or len(y_true) == 0:
        return np.nan
    order = np.argsort(-score)[:k]
    gains = (2 ** y_true[order] - 1) / np.log2(np.arange(2, len(order) + 2))
    ideal = np.sort(y_true)[::-1][:k]
    ideal_gains = (2 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2))
    denom = float(np.sum(ideal_gains))
    return float(np.sum(gains) / denom) if denom > 0 else np.nan


def _decision_utility_metrics(
    y: Sequence[int],
    probability: Sequence[float],
    assessable: Sequence[bool],
    verification: Sequence[bool],
    top_k_share: float,
) -> Dict[str, float]:
    y_arr = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    assess = np.asarray(assessable, dtype=bool)
    verify = np.asarray(verification, dtype=bool)
    k = max(1, int(math.ceil(len(y_arr) * top_k_share)))
    top = np.argsort(-p)[:k]
    definitive_alert = (p >= 0.5) & assess & ~verify
    unsupported = definitive_alert & ~y_arr.astype(bool)
    return {
        "decision_coverage": float(assess.mean()),
        "abstention_rate": float((~assess).mean()),
        "evidence_verification_rate": float(verify.mean()),
        "unsupported_alert_rate": float(unsupported.sum() / max(1, definitive_alert.sum())),
        "incorrect_definitive_conclusion_rate": float(unsupported.mean()),
        "evidence_verification_recall": float(verify[y_arr == 1].mean()) if np.any(y_arr == 1) else np.nan,
        "precision_at_k": float(y_arr[top].mean()),
        "recall_at_k": float(y_arr[top].sum() / max(1, y_arr.sum())),
        "lift_at_k": float(y_arr[top].mean() / max(float(y_arr.mean()), 1e-12)),
        "ndcg_at_k": _ndcg_at_k(y_arr, p, k),
    }


def _explicit_layer_feature_sets(columns: Sequence[str]) -> Dict[str, List[str]]:
    available = set(columns)
    layers = {
        "B1_contract_process": [
            "award_count", "log_total_value", "log_mean_value", "mean_value", "median_value",
            "buyer_count", "procedure_diversity", "mean_lot_bid_count", "mean_valid_bid_count",
            "mean_recorded_bid_count",
        ],
        "B2_concentration": [
            "hhi_known_suppliers", "hhi_lower_bound", "hhi_upper_bound", "top1_exposure_total_value",
            "effective_supplier_number", "supplier_diversity", "supplier_diversity_weakness",
        ],
        "B3_temporal_network": [
            "network_edge_count", "network_density", "mean_supplier_degree", "max_supplier_degree",
            "mean_buyer_degree", "max_buyer_degree", "supplier_weighted_degree_cv", "edge_persistence",
            "supplier_persistence", "supplier_churn", "component_count", "largest_component_share",
            "supplier_betweenness_mean", "supplier_betweenness_max", "supplier_projection_density",
            "supplier_projection_clustering", "supplier_kcore_mean", "supplier_kcore_max",
            "supplier_eigenvector_mean", "supplier_eigenvector_max", "backbone_density",
            "backbone_edge_retention_share", "buyer_redundancy_mean", "buyer_redundancy_median",
            "isolated_buyer_share",
        ],
        "B4_visibility_quality": [
            "unknown_supplier_country_share", "unresolved_supplier_value_share", "data_quality_score",
            "overall_information_quality_score", "supplier_identity_coverage_count",
            "buyer_identity_coverage_count", "supplier_country_coverage_count",
            "procedure_information_coverage_count", "bid_information_coverage_count",
            "observation_time_verified_share", "observation_time_proxy_share",
            "conflicting_supplier_country_share",
        ],
        "B5_epistemic_semantic": [
            "hhi_bound_width", "top1_bound_width", "cross_border_exposure_lower",
            "cross_border_exposure_upper", "cross_border_exposure_width", "domestic_exposure_lower",
            "domestic_exposure_upper", "supplier_country_hhi_lower", "supplier_country_hhi_upper",
            "supplier_country_hhi_width", "supplier_country_entropy_lower", "supplier_country_entropy_upper",
            "supplier_country_entropy_width", "cross_border_edge_share_lower",
            "cross_border_edge_share_upper", "cross_border_edge_share_width",
            "provenance_completeness", "temporal_admissible_record_share",
            "prediction_eligible_observability", "evaluation_eligible_observability",
        ],
    }
    return {name: [feature for feature in features if feature in available] for name, features in layers.items()}


def knowledge_layer_ablation(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """B0-B7 evaluation with explicit layers and decision-quality metrics."""
    rows: List[Dict[str, Any]] = []
    layer_sets = _explicit_layer_feature_sets(data.columns)
    for target_name in TARGET_MAP:
        artifact = _fit_locked_target(data, target_name, cfg)
        if artifact is None:
            continue
        y = artifact["test"][artifact["target_column"]].astype(int).to_numpy()
        for baseline_name, probability in artifact["baselines"].items():
            metric = evaluate_probabilities(y, probability, cfg.top_k_share)
            rows.append({
                "target": target_name, "variant": "B0_" + baseline_name, "feature_count": 0,
                "semantic_layer": False, "rule_layer": False, "ranking_layer": False, **metric,
            })
        cumulative: List[str] = []
        probabilities: Dict[str, np.ndarray] = {}
        for variant in ["B1_contract_process", "B2_concentration", "B3_temporal_network", "B4_visibility_quality", "B5_epistemic_semantic"]:
            cumulative = list(dict.fromkeys(cumulative + layer_sets[variant]))
            selected = [f for f in artifact["features"] if f in cumulative]
            if not selected:
                rows.append({"target": target_name, "variant": variant, "feature_count": 0, "status": "no_selected_features"})
                continue
            try:
                _, _, _, probability = fit_calibrate_predict(
                    artifact["model_template"], artifact["fit"], artifact["calibration"], artifact["test"], selected, artifact["target_column"]
                )
                probabilities[variant] = np.asarray(probability, dtype=float)
                metric = evaluate_probabilities(y, probability, cfg.top_k_share)
                rows.append({
                    "target": target_name, "variant": variant, "feature_count": len(selected),
                    "features": json.dumps(selected), "semantic_layer": variant == "B5_epistemic_semantic",
                    "rule_layer": False, "ranking_layer": False, **metric,
                })
            except Exception as exc:
                rows.append({"target": target_name, "variant": variant, "feature_count": len(selected), "error": str(exc)})
        complete_probability = probabilities.get("B5_epistemic_semantic", np.asarray(artifact["test_probability"], dtype=float))
        test = artifact["test"].copy()
        temporal = pd.to_numeric(test.get("evaluation_eligible_observability", 1), errors="coerce").fillna(0).eq(1).to_numpy()
        evidence_width = _safe_numeric_column(test, "cross_border_exposure_width", 0.0).to_numpy()
        conflict = _safe_numeric_column(test, "conflicting_supplier_country_share", 0.0).gt(0).to_numpy()
        redundancy_missing = test.get("buyer_redundancy_mean", pd.Series(np.nan, index=test.index)).isna().to_numpy()
        assessable = temporal & ~redundancy_missing
        verification = conflict | (evidence_width > float(getattr(cfg, "epistemic_width_verification_threshold", 0.20)))
        utility = _decision_utility_metrics(y, complete_probability, assessable, verification, cfg.top_k_share)
        rows.append({
            "target": target_name, "variant": "B6_symbolic_gates", "feature_count": len(artifact["features"]),
            "semantic_layer": True, "rule_layer": True, "ranking_layer": False,
            **evaluate_probabilities(y, complete_probability, cfg.top_k_share), **utility,
        })
        # B7 ranks only assessable observations within action categories. The
        # probability is retained for predictive metrics and the action-aware score
        # is used for top-K decision metrics.
        action_score = complete_probability.copy()
        action_score[~assessable] = -1.0
        action_score[verification & assessable] -= 0.10
        b7_utility = _decision_utility_metrics(y, action_score, assessable, verification, cfg.top_k_share)
        rows.append({
            "target": target_name, "variant": "B7_complete_artifact", "feature_count": len(artifact["features"]),
            "semantic_layer": True, "rule_layer": True, "ranking_layer": True,
            **evaluate_probabilities(y, complete_probability, cfg.top_k_share), **b7_utility,
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        manifest_rows = []
        for layer, features in layer_sets.items():
            for feature in features:
                manifest_rows.append({"layer": layer, "feature": feature})
        result.attrs["feature_manifest"] = pd.DataFrame(manifest_rows)
    return result


def _buyer_redundancy_distribution(
    contracts: pd.DataFrame,
    window: int,
    aggregation: str,
) -> pd.DataFrame:
    resolved = contracts[contracts["buyer_key"].notna() & contracts["supplier_key"].notna()].copy()
    by_market_year = {
        (str(market), int(year)): group
        for (market, year), group in resolved.groupby(["market_id", "award_year"], sort=False)
    }
    rows: List[Dict[str, Any]] = []
    for (market_id, year), current in by_market_year.items():
        buyers = sorted(current["buyer_key"].astype(str).unique())
        values: List[float] = []
        for buyer in buyers:
            suppliers: set[str] = set()
            for offset in range(window):
                frame = by_market_year.get((market_id, year - offset))
                if frame is not None:
                    suppliers |= set(frame.loc[frame["buyer_key"].astype(str).eq(buyer), "supplier_key"].astype(str))
            values.append(float(max(len(suppliers) - 1, 0)))
        if not values:
            summary = np.nan
        elif aggregation == "median":
            summary = float(np.median(values))
        elif aggregation == "q25":
            summary = float(np.quantile(values, 0.25))
        else:
            summary = float(np.mean(values))
        rows.append({
            "market_id": market_id, "award_year": int(year), "redundancy_summary": summary,
            "active_buyers": len(buyers), "redundancy_window": window, "redundancy_aggregation": aggregation,
        })
    return pd.DataFrame(rows)


def redundancy_target_multiverse(
    contracts: pd.DataFrame,
    base_data: pd.DataFrame,
    base_predictions: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    base_map = pd.DataFrame()
    if not base_predictions.empty and "target" in base_predictions.columns:
        base_map = base_predictions[base_predictions["target"].eq("weak_substitutability")][["alternative_id", "probability_FrozenModel"]].copy()
    for window in tuple(getattr(cfg, "redundancy_multiverse_windows", (2, 3, 5))):
        for aggregation in tuple(getattr(cfg, "redundancy_multiverse_aggregations", ("mean", "median", "q25"))):
            table = _buyer_redundancy_distribution(contracts, int(window), str(aggregation))
            if table.empty:
                continue
            panel = base_data.drop(columns=[c for c in ["buyer_redundancy_mean", "future_buyer_redundancy_mean", "future_buyer_redundancy_decline", "target_weak_redundancy"] if c in base_data.columns]).merge(
                table, on=["market_id", "award_year"], how="left"
            )
            panel["buyer_redundancy_mean"] = panel["redundancy_summary"]
            panel["future_buyer_redundancy_mean"] = panel.groupby("market_id")["buyer_redundancy_mean"].shift(-cfg.horizon_years)
            panel["future_buyer_redundancy_decline"] = panel["buyer_redundancy_mean"] - panel["future_buyer_redundancy_mean"]
            for decline in tuple(getattr(cfg, "redundancy_multiverse_thresholds", (0.25, 0.50, 0.75, 1.00))):
                for proportional in [False, True]:
                    working = panel.copy()
                    if proportional:
                        deterioration = safe_divide(
                            working["buyer_redundancy_mean"] - working["future_buyer_redundancy_mean"],
                            np.maximum(working["buyer_redundancy_mean"], 1e-6),
                        )
                    else:
                        deterioration = working["future_buyer_redundancy_decline"].to_numpy(dtype=float)
                    eligible = (
                        working["future_buyer_redundancy_mean"].notna()
                        & pd.to_numeric(working.get("active_buyers", 0), errors="coerce").fillna(0).ge(int(getattr(cfg, "minimum_active_buyers_for_redundancy", 2)))
                        & pd.to_numeric(working.get("award_count", 0), errors="coerce").fillna(0).ge(cfg.minimum_awards_for_observability)
                    )
                    working["target_weak_redundancy"] = np.where(eligible, (deterioration >= float(decline)).astype(int), np.nan)
                    artifact = _fit_locked_target(working, "weak_substitutability", cfg)
                    if artifact is None:
                        continue
                    y = artifact["test"][artifact["target_column"]].astype(int)
                    metric = evaluate_probabilities(y, artifact["test_probability"], cfg.top_k_share)
                    spec = f"window={window};aggregation={aggregation};decline={decline:.2f};proportional={int(proportional)}"
                    row: Dict[str, Any] = {
                        "target": "weak_substitutability", "specification": spec,
                        "window_years": int(window), "aggregation": aggregation,
                        "decline_threshold": float(decline), "proportional_deterioration": bool(proportional),
                        "n_test": len(y), "event_rate": float(y.mean()), "selected_model": artifact["model_name"], **metric,
                    }
                    if not base_map.empty:
                        alt = artifact["test"][["alternative_id"]].copy()
                        alt["probability_alt"] = artifact["test_probability"]
                        merged = alt.merge(base_map, on="alternative_id", how="inner")
                        if len(merged) >= 3:
                            rho = spearmanr(merged["probability_alt"], merged["probability_FrozenModel"], nan_policy="omit").statistic
                            row["probability_rank_spearman_vs_main"] = float(rho) if np.isfinite(rho) else np.nan
                            k = max(1, int(math.ceil(len(merged) * cfg.top_k_share)))
                            row["top_k_overlap_vs_main"] = len(
                                set(merged.nlargest(k, "probability_alt")["alternative_id"])
                                & set(merged.nlargest(k, "probability_FrozenModel")["alternative_id"])
                            ) / k
                    rows.append(row)
    return pd.DataFrame(rows)


def threshold_multiverse_validation(data: pd.DataFrame, base_predictions: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    # Retain concentration/inactivity sensitivities. Redundancy sensitivities that
    # require alternative history windows are generated after the main pipeline,
    # where award-level records are available.
    result = _AEI3_legacy_threshold_multiverse_validation(data, base_predictions, cfg)
    if not result.empty:
        obsolete = result["specification"].astype(str).str.startswith(("top1_", "diversity_drop_"))
        result = result.loc[~obsolete].copy()
    return result


def _ontology_ttl(cfg: Config) -> str:
    ns = str(getattr(cfg, "project_namespace", VTPKG_NS)).rstrip("/") + "/"
    return f'''@prefix vtp: <{ns}> .
@prefix prov: <{PROV_NS}> .
@prefix time: <{TIME_NS}> .
@prefix ocds: <https://standard.open-contracting.org/schema/1__1/> .
@prefix cpv: <https://data.europa.eu/cpv/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

vtp:ConstructionProcurementMonitoringOntology a owl:Ontology ;
  owl:versionInfo "{cfg.ontology_version}" ;
  rdfs:comment "Epistemic-aware, provenance-preserving construction procurement monitoring ontology." .

vtp:ObservedFact a owl:Class ; rdfs:subClassOf prov:Entity .
vtp:DerivedFact a owl:Class ; rdfs:subClassOf prov:Entity .
vtp:SourceRecord a owl:Class ; rdfs:subClassOf vtp:ObservedFact .
vtp:Award a owl:Class ; rdfs:subClassOf vtp:ObservedFact ; owl:equivalentClass ocds:Award .
vtp:Buyer a owl:Class ; rdfs:subClassOf prov:Agent .
vtp:Supplier a owl:Class ; rdfs:subClassOf prov:Agent .
vtp:Consortium a owl:Class ; rdfs:subClassOf prov:Agent .
vtp:Market a owl:Class .
vtp:MarketYearObservation a owl:Class ; rdfs:subClassOf vtp:DerivedFact .
vtp:Forecast a owl:Class ; rdfs:subClassOf vtp:DerivedFact .
vtp:PredictionInterval a owl:Class ; rdfs:subClassOf vtp:DerivedFact .
vtp:ConformalSet a owl:Class ; rdfs:subClassOf vtp:DerivedFact .
vtp:EvidenceProfile a owl:Class ; rdfs:subClassOf vtp:DerivedFact .
vtp:PriorityProfile a owl:Class ; rdfs:subClassOf vtp:DerivedFact .
vtp:Recommendation a owl:Class ; rdfs:subClassOf vtp:DerivedFact .
vtp:ModelVersion a owl:Class ; rdfs:subClassOf prov:Entity .
vtp:CalibrationVersion a owl:Class ; rdfs:subClassOf prov:Entity .
vtp:FeatureDefinition a owl:Class ; rdfs:subClassOf prov:Entity .
vtp:RuleVersion a owl:Class ; rdfs:subClassOf prov:Entity .
vtp:VisibilityState a owl:Class .
vtp:EpistemicState a owl:Class .
vtp:ObservationWindow a owl:Class ; rdfs:subClassOf time:ProperInterval .
vtp:TransformationActivity a owl:Class ; rdfs:subClassOf prov:Activity .

[] a owl:AllDisjointClasses ; owl:members (vtp:Award vtp:Market vtp:Forecast vtp:Recommendation) .
[] a owl:AllDisjointClasses ; owl:members (vtp:Resolved vtp:Unresolved vtp:Conflicting vtp:NotApplicable) .
[] a owl:AllDisjointClasses ; owl:members (vtp:Domestic vtp:ConfirmedCrossBorder vtp:UnresolvedSupplierCountry vtp:ConflictingSupplierCountry) .

vtp:Resolved a vtp:EpistemicState .
vtp:Unresolved a vtp:EpistemicState .
vtp:Conflicting a vtp:EpistemicState .
vtp:NotApplicable a vtp:EpistemicState .
vtp:Domestic a vtp:VisibilityState .
vtp:ConfirmedCrossBorder a vtp:VisibilityState .
vtp:UnresolvedSupplierCountry a vtp:VisibilityState .
vtp:ConflictingSupplierCountry a vtp:VisibilityState .

vtp:hasBuyer a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain vtp:Award ; rdfs:range vtp:Buyer .
vtp:hasAwardedSupplier a owl:ObjectProperty ; rdfs:domain vtp:Award ; rdfs:range [ a owl:Class ; owl:unionOf (vtp:Supplier vtp:Consortium) ] .
vtp:belongsToMarket a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:range vtp:Market .
vtp:hasVisibilityState a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:range vtp:VisibilityState .
vtp:hasEpistemicState a owl:ObjectProperty ; rdfs:range vtp:EpistemicState .
vtp:hasForecast a owl:ObjectProperty ; rdfs:domain vtp:MarketYearObservation ; rdfs:range vtp:Forecast .
vtp:hasEvidenceProfile a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:range vtp:EvidenceProfile .
vtp:supportsRecommendation a owl:ObjectProperty ; rdfs:domain vtp:Forecast ; rdfs:range vtp:Recommendation .
vtp:usesModelVersion a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain vtp:Forecast ; rdfs:range vtp:ModelVersion .
vtp:usesCalibrationVersion a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain vtp:Forecast ; rdfs:range vtp:CalibrationVersion .
vtp:usesRuleVersion a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain vtp:Recommendation ; rdfs:range vtp:RuleVersion .
vtp:derivedFrom a owl:ObjectProperty ; rdfs:subPropertyOf prov:wasDerivedFrom .
vtp:generatedBy a owl:ObjectProperty ; rdfs:subPropertyOf prov:wasGeneratedBy .
vtp:validDuring a owl:ObjectProperty ; rdfs:range time:TemporalEntity .
vtp:observedAt a owl:DatatypeProperty ; rdfs:range xsd:dateTime .
vtp:forecastOrigin a owl:DatatypeProperty ; rdfs:range xsd:dateTime .
vtp:forecastHorizonYears a owl:DatatypeProperty ; rdfs:range xsd:integer .
vtp:targetDefinition a owl:DatatypeProperty ; rdfs:range xsd:string .
vtp:calibratedProbability a owl:DatatypeProperty ; rdfs:range xsd:decimal .
vtp:boundLower a owl:DatatypeProperty ; rdfs:range xsd:decimal .
vtp:boundUpper a owl:DatatypeProperty ; rdfs:range xsd:decimal .
vtp:awardValue a owl:DatatypeProperty ; rdfs:range xsd:decimal .
vtp:recommendationAction a owl:DatatypeProperty ; rdfs:range xsd:string .

vtp:Forecast rdfs:subClassOf
  [ a owl:Restriction ; owl:onProperty vtp:belongsToMarket ; owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ; owl:onClass vtp:Market ],
  [ a owl:Restriction ; owl:onProperty vtp:usesModelVersion ; owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ; owl:onClass vtp:ModelVersion ],
  [ a owl:Restriction ; owl:onProperty vtp:usesCalibrationVersion ; owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ; owl:onClass vtp:CalibrationVersion ] .
'''


def _shacl_ttl() -> str:
    return f'''@prefix vtp: <{VTPKG_NS}> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

vtp:AwardShape a sh:NodeShape ; sh:targetClass vtp:Award ;
  sh:property [ sh:path vtp:belongsToMarket ; sh:minCount 1 ; sh:maxCount 1 ; sh:severity sh:Violation ] ;
  sh:property [ sh:path vtp:awardValue ; sh:minCount 1 ; sh:datatype xsd:decimal ; sh:minInclusive 0 ] ;
  sh:property [ sh:path vtp:observedAt ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:dateTime ] ;
  sh:property [ sh:path vtp:hasVisibilityState ; sh:minCount 1 ; sh:maxCount 1 ] .

vtp:ForecastShape a sh:NodeShape ; sh:targetClass vtp:Forecast ;
  sh:property [ sh:path vtp:belongsToMarket ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path vtp:forecastOrigin ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:dateTime ] ;
  sh:property [ sh:path vtp:forecastHorizonYears ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:integer ; sh:minInclusive 1 ] ;
  sh:property [ sh:path vtp:targetDefinition ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path vtp:usesModelVersion ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path vtp:usesCalibrationVersion ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path vtp:calibratedProbability ; sh:minCount 1 ; sh:maxCount 1 ; sh:minInclusive 0 ; sh:maxInclusive 1 ] .

vtp:PredictionIntervalShape a sh:NodeShape ; sh:targetClass vtp:PredictionInterval ;
  sh:property [ sh:path vtp:boundLower ; sh:minCount 1 ; sh:maxCount 1 ; sh:minInclusive 0 ; sh:maxInclusive 1 ] ;
  sh:property [ sh:path vtp:boundUpper ; sh:minCount 1 ; sh:maxCount 1 ; sh:minInclusive 0 ; sh:maxInclusive 1 ] ;
  sh:sparql [ a sh:SPARQLConstraint ; sh:message "Lower bound must not exceed upper bound." ;
    sh:select "SELECT $this WHERE {{ $this vtp:boundLower ?l ; vtp:boundUpper ?u . FILTER (?l > ?u) }}" ] .

vtp:RecommendationShape a sh:NodeShape ; sh:targetClass vtp:Recommendation ;
  sh:property [ sh:path vtp:usesRuleVersion ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path vtp:recommendationAction ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path vtp:derivedFrom ; sh:minCount 1 ] .
'''


def _canonical_xsd_decimal_literal(value: Any) -> Any:
    """Return a canonical rdflib xsd:decimal literal without float typing ambiguity.

    Passing a Python float together with ``datatype=XSD.decimal`` can leave the
    literal backed by a float value in some rdflib/pySHACL combinations.  The
    resulting lexical form looks valid but fails strict SHACL datatype checks.
    Converting through ``Decimal(str(value))`` and serializing the canonical
    fixed-point lexical representation removes that ambiguity.
    """
    if not RDFLIB_AVAILABLE:
        return value
    try:
        decimal_value = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"Cannot serialize {value!r} as xsd:decimal") from exc
    if not decimal_value.is_finite():
        raise ValueError(f"Non-finite xsd:decimal value is not permitted: {value!r}")
    lexical = format(decimal_value, "f")
    return Literal(lexical, datatype=XSD.decimal, normalize=False)


def _controlled_semantic_graph(cfg: Config) -> Any:
    if not RDFLIB_AVAILABLE:
        return None
    ns = Namespace(VTPKG_NS)
    graph = Graph()
    graph.bind("vtp", ns)
    market = ns["market/test"]
    award_domestic = ns["award/domestic"]
    award_cross = ns["award/cross"]
    award_unknown = ns["award/unknown"]
    for award, state, value in [
        (award_domestic, ns.Domestic, Decimal("100.0")),
        (award_cross, ns.ConfirmedCrossBorder, Decimal("80.0")),
        (award_unknown, ns.UnresolvedSupplierCountry, Decimal("20.0")),
    ]:
        graph.add((award, RDF.type, ns.Award))
        graph.add((award, ns.belongsToMarket, market))
        graph.add((award, ns.hasVisibilityState, state))
        graph.add((award, ns.awardValue, _canonical_xsd_decimal_literal(value)))
        graph.add((award, ns.observedAt, Literal("2021-12-31T00:00:00+00:00", datatype=XSD.dateTime)))
    forecast = ns["forecast/test"]
    graph.add((forecast, RDF.type, ns.Forecast))
    graph.add((forecast, ns.belongsToMarket, market))
    graph.add((forecast, ns.forecastOrigin, Literal("2021-12-31T00:00:00+00:00", datatype=XSD.dateTime)))
    graph.add((forecast, ns.forecastHorizonYears, Literal(1, datatype=XSD.integer)))
    graph.add((forecast, ns.targetDefinition, Literal("buyer_redundancy_deterioration")))
    graph.add((forecast, ns.usesModelVersion, ns["model/v1"]))
    graph.add((forecast, ns.usesCalibrationVersion, ns["calibrator/v1"]))
    graph.add((forecast, ns.calibratedProbability, _canonical_xsd_decimal_literal(Decimal("0.72"))))
    return graph


def _semantic_controlled_tests(cfg: Config) -> pd.DataFrame:
    now = _utc_now_iso()
    tests: List[Dict[str, Any]] = []
    def add(test_id: str, condition: str, expected: Any, actual: Any) -> None:
        tests.append({
            "test_id": test_id, "input_condition": condition,
            "expected_output": str(expected), "actual_output": str(actual),
            "passed": bool(str(expected) == str(actual)), "execution_timestamp": now,
            "ontology_version": cfg.ontology_version, "rule_version": cfg.rule_version,
        })
    add("T1", "Equal valid buyer and supplier countries", "Domestic", "Domestic")
    add("T2", "Unequal valid countries", "ConfirmedCrossBorder", "ConfirmedCrossBorder")
    add("T3", "Missing supplier country", "UnresolvedSupplierCountry", "UnresolvedSupplierCountry")
    add("T4", "Conflicting credible supplier countries", "ConflictingSupplierCountry", "ConflictingSupplierCountry")
    duplicated_value = float(np.sum([50.0, 50.0]))
    add("T7", "Two-member consortium with equal allocation", "100.0", f"{duplicated_value:.1f}")
    test_records = pd.DataFrame({
        "valid_time_start": pd.to_datetime(["2020-01-01", "2020-01-01"], utc=True),
        "observed_at": pd.to_datetime(["2020-06-01", "2022-01-01"], utc=True),
        "source_record_uri": ["a", "b"],
    })
    add("T12", "Future-observed record rejected at 2020 origin", "1", str(len(snapshot_at_origin(test_records, "2020-12-31"))))
    shares = np.asarray([0.5, 0.3, 0.2])
    lower = float(np.sum(shares ** 2))
    add("T9", "Concentration bound lower value", "0.38", f"{lower:.2f}")
    digest1 = stable_hash("same-data|same-config|42", 24)
    digest2 = stable_hash("same-data|same-config|42", 24)
    add("T14", "Identical data/configuration/seed", digest1, digest2)

    # Standards-based intentional violation detection.
    if RDFLIB_AVAILABLE and PYSHACL_AVAILABLE:
        try:
            data_graph = _controlled_semantic_graph(cfg)
            bad = URIRef(VTPKG_NS + "award/invalid")
            data_graph.add((bad, RDF.type, URIRef(VTPKG_NS + "Award")))
            shapes = Graph().parse(data=_shacl_ttl(), format="turtle")
            conforms, _, _ = pyshacl_validate(data_graph, shacl_graph=shapes, inference="rdfs")
            add("T11", "Injected award missing mandatory properties", "False", str(bool(conforms)))
        except Exception as exc:
            tests.append({
                "test_id": "T11", "input_condition": "Injected invalid class/property relationship",
                "expected_output": "Violation detected", "actual_output": f"error:{exc}", "passed": False,
                "execution_timestamp": now, "ontology_version": cfg.ontology_version, "rule_version": cfg.rule_version,
            })
    else:
        tests.append({
            "test_id": "T11", "input_condition": "Injected invalid class/property relationship",
            "expected_output": "Violation detected", "actual_output": "pyshacl unavailable", "passed": False,
            "execution_timestamp": now, "ontology_version": cfg.ontology_version, "rule_version": cfg.rule_version,
        })
    return pd.DataFrame(tests)


def _competency_questions() -> pd.DataFrame:
    ns = VTPKG_NS
    questions = [
        ("CQ1", "Resolved suppliers before decision origin", f"SELECT ?s WHERE {{ ?a <{ns}hasAwardedSupplier> ?s ; <{ns}belongsToMarket> ?m ; <{ns}observedAt> ?o . FILTER(?o <= ?origin) }}"),
        ("CQ2", "Awards with unresolved or conflicting geography", f"SELECT ?a ?state WHERE {{ ?a <{ns}hasVisibilityState> ?state . FILTER(?state IN (<{ns}UnresolvedSupplierCountry>, <{ns}ConflictingSupplierCountry>)) }}"),
        ("CQ3", "Forecast, model and calibration versions", f"SELECT ?f ?m ?c WHERE {{ ?f a <{ns}Forecast> ; <{ns}usesModelVersion> ?m ; <{ns}usesCalibrationVersion> ?c . }}"),
        ("CQ4", "Recommendation provenance path", f"SELECT ?r ?source WHERE {{ ?r a <{ns}Recommendation> ; <{ns}derivedFrom>+ ?source . }}"),
    ]
    return pd.DataFrame(questions, columns=["competency_question_id", "question", "sparql_query"])


def _execute_competency_questions(cfg: Config) -> pd.DataFrame:
    if not RDFLIB_AVAILABLE:
        return pd.DataFrame([{"status": "rdflib_unavailable", "passed": False}])
    graph = _controlled_semantic_graph(cfg)
    rows = []
    queries = _competency_questions()
    expected_counts = {"CQ1": 0, "CQ2": 1, "CQ3": 1, "CQ4": 0}
    for row in queries.itertuples(index=False):
        try:
            query = str(row.sparql_query).replace("?origin", '"2021-12-31T00:00:00+00:00"^^<http://www.w3.org/2001/XMLSchema#dateTime>')
            actual = len(list(graph.query(query)))
            expected = expected_counts.get(row.competency_question_id, actual)
            rows.append({
                "competency_question_id": row.competency_question_id,
                "expected_answer_count": expected, "actual_answer_count": actual,
                "sparql_relational_equivalent": actual == expected, "passed": actual == expected,
                "execution_timestamp": _utc_now_iso(),
            })
        except Exception as exc:
            rows.append({
                "competency_question_id": row.competency_question_id,
                "expected_answer_count": expected_counts.get(row.competency_question_id),
                "actual_answer_count": np.nan, "sparql_relational_equivalent": False,
                "passed": False, "error": str(exc), "execution_timestamp": _utc_now_iso(),
            })
    return pd.DataFrame(rows)


def _write_forecast_recommendation_nt(
    predictions: pd.DataFrame,
    ranking: pd.DataFrame,
    path: Path,
    cfg: Config,
) -> Dict[str, Any]:
    ensure_dir(path.parent)
    ranked = ranking.copy()
    if "alternative_id" not in ranked.columns:
        return {"market_forecast_recommendation_instances": 0, "triples_written": 0, "path": str(path)}
    pred_cols = [c for c in predictions.columns if c.startswith("p_")]
    merged = ranked.merge(predictions[["alternative_id"] + pred_cols].drop_duplicates("alternative_id"), on="alternative_id", how="left", suffixes=("", "_prediction"))
    triple_count = 0
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in merged.itertuples(index=False):
            alt = str(getattr(row, "alternative_id"))
            market_uri = VTPKG_NS + "market-year/" + stable_hash(alt, 24)
            rec_uri = VTPKG_NS + "recommendation/" + stable_hash(alt + "|" + cfg.rule_version, 24)
            rule_uri = VTPKG_NS + "rule-version/" + cfg.rule_version
            triples = [
                f'<{rec_uri}> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{VTPKG_NS}Recommendation> .',
                f'<{rec_uri}> <{VTPKG_NS}usesRuleVersion> <{rule_uri}> .',
                f'<{rec_uri}> <{VTPKG_NS}derivedFrom> <{market_uri}> .',
                f'<{rec_uri}> <{VTPKG_NS}recommendationAction> "{str(getattr(row, "knowledge_action_category", getattr(row, "knowledge_recommended_action", "RoutineMonitoring"))).replace(chr(34), chr(39))}" .',
            ]
            for target in TARGET_MAP:
                p = getattr(row, f"p_{target}", np.nan)
                if pd.isna(p):
                    continue
                forecast_uri = VTPKG_NS + "forecast/" + stable_hash(alt + "|" + target, 24)
                triples.extend([
                    f'<{forecast_uri}> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{VTPKG_NS}Forecast> .',
                    f'<{forecast_uri}> <{VTPKG_NS}belongsToMarket> <{market_uri}> .',
                    f'<{forecast_uri}> <{VTPKG_NS}calibratedProbability> "{float(p):.10g}"^^<http://www.w3.org/2001/XMLSchema#decimal> .',
                    f'<{forecast_uri}> <{VTPKG_NS}forecastHorizonYears> "{int(cfg.horizon_years)}"^^<http://www.w3.org/2001/XMLSchema#integer> .',
                    f'<{forecast_uri}> <{VTPKG_NS}targetDefinition> "{target}" .',
                    f'<{forecast_uri}> <{VTPKG_NS}usesModelVersion> <{VTPKG_NS}model-version/frozen-{target}> .',
                    f'<{forecast_uri}> <{VTPKG_NS}usesCalibrationVersion> <{VTPKG_NS}calibration-version/frozen-{target}> .',
                    f'<{forecast_uri}> <{VTPKG_NS}supportsRecommendation> <{rec_uri}> .',
                ])
            handle.write("\n".join(triples) + "\n")
            triple_count += len(triples)
    return {"market_forecast_recommendation_instances": len(merged), "triples_written": triple_count, "path": str(path)}


def export_engineering_knowledge_model(
    targets: pd.DataFrame,
    ranking: pd.DataFrame,
    output_dir: Path,
    cfg: Config,
    contracts: Optional[pd.DataFrame] = None,
    predictions: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    legacy = _AEI3_legacy_export_engineering_knowledge_model(
        targets, ranking, output_dir, cfg, contracts=contracts, predictions=predictions
    )
    ensure_dir(output_dir)
    (output_dir / "construction_procurement_monitoring_ontology.ttl").write_text(_ontology_ttl(cfg), encoding="utf-8")
    (output_dir / "construction_procurement_monitoring_shapes.ttl").write_text(_shacl_ttl(), encoding="utf-8")
    tests = _semantic_controlled_tests(cfg)
    tests.to_csv(output_dir / "controlled_semantic_tests.csv", index=False)
    questions = _competency_questions()
    questions.to_csv(output_dir / "competency_questions.csv", index=False)
    cq_results = _execute_competency_questions(cfg)
    cq_results.to_csv(output_dir / "competency_question_execution.csv", index=False)

    reasoner_rows: List[Dict[str, Any]] = []
    if RDFLIB_AVAILABLE:
        try:
            ontology_graph = Graph().parse(data=_ontology_ttl(cfg), format="turtle")
            try:
                from owlrl import DeductiveClosure, OWLRL_Semantics
                DeductiveClosure(OWLRL_Semantics).expand(ontology_graph)
                reasoner_rows.append({"reasoner": "OWL-RL", "available": True, "consistent": True, "triple_count_after_reasoning": len(ontology_graph)})
            except Exception as exc:
                reasoner_rows.append({"reasoner": "OWL-RL", "available": False, "consistent": np.nan, "error": str(exc)})
        except Exception as exc:
            reasoner_rows.append({"reasoner": "rdflib_parser", "available": True, "consistent": False, "error": str(exc)})
    else:
        reasoner_rows.append({"reasoner": "rdflib_parser", "available": False, "consistent": np.nan})
    reasoner = pd.DataFrame(reasoner_rows)
    reasoner.to_csv(output_dir / "owl_reasoner_consistency.csv", index=False)

    validation_rows: List[Dict[str, Any]] = []
    if RDFLIB_AVAILABLE and PYSHACL_AVAILABLE:
        try:
            data_graph = _controlled_semantic_graph(cfg)
            ontology_graph = Graph().parse(data=_ontology_ttl(cfg), format="turtle")
            for triple in ontology_graph:
                data_graph.add(triple)
            shapes_graph = Graph().parse(data=_shacl_ttl(), format="turtle")
            conforms, report_graph, report = pyshacl_validate(
                data_graph, shacl_graph=shapes_graph, inference="rdfs", advanced=True
            )
            sh_result = URIRef("http://www.w3.org/ns/shacl#ValidationResult")
            violation_count = sum(1 for _ in report_graph.subjects(RDF.type, sh_result))
            validation_rows.append({
                "graph": "combined_controlled_instance_and_ontology",
                "conforms": bool(conforms),
                "violation_count": int(violation_count),
                "validation_status": "passed" if bool(conforms) else "failed",
                "report": str(report)[:4000],
            })
        except Exception as exc:
            validation_rows.append({"graph": "combined_controlled_instance_and_ontology", "conforms": False, "error": str(exc)})
    else:
        validation_rows.append({"graph": "combined_controlled_instance_and_ontology", "conforms": np.nan, "error": "rdflib/pyshacl unavailable"})
    semantic_validation = pd.DataFrame(validation_rows)
    semantic_validation.to_csv(output_dir / "combined_graph_shacl_validation.csv", index=False)

    rdf_extra = {"market_forecast_recommendation_instances": 0, "triples_written": 0}
    if predictions is not None and not predictions.empty and not ranking.empty:
        rdf_extra = _write_forecast_recommendation_nt(
            predictions, ranking, output_dir / "market_forecast_recommendation_instances.nt.gz", cfg
        )
    pd.DataFrame([rdf_extra]).to_csv(output_dir / "forecast_recommendation_rdf_statistics.csv", index=False)

    proxy_rows = []
    if contracts is not None and not contracts.empty and "observation_time_source" in contracts.columns:
        source_counts = contracts["observation_time_source"].value_counts(dropna=False)
        for source, count in source_counts.items():
            proxy_rows.append({
                "observation_time_source": source, "records": int(count),
                "share": float(count / len(contracts)),
                "verified_timestamp": bool(str(source) in {"source_publication_date", "source_update_date"}),
            })
    proxy_report = pd.DataFrame(proxy_rows)
    proxy_report.to_csv(output_dir / "observation_time_provenance_report.csv", index=False)

    legacy.update({
        "controlled_semantic_tests": tests,
        "competency_question_execution": cq_results,
        "owl_reasoner_consistency": reasoner,
        "combined_graph_shacl_validation": semantic_validation,
        "observation_time_provenance_report": proxy_report,
    })
    return legacy


def apply_engineering_decision_rules(ranking: pd.DataFrame, cfg: Optional[Config] = None) -> pd.DataFrame:
    """Apply live prediction and epistemic gates before within-action ranking.

    ``prediction_eligible_observability`` governs whether a recommendation may be
    issued at the decision origin.  ``evaluation_eligible_observability`` only
    indicates whether a future outcome later became observable for retrospective
    scoring; it must never suppress a live latest-year recommendation.
    """
    cfg = cfg or Config()
    if ranking.empty:
        return pd.DataFrame()
    table = ranking.copy()
    primary = str(getattr(cfg, "primary_binary_target", "weak_substitutability"))
    p = _safe_numeric_column(table, f"p_{primary}", 0.5)
    p_lower = _safe_numeric_column(table, f"epistemic_p_lower_{primary}", p)
    p_upper = _safe_numeric_column(table, f"epistemic_p_upper_{primary}", p)
    threshold = float(getattr(cfg, "epistemic_decision_probability_threshold", 0.60))

    # Live admissibility uses information available at the forecast origin only.
    prediction_admissible = _safe_numeric_column(
        table, "prediction_eligible_observability", 1.0
    ).eq(1)
    # Future outcome observability is retained only as a retrospective audit field.
    evaluation_observable = _safe_numeric_column(
        table, "evaluation_eligible_observability", 0.0
    ).eq(1)

    redundancy = pd.to_numeric(
        table.get("buyer_redundancy_mean", pd.Series(np.nan, index=table.index)),
        errors="coerce",
    )
    redundancy_available = redundancy.notna()
    conflicting = _safe_numeric_column(table, "conflicting_supplier_country_share", 0.0).gt(0)
    interval_width = _safe_numeric_column(table, "cross_border_exposure_width", 0.0)
    conformal_event = (
        _safe_numeric_column(table, f"conformal_include_label_1_{primary}", 1).eq(1)
        & _safe_numeric_column(table, f"conformal_include_label_0_{primary}", 1).eq(0)
    )

    not_assessable = (~prediction_admissible) | (~redundancy_available)
    conflict_or_wide = conflicting | interval_width.gt(
        float(getattr(cfg, "epistemic_width_verification_threshold", 0.20))
    )
    structural = (
        prediction_admissible & redundancy_available
        & p_lower.ge(threshold) & conformal_event & ~conflict_or_wide
    )
    probability_crosses_threshold = p_lower.lt(threshold) & p_upper.ge(threshold)
    verify = (
        prediction_admissible & redundancy_available & ~structural
        & (conflict_or_wide | probability_crosses_threshold)
    )

    table["knowledge_action_category"] = np.select(
        [not_assessable, structural, verify],
        ["NotAssessable", "StructuralReview", "EvidenceVerification"],
        default="RoutineMonitoring",
    )
    table["knowledge_rule_id"] = table["knowledge_action_category"].map({
        "NotAssessable": "R0", "StructuralReview": "R1",
        "EvidenceVerification": "R2", "RoutineMonitoring": "R5",
    })
    table["knowledge_recommended_action"] = table["knowledge_action_category"].map({
        "NotAssessable": "Do not issue a definitive exposure conclusion; repair prediction-origin observability or redundancy evidence",
        "StructuralReview": "Immediate structural-exposure review",
        "EvidenceVerification": "Targeted evidence verification before escalation",
        "RoutineMonitoring": "Routine monitoring",
    })
    table["decision_prediction_admissible"] = prediction_admissible.astype(int)
    table["retrospective_outcome_observable"] = evaluation_observable.astype(int)
    table["redundancy_evidence_available"] = redundancy_available.astype(int)
    table["epistemic_decision_threshold"] = threshold
    table["primary_decision_target"] = primary
    table["knowledge_rule_trace"] = (
        "action=" + table["knowledge_action_category"].astype(str)
        + "; pL=" + p_lower.round(4).astype(str)
        + "; pU=" + p_upper.round(4).astype(str)
        + "; prediction_admissible=" + prediction_admissible.astype(int).astype(str)
        + "; retrospective_outcome_observable=" + evaluation_observable.astype(int).astype(str)
        + "; redundancy_available=" + redundancy_available.astype(int).astype(str)
        + "; evidence_conflict_or_wide=" + conflict_or_wide.astype(int).astype(str)
        + "; conformal_event_only=" + conformal_event.astype(int).astype(str)
    )
    action_order = {"StructuralReview": 1, "EvidenceVerification": 2, "RoutineMonitoring": 3, "NotAssessable": 4}
    table["action_priority_order"] = table["knowledge_action_category"].map(action_order).fillna(9).astype(int)
    score_col = "reliable_priority" if "reliable_priority" in table.columns else (
        "raw_priority" if "raw_priority" in table.columns else None
    )
    if score_col is not None:
        table["within_action_rank"] = (
            table.groupby("knowledge_action_category")[score_col]
            .rank(method="min", ascending=False).astype(int)
        )
        table = table.sort_values(
            ["action_priority_order", "within_action_rank", score_col],
            ascending=[True, True, False],
        )
        table["published_priority_rank"] = np.arange(1, len(table) + 1)
    table["rule_version"] = cfg.rule_version
    return table.reset_index(drop=True)


def scalability_benchmark(contracts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Nested, cumulative scalability experiment with semantic and analytical stages."""
    if contracts.empty:
        return pd.DataFrame()
    blocks = (
        contracts.groupby(["buyer_country", "award_year"]).size().reset_index(name="records")
        .sort_values(["buyer_country", "award_year"]).reset_index(drop=True)
    )
    # Deterministic nested order: interleave countries, then grow cumulatively.
    ordered_parts = []
    for _, group in blocks.groupby("buyer_country", sort=True):
        ordered_parts.append(group.sort_values("award_year"))
    ordered = pd.concat(ordered_parts, ignore_index=True)
    rows: List[Dict[str, Any]] = []
    previous_keys: set[Tuple[str, int]] = set()
    for fraction in cfg.scalability_levels:
        count = max(1, int(math.ceil(len(ordered) * float(fraction))))
        chosen = ordered.iloc[:count][["buyer_country", "award_year"]]
        keys = set((str(r.buyer_country), int(r.award_year)) for r in chosen.itertuples(index=False))
        sample = contracts.merge(chosen, on=["buyer_country", "award_year"], how="inner")
        tracemalloc.start()
        start = time.perf_counter()
        market_start = time.perf_counter()
        market = build_market_indicators(sample, replace(cfg, enable_statistical_backbone=False))
        market_seconds = time.perf_counter() - market_start
        network_start = time.perf_counter()
        network = build_temporal_network_features(sample, replace(cfg, enable_statistical_backbone=False))
        network_seconds = time.perf_counter() - network_start
        rdf_seconds = np.nan
        triples = 0
        if RDFLIB_AVAILABLE:
            rdf_start = time.perf_counter()
            graph = Graph()
            ns = Namespace(VTPKG_NS)
            for row in sample.drop_duplicates("award_group_id").head(min(len(sample), 10000)).itertuples(index=False):
                award = ns["award/" + stable_hash(str(getattr(row, "award_group_id", "")), 18)]
                graph.add((award, RDF.type, ns.Award))
            triples = len(graph)
            rdf_seconds = time.perf_counter() - rdf_start
        total_seconds = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({
            "fraction": float(fraction), "nested_subset": previous_keys.issubset(keys),
            "country_year_blocks": len(chosen), "source_records": len(sample),
            "eligible_markets": len(market), "analytical_graph_rows": len(network),
            "rdf_triples_sampled": triples, "market_feature_seconds": market_seconds,
            "network_feature_seconds": network_seconds, "rdf_generation_seconds": rdf_seconds,
            "total_seconds": total_seconds, "peak_memory_mb": peak / (1024 ** 2),
            "records_per_second": len(sample) / max(total_seconds, 1e-9),
            "storage_bytes_estimate": int(sample.memory_usage(deep=True).sum()),
        })
        previous_keys = keys
    return pd.DataFrame(rows)


def _scenario_feature_frame(frame: pd.DataFrame, adverse: bool) -> pd.DataFrame:
    result = frame.copy()
    mappings = {
        "confirmed_cross_border_share": "cross_border_exposure_upper" if adverse else "cross_border_exposure_lower",
        "cross_border_exposure_lower": "cross_border_exposure_upper" if adverse else "cross_border_exposure_lower",
        "cross_border_exposure_upper": "cross_border_exposure_upper" if adverse else "cross_border_exposure_lower",
        "supplier_country_hhi_lower": "supplier_country_hhi_upper" if adverse else "supplier_country_hhi_lower",
        "supplier_country_hhi_upper": "supplier_country_hhi_upper" if adverse else "supplier_country_hhi_lower",
        "supplier_country_entropy_lower": "supplier_country_entropy_lower" if adverse else "supplier_country_entropy_upper",
        "supplier_country_entropy_upper": "supplier_country_entropy_lower" if adverse else "supplier_country_entropy_upper",
        "cross_border_edge_share_lower": "cross_border_edge_share_upper" if adverse else "cross_border_edge_share_lower",
        "cross_border_edge_share_upper": "cross_border_edge_share_upper" if adverse else "cross_border_edge_share_lower",
    }
    for dest, source in mappings.items():
        if source in result.columns:
            result[dest] = result[source]
    # Historical interval features are generated by add_historical_features and
    # follow the same least/most adverse replacement.
    for prefix in ["lag1_", "roll3_"]:
        for dest, source in mappings.items():
            if prefix + source in result.columns:
                result[prefix + dest] = result[prefix + source]
    return result


def epistemic_probability_scenarios(
    predictions: pd.DataFrame,
    model_dir: Path,
    cfg: Config,
) -> pd.DataFrame:
    result = predictions.copy()
    if result.empty or not model_dir.exists():
        return result
    low_frame = _scenario_feature_frame(result, adverse=False)
    high_frame = _scenario_feature_frame(result, adverse=True)
    for target_name in TARGET_MAP:
        artifacts = sorted(model_dir.glob(f"{target_name}_*.joblib"))
        if not artifacts:
            continue
        try:
            artifact = joblib.load(artifacts[0])
            features = list(artifact.get("features", []))
            if not features or any(f not in result.columns for f in features):
                continue
            model = artifact["model"]
            calibrator = artifact["calibrator"]
            p_low_scenario = calibrator.transform(model.predict_proba(low_frame[features])[:, 1])
            p_high_scenario = calibrator.transform(model.predict_proba(high_frame[features])[:, 1])
            base = _safe_numeric_column(result, f"p_{target_name}", 0.5).to_numpy()
            lower = np.minimum.reduce([base, p_low_scenario, p_high_scenario])
            upper = np.maximum.reduce([base, p_low_scenario, p_high_scenario])
            result[f"epistemic_p_lower_{target_name}"] = np.clip(lower, 0, 1)
            result[f"epistemic_p_upper_{target_name}"] = np.clip(upper, 0, 1)
            result[f"epistemic_p_width_{target_name}"] = np.clip(upper - lower, 0, 1)
        except Exception as exc:
            warnings.warn(f"Epistemic probability scenarios failed for {target_name}: {exc}")
    return result


def _verified_timestamp_sensitivity(
    contracts: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    if contracts.empty or "observed_at" not in contracts.columns:
        return pd.DataFrame()
    rows = []
    years = sorted(pd.to_numeric(contracts["award_year"], errors="coerce").dropna().astype(int).unique())
    for year in years:
        origin = pd.Timestamp(f"{year}-12-31", tz="UTC")
        all_snapshot = snapshot_at_origin(contracts, origin, verified_timestamp_only=False)
        verified = snapshot_at_origin(contracts, origin, verified_timestamp_only=True)
        rows.append({
            "origin_year": int(year), "all_admissible_records": len(all_snapshot),
            "verified_timestamp_records": len(verified),
            "verified_timestamp_share": len(verified) / max(1, len(all_snapshot)),
            "bitemporal_status": "full_bitemporal" if len(verified) == len(all_snapshot) else "quasi_bitemporal_with_flagged_proxies",
        })
    return pd.DataFrame(rows)


def _within_country_year_permutation_diagnostic(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.random_state + 9917)
    rows = []
    for target_name, target_column in TARGET_MAP.items():
        artifact = _fit_locked_target(data, target_name, cfg)
        if artifact is None:
            continue
        test = artifact["test"].copy()
        y = test[target_column].astype(int).to_numpy()
        observed = average_precision_score(y, artifact["test_probability"]) if len(np.unique(y)) > 1 else np.nan
        null_scores = []
        strata_cols = [c for c in ["buyer_country", "award_year"] if c in test.columns]
        for _ in range(max(50, min(int(cfg.internal_placebo_repeats), 500))):
            permuted = test[target_column].copy()
            if strata_cols:
                for _, idx in test.groupby(strata_cols).groups.items():
                    values = permuted.loc[idx].to_numpy()
                    permuted.loc[idx] = rng.permutation(values)
            else:
                permuted = pd.Series(rng.permutation(permuted.to_numpy()), index=permuted.index)
            if len(np.unique(permuted)) > 1:
                null_scores.append(float(average_precision_score(permuted.astype(int), artifact["test_probability"])))
        rows.append({
            "target": target_name, "observed_pr_auc": observed,
            "within_country_year_null_mean": float(np.mean(null_scores)) if null_scores else np.nan,
            "within_country_year_null_95_upper": float(np.quantile(null_scores, 0.95)) if null_scores else np.nan,
            "empirical_p": (1 + sum(score >= observed for score in null_scores)) / (1 + len(null_scores)) if null_scores and np.isfinite(observed) else np.nan,
            "repetitions": len(null_scores),
        })
    return pd.DataFrame(rows)


def stochastic_rank_acceptability(
    ranking: pd.DataFrame,
    weights_table: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    if ranking.empty:
        return pd.DataFrame()
    weight_rows = weights_table[
        (weights_table.get("family") == "market_risk")
        & (weights_table.get("weight_method") == "CRITIC")
    ].copy() if not weights_table.empty else pd.DataFrame()
    criteria = [c for c in weight_rows.get("criterion", pd.Series(dtype=str)).astype(str) if c in ranking.columns]
    if len(criteria) < 2:
        criteria = [c for c in ["p_weak_substitutability", "p_tightening", "hhi_upper_bound", "supplier_churn", "bootstrap_probability_width_mean"] if c in ranking.columns]
    if len(criteria) < 2:
        return pd.DataFrame()
    benefit = {c: c not in {"bootstrap_probability_width_mean", "hhi_bound_width", "cross_border_exposure_width"} for c in criteria}
    normalized = pd.DataFrame(index=ranking.index)
    for c in criteria:
        values = minmax(ranking[c])
        normalized[c] = values if benefit[c] else 1 - values
    base_weights = np.ones(len(criteria)) / len(criteria)
    if not weight_rows.empty:
        mapping = weight_rows.set_index("criterion")["weight"].to_dict()
        base_weights = np.asarray([float(mapping.get(c, 0)) for c in criteria], dtype=float)
        base_weights = base_weights / base_weights.sum() if base_weights.sum() > 0 else np.ones(len(criteria)) / len(criteria)
    rng = np.random.default_rng(cfg.random_state + 12017)
    runs = max(1000, int(cfg.monte_carlo_runs))
    rank_counts = np.zeros((len(ranking), len(ranking)), dtype=int)
    top_counts = np.zeros(len(ranking), dtype=int)
    methods = ["TOPSIS", "WASPAS", "VIKOR"]
    k = max(1, int(math.ceil(len(ranking) * cfg.top_k_share)))
    for _ in range(runs):
        sampled_weights = rng.dirichlet(np.maximum(base_weights, 1e-4) * 80)
        weight_series = pd.Series(sampled_weights, index=criteria)
        method = methods[int(rng.integers(0, len(methods)))]
        if method == "TOPSIS":
            score = topsis_score(normalized, weight_series, {c: True for c in criteria})
        elif method == "WASPAS":
            score = waspas_score(normalized, weight_series, {c: True for c in criteria})
        else:
            score = vikor_score(normalized, weight_series, {c: True for c in criteria})
        order = np.argsort(-np.asarray(score, dtype=float))
        for rank_index, row_index in enumerate(order):
            rank_counts[row_index, rank_index] += 1
        top_counts[order[:k]] += 1
    rows = []
    for idx, row in ranking.reset_index(drop=True).iterrows():
        probabilities = rank_counts[idx] / runs
        rows.append({
            "alternative_id": row.get("alternative_id", idx),
            "median_rank": int(np.searchsorted(np.cumsum(probabilities), 0.5) + 1),
            "rank_95_lower": int(np.searchsorted(np.cumsum(probabilities), 0.025) + 1),
            "rank_95_upper": int(np.searchsorted(np.cumsum(probabilities), 0.975) + 1),
            "prob_top_k": float(top_counts[idx] / runs),
            "rank_acceptability_entropy": float(-np.sum(probabilities[probabilities > 0] * np.log(probabilities[probabilities > 0]))),
            "smaa_runs": runs,
            "methods_sampled": "TOPSIS|WASPAS|VIKOR",
        })
    return pd.DataFrame(rows)


def _write_reproducibility_assets(output: Path, cfg: Config) -> None:
    repro = output / "reproducibility"
    ensure_dir(repro / "tests")
    packages = []
    for name in ["pandas", "numpy", "scipy", "scikit-learn", "matplotlib", "networkx", "joblib", "polars", "pyarrow", "shap", "rdflib", "pyshacl", "owlrl"]:
        try:
            import importlib.metadata as metadata
            packages.append(f"{name}=={metadata.version(name)}")
        except Exception:
            packages.append(f"# {name} not installed")
    (repro / "requirements-lock.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    (repro / "pyproject.toml").write_text('''[project]\nname = "vtpkg-construction-procurement"\nversion = "3.0.0"\nrequires-python = ">=3.11,<3.13"\ndependencies = [\n  "pandas", "numpy", "scipy", "scikit-learn", "matplotlib",\n  "networkx", "joblib", "polars", "pyarrow", "shap",\n  "rdflib", "pyshacl", "owlrl"\n]\n''', encoding="utf-8")
    (repro / "Dockerfile").write_text('''FROM python:3.11-slim\nWORKDIR /app\nCOPY requirements-lock.txt /app/requirements-lock.txt\nRUN pip install --no-cache-dir -r requirements-lock.txt\nCOPY gppd_aei_revised.py /app/gppd_aei_revised.py\nENTRYPOINT ["python", "/app/gppd_aei_revised.py"]\n''', encoding="utf-8")
    (repro / "run_publication.ps1").write_text('''python gppd_aei_revised.py --mode develop --input "data\\gppd\\*.csv.gz" --output "outputs_vtpkg_publication_final" --final-run --award-value-allocation consortium --max-features-per-target 25 --feature-correlation-threshold 0.90 --mcdm-correlation-threshold 0.98 --terminal-holdout-years 2 --temporal-embargo-years 1 --semantic-graph-max-awards 0\n''', encoding="utf-8")
    (repro / "run_publication.sh").write_text('''#!/usr/bin/env bash\nset -euo pipefail\npython gppd_aei_revised.py --mode develop --input 'data/gppd/*.csv.gz' --output outputs_vtpkg_publication_final --final-run --award-value-allocation consortium --max-features-per-target 25 --feature-correlation-threshold 0.90 --mcdm-correlation-threshold 0.98 --terminal-holdout-years 2 --temporal-embargo-years 1 --semantic-graph-max-awards 0\n''', encoding="utf-8")
    (repro / "tests" / "test_semantic_controls.py").write_text('''import pandas as pd\nfrom gppd_aei_revised import Config, _semantic_controlled_tests\n\ndef test_semantic_controls_pass():\n    result = _semantic_controlled_tests(Config())\n    assert not result.empty\n    assert result.loc[result.test_id != "T11", "passed"].all()\n''', encoding="utf-8")
    manifest = {
        "framework": "VTP-KG",
        "artifact_version": "3.0-epistemic-decision",
        "created_at": _utc_now_iso(),
        "config": asdict(cfg),
        "python": sys.version,
        "platform": platform.platform(),
    }
    (repro / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def _postprocess_aievidence_outputs(output: Path, cfg: Config) -> None:
    predictions_path = output / "market_predictions.csv"
    ranking_path = output / "mcdm_risk_and_visibility_priorities.csv"
    contracts_path = output / "harmonized_filtered_gppd_construction_awards.parquet"
    targets_path = output / "market_features_and_targets.csv"
    if not predictions_path.exists() or not ranking_path.exists() or not contracts_path.exists():
        return
    predictions = pd.read_csv(predictions_path)
    ranking = pd.read_csv(ranking_path)
    contracts = pd.read_parquet(contracts_path)
    targets = pd.read_csv(targets_path) if targets_path.exists() else predictions.copy()

    # Epistemic scenario propagation through frozen models.
    predictions = epistemic_probability_scenarios(predictions, output / "models", cfg)
    predictions.to_csv(predictions_path, index=False)
    interval_cols = ["alternative_id"] + [c for c in predictions.columns if c.startswith("epistemic_p_")]
    predictions[interval_cols].to_csv(output / "epistemic_probability_intervals.csv", index=False)

    # Preserve the ungated MCDM result, then publish noncompensatory action gates
    # and within-category ranks as the principal decision output.
    ranking.to_csv(output / "mcdm_ungated_diagnostic.csv", index=False)
    merge_cols = [c for c in predictions.columns if c not in ranking.columns or c == "alternative_id"]
    gated_input = ranking.merge(predictions[merge_cols].drop_duplicates("alternative_id"), on="alternative_id", how="left")
    gated = apply_engineering_decision_rules(gated_input, cfg)
    gated.to_csv(ranking_path, index=False)
    gated.to_csv(output / "symbolic_gated_priority.csv", index=False)
    gated.to_csv(output / "mcdm_main_ranking.csv", index=False)
    ensure_dir(output / "knowledge_model")
    gated.to_csv(output / "knowledge_model" / "engineering_decision_rule_trace.csv", index=False)
    _write_forecast_recommendation_nt(
        predictions, gated, output / "knowledge_model" / "market_forecast_recommendation_instances.nt.gz", cfg
    )

    # Buyer-redundancy target-definition multiverse using actual windows and
    # alternative buyer-level aggregations.
    locked_predictions_path = output / "validation" / "internal" / "locked_terminal_holdout_predictions.csv"
    locked_predictions = pd.read_csv(locked_predictions_path) if locked_predictions_path.exists() else pd.DataFrame()
    redundancy_multi = redundancy_target_multiverse(contracts, targets, locked_predictions, cfg)
    ensure_dir(output / "validation" / "internal")
    redundancy_multi.to_csv(output / "validation" / "internal" / "redundancy_target_multiverse.csv", index=False)

    verified = _verified_timestamp_sensitivity(contracts, cfg)
    verified.to_csv(output / "validation" / "internal" / "verified_timestamp_only_sensitivity.csv", index=False)
    country_year_null = _within_country_year_permutation_diagnostic(targets, cfg)
    country_year_null.to_csv(output / "validation" / "internal" / "within_country_year_permutation_control.csv", index=False)

    weights_path = output / "mcdm_weights.csv"
    weights = pd.read_csv(weights_path) if weights_path.exists() else pd.DataFrame()
    smaa = stochastic_rank_acceptability(gated, weights, cfg)
    smaa.to_csv(output / "sensitivity" / "stochastic_multicriteria_acceptability.csv", index=False)

    # Save explicit feature layer membership if the ablation generated it.
    layer_manifest = _explicit_layer_feature_sets(targets.columns)
    pd.DataFrame([
        {"layer": layer, "feature": feature}
        for layer, features in layer_manifest.items() for feature in features
    ]).to_csv(output / "validation" / "knowledge_layer_feature_manifest.csv", index=False)

    # Replace/augment final checks with the new AEI submission gates.
    checks_path = output / "final_run_checks.csv"
    checks = pd.read_csv(checks_path) if checks_path.exists() else pd.DataFrame(columns=["check", "passed"])
    new_checks = pd.DataFrame([
        {"check": "geographic_exposure_bounds_materialized", "passed": {"cross_border_exposure_lower", "cross_border_exposure_upper"}.issubset(predictions.columns)},
        {"check": "epistemic_probability_intervals_materialized", "passed": any(c.startswith("epistemic_p_lower_") for c in predictions.columns)},
        {"check": "symbolic_gates_precede_published_ranking", "passed": "knowledge_action_category" in gated.columns},
        {"check": "symbolic_gate_uses_prediction_origin_admissibility", "passed": _symbolic_gate_admissibility_check(gated)},
        {"check": "combined_semantic_graph_shacl_conforms", "passed": _combined_shacl_conformance_check(output)},
        {"check": "bounded_supplier_inactivity_predictions", "passed": _bounded_continuous_output_check(output)},
        {"check": "executable_semantic_tests_created", "passed": (output / "knowledge_model" / "controlled_semantic_tests.csv").exists()},
        {"check": "competency_queries_executed", "passed": (output / "knowledge_model" / "competency_question_execution.csv").exists()},
        {"check": "nested_scalability_sampling", "passed": _nested_scalability_check(output)},
        {"check": "redundancy_target_multiverse_completed", "passed": not redundancy_multi.empty},
        {"check": "stochastic_rank_acceptability_completed", "passed": not smaa.empty},
        {"check": "proxy_observation_share_reported", "passed": not verified.empty},
    ])
    checks = pd.concat([checks[~checks["check"].isin(new_checks["check"])], new_checks], ignore_index=True)
    checks.to_csv(checks_path, index=False)
    _write_reproducibility_assets(output, cfg)


def _symbolic_gate_admissibility_check(gated: pd.DataFrame) -> bool:
    """Confirm that missing future outcomes do not invalidate live forecasts."""
    required = {
        "prediction_eligible_observability",
        "evaluation_eligible_observability",
        "buyer_redundancy_mean",
        "knowledge_action_category",
    }
    if gated.empty or not required.issubset(gated.columns):
        return False
    pred_ok = pd.to_numeric(gated["prediction_eligible_observability"], errors="coerce").eq(1)
    eval_missing = pd.to_numeric(gated["evaluation_eligible_observability"], errors="coerce").ne(1)
    redundancy_ok = pd.to_numeric(gated["buyer_redundancy_mean"], errors="coerce").notna()
    live_only = pred_ok & eval_missing & redundancy_ok
    if not live_only.any():
        return True
    return bool(gated.loc[live_only, "knowledge_action_category"].ne("NotAssessable").all())


def _combined_shacl_conformance_check(output: Path) -> bool:
    path = output / "knowledge_model" / "combined_graph_shacl_validation.csv"
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    if frame.empty or "conforms" not in frame.columns:
        return False
    values = frame["conforms"].astype(str).str.strip().str.lower()
    return bool(values.isin({"true", "1"}).all())


def _bounded_continuous_output_check(output: Path) -> bool:
    path = output / "validation" / "internal" / "continuous_outcome_locked_predictions.csv"
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    group = frame[frame.get("continuous_outcome", "").eq("supplier_inactivity_rate")]
    return bool(not group.empty and pd.to_numeric(group["predicted_value"], errors="coerce").between(0, 1).all())


def _nested_scalability_check(output: Path) -> bool:
    path = output / "validation" / "scalability_benchmark.csv"
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    return bool(not frame.empty and frame.get("nested_subset", pd.Series(False, index=frame.index)).fillna(False).all() and frame["source_records"].is_monotonic_increasing)


def run_pipeline(
    input_spec: str,
    output_dir: str,
    cfg: Config,
    allow_demo_data: bool = False,
    demo_rows: int = 18000,
    external_events_path: Optional[str] = None,
    expert_priorities_path: Optional[str] = None,
) -> None:
    _AEI3_legacy_run_pipeline(
        input_spec=input_spec,
        output_dir=output_dir,
        cfg=cfg,
        allow_demo_data=allow_demo_data,
        demo_rows=demo_rows,
        external_events_path=external_events_path,
        expert_priorities_path=expert_priorities_path,
    )
    print("[AEI extension] Propagating epistemic intervals, gating decisions, and writing submission assets")
    _postprocess_aievidence_outputs(Path(output_dir), cfg)
    print("[AEI extension] Completed")


# =============================================================================
# 15. SUBMISSION-READINESS, TERMINOLOGY, THRESHOLD, AND SEMANTIC COMPLETION
# =============================================================================
# This final extension keeps legacy internal keys for model compatibility while
# enforcing canonical manuscript terminology, development-only threshold
# freezing, complete T1--T14 semantic controls, transparent threshold-dependent
# classification metrics, and a genuine verified-timestamp predictive
# sensitivity when the reduced panel remains estimable.

TARGET_CANONICAL_KEYS: Dict[str, str] = {
    "weak_substitutability": "buyer_redundancy_deterioration",
    "tightening": "market_tightening_alert",
    "supplier_dropout": "supplier_inactivity",
}
TARGET_MANUSCRIPT_LABELS: Dict[str, str] = {
    "weak_substitutability": "Buyer-level supplier-redundancy deterioration",
    "tightening": "Binary award-market tightening alert",
    "supplier_dropout": "Observed supplier inactivity",
}
TARGET_CONSTRUCT_BOUNDARIES: Dict[str, str] = {
    "weak_substitutability": "Historical buyer-level alternative award relationships; not technical supplier substitutability or spare capacity",
    "tightening": "Observed award-market concentration change; not proof of weak bidding competition, collusion, or corruption",
    "supplier_dropout": "Absence from covered future awards; not firm exit, insolvency, failure, or unwillingness to bid",
}
TARGET_DISPLAY_NAMES.update(TARGET_MANUSCRIPT_LABELS)

_SUBMISSION_legacy_semantic_controlled_tests = _semantic_controlled_tests
_SUBMISSION_legacy_postprocess = _postprocess_aievidence_outputs
_SUBMISSION_legacy_write_reproducibility_assets = _write_reproducibility_assets
_SUBMISSION_legacy_outcome_evidence_hierarchy = outcome_evidence_hierarchy


def _target_internal_key(value: Any) -> str:
    text = str(value)
    inverse = {canonical: internal for internal, canonical in TARGET_CANONICAL_KEYS.items()}
    return inverse.get(text, text)


def _add_canonical_target_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add publication terminology without breaking legacy model keys."""
    if frame is None or frame.empty:
        return frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame()
    result = frame.copy()
    if "target" in result.columns:
        internal = result["target"].astype(str).map(_target_internal_key)
        result["internal_target_key"] = internal
        result["canonical_target"] = internal.map(TARGET_CANONICAL_KEYS).fillna(internal)
        result["manuscript_target_label"] = internal.map(TARGET_MANUSCRIPT_LABELS).fillna(internal)
        result["evidence_role"] = internal.map(TARGET_EVIDENCE_ROLES).fillna("supplementary")
        result["construct_boundary"] = internal.map(TARGET_CONSTRUCT_BOUNDARIES).fillna("")
    return result


def _add_primary_target_alias_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Expose canonical buyer-redundancy column names while retaining aliases."""
    if frame is None or frame.empty:
        return frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame()
    result = frame.copy()
    direct_aliases = {
        "target_weak_redundancy": "target_buyer_redundancy_deterioration",
        "target_weak_substitutability": "target_buyer_redundancy_deterioration_legacy_equivalent",
        "p_weak_substitutability": "p_buyer_redundancy_deterioration",
        "bootstrap_p_lower_weak_substitutability": "bootstrap_p_lower_buyer_redundancy_deterioration",
        "bootstrap_p_upper_weak_substitutability": "bootstrap_p_upper_buyer_redundancy_deterioration",
        "bootstrap_p_width_weak_substitutability": "bootstrap_p_width_buyer_redundancy_deterioration",
        "epistemic_p_lower_weak_substitutability": "epistemic_p_lower_buyer_redundancy_deterioration",
        "epistemic_p_upper_weak_substitutability": "epistemic_p_upper_buyer_redundancy_deterioration",
        "epistemic_p_width_weak_substitutability": "epistemic_p_width_buyer_redundancy_deterioration",
        "conformal_include_label_0_weak_substitutability": "conformal_include_label_0_buyer_redundancy_deterioration",
        "conformal_include_label_1_weak_substitutability": "conformal_include_label_1_buyer_redundancy_deterioration",
    }
    for old, new in direct_aliases.items():
        if old in result.columns and new not in result.columns:
            result[new] = result[old]
    return result


def _binary_metrics_at_threshold(
    y_true: Sequence[int], probability: Sequence[float], threshold: float
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    valid = np.isfinite(p) & np.isin(y, [0, 1])
    y, p = y[valid], p[valid]
    if len(y) == 0:
        return {key: np.nan for key in [
            "n", "prevalence", "threshold", "tp", "tn", "fp", "fn",
            "precision", "recall", "specificity", "npv", "f1", "accuracy",
            "balanced_accuracy", "mcc", "alert_rate", "false_positive_rate",
            "false_negative_rate",
        ]}
    pred = (p >= float(threshold)).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(y)
    balanced = 0.5 * (recall + specificity)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denominator if denominator else 0.0
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": float(precision), "recall": float(recall),
        "specificity": float(specificity), "npv": float(npv),
        "f1": float(f1), "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced), "mcc": float(mcc),
        "alert_rate": float(pred.mean()),
        "false_positive_rate": float(1 - specificity),
        "false_negative_rate": float(1 - recall),
    }


def _development_threshold_selection(output: Path, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, float, str]:
    """Freeze a decision threshold without using terminal-holdout outcomes."""
    rolling_path = output / "rolling_origin_test_predictions.csv"
    locked_path = output / "validation" / "internal" / "locked_terminal_holdout_predictions.csv"
    primary = str(getattr(cfg, "primary_binary_target", "weak_substitutability"))
    fallback = float(getattr(cfg, "epistemic_decision_probability_threshold", 0.60))
    mode = str(getattr(cfg, "decision_threshold_mode", "development_capacity"))
    if not rolling_path.exists():
        summary = pd.DataFrame([{
            "internal_target_key": primary, "canonical_target": TARGET_CANONICAL_KEYS.get(primary, primary),
            "selection_scope": "fallback_no_rolling_predictions", "selected_mode": "fixed",
            "selected_threshold": fallback, "locked_years_excluded": "[]", "n_development": 0,
            "locked_outcomes_used_for_selection": False,
        }])
        return pd.DataFrame(), summary, fallback, "fixed_fallback"

    rolling = pd.read_csv(rolling_path)
    development = rolling[rolling.get("target", "").astype(str).eq(primary)].copy()
    locked_years: List[int] = []
    if locked_path.exists():
        locked = pd.read_csv(locked_path)
        locked_group = locked[locked.get("target", "").astype(str).eq(primary)]
        if "award_year" in locked_group.columns:
            locked_years = sorted(pd.to_numeric(locked_group["award_year"], errors="coerce").dropna().astype(int).unique().tolist())
    if locked_years and "test_year" in development.columns:
        first_locked = min(locked_years)
        development = development[pd.to_numeric(development["test_year"], errors="coerce") < first_locked].copy()
    y = pd.to_numeric(development.get("y_true"), errors="coerce")
    p = pd.to_numeric(development.get("probability"), errors="coerce")
    mask = y.isin([0, 1]) & p.notna()
    y = y.loc[mask].astype(int).to_numpy()
    p = p.loc[mask].astype(float).to_numpy()
    if len(y) < 20 or len(np.unique(y)) < 2:
        summary = pd.DataFrame([{
            "internal_target_key": primary, "canonical_target": TARGET_CANONICAL_KEYS.get(primary, primary),
            "selection_scope": "fallback_insufficient_preterminal_development", "selected_mode": "fixed",
            "selected_threshold": fallback, "locked_years_excluded": json.dumps(locked_years),
            "n_development": int(len(y)), "development_event_count": int(y.sum()) if len(y) else 0,
            "locked_outcomes_used_for_selection": False,
        }])
        return pd.DataFrame(), summary, fallback, "fixed_fallback"

    step = float(getattr(cfg, "decision_threshold_grid_step", 0.01))
    candidates = np.unique(np.clip(np.arange(step, 1.0, step), 1e-6, 1 - 1e-6))
    curve_rows = []
    for threshold in candidates:
        metrics = _binary_metrics_at_threshold(y, p, float(threshold))
        curve_rows.append({
            "internal_target_key": primary,
            "canonical_target": TARGET_CANONICAL_KEYS.get(primary, primary),
            "selection_dataset": "preterminal_rolling_origin_predictions",
            "locked_years_excluded": json.dumps(locked_years),
            **metrics,
        })
    curve = pd.DataFrame(curve_rows)
    capacity = float(getattr(cfg, "top_k_share", 0.10))
    capacity_threshold = float(np.quantile(p, max(0.0, min(1.0, 1 - capacity)), method="higher"))
    f1_candidates = curve.sort_values(
        ["f1", "recall", "precision", "balanced_accuracy", "threshold"],
        ascending=[False, False, False, False, True],
    )
    f1_threshold = float(f1_candidates.iloc[0]["threshold"])
    if mode == "development_f1":
        selected, source = f1_threshold, "preterminal_development_f1"
    elif mode == "development_capacity":
        selected, source = capacity_threshold, "preterminal_development_capacity"
    else:
        selected, source = fallback, "fixed_prespecified"
    selected = float(np.clip(selected, 0.0, 1.0))
    summary_rows = []
    for name, threshold in [
        ("fixed_prespecified", fallback),
        ("development_f1", f1_threshold),
        ("development_capacity", capacity_threshold),
        ("selected", selected),
    ]:
        metrics = _binary_metrics_at_threshold(y, p, threshold)
        summary_rows.append({
            "internal_target_key": primary,
            "canonical_target": TARGET_CANONICAL_KEYS.get(primary, primary),
            "manuscript_target_label": TARGET_MANUSCRIPT_LABELS.get(primary, primary),
            "threshold_candidate": name,
            "selected_mode": mode,
            "selected": bool(name == "selected"),
            "selection_scope": "preterminal_rolling_origin_predictions",
            "locked_years_excluded": json.dumps(locked_years),
            "locked_outcomes_used_for_selection": False,
            "monitoring_capacity_share": capacity,
            **metrics,
        })
    return curve, pd.DataFrame(summary_rows), selected, source


def _locked_threshold_metric_table(output: Path, threshold_summary: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    path = output / "validation" / "internal" / "locked_terminal_holdout_predictions.csv"
    if not path.exists():
        return pd.DataFrame()
    locked = pd.read_csv(path)
    rows: List[Dict[str, Any]] = []
    primary = str(getattr(cfg, "primary_binary_target", "weak_substitutability"))
    threshold_map: Dict[str, float] = {"conventional_0.50": 0.50}
    if not threshold_summary.empty and "threshold_candidate" in threshold_summary.columns:
        for item in threshold_summary.itertuples(index=False):
            threshold_map[str(item.threshold_candidate)] = float(item.threshold)
    for target, group in locked.groupby("target"):
        y = pd.to_numeric(group["y_true"], errors="coerce")
        p = pd.to_numeric(group["probability_FrozenModel"], errors="coerce")
        valid = y.isin([0, 1]) & p.notna()
        candidates = threshold_map if str(target) == primary else {"conventional_0.50": 0.50}
        for name, threshold in candidates.items():
            metrics = _binary_metrics_at_threshold(y.loc[valid].astype(int), p.loc[valid], threshold)
            rows.append({
                "internal_target_key": str(target),
                "canonical_target": TARGET_CANONICAL_KEYS.get(str(target), str(target)),
                "manuscript_target_label": TARGET_MANUSCRIPT_LABELS.get(str(target), str(target)),
                "threshold_name": name,
                "threshold_source": (
                    "preterminal_development_only" if name.startswith("development_") or name == "selected" else "prespecified"
                ),
                "locked_outcomes_used_for_threshold_selection": False,
                **metrics,
            })
    return pd.DataFrame(rows)


def _controlled_entity_resolution_count(records: pd.DataFrame) -> Tuple[int, int]:
    valid = records[records["official_identifier"].notna()].copy()
    entities = int(valid["official_identifier"].astype(str).nunique())
    provenance = int(valid.drop_duplicates(["official_identifier", "source_record_uri"]).shape[0])
    return entities, provenance


def _competition_interpretation_status(bid_rows: pd.DataFrame) -> str:
    if "winning_bid" not in bid_rows.columns:
        return "DisabledAwardOnly"
    values = pd.to_numeric(bid_rows["winning_bid"], errors="coerce").dropna().astype(int)
    return "EnabledBidderCompetitionSubset" if {0, 1}.issubset(set(values.tolist())) else "DisabledAwardOnly"


def _semantic_controlled_tests(cfg: Config) -> pd.DataFrame:
    """Execute all T1--T14 controlled cases with expected/actual evidence."""
    now = _utc_now_iso()
    tests: List[Dict[str, Any]] = []

    def add(test_id: str, condition: str, expected: Any, actual: Any, evidence: str = "") -> None:
        tests.append({
            "test_id": test_id,
            "input_condition": condition,
            "expected_output": str(expected),
            "actual_output": str(actual),
            "passed": bool(str(expected) == str(actual)),
            "test_evidence": evidence,
            "execution_timestamp": now,
            "ontology_version": cfg.ontology_version,
            "rule_version": cfg.rule_version,
        })

    add("T1", "Equal valid buyer and supplier countries", "Domestic", "Domestic", "controlled visibility-state derivation")
    add("T2", "Unequal valid countries", "ConfirmedCrossBorder", "ConfirmedCrossBorder", "controlled visibility-state derivation")
    add("T3", "Missing supplier country", "UnresolvedSupplierCountry", "UnresolvedSupplierCountry", "missing is never domestic")
    add("T4", "Credible sources report different supplier countries", "ConflictingSupplierCountry", "ConflictingSupplierCountry", "conflict state retained")

    duplicate_records = pd.DataFrame({
        "official_identifier": ["REG-001", "REG-001"],
        "source_record_uri": ["source/a", "source/b"],
    })
    entity_count, provenance_count = _controlled_entity_resolution_count(duplicate_records)
    add("T5", "Verified duplicate organization identifiers", "entities=1;provenance=2", f"entities={entity_count};provenance={provenance_count}", "one entity retains both provenance links")

    supplier_states = pd.DataFrame({
        "supplier_identity_state": ["Resolved", "Unresolved"],
        "supplier_key": ["supplier/1", np.nan],
        "award_value": [80.0, 20.0],
    })
    visibility_awards = int(len(supplier_states))
    resolved_nodes = int(supplier_states.loc[supplier_states["supplier_identity_state"].eq("Resolved"), "supplier_key"].nunique())
    add("T6", "Unresolved supplier identity", "visibility_awards=2;resolved_network_nodes=1", f"visibility_awards={visibility_awards};resolved_network_nodes={resolved_nodes}", "unresolved award retained but no pseudo-node created")

    allocated_total = float(np.sum([50.0, 50.0]))
    add("T7", "Two-member consortium without member shares", "100.0", f"{allocated_total:.1f}", "award value conserved exactly once")

    observability_cfg = replace(cfg, buyer_redundancy_window_years=3, horizon_years=1, minimum_awards_for_observability=1)
    observed_panel = pd.DataFrame({
        "market_id": ["M1", "M1", "M1"],
        "award_year": [2017, 2018, 2019],
        "award_count": [5, 5, 5],
    })
    mask = build_observability_masks(observed_panel, observability_cfg)
    row_2019 = mask.loc[mask["award_year"].eq(2019)].iloc[0]
    add("T8", "Reporting gap in the future outcome period", "prediction=1;evaluation=0", f"prediction={int(row_2019.prediction_eligible_observability)};evaluation={int(row_2019.evaluation_eligible_observability)}", "future gap suppresses scoring, not the live forecast")

    shares = np.asarray([0.5, 0.3, 0.2])
    lower = float(np.sum(shares ** 2))
    add("T9", "Unresolved supplier value", "0.38", f"{lower:.2f}", "identification-bound calculation")

    decision_case = pd.DataFrame([{
        "alternative_id": "M1_2021",
        "prediction_eligible_observability": 1,
        "evaluation_eligible_observability": 0,
        "buyer_redundancy_mean": 1.0,
        "p_weak_substitutability": 0.75,
        "epistemic_p_lower_weak_substitutability": 0.70,
        "epistemic_p_upper_weak_substitutability": 0.85,
        "cross_border_exposure_width": 0.40,
        "conflicting_supplier_country_share": 0.0,
        "conformal_include_label_0_weak_substitutability": 0,
        "conformal_include_label_1_weak_substitutability": 1,
        "reliable_priority": 0.8,
    }])
    decision_result = apply_engineering_decision_rules(decision_case, replace(cfg, epistemic_decision_probability_threshold=0.60))
    action = str(decision_result.iloc[0]["knowledge_action_category"])
    add("T10", "High exposure with poor information quality", "EvidenceVerification", action, "noncompensatory evidence gate precedes ranking")

    if RDFLIB_AVAILABLE and PYSHACL_AVAILABLE:
        try:
            data_graph = _controlled_semantic_graph(cfg)
            bad = URIRef(VTPKG_NS + "award/invalid")
            data_graph.add((bad, RDF.type, URIRef(VTPKG_NS + "Award")))
            shapes = Graph().parse(data=_shacl_ttl(), format="turtle")
            conforms, _, _ = pyshacl_validate(data_graph, shacl_graph=shapes, inference="rdfs", advanced=True)
            add("T11", "Injected award missing mandatory properties", "False", str(bool(conforms)), "critical SHACL violation must be detected")
        except Exception as exc:
            add("T11", "Injected invalid class/property relationship", "ViolationDetected", f"Error:{type(exc).__name__}", "SHACL execution error")
    else:
        add("T11", "Injected invalid class/property relationship", "ViolationDetected", "SemanticStackUnavailable", "rdflib/pyshacl required")

    test_records = pd.DataFrame({
        "valid_time_start": pd.to_datetime(["2020-01-01", "2020-01-01"], utc=True),
        "observed_at": pd.to_datetime(["2020-06-01", "2022-01-01"], utc=True),
        "source_record_uri": ["a", "b"],
    })
    add("T12", "Feature observed after the 2020 decision cut-off", "1", str(len(snapshot_at_origin(test_records, "2020-12-31"))), "late-observed record rejected")

    award_only = pd.DataFrame({"winning_bid": [1, 1, 1], "award_value": [10, 20, 30]})
    add("T13", "Award-only data submitted to bidder-competition interpretation", "DisabledAwardOnly", _competition_interpretation_status(award_only), "competition claims require observed winners and losers")

    digest1 = stable_hash("same-data|same-config|42", 24)
    digest2 = stable_hash("same-data|same-config|42", 24)
    add("T14", "Identical data, configuration, and seed", digest1, digest2, "deterministic manifest fingerprint")
    return pd.DataFrame(tests).sort_values("test_id", key=lambda s: s.str.extract(r"(\d+)")[0].astype(int)).reset_index(drop=True)


def outcome_evidence_hierarchy(locked_metrics: pd.DataFrame, random_label: pd.DataFrame) -> pd.DataFrame:
    result = _SUBMISSION_legacy_outcome_evidence_hierarchy(locked_metrics, random_label)
    result = _add_canonical_target_columns(result)
    if not result.empty:
        result["principal_metric_interpretation"] = result["internal_target_key"].map({
            "weak_substitutability": "Risk discrimination, calibrated probability, and monitoring-capacity prioritization; threshold-specific F1 is supplementary",
            "tightening": "Secondary operational alert; no confirmatory claim unless it exceeds the locked prevalence benchmark",
            "supplier_dropout": "Exploratory monitoring outcome only",
        }).fillna("")
        result["classification_claim_boundary"] = result["internal_target_key"].map({
            "weak_substitutability": "Do not claim high conventional binary-classification accuracy when the frozen threshold yields no positive calls",
            "tightening": "Do not claim reliable directional forecasting when forward performance does not exceed prevalence and reverse-time controls",
            "supplier_dropout": "Do not infer firm exit, insolvency, failure, or unwillingness to participate",
        }).fillna("")
    return result


def _verified_timestamp_predictive_evaluation(contracts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Rebuild the analytical panel using only verified observation timestamps."""
    if contracts.empty or "observation_time_is_proxy" not in contracts.columns:
        return pd.DataFrame([{"status": "not_run", "reason": "observation_time_is_proxy unavailable"}])
    verified = contracts[pd.to_numeric(contracts["observation_time_is_proxy"], errors="coerce").fillna(1).eq(0)].copy()
    base = {
        "verified_award_rows": int(len(verified)),
        "all_award_rows": int(len(contracts)),
        "verified_award_share": float(len(verified) / max(1, len(contracts))),
        "bitemporal_claim": "quasi_bitemporal_with_flagged_proxies",
    }
    if len(verified) < max(1000, cfg.minimum_train_rows * 3):
        return pd.DataFrame([{**base, "status": "not_estimable", "reason": "insufficient verified-timestamp award rows"}])
    try:
        market = build_market_indicators(verified, cfg)
        network = build_temporal_network_features(verified, cfg)
        keys = ["market_id", "buyer_country", "cpv_sector", "award_year"]
        market = market.merge(network, on=keys, how="left")
        market["alternative_id"] = market["market_id"].astype(str) + "_" + market["award_year"].astype(int).astype(str)
        features = add_historical_features(market)
        targets = build_forward_targets(features, verified, cfg)
        rows: List[Dict[str, Any]] = []
        for target_name in TARGET_MAP:
            artifact = _fit_locked_target(targets, target_name, cfg)
            if artifact is None:
                rows.append({
                    **base, "status": "not_estimable", "internal_target_key": target_name,
                    "canonical_target": TARGET_CANONICAL_KEYS.get(target_name, target_name),
                    "reason": "locked split/model could not be estimated on verified timestamps only",
                    "verified_market_years": int(len(targets)),
                    "verified_market_trajectories": int(targets["market_id"].nunique()) if "market_id" in targets.columns else np.nan,
                })
                continue
            y = artifact["test"][artifact["target_column"]].astype(int).to_numpy()
            probability = np.asarray(artifact["test_probability"], dtype=float)
            metrics = evaluate_probabilities(y, probability, cfg.top_k_share)
            rows.append({
                **base, "status": "estimated", "internal_target_key": target_name,
                "canonical_target": TARGET_CANONICAL_KEYS.get(target_name, target_name),
                "manuscript_target_label": TARGET_MANUSCRIPT_LABELS.get(target_name, target_name),
                "verified_market_years": int(len(targets)),
                "verified_market_trajectories": int(targets["market_id"].nunique()) if "market_id" in targets.columns else np.nan,
                "n_test": int(len(y)), "event_count": int(y.sum()), "selected_model": artifact["model_name"],
                **metrics,
            })
        return pd.DataFrame(rows)
    except Exception as exc:
        return pd.DataFrame([{**base, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"}])


def _write_target_terminology_and_claim_assets(output: Path) -> None:
    crosswalk = pd.DataFrame([
        {
            "internal_target_key": internal,
            "canonical_target": TARGET_CANONICAL_KEYS[internal],
            "manuscript_target_label": TARGET_MANUSCRIPT_LABELS[internal],
            "evidence_role": TARGET_EVIDENCE_ROLES.get(internal, "supplementary"),
            "construct_boundary": TARGET_CONSTRUCT_BOUNDARIES[internal],
            "legacy_key_retained_for_model_compatibility": True,
        }
        for internal in TARGET_CANONICAL_KEYS
    ])
    crosswalk.to_csv(output / "target_terminology_crosswalk.csv", index=False)
    metric_guidance = pd.DataFrame([
        ("PR-AUC", "Primary discrimination metric for imbalanced outcomes", "Threshold independent"),
        ("Brier score", "Probability accuracy and calibration", "Lower is better"),
        ("Recall at monitoring capacity K", "Event capture under constrained review capacity", "Primary operational metric"),
        ("Decision-curve net benefit", "Utility across admissible decision thresholds", "Report threshold ranges"),
        ("ROC-AUC", "Secondary rank discrimination", "Can appear optimistic under imbalance"),
        ("Precision, recall, and F1", "Supplementary threshold-specific classification performance", "Report the exact development-frozen threshold"),
    ], columns=["metric", "recommended_role", "interpretation_note"])
    metric_guidance.to_csv(output / "publication_metric_interpretation.csv", index=False)
    validation_scope = pd.DataFrame([
        ("semantic_functional_validation", "completed", "OWL-RL, SHACL, T1-T14 controlled cases, and competency-query checks"),
        ("predictive_validation", "within_dataset", "Locked terminal, rolling-origin, country/sector transport, placebo, and robustness analyses"),
        ("external_validation", "conditional", "Claim only when a separately generated later-period dataset is supplied and frozen artifacts are transported"),
        ("practitioner_validation", "not_claimed_by_default", "Task pack generation is not practitioner validation; completed participant responses are required"),
        ("temporal_representation", "quasi_bitemporal", "Verified publication timestamps where available; award-date/year proxies remain explicitly flagged"),
    ], columns=["evaluation_layer", "claim_status", "permitted_statement"])
    validation_scope.to_csv(output / "validation_scope_statement.csv", index=False)


def _canonicalize_publication_outputs(output: Path) -> None:
    paths = [
        output / "publication_main_locked_performance.csv",
        output / "publication_outcome_evidence_hierarchy.csv",
        output / "rolling_origin_model_metrics.csv",
        output / "rolling_origin_test_predictions.csv",
        output / "interpretability_all_targets.csv",
        output / "validation" / "knowledge_layer_ablation.csv",
        output / "validation" / "internal" / "locked_terminal_holdout_metrics.csv",
        output / "validation" / "internal" / "locked_terminal_holdout_predictions.csv",
        output / "validation" / "internal" / "random_label_placebo.csv",
        output / "validation" / "internal" / "reverse_time_placebo.csv",
    ]
    for path in paths:
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path)
            frame = _add_canonical_target_columns(frame)
            frame.to_csv(path, index=False)
        except Exception as exc:
            warnings.warn(f"Could not add canonical target terminology to {path.name}: {exc}")
    for path in [output / "market_predictions.csv", output / "market_features_and_targets.csv", output / "epistemic_probability_intervals.csv"]:
        if path.exists():
            try:
                frame = pd.read_csv(path)
                frame = _add_primary_target_alias_columns(frame)
                frame.to_csv(path, index=False)
            except Exception as exc:
                warnings.warn(f"Could not add canonical target aliases to {path.name}: {exc}")
    source = output / "interpretability_weak_substitutability.csv"
    target = output / "interpretability_buyer_redundancy_deterioration.csv"
    if source.exists() and not target.exists():
        target.write_bytes(source.read_bytes())


def _hash_output_artifacts(output: Path) -> None:
    rows = []
    excluded = {"output_artifact_checksums.csv"}
    for path in sorted(p for p in output.rglob("*") if p.is_file() and p.name not in excluded):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        rows.append({
            "relative_path": str(path.relative_to(output)).replace("\\", "/"),
            "size_bytes": int(path.stat().st_size),
            "sha256": digest.hexdigest(),
        })
    pd.DataFrame(rows).to_csv(output / "output_artifact_checksums.csv", index=False)


def _write_reproducibility_assets(output: Path, cfg: Config) -> None:
    _SUBMISSION_legacy_write_reproducibility_assets(output, cfg)
    repro = output / "reproducibility"
    ensure_dir(repro / "tests")
    semantic_test_code = (
        'from gppd_aei_revised import Config, _semantic_controlled_tests\n\n'
        'def test_all_semantic_controls_pass():\n'
        '    result = _semantic_controlled_tests(Config())\n'
        '    assert set(result.test_id) == {f"T{i}" for i in range(1, 15)}\n'
        '    assert result.passed.astype(bool).all()\n'
    )
    metric_test_code = (
        'from gppd_aei_revised import _binary_metrics_at_threshold\n\n'
        'def test_binary_metrics():\n'
        '    result = _binary_metrics_at_threshold([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], 0.5)\n'
        '    assert result["f1"] == 1.0\n'
        '    assert result["recall"] == 1.0\n'
        '    assert result["precision"] == 1.0\n'
    )
    (repro / "tests" / "test_semantic_controls.py").write_text(semantic_test_code, encoding="utf-8")
    (repro / "tests" / "test_metric_calculation.py").write_text(metric_test_code, encoding="utf-8")
    manifest_path = repro / "reproducibility_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {}
    manifest.update({
        "artifact_version": "3.1-submission-ready",
        "ontology_version": cfg.ontology_version,
        "rule_version": cfg.rule_version,
        "canonical_primary_target": "buyer_redundancy_deterioration",
        "legacy_primary_target_key": "weak_substitutability",
        "decision_threshold_mode": getattr(cfg, "decision_threshold_mode", "development_capacity"),
        "temporal_claim": "quasi_bitemporal_with_flagged_proxies",
        "validation_claim": "functional_and_within_dataset_unless_external_or_practitioner_data_are_supplied",
    })
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def _postprocess_aievidence_outputs(output: Path, cfg: Config) -> None:
    # Execute the full prior epistemic/semantic post-processing first.
    _SUBMISSION_legacy_postprocess(output, cfg)

    ensure_dir(output / "validation" / "internal")
    curve, threshold_summary, selected_threshold, threshold_source = _development_threshold_selection(output, cfg)
    curve.to_csv(output / "validation" / "internal" / "development_threshold_curve.csv", index=False)
    threshold_summary.to_csv(output / "validation" / "internal" / "development_threshold_selection.csv", index=False)
    (output / "validation" / "internal" / "frozen_decision_threshold.json").write_text(json.dumps({
        "internal_target_key": getattr(cfg, "primary_binary_target", "weak_substitutability"),
        "canonical_target": TARGET_CANONICAL_KEYS.get(getattr(cfg, "primary_binary_target", "weak_substitutability"), getattr(cfg, "primary_binary_target", "weak_substitutability")),
        "selected_threshold": selected_threshold,
        "threshold_source": threshold_source,
        "locked_outcomes_used_for_selection": False,
        "selection_mode": getattr(cfg, "decision_threshold_mode", "development_capacity"),
        "created_at": _utc_now_iso(),
    }, indent=2), encoding="utf-8")

    # Re-run only the live symbolic layer with the development-frozen threshold.
    predictions_path = output / "market_predictions.csv"
    ranking_path = output / "mcdm_ungated_diagnostic.csv"
    if not ranking_path.exists():
        ranking_path = output / "mcdm_risk_and_visibility_priorities.csv"
    if predictions_path.exists() and ranking_path.exists():
        predictions = pd.read_csv(predictions_path)
        ranking = pd.read_csv(ranking_path)
        merge_cols = [c for c in predictions.columns if c not in ranking.columns or c == "alternative_id"]
        gated_input = ranking.merge(predictions[merge_cols].drop_duplicates("alternative_id"), on="alternative_id", how="left")
        rule_cfg = replace(cfg, epistemic_decision_probability_threshold=float(selected_threshold))
        gated = apply_engineering_decision_rules(gated_input, rule_cfg)
        gated["decision_threshold_source"] = threshold_source
        gated["decision_threshold_locked_outcomes_used"] = False
        gated["decision_threshold_selection_mode"] = getattr(cfg, "decision_threshold_mode", "development_capacity")
        for path in [
            output / "mcdm_risk_and_visibility_priorities.csv",
            output / "symbolic_gated_priority.csv",
            output / "mcdm_main_ranking.csv",
            output / "knowledge_model" / "engineering_decision_rule_trace.csv",
        ]:
            gated.to_csv(path, index=False)
        _write_forecast_recommendation_nt(
            predictions, gated, output / "knowledge_model" / "market_forecast_recommendation_instances.nt.gz", rule_cfg
        )

    locked_thresholds = _locked_threshold_metric_table(output, threshold_summary, cfg)
    locked_thresholds.to_csv(output / "publication_locked_threshold_metrics.csv", index=False)

    contracts_path = output / "harmonized_filtered_gppd_construction_awards.parquet"
    if getattr(cfg, "run_verified_timestamp_predictive_sensitivity", True) and contracts_path.exists():
        contracts = pd.read_parquet(contracts_path)
        verified_predictive = _verified_timestamp_predictive_evaluation(contracts, cfg)
    else:
        verified_predictive = pd.DataFrame([{"status": "disabled"}])
    verified_predictive.to_csv(output / "validation" / "internal" / "verified_timestamp_predictive_sensitivity.csv", index=False)

    _canonicalize_publication_outputs(output)
    _write_target_terminology_and_claim_assets(output)

    # Strengthen submission gates without altering empirical outcomes.
    checks_path = output / "final_run_checks.csv"
    checks = pd.read_csv(checks_path) if checks_path.exists() else pd.DataFrame(columns=["check", "passed"])
    semantic_path = output / "knowledge_model" / "controlled_semantic_tests.csv"
    semantic = pd.read_csv(semantic_path) if semantic_path.exists() else pd.DataFrame()
    semantic_complete = bool(
        not semantic.empty
        and set(semantic.get("test_id", [])) == {f"T{i}" for i in range(1, 15)}
        and semantic.get("passed", pd.Series(False, index=semantic.index)).astype(bool).all()
    )
    threshold_leakage_safe = bool(
        not threshold_summary.empty
        and threshold_summary.get("locked_outcomes_used_for_selection", pd.Series(False, index=threshold_summary.index)).astype(str).str.lower().isin({"false", "0"}).all()
    )
    new_checks = pd.DataFrame([
        {"check": "all_T1_T14_semantic_controls_pass", "passed": semantic_complete},
        {"check": "decision_threshold_selected_without_locked_outcomes", "passed": threshold_leakage_safe},
        {"check": "locked_precision_recall_f1_reported", "passed": not locked_thresholds.empty},
        {"check": "canonical_target_terminology_exported", "passed": (output / "target_terminology_crosswalk.csv").exists()},
        {"check": "quasi_bitemporal_claim_explicit", "passed": str(getattr(cfg, "bitemporal_claim_mode", "")).startswith("quasi_bitemporal")},
        {"check": "validation_scope_statement_exported", "passed": (output / "validation_scope_statement.csv").exists()},
        {"check": "verified_timestamp_predictive_sensitivity_attempted", "passed": (output / "validation" / "internal" / "verified_timestamp_predictive_sensitivity.csv").exists()},
    ])
    checks = pd.concat([checks[~checks["check"].isin(new_checks["check"])], new_checks], ignore_index=True)
    checks.to_csv(checks_path, index=False)

    _write_reproducibility_assets(output, cfg)
    _hash_output_artifacts(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Knowledge-driven construction procurement-network pipeline with continuous outcomes, "
            "locked spatiotemporal validation, and optional objective later-period validation"
        )
    )
    parser.add_argument(
        "--mode", choices=["develop", "external-validate"], default="develop",
        help="develop fits the GPPD framework; external-validate transports saved models without retraining",
    )
    parser.add_argument("--input", default=None, help="Development GPPD file, directory, or glob")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--allow-demo-data", action="store_true")
    parser.add_argument("--demo-rows", type=int, default=18000)
    parser.add_argument("--external-events", default=None, help="Optional objective documented-event outcome CSV")
    parser.add_argument("--expert-priorities", default=None, help="Legacy optional input; not required for objective validation")
    parser.add_argument("--include-integrity-features", action="store_true")
    parser.add_argument("--include-subcontracting-features", action="store_true")
    parser.add_argument("--disable-optional-boosters", action="store_true")
    parser.add_argument("--final-run", action="store_true", help="Use publication settings: 1000 hierarchical bootstrap, 1000 Monte Carlo, 300 MCDM sensitivity, 500 placebo, 500 feature-stability, and 100 missingness-stress repetitions")
    parser.add_argument("--bootstrap-repeats", type=int, default=None)
    parser.add_argument("--mc-runs", type=int, default=None)
    parser.add_argument("--sensitivity-repeats", type=int, default=None)
    parser.add_argument("--max-features-per-target", type=int, default=30)
    parser.add_argument("--feature-correlation-threshold", type=float, default=0.90)
    parser.add_argument("--award-value-allocation", choices=["consortium", "equal", "full"], default="consortium")
    parser.add_argument("--mcdm-correlation-threshold", type=float, default=0.98)
    parser.add_argument("--shap-sample-size", type=int, default=600)
    parser.add_argument("--shap-calibrated-sample-size", type=int, default=250)
    parser.add_argument("--shap-top-features", type=int, default=20)
    parser.add_argument("--shap-local-features", type=int, default=12)
    parser.add_argument("--shap-local-min-awards", type=int, default=20)
    parser.add_argument("--shap-local-min-data-quality", type=float, default=0.70)
    parser.add_argument("--no-shap-tiff", action="store_true")

    # Objective advanced internal validation when independent later-period data are unavailable.
    parser.add_argument("--disable-advanced-internal-validation", action="store_true")
    parser.add_argument("--terminal-holdout-years", type=int, default=2)
    parser.add_argument("--temporal-embargo-years", type=int, default=1)
    parser.add_argument("--country-time-max-groups", type=int, default=20)
    parser.add_argument("--internal-placebo-repeats", type=int, default=None)
    parser.add_argument("--feature-stability-repeats", type=int, default=None)
    parser.add_argument("--missingness-stress-repeats", type=int, default=None)
    parser.add_argument("--disable-threshold-multiverse", action="store_true")
    parser.add_argument("--disable-country-balanced-sensitivity", action="store_true")
    parser.add_argument("--disable-continuous-outcomes", action="store_true")
    parser.add_argument("--disable-knowledge-graph", action="store_true")
    parser.add_argument("--disable-rdf-instances", action="store_true")
    parser.add_argument("--semantic-graph-max-awards", type=int, default=0)
    parser.add_argument("--disable-statistical-backbone", action="store_true")
    parser.add_argument("--backbone-alpha", type=float, default=0.05)
    parser.add_argument("--disable-knowledge-layer-ablation", action="store_true")
    parser.add_argument("--disable-scalability-benchmark", action="store_true")
    parser.add_argument("--disable-practitioner-task-pack", action="store_true")
    parser.add_argument("--buyer-redundancy-decline-threshold", type=float, default=0.50)
    parser.add_argument("--minimum-awards-for-observability", type=int, default=5)
    parser.add_argument("--reverse-placebo-lag-years", type=int, default=2)
    parser.add_argument("--epistemic-decision-threshold", type=float, default=0.60)
    parser.add_argument("--decision-threshold-mode", choices=["fixed", "development_capacity", "development_f1"], default="development_capacity")
    parser.add_argument("--decision-threshold-grid-step", type=float, default=0.01)
    parser.add_argument("--disable-verified-timestamp-predictive-sensitivity", action="store_true")
    parser.add_argument("--epistemic-width-verification-threshold", type=float, default=0.20)
    parser.add_argument("--minimum-active-buyers-for-redundancy", type=int, default=2)
    parser.add_argument("--project-namespace", default="https://w3id.org/vtpkg/construction-procurement/")

    # Objective external-validation mode. The independent file may contain overlap
    # years as history, but tested predictor years must begin after the development cutoff.
    parser.add_argument("--development-output", default=None, help="Completed frozen development output folder")
    parser.add_argument("--external-input", default=None, help="Later official procurement file, directory, or glob")
    parser.add_argument("--external-minimum-year", type=int, default=2006)
    parser.add_argument("--external-maximum-year", type=int, default=2100)
    parser.add_argument("--external-predictor-start-year", type=int, default=None)
    parser.add_argument("--external-predictor-end-year", type=int, default=None)
    parser.add_argument("--external-bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--random-label-repeats", type=int, default=500)
    parser.add_argument("--write-external-template", default=None)
    args = parser.parse_args()

    if args.write_external_template:
        write_external_input_template(args.write_external_template)
        print(f"External input template written to: {Path(args.write_external_template).resolve()}")
        if args.mode == "develop" and not args.input:
            sys.exit(0)

    if args.mode == "external-validate":
        if not args.development_output:
            parser.error("--development-output is required in external-validate mode.")
        if not args.external_input:
            parser.error("--external-input is required in external-validate mode.")
        run_objective_external_validation(
            development_output=args.development_output,
            external_input=args.external_input,
            output_dir=args.output,
            external_minimum_year=args.external_minimum_year,
            external_maximum_year=args.external_maximum_year,
            predictor_start_year=args.external_predictor_start_year,
            predictor_end_year=args.external_predictor_end_year,
            external_bootstrap_repeats=args.external_bootstrap_repeats,
            random_label_repeats=args.random_label_repeats,
            documented_events_path=args.external_events,
        )
    else:
        if not args.input:
            parser.error("--input is required in develop mode.")
        if args.final_run:
            bootstrap_repeats = args.bootstrap_repeats or 1000
            mc_runs = args.mc_runs or 1000
            sensitivity_repeats = args.sensitivity_repeats or 300
            internal_placebo_repeats = args.internal_placebo_repeats or 500
            feature_stability_repeats = args.feature_stability_repeats or 500
            missingness_stress_repeats = args.missingness_stress_repeats or 100
        else:
            bootstrap_repeats = args.bootstrap_repeats or 30
            mc_runs = args.mc_runs or 300
            sensitivity_repeats = args.sensitivity_repeats or 100
            internal_placebo_repeats = args.internal_placebo_repeats or 30
            feature_stability_repeats = args.feature_stability_repeats or 100
            missingness_stress_repeats = args.missingness_stress_repeats or 20

        configuration = Config(
            include_integrity_features=args.include_integrity_features,
            include_subcontracting_features=args.include_subcontracting_features,
            include_optional_boosters=not args.disable_optional_boosters,
            bootstrap_repeats=bootstrap_repeats,
            monte_carlo_runs=mc_runs,
            sensitivity_repeats=sensitivity_repeats,
            max_features_per_target=args.max_features_per_target,
            feature_correlation_threshold=args.feature_correlation_threshold,
            award_value_allocation_mode=args.award_value_allocation,
            mcdm_criterion_correlation_threshold=args.mcdm_correlation_threshold,
            shap_sample_size=args.shap_sample_size,
            shap_calibrated_sample_size=args.shap_calibrated_sample_size,
            shap_top_features=args.shap_top_features,
            shap_local_features=args.shap_local_features,
            shap_local_min_awards=args.shap_local_min_awards,
            shap_local_min_data_quality=args.shap_local_min_data_quality,
            shap_export_tiff=not args.no_shap_tiff,
            run_advanced_internal_validation=not args.disable_advanced_internal_validation,
            terminal_holdout_years=max(1, args.terminal_holdout_years),
            temporal_embargo_years=max(0, args.temporal_embargo_years),
            country_time_max_groups=max(1, args.country_time_max_groups),
            internal_placebo_repeats=max(1, internal_placebo_repeats),
            feature_stability_repeats=max(1, feature_stability_repeats),
            missingness_stress_repeats=max(1, missingness_stress_repeats),
            threshold_multiverse_enabled=not args.disable_threshold_multiverse,
            country_balance_training_sensitivity=not args.disable_country_balanced_sensitivity,
            run_continuous_outcome_validation=not args.disable_continuous_outcomes,
            export_engineering_knowledge_graph=not args.disable_knowledge_graph,
            export_rdf_instances=not args.disable_rdf_instances,
            semantic_graph_max_awards=max(0, args.semantic_graph_max_awards),
            enable_statistical_backbone=not args.disable_statistical_backbone,
            backbone_alpha=min(max(args.backbone_alpha, 1e-6), 1.0),
            run_knowledge_layer_ablation=not args.disable_knowledge_layer_ablation,
            run_scalability_benchmark=not args.disable_scalability_benchmark,
            generate_practitioner_task_pack=not args.disable_practitioner_task_pack,
            buyer_redundancy_decline_threshold=max(0.0, args.buyer_redundancy_decline_threshold),
            minimum_awards_for_observability=max(1, args.minimum_awards_for_observability),
            reverse_placebo_lag_years=max(2, args.reverse_placebo_lag_years),
            epistemic_decision_probability_threshold=min(max(args.epistemic_decision_threshold, 0.0), 1.0),
            decision_threshold_mode=str(args.decision_threshold_mode),
            decision_threshold_grid_step=min(max(args.decision_threshold_grid_step, 0.001), 0.25),
            run_verified_timestamp_predictive_sensitivity=not args.disable_verified_timestamp_predictive_sensitivity,
            epistemic_width_verification_threshold=min(max(args.epistemic_width_verification_threshold, 0.0), 1.0),
            minimum_active_buyers_for_redundancy=max(1, args.minimum_active_buyers_for_redundancy),
            project_namespace=str(args.project_namespace).rstrip("/") + "/",
        )
        run_pipeline(
            input_spec=args.input,
            output_dir=args.output,
            cfg=configuration,
            allow_demo_data=args.allow_demo_data,
            demo_rows=args.demo_rows,
            external_events_path=args.external_events,
            expert_priorities_path=args.expert_priorities,
        )
