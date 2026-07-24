#!/usr/bin/env python3
"""Re-run ADEPT-CP's 34-case symbolic decision router.

This script deliberately does not retrain any model or execute MCDM/B7. It
uses the frozen probability interval, conformal set, observability, and evidence
fields already present in the 34-case input.

Routing policy (Eq. 16 implementation):

1. NotAssessable has first precedence when the live prediction/outcome
   construct cannot be assessed.
2. StructuralReview is disabled because its prespecified predictive pathway
   was not empirically supported.
3. RoutineMonitoring is allowed only when record evidence is adequate,
   p_upper < tau, and the conformal set is exactly {0}.
4. Every other assessable case is deferred to EvidenceVerification.

The run fails on malformed probability bounds, duplicate alternatives, a
locked-outcome-selected threshold, a case-count mismatch, or any policy/code
conformance failure.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


NAMESPACE = "https://w3id.org/vtpkg/construction-procurement/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
XSD_DECIMAL = "http://www.w3.org/2001/XMLSchema#decimal"
XSD_INTEGER = "http://www.w3.org/2001/XMLSchema#integer"

DEFAULT_TARGET_KEY = "weak_substitutability"
DEFAULT_CANONICAL_TARGET = "buyer_redundancy_deterioration"
DEFAULT_RULE_VERSION = "2.2.1"
DEFAULT_GEOGRAPHY_WIDTH_THRESHOLD = 0.20

STALE_B7_COLUMNS = {
    "size_confidence",
    "market_risk_raw_score",
    "reliable_priority",
    "reliable_priority_rank",
    "visibility_priority",
    "visibility_priority_rank",
    "decision_quadrant",
    "action_priority_order",
    "within_action_rank",
    "published_priority_rank",
}

ACTION_RULE = {
    "NotAssessable": "R0",
    "EvidenceVerification": "R2",
    "RoutineMonitoring": "R5",
}

ACTION_TEXT = {
    "NotAssessable": (
        "Suppress the outcome conclusion until prediction-origin observability "
        "or required outcome evidence is restored"
    ),
    "EvidenceVerification": (
        "Obtain or reconcile evidence before issuing a substantive conclusion"
    ),
    "RoutineMonitoring": "Continue routine monitoring",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(text: str, length: int = 24) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:length]


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _binary(frame: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a binary column while rejecting non-missing, non-binary values."""
    raw = frame[column]
    text = raw.astype("string").str.strip().str.lower()
    mapped = text.map(
        {
            "true": 1.0,
            "false": 0.0,
            "yes": 1.0,
            "no": 0.0,
            "1": 1.0,
            "0": 0.0,
            "1.0": 1.0,
            "0.0": 0.0,
        }
    )
    numeric = pd.to_numeric(raw, errors="coerce")
    result = mapped.where(mapped.notna(), numeric)
    invalid = raw.notna() & ~result.isin([0.0, 1.0])
    if invalid.any():
        examples = raw.loc[invalid].astype(str).head(5).tolist()
        raise ValueError(f"{column} contains non-binary values: {examples}")
    return result.astype(float)


def _validate_unit_interval(series: pd.Series, name: str) -> None:
    bad = series.notna() & (~np.isfinite(series) | series.lt(0.0) | series.gt(1.0))
    if bad.any():
        examples = series.loc[bad].head(5).tolist()
        raise ValueError(f"{name} must lie in [0, 1]; invalid values: {examples}")


def _format_number(value: Any, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}".rstrip("0").rstrip(".")


def _conformal_text(include_0: Any, include_1: Any) -> str:
    if pd.isna(include_0) or pd.isna(include_1):
        return "unavailable"
    labels: list[str] = []
    if int(include_0) == 1:
        labels.append("0")
    if int(include_1) == 1:
        labels.append("1")
    return "{" + ",".join(labels) + "}"


def required_columns(target_key: str) -> list[str]:
    return [
        "alternative_id",
        "prediction_eligible_observability",
        "buyer_redundancy_mean",
        "conflicting_supplier_country_share",
        "cross_border_exposure_width",
        f"epistemic_p_lower_{target_key}",
        f"epistemic_p_upper_{target_key}",
        f"conformal_include_label_0_{target_key}",
        f"conformal_include_label_1_{target_key}",
    ]


def load_router_input(
    input_csv: Path,
    predictions_csv: Path | None,
    target_key: str,
) -> pd.DataFrame:
    frame = pd.read_csv(input_csv)
    if "alternative_id" not in frame.columns:
        raise ValueError(f"{input_csv} has no alternative_id column")

    needed = required_columns(target_key)
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        if predictions_csv is None or not predictions_csv.exists():
            raise ValueError(
                "Router input is missing columns and no usable predictions CSV was "
                f"provided: {missing}"
            )
        predictions = pd.read_csv(predictions_csv)
        if predictions["alternative_id"].duplicated().any():
            raise ValueError("predictions CSV contains duplicate alternative_id values")
        unavailable = [column for column in missing if column not in predictions.columns]
        if unavailable:
            raise ValueError(f"Predictions CSV also lacks required columns: {unavailable}")
        frame = frame.merge(
            predictions[["alternative_id", *missing]],
            on="alternative_id",
            how="left",
            validate="one_to_one",
        )

    if frame["alternative_id"].isna().any():
        raise ValueError("alternative_id may not be missing")
    if frame["alternative_id"].duplicated().any():
        duplicates = frame.loc[
            frame["alternative_id"].duplicated(keep=False), "alternative_id"
        ].astype(str).tolist()
        raise ValueError(f"Duplicate router alternatives: {duplicates[:10]}")
    return frame


def read_frozen_threshold(path: Path) -> tuple[float, dict[str, Any]]:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if "selected_threshold" not in metadata:
        raise ValueError(f"{path} does not contain selected_threshold")
    threshold = float(metadata["selected_threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Frozen threshold must lie in (0, 1), got {threshold}")

    locked_used = metadata.get("locked_outcomes_used_for_selection")
    if locked_used not in (False, 0, "false", "False"):
        raise ValueError(
            "Refusing to run: threshold metadata does not certify that locked "
            "outcomes were excluded from threshold selection"
        )
    return threshold, metadata


def validate_router_values(frame: pd.DataFrame, target_key: str) -> None:
    p_lower = _numeric(frame, f"epistemic_p_lower_{target_key}")
    p_upper = _numeric(frame, f"epistemic_p_upper_{target_key}")
    conflict = _numeric(frame, "conflicting_supplier_country_share")
    geography_width = _numeric(frame, "cross_border_exposure_width")
    include_0 = _binary(frame, f"conformal_include_label_0_{target_key}")
    include_1 = _binary(frame, f"conformal_include_label_1_{target_key}")
    _binary(frame, "prediction_eligible_observability")

    for values, name in [
        (p_lower, "epistemic probability lower bound"),
        (p_upper, "epistemic probability upper bound"),
        (conflict, "conflicting supplier-country share"),
        (geography_width, "cross-border exposure width"),
        (include_0, "conformal label-0 inclusion"),
        (include_1, "conformal label-1 inclusion"),
    ]:
        _validate_unit_interval(values, name)

    reversed_bounds = p_lower.notna() & p_upper.notna() & p_lower.gt(p_upper + 1e-12)
    if reversed_bounds.any():
        ids = frame.loc[reversed_bounds, "alternative_id"].astype(str).tolist()
        raise ValueError(f"Probability lower bound exceeds upper bound for: {ids}")


def route_symbolic_cases(
    frame: pd.DataFrame,
    *,
    threshold: float,
    target_key: str = DEFAULT_TARGET_KEY,
    canonical_target: str = DEFAULT_CANONICAL_TARGET,
    geography_width_threshold: float = DEFAULT_GEOGRAPHY_WIDTH_THRESHOLD,
    rule_version: str = DEFAULT_RULE_VERSION,
    threshold_source: str = "preterminal_development_capacity",
) -> pd.DataFrame:
    """Apply the corrected noncompensatory router to a case table."""
    validate_router_values(frame, target_key)
    result = frame.copy()

    prediction_admissible_raw = _binary(result, "prediction_eligible_observability")
    prediction_admissible = prediction_admissible_raw.eq(1.0)
    redundancy = _numeric(result, "buyer_redundancy_mean")
    redundancy_available = redundancy.notna()
    p_lower = _numeric(result, f"epistemic_p_lower_{target_key}")
    p_upper = _numeric(result, f"epistemic_p_upper_{target_key}")
    include_0 = _binary(result, f"conformal_include_label_0_{target_key}")
    include_1 = _binary(result, f"conformal_include_label_1_{target_key}")
    conflict = _numeric(result, "conflicting_supplier_country_share")
    geography_width = _numeric(result, "cross_border_exposure_width")

    probability_available = p_lower.notna() & p_upper.notna()
    conformal_available = include_0.notna() & include_1.notna()
    not_assessable = (
        ~prediction_admissible
        | ~redundancy_available
        | ~probability_available
        | ~conformal_available
    )

    geography_evidence_available = conflict.notna() & geography_width.notna()
    record_evidence_adequate = (
        geography_evidence_available
        & conflict.eq(0.0)
        & geography_width.le(geography_width_threshold)
    )
    conformal_zero_only = include_0.eq(1.0) & include_1.eq(0.0)
    conformal_one_only = include_0.eq(0.0) & include_1.eq(1.0)
    conformal_ambiguous = include_0.eq(1.0) & include_1.eq(1.0)
    conformal_empty = include_0.eq(0.0) & include_1.eq(0.0)
    probability_crosses_threshold = p_lower.lt(threshold) & p_upper.ge(threshold)
    probability_at_or_above_threshold = p_lower.ge(threshold)

    # StructuralReview is intentionally absent: the relevant prespecified
    # escalation pathway was unsupported. RoutineMonitoring must satisfy every
    # safe-side clause; all remaining assessable cases are EvidenceVerification.
    routine = (
        ~not_assessable
        & record_evidence_adequate
        & conformal_zero_only
        & p_upper.lt(threshold)
    )

    action = pd.Series("EvidenceVerification", index=result.index, dtype="string")
    action.loc[routine] = "RoutineMonitoring"
    action.loc[not_assessable] = "NotAssessable"

    conformal_set = [
        _conformal_text(zero, one) for zero, one in zip(include_0, include_1)
    ]
    reason_codes: list[str] = []
    for index in result.index:
        reasons: list[str] = []
        if not prediction_admissible.loc[index]:
            reasons.append("prediction_origin_not_admissible")
        if not redundancy_available.loc[index]:
            reasons.append("buyer_redundancy_unavailable")
        if not probability_available.loc[index]:
            reasons.append("probability_interval_unavailable")
        if not conformal_available.loc[index]:
            reasons.append("conformal_set_unavailable")

        if not not_assessable.loc[index]:
            if not geography_evidence_available.loc[index]:
                reasons.append("geography_evidence_unavailable")
            else:
                if conflict.loc[index] > 0.0:
                    reasons.append("conflicting_supplier_country_evidence")
                if geography_width.loc[index] > geography_width_threshold:
                    reasons.append("geography_interval_too_wide")

            if conformal_ambiguous.loc[index]:
                reasons.append("conformal_set_ambiguous")
            elif conformal_empty.loc[index]:
                reasons.append("conformal_set_empty")
            elif conformal_one_only.loc[index]:
                reasons.append("event_only_set_structural_review_disabled")

            if probability_crosses_threshold.loc[index]:
                reasons.append("probability_interval_crosses_threshold")
            elif probability_at_or_above_threshold.loc[index]:
                reasons.append("probability_interval_at_or_above_threshold")

        if routine.loc[index]:
            reasons = ["all_routine_conditions_satisfied"]
        elif not reasons:
            reasons = ["non_routine_condition_requires_verification"]
        reason_codes.append("|".join(reasons))

    result["decision_prediction_admissible"] = prediction_admissible.astype(int)
    if "evaluation_eligible_observability" in result.columns:
        evaluation = _binary(result, "evaluation_eligible_observability")
        result["retrospective_outcome_observable"] = evaluation.fillna(0).astype(int)
    else:
        result["retrospective_outcome_observable"] = 0
    result["redundancy_evidence_available"] = redundancy_available.astype(int)
    result["probability_interval_available"] = probability_available.astype(int)
    result["conformal_set_available"] = conformal_available.astype(int)
    result["geography_evidence_available"] = geography_evidence_available.astype(int)
    result["record_evidence_adequate"] = record_evidence_adequate.astype(int)
    result["conformal_set"] = conformal_set
    result["conformal_zero_only"] = conformal_zero_only.astype(int)
    result["conformal_ambiguous"] = conformal_ambiguous.astype(int)
    result["conformal_empty"] = conformal_empty.astype(int)
    result["probability_crosses_threshold"] = probability_crosses_threshold.astype(int)
    result["routine_conditions_satisfied"] = routine.astype(int)
    result["structural_review_enabled"] = 0
    result["knowledge_action_category"] = action
    result["knowledge_rule_id"] = action.map(ACTION_RULE)
    result["knowledge_recommended_action"] = action.map(ACTION_TEXT)
    result["routing_reason_codes"] = reason_codes
    result["epistemic_decision_threshold"] = float(threshold)
    result["decision_threshold_source"] = threshold_source
    result["decision_threshold_locked_outcomes_used"] = False
    result["internal_target_key"] = target_key
    result["primary_decision_target"] = canonical_target
    result["routing_policy_id"] = "ADEPT-EQ16-CORRECTED"
    result["rule_version"] = rule_version

    traces: list[str] = []
    for index in result.index:
        traces.append(
            "; ".join(
                [
                    f"policy=ADEPT-EQ16-CORRECTED",
                    f"rule={result.at[index, 'knowledge_rule_id']}",
                    f"action={result.at[index, 'knowledge_action_category']}",
                    f"tau={_format_number(threshold)}",
                    f"pL={_format_number(p_lower.loc[index])}",
                    f"pU={_format_number(p_upper.loc[index])}",
                    f"conformal={result.at[index, 'conformal_set']}",
                    f"prediction_admissible={int(prediction_admissible.loc[index])}",
                    f"redundancy_available={int(redundancy_available.loc[index])}",
                    f"record_evidence_adequate={int(record_evidence_adequate.loc[index])}",
                    f"geography_width={_format_number(geography_width.loc[index])}",
                    f"structural_review_enabled=0",
                    f"reasons={result.at[index, 'routing_reason_codes']}",
                ]
            )
        )
    result["knowledge_rule_trace"] = traces
    return result


def conformance_report(routed: pd.DataFrame, threshold: float) -> pd.DataFrame:
    action = routed["knowledge_action_category"].astype(str)
    not_assessable = (
        routed["decision_prediction_admissible"].eq(0)
        | routed["redundancy_evidence_available"].eq(0)
        | routed["probability_interval_available"].eq(0)
        | routed["conformal_set_available"].eq(0)
    )
    routine_condition = (
        ~not_assessable
        & routed["record_evidence_adequate"].eq(1)
        & routed["conformal_zero_only"].eq(1)
        & pd.to_numeric(
            routed[f"epistemic_p_upper_{routed['internal_target_key'].iloc[0]}"],
            errors="coerce",
        ).lt(threshold)
    )
    expected = pd.Series("EvidenceVerification", index=routed.index, dtype="string")
    expected.loc[routine_condition] = "RoutineMonitoring"
    expected.loc[not_assessable] = "NotAssessable"

    report = pd.DataFrame(
        {
            "alternative_id": routed["alternative_id"].astype(str),
            "actual_action": action,
            "expected_action": expected,
            "action_matches_policy": action.eq(expected),
            "routine_gate_pass": ~action.eq("RoutineMonitoring") | routine_condition,
            "not_assessable_precedence_pass": ~not_assessable | action.eq("NotAssessable"),
            "ambiguous_or_empty_deferral_pass": ~(
                ~not_assessable
                & (routed["conformal_ambiguous"].eq(1) | routed["conformal_empty"].eq(1))
            )
            | action.eq("EvidenceVerification"),
            "threshold_deferral_pass": ~(
                ~not_assessable
                & pd.to_numeric(
                    routed[
                        f"epistemic_p_upper_{routed['internal_target_key'].iloc[0]}"
                    ],
                    errors="coerce",
                ).ge(threshold)
            )
            | action.eq("EvidenceVerification"),
            "structural_review_disabled_pass": ~action.eq("StructuralReview"),
            "rule_trace_present": routed["knowledge_rule_trace"].astype(str).str.len().gt(0),
        }
    )
    check_columns = [column for column in report.columns if column.endswith("pass")]
    check_columns.extend(["action_matches_policy", "rule_trace_present"])
    report["case_conforms"] = report[check_columns].all(axis=1)
    return report


def boundary_tests(
    threshold: float,
    target_key: str,
    canonical_target: str,
    geography_width_threshold: float,
    rule_version: str,
) -> pd.DataFrame:
    lower = f"epistemic_p_lower_{target_key}"
    upper = f"epistemic_p_upper_{target_key}"
    label_0 = f"conformal_include_label_0_{target_key}"
    label_1 = f"conformal_include_label_1_{target_key}"
    base: dict[str, Any] = {
        "prediction_eligible_observability": 1,
        "evaluation_eligible_observability": 0,
        "buyer_redundancy_mean": 1.0,
        "conflicting_supplier_country_share": 0.0,
        "cross_border_exposure_width": 0.10,
        lower: max(0.0, threshold - 0.20),
        upper: max(0.0, threshold - 0.10),
        label_0: 1,
        label_1: 0,
    }
    specifications: list[tuple[str, str, dict[str, Any]]] = [
        ("safe_below_threshold_zero_only", "RoutineMonitoring", {}),
        ("p_upper_immediately_below_tau", "RoutineMonitoring", {upper: np.nextafter(threshold, 0.0)}),
        ("p_upper_equal_tau", "EvidenceVerification", {upper: threshold}),
        ("interval_crosses_tau", "EvidenceVerification", {lower: threshold - 0.05, upper: threshold + 0.05}),
        ("ambiguous_set_below_tau", "EvidenceVerification", {label_0: 1, label_1: 1}),
        ("empty_set_below_tau", "EvidenceVerification", {label_0: 0, label_1: 0}),
        ("event_only_set", "EvidenceVerification", {lower: threshold, upper: min(1.0, threshold + 0.10), label_0: 0, label_1: 1}),
        ("conflicting_geography", "EvidenceVerification", {"conflicting_supplier_country_share": 0.01}),
        ("geography_width_above_limit", "EvidenceVerification", {"cross_border_exposure_width": geography_width_threshold + 0.01}),
        ("geography_width_equal_limit", "RoutineMonitoring", {"cross_border_exposure_width": geography_width_threshold}),
        ("prediction_not_admissible", "NotAssessable", {"prediction_eligible_observability": 0}),
        ("redundancy_unavailable", "NotAssessable", {"buyer_redundancy_mean": np.nan}),
        ("probability_interval_unavailable", "NotAssessable", {upper: np.nan}),
        ("conformal_set_unavailable", "NotAssessable", {label_1: np.nan}),
    ]

    rows: list[dict[str, Any]] = []
    expected: dict[str, str] = {}
    for test_id, expected_action, changes in specifications:
        row = dict(base)
        row.update(changes)
        row["alternative_id"] = f"TEST_{test_id}"
        row["market_id"] = row["alternative_id"]
        rows.append(row)
        expected[row["alternative_id"]] = expected_action

    routed = route_symbolic_cases(
        pd.DataFrame(rows),
        threshold=threshold,
        target_key=target_key,
        canonical_target=canonical_target,
        geography_width_threshold=geography_width_threshold,
        rule_version=rule_version,
        threshold_source="boundary_test",
    )
    report = routed[["alternative_id", "knowledge_action_category", "routing_reason_codes"]].copy()
    report["test_id"] = report["alternative_id"].str.removeprefix("TEST_")
    report["expected_action"] = report["alternative_id"].map(expected)
    report["passed"] = report["knowledge_action_category"].eq(report["expected_action"])
    return report[
        [
            "test_id",
            "expected_action",
            "knowledge_action_category",
            "routing_reason_codes",
            "passed",
        ]
    ]


def rules_table(
    threshold: float,
    geography_width_threshold: float,
    rule_version: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "rule_id": "R0",
                "version": rule_version,
                "status": "active",
                "precedence": 1,
                "formal_condition": (
                    "NOT prediction_origin_admissible OR buyer_redundancy_unavailable "
                    "OR probability_interval_unavailable OR conformal_set_unavailable"
                ),
                "action": "NotAssessable",
                "interpretation": "True suppression; no substantive outcome conclusion is issued",
            },
            {
                "rule_id": "R1",
                "version": rule_version,
                "status": "disabled",
                "precedence": 2,
                "formal_condition": "Disabled because the prespecified escalation pathway was unsupported",
                "action": "No StructuralReview action emitted",
                "interpretation": "No automatic or definitive structural alert is permitted",
            },
            {
                "rule_id": "R2",
                "version": rule_version,
                "status": "active",
                "precedence": 3,
                "formal_condition": (
                    "Assessable AND NOT R5; includes conflicting/missing/wide evidence, "
                    "ambiguous/empty/event-only conformal sets, or p_upper >= tau"
                ),
                "action": "EvidenceVerification",
                "interpretation": "Deferral for evidence acquisition; not abstention",
            },
            {
                "rule_id": "R5",
                "version": rule_version,
                "status": "active",
                "precedence": 4,
                "formal_condition": (
                    "Assessable AND no conflicting geography AND geography_width <= "
                    f"{geography_width_threshold:g} AND p_upper < {threshold:.15g} "
                    "AND conformal_set = {0}"
                ),
                "action": "RoutineMonitoring",
                "interpretation": "Safe-side routine monitoring only",
            },
        ]
    )


def _escape_literal(value: Any) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def write_recommendation_rdf(
    routed: pd.DataFrame,
    path: Path,
    *,
    rule_version: str,
    horizon_years: int,
) -> dict[str, Any]:
    targets = [
        target
        for target in ("tightening", "supplier_dropout", "weak_substitutability")
        if f"p_{target}" in routed.columns
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    triple_count = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as handle:
        for row in routed.itertuples(index=False):
            alternative_id = str(getattr(row, "alternative_id"))
            action = str(getattr(row, "knowledge_action_category"))
            market_uri = NAMESPACE + "market-year/" + stable_hash(alternative_id)
            recommendation_uri = NAMESPACE + "recommendation/" + stable_hash(
                alternative_id + "|" + rule_version
            )
            rule_uri = NAMESPACE + "rule-version/" + rule_version
            triples = [
                f"<{recommendation_uri}> <{RDF_TYPE}> <{NAMESPACE}Recommendation> .",
                f"<{recommendation_uri}> <{NAMESPACE}usesRuleVersion> <{rule_uri}> .",
                f"<{recommendation_uri}> <{NAMESPACE}derivedFrom> <{market_uri}> .",
                f'<{recommendation_uri}> <{NAMESPACE}recommendationAction> "{_escape_literal(action)}" .',
            ]
            for target in targets:
                probability = getattr(row, f"p_{target}", np.nan)
                if pd.isna(probability):
                    continue
                forecast_uri = NAMESPACE + "forecast/" + stable_hash(
                    alternative_id + "|" + target
                )
                triples.extend(
                    [
                        f"<{forecast_uri}> <{RDF_TYPE}> <{NAMESPACE}Forecast> .",
                        f"<{forecast_uri}> <{NAMESPACE}belongsToMarket> <{market_uri}> .",
                        f'<{forecast_uri}> <{NAMESPACE}calibratedProbability> "{float(probability):.10g}"^^<{XSD_DECIMAL}> .',
                        f'<{forecast_uri}> <{NAMESPACE}forecastHorizonYears> "{int(horizon_years)}"^^<{XSD_INTEGER}> .',
                        f'<{forecast_uri}> <{NAMESPACE}targetDefinition> "{_escape_literal(target)}" .',
                        f"<{forecast_uri}> <{NAMESPACE}usesModelVersion> <{NAMESPACE}model-version/frozen-{target}> .",
                        f"<{forecast_uri}> <{NAMESPACE}usesCalibrationVersion> <{NAMESPACE}calibration-version/frozen-{target}> .",
                        f"<{forecast_uri}> <{NAMESPACE}supportsRecommendation> <{recommendation_uri}> .",
                    ]
                )
            handle.write("\n".join(triples) + "\n")
            triple_count += len(triples)
    return {
        "market_forecast_recommendation_instances": int(len(routed)),
        "triples_written": int(triple_count),
        "path": path.as_posix(),
    }


def trace_columns(frame: pd.DataFrame, target_key: str) -> list[str]:
    candidates = [
        "alternative_id",
        "market_id",
        "buyer_country",
        "cpv_sector",
        "award_year",
        "prediction_eligible_observability",
        "evaluation_eligible_observability",
        "buyer_redundancy_mean",
        "conflicting_supplier_country_share",
        "cross_border_exposure_width",
        f"p_{target_key}",
        f"epistemic_p_lower_{target_key}",
        f"epistemic_p_upper_{target_key}",
        f"conformal_include_label_0_{target_key}",
        f"conformal_include_label_1_{target_key}",
        "conformal_set",
        "decision_prediction_admissible",
        "retrospective_outcome_observable",
        "redundancy_evidence_available",
        "probability_interval_available",
        "conformal_set_available",
        "geography_evidence_available",
        "record_evidence_adequate",
        "conformal_zero_only",
        "conformal_ambiguous",
        "conformal_empty",
        "probability_crosses_threshold",
        "routine_conditions_satisfied",
        "structural_review_enabled",
        "knowledge_action_category",
        "knowledge_rule_id",
        "knowledge_recommended_action",
        "routing_reason_codes",
        "epistemic_decision_threshold",
        "decision_threshold_source",
        "decision_threshold_locked_outcomes_used",
        "internal_target_key",
        "primary_decision_target",
        "routing_policy_id",
        "rule_version",
        "knowledge_rule_trace",
    ]
    return [column for column in candidates if column in frame.columns]


def count_action(frame: pd.DataFrame, action: str) -> int:
    return int(frame["knowledge_action_category"].eq(action).sum())


def assert_expected_counts(routed: pd.DataFrame, args: argparse.Namespace) -> None:
    expectations = {
        "EvidenceVerification": args.expected_verification,
        "RoutineMonitoring": args.expected_routine,
        "NotAssessable": args.expected_not_assessable,
        "StructuralReview": args.expected_structural_review,
    }
    for action, expected in expectations.items():
        if expected is None:
            continue
        actual = count_action(routed, action)
        if actual != expected:
            raise AssertionError(f"Expected {expected} {action} cases, got {actual}")


def write_outputs(
    *,
    routed: pd.DataFrame,
    previous_action: pd.Series,
    conformance: pd.DataFrame,
    boundary: pd.DataFrame,
    input_csv: Path,
    threshold_json: Path,
    threshold_metadata: dict[str, Any],
    output_dir: Path,
    target_key: str,
    canonical_target: str,
    threshold: float,
    geography_width_threshold: float,
    rule_version: str,
    horizon_years: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    knowledge_dir = output_dir / "knowledge_model"
    knowledge_dir.mkdir(parents=True, exist_ok=True)

    # Remove withdrawn B7/MCDM ranking fields from the corrected compatibility
    # output. Alphabetical case ordering avoids carrying forward an old rank.
    full = routed.drop(columns=[c for c in STALE_B7_COLUMNS if c in routed.columns])
    full = full.sort_values("alternative_id", kind="stable").reset_index(drop=True)
    trace = full[trace_columns(full, target_key)].copy()

    full_path = output_dir / "symbolic_gated_priority.csv"
    result_path = output_dir / "symbolic_router_results.csv"
    trace_path = knowledge_dir / "engineering_decision_rule_trace.csv"
    full.to_csv(full_path, index=False)
    trace.to_csv(result_path, index=False)
    trace.to_csv(trace_path, index=False)
    conformance.to_csv(output_dir / "symbolic_router_conformance.csv", index=False)
    boundary.to_csv(output_dir / "symbolic_router_boundary_tests.csv", index=False)
    rules_table(threshold, geography_width_threshold, rule_version).to_csv(
        knowledge_dir / "engineering_knowledge_rules.csv", index=False
    )

    previous = previous_action.reindex(routed.index).astype("string")
    changes = routed[
        ["alternative_id", "market_id"]
        if "market_id" in routed.columns
        else ["alternative_id"]
    ].copy()
    changes["previous_action"] = previous
    changes["corrected_action"] = routed["knowledge_action_category"].astype("string")
    changes["routing_reason_codes"] = routed["routing_reason_codes"]
    changes = changes.loc[
        changes["previous_action"].fillna("UNAVAILABLE")
        .ne(changes["corrected_action"])
    ].sort_values("alternative_id")
    changes.to_csv(output_dir / "symbolic_router_changes.csv", index=False)

    total = len(routed)
    counts = {
        action: count_action(routed, action)
        for action in (
            "EvidenceVerification",
            "RoutineMonitoring",
            "NotAssessable",
            "StructuralReview",
        )
    }
    assessable = total - counts["NotAssessable"]
    summary_rows = [
        {"metric": "total_cases", "value": total},
        {"metric": "assessable_cases", "value": assessable},
        {"metric": "evidence_verification_count", "value": counts["EvidenceVerification"]},
        {"metric": "routine_monitoring_count", "value": counts["RoutineMonitoring"]},
        {"metric": "suppression_not_assessable_count", "value": counts["NotAssessable"]},
        {"metric": "structural_review_count", "value": counts["StructuralReview"]},
        {
            "metric": "evidence_verification_deferral_rate_all_cases",
            "value": counts["EvidenceVerification"] / total if total else math.nan,
        },
        {
            "metric": "suppression_not_assessable_rate_all_cases",
            "value": counts["NotAssessable"] / total if total else math.nan,
        },
        {"metric": "changed_action_count", "value": len(changes)},
        {"metric": "all_case_conformance_checks_pass", "value": bool(conformance["case_conforms"].all())},
        {"metric": "all_boundary_tests_pass", "value": bool(boundary["passed"].all())},
        {"metric": "frozen_threshold", "value": threshold},
        {"metric": "geography_width_threshold", "value": geography_width_threshold},
        {"metric": "rule_version", "value": rule_version},
    ]
    pd.DataFrame(summary_rows).to_csv(output_dir / "symbolic_router_summary.csv", index=False)

    rdf_stats = write_recommendation_rdf(
        full,
        knowledge_dir / "market_forecast_recommendation_instances.nt.gz",
        rule_version=rule_version,
        horizon_years=horizon_years,
    )
    pd.DataFrame([rdf_stats]).to_csv(
        knowledge_dir / "forecast_recommendation_rdf_statistics.csv", index=False
    )

    primary_probability = f"p_{target_key}"
    with_forecast = (
        int(pd.to_numeric(full[primary_probability], errors="coerce").notna().sum())
        if primary_probability in full.columns
        else 0
    )
    with_evidence = int(
        full[
            [
                "prediction_eligible_observability",
                "buyer_redundancy_mean",
                "conflicting_supplier_country_share",
                "cross_border_exposure_width",
                f"epistemic_p_lower_{target_key}",
                f"epistemic_p_upper_{target_key}",
                f"conformal_include_label_0_{target_key}",
                f"conformal_include_label_1_{target_key}",
            ]
        ]
        .notna()
        .all(axis=1)
        .sum()
    )
    trace_completeness = pd.DataFrame(
        [
            {
                "routed_alternatives": total,
                "with_rule": int(full["knowledge_rule_id"].notna().sum()),
                "with_forecast": with_forecast,
                "with_evidence_profile": with_evidence,
                "source_to_recommendation_trace_complete": bool(
                    full["knowledge_rule_id"].notna().all()
                    and with_forecast == total
                    and with_evidence == total
                ),
            }
        ]
    )
    trace_completeness.to_csv(
        knowledge_dir / "source_to_recommendation_trace_completeness.csv", index=False
    )

    manifest = {
        "artifact": "ADEPT-CP 34-case symbolic-router rerun",
        "created_at_utc": utc_now(),
        "routing_policy_id": "ADEPT-EQ16-CORRECTED",
        "structural_review_enabled": False,
        "target_key": target_key,
        "canonical_target": canonical_target,
        "rule_version": rule_version,
        "case_count": total,
        "frozen_threshold": threshold,
        "threshold_source": threshold_metadata.get("threshold_source"),
        "locked_outcomes_used_for_threshold_selection": False,
        "geography_width_threshold": geography_width_threshold,
        "input_csv": input_csv.resolve().as_posix(),
        "input_csv_sha256": sha256_file(input_csv),
        "threshold_json": threshold_json.resolve().as_posix(),
        "threshold_json_sha256": sha256_file(threshold_json),
        "action_counts": counts,
        "changed_action_count": len(changes),
        "all_case_conformance_checks_pass": bool(conformance["case_conforms"].all()),
        "all_boundary_tests_pass": bool(boundary["passed"].all()),
    }
    (output_dir / "symbolic_router_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    checksum_rows: list[dict[str, Any]] = []
    checksum_path = output_dir / "symbolic_router_output_checksums.csv"
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path != checksum_path:
            checksum_rows.append(
                {
                    "relative_path": path.relative_to(output_dir).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(checksum_rows).to_csv(checksum_path, index=False)


def resolve_path(explicit: Path | None, default: Path) -> Path:
    return (explicit if explicit is not None else default).expanduser().resolve()


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package-root",
        type=Path,
        default=Path("."),
        help="Existing ADEPT-CP output-package root",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        help="34-case CSV; defaults to PACKAGE_ROOT/symbolic_gated_priority.csv",
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        help="Optional frozen predictions used only to supply missing router columns",
    )
    parser.add_argument(
        "--threshold-json",
        type=Path,
        help="Defaults to PACKAGE_ROOT/validation/internal/frozen_decision_threshold.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to PACKAGE_ROOT/symbolic_router_rerun",
    )
    parser.add_argument("--expected-cases", type=int, default=34)
    parser.add_argument("--expected-changes", type=int)
    parser.add_argument("--expected-verification", type=int)
    parser.add_argument("--expected-routine", type=int)
    parser.add_argument("--expected-not-assessable", type=int)
    parser.add_argument("--expected-structural-review", type=int)
    parser.add_argument("--target-key", default=DEFAULT_TARGET_KEY)
    parser.add_argument("--canonical-target", default=DEFAULT_CANONICAL_TARGET)
    parser.add_argument(
        "--geography-width-threshold",
        type=float,
        default=DEFAULT_GEOGRAPHY_WIDTH_THRESHOLD,
    )
    parser.add_argument("--rule-version", default=DEFAULT_RULE_VERSION)
    parser.add_argument("--horizon-years", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    package_root = args.package_root.expanduser().resolve()
    input_csv = resolve_path(
        args.input_csv, package_root / "symbolic_gated_priority.csv"
    )
    predictions_csv = resolve_path(
        args.predictions_csv, package_root / "market_predictions.csv"
    )
    threshold_json = resolve_path(
        args.threshold_json,
        package_root / "validation" / "internal" / "frozen_decision_threshold.json",
    )
    output_dir = resolve_path(
        args.output_dir, package_root / "symbolic_router_rerun"
    )

    for required_path in (input_csv, threshold_json):
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    threshold, threshold_metadata = read_frozen_threshold(threshold_json)
    frame = load_router_input(
        input_csv,
        predictions_csv if predictions_csv.exists() else None,
        args.target_key,
    )
    if len(frame) != args.expected_cases:
        raise AssertionError(
            f"Expected exactly {args.expected_cases} cases, found {len(frame)}"
        )

    previous_action = frame.get(
        "knowledge_action_category",
        pd.Series(pd.NA, index=frame.index, dtype="string"),
    ).copy()
    routed = route_symbolic_cases(
        frame,
        threshold=threshold,
        target_key=args.target_key,
        canonical_target=args.canonical_target,
        geography_width_threshold=args.geography_width_threshold,
        rule_version=args.rule_version,
        threshold_source=str(
            threshold_metadata.get("threshold_source", "preterminal_development_capacity")
        ),
    )
    conformance = conformance_report(routed, threshold)
    boundary = boundary_tests(
        threshold,
        args.target_key,
        args.canonical_target,
        args.geography_width_threshold,
        args.rule_version,
    )

    if not conformance["case_conforms"].all():
        failed = conformance.loc[
            ~conformance["case_conforms"], "alternative_id"
        ].tolist()
        raise AssertionError(f"Case-level rule conformance failed for: {failed}")
    if not boundary["passed"].all():
        failed = boundary.loc[~boundary["passed"], "test_id"].tolist()
        raise AssertionError(f"Boundary tests failed: {failed}")

    assert_expected_counts(routed, args)
    changed_count = int(
        previous_action.astype("string")
        .fillna("UNAVAILABLE")
        .ne(routed["knowledge_action_category"].astype("string"))
        .sum()
    )
    if args.expected_changes is not None and changed_count != args.expected_changes:
        raise AssertionError(
            f"Expected {args.expected_changes} changed actions, got {changed_count}"
        )

    write_outputs(
        routed=routed,
        previous_action=previous_action,
        conformance=conformance,
        boundary=boundary,
        input_csv=input_csv,
        threshold_json=threshold_json,
        threshold_metadata=threshold_metadata,
        output_dir=output_dir,
        target_key=args.target_key,
        canonical_target=args.canonical_target,
        threshold=threshold,
        geography_width_threshold=args.geography_width_threshold,
        rule_version=args.rule_version,
        horizon_years=args.horizon_years,
    )

    counts = routed["knowledge_action_category"].value_counts().to_dict()
    print(f"Router rerun passed for {len(routed)} cases.")
    print(f"Frozen threshold: {threshold:.15g}")
    print(f"Action counts: {json.dumps(counts, sort_keys=True)}")
    print(f"Changed actions: {changed_count}")
    print(f"Outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
