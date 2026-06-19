"""
Validates and coerces VLM JSON output to allowed enum values.
"""

ALLOWED_CLAIM_STATUS = {"supported", "contradicted", "not_enough_information"}
ALLOWED_ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown"
}
ALLOWED_SEVERITY = {"none", "low", "medium", "high", "unknown"}
ALLOWED_RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required"
}

CAR_PARTS = {
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"
}
LAPTOP_PARTS = {
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"
}
PACKAGE_PARTS = {
    "box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"
}

OBJECT_PARTS = {
    "car": CAR_PARTS,
    "laptop": LAPTOP_PARTS,
    "package": PACKAGE_PARTS,
}


def _coerce(value: str, allowed: set, default: str = "unknown") -> str:
    v = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if v in allowed:
        return v
    return default


def _coerce_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)


def _coerce_risk_flags(raw: str) -> str:
    """Parse and validate semicolon-separated risk flags."""
    if not raw or str(raw).strip().lower() in ("none", "", "null"):
        return "none"
    parts = [p.strip().lower() for p in str(raw).split(";") if p.strip()]
    valid = [f for f in parts if f in ALLOWED_RISK_FLAGS]
    if not valid:
        return "none"
    return ";".join(dict.fromkeys(valid))  # deduplicate, preserve order


def _coerce_supporting_ids(raw: str, valid_ids: list) -> str:
    """Parse supporting_image_ids and keep only valid ones."""
    if not raw or str(raw).strip().lower() in ("none", "", "null"):
        return "none"
    parts = [p.strip() for p in str(raw).split(";") if p.strip()]
    valid = [p for p in parts if p in valid_ids]
    if not valid:
        return "none"
    return ";".join(dict.fromkeys(valid))


def validate_output(raw: dict, claim_object: str, valid_image_ids: list) -> dict:
    """
    Validate and coerce all VLM output fields to allowed enum values.
    Returns a clean dict ready for CSV writing.
    """
    allowed_parts = OBJECT_PARTS.get(claim_object.lower(), {"unknown"})

    # Merge user_history_risk from history into risk_flags if present
    risk_flags_raw = raw.get("risk_flags", "none")
    risk_flags = _coerce_risk_flags(risk_flags_raw)

    return {
        "evidence_standard_met": str(_coerce_bool(raw.get("evidence_standard_met", False))).lower(),
        "evidence_standard_met_reason": str(raw.get("evidence_standard_met_reason", "")).strip() or "Unable to determine.",
        "risk_flags": risk_flags,
        "issue_type": _coerce(raw.get("issue_type", "unknown"), ALLOWED_ISSUE_TYPES, "unknown"),
        "object_part": _coerce(raw.get("object_part", "unknown"), allowed_parts, "unknown"),
        "claim_status": _coerce(raw.get("claim_status", "not_enough_information"), ALLOWED_CLAIM_STATUS, "not_enough_information"),
        "claim_status_justification": str(raw.get("claim_status_justification", "")).strip() or "No justification provided.",
        "supporting_image_ids": _coerce_supporting_ids(raw.get("supporting_image_ids", "none"), valid_image_ids),
        "valid_image": str(_coerce_bool(raw.get("valid_image", True))).lower(),
        "severity": _coerce(raw.get("severity", "unknown"), ALLOWED_SEVERITY, "unknown"),
    }
