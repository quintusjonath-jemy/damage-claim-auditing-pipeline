"""
Core claim processor: loads images, calls Gemini VLM, returns structured output.
Uses the new google-genai SDK (google.genai).

Improvements:
- Structured JSON schema (response_mime_type + response_schema) eliminates parse errors
- Two-pass reasoning: visual description first (unbiased), then comparison with claim
- 4-model fallback chain for resilience
"""
import json
import os
import time
import pathlib

from google import genai
from google.genai import types

from .prompt_builder import (
    SYSTEM_PROMPT,
    build_user_prompt,
    build_visual_description_prompt,
    build_comparison_prompt,
)
from .output_validator import validate_output


# ── Model configuration ─────────────────────────────────────────────────────
PRIMARY_MODEL  = "gemini-2.5-flash"       # best model — for single/two-pass
FALLBACK_MODEL = "gemini-3.1-flash-lite"

# Full priority chain — tried in order on failure
# NOTE: gemini-flash-latest and gemini-3.5-flash do NOT support JSON schema output
# NOTE: gemini-2.0-flash / gemini-2.5-pro have quota exhausted on free tier
MODELS_PRIORITY = [
    "gemini-2.5-flash",         # best vision quality — single/two-pass primary
    "gemini-3.1-flash-lite",    # triangle voter 1 — latest lite, no TPM issues
    "gemini-2.5-flash-lite",    # triangle voter 2 — 2.5 lite
    "gemini-flash-lite-latest", # triangle voter 3 — reliable lite fallback
]

# Triangle pass uses 3 DIFFERENT lite models (no gemini-2.5-flash TPM dependency).
# All three are confirmed to support JSON schema and run without TPM issues.
TRIANGLE_MODELS = [
    "gemini-3.1-flash-lite",    # voter 1
    "gemini-2.5-flash-lite",    # voter 2
    "gemini-flash-lite-latest", # voter 3
]

MAX_RETRIES      = 3
RETRY_DELAYS     = [2, 5, 15]   # exponential backoff seconds
INTER_CALL_DELAY = 1.5           # seconds between calls (rate limit buffer)

# Image search prefixes — tried in order when a path is not found directly
IMAGE_SEARCH_PREFIXES = ["", "dataset/", "dataset"]

# ── Structured output JSON schema ────────────────────────────────────────────
# Forces the model to output valid enum values — eliminates parse errors entirely
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence_standard_met": {"type": "boolean"},
        "evidence_standard_met_reason": {"type": "string"},
        "risk_flags": {"type": "string"},
        "issue_type": {
            "type": "string",
            "enum": [
                "dent", "scratch", "crack", "glass_shatter", "broken_part",
                "missing_part", "torn_packaging", "crushed_packaging",
                "water_damage", "stain", "none", "unknown"
            ]
        },
        "object_part": {"type": "string"},
        "claim_status": {
            "type": "string",
            "enum": ["supported", "contradicted", "not_enough_information"]
        },
        "claim_status_justification": {"type": "string"},
        "supporting_image_ids": {"type": "string"},
        "valid_image": {"type": "boolean"},
        "severity": {
            "type": "string",
            "enum": ["none", "low", "medium", "high", "unknown"]
        }
    },
    "required": [
        "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
        "issue_type", "object_part", "claim_status", "claim_status_justification",
        "supporting_image_ids", "valid_image", "severity"
    ]
}


def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "No Gemini API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY "
            "in your environment or .env file."
        )
    return genai.Client(api_key=api_key)


def _resolve_image_path(image_path: str, base_dir: str) -> pathlib.Path | None:
    """Try several prefixes to locate the image file."""
    base = pathlib.Path(base_dir)
    for prefix in IMAGE_SEARCH_PREFIXES:
        candidate = base / prefix / image_path.strip()
        if candidate.exists():
            return candidate
    return None


def _load_image_bytes(image_path: str, base_dir: str) -> tuple[bytes, str] | tuple[None, None]:
    resolved = _resolve_image_path(image_path, base_dir)
    if resolved is None:
        return None, None
    with open(resolved, "rb") as f:
        data = f.read()
    suffix = resolved.suffix.lower()
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".webp": "image/webp"}.get(suffix, "image/jpeg")
    return data, mime


def _make_content(image_parts: list, text_prompt: str) -> list:
    """Build a single-turn content list (images + text as one user message)."""
    parts = list(image_parts) + [types.Part.from_text(text=text_prompt)]
    return [types.Content(role="user", parts=parts)]


def _call_gemini(
    client: genai.Client,
    model_name: str,
    image_parts: list,
    text_prompt: str,
    use_json_schema: bool = True,
) -> str:
    """Call Gemini and return response text. Uses structured JSON schema by default."""
    config_kwargs = dict(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.1,
        max_output_tokens=2048,
    )
    if use_json_schema:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = RESPONSE_SCHEMA

    response = client.models.generate_content(
        model=model_name,
        contents=_make_content(image_parts, text_prompt),
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return response.text


def _call_gemini_text_only(
    client: genai.Client,
    model_name: str,
    image_parts: list,
    text_prompt: str,
) -> str:
    """Call Gemini for plain text response (used in two-pass visual description step)."""
    response = client.models.generate_content(
        model=model_name,
        contents=_make_content(image_parts, text_prompt),
        config=types.GenerateContentConfig(
            system_instruction="You are a careful visual inspector. Describe only what you see in the images.",
            temperature=0.1,
            max_output_tokens=512,
        ),
    )
    return response.text


def _call_with_retry(
    client: genai.Client,
    image_parts: list,
    text_prompt: str,
    use_json_schema: bool = True,
) -> str | None:
    """Try all models in priority order with retry/backoff. Returns response text or None."""
    models_to_try = MODELS_PRIORITY
    model_idx = 0

    for attempt in range(MAX_RETRIES * len(models_to_try)):
        try:
            model = models_to_try[model_idx]
            result = _call_gemini(client, model, image_parts, text_prompt, use_json_schema)
            return result
        except Exception as e:
            err_str = str(e)
            is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower()
            is_unavailable = "503" in err_str or "UNAVAILABLE" in err_str
            print(f"  [ERROR attempt {attempt+1}/{MAX_RETRIES * len(models_to_try)}] {err_str[:140]}")
            if is_rate_limit:
                wait = RETRY_DELAYS[min(attempt % MAX_RETRIES, len(RETRY_DELAYS) - 1)]
                print(f"  [RATE LIMIT] Waiting {wait}s...")
                time.sleep(wait)
            elif is_unavailable and attempt % MAX_RETRIES < MAX_RETRIES - 1:
                print(f"  [UNAVAILABLE] Waiting 3s before retry...")
                time.sleep(3)
            elif model_idx < len(models_to_try) - 1:
                model_idx += 1
                print(f"  [FALLBACK] Switching to {models_to_try[model_idx]}")
            else:
                if attempt < MAX_RETRIES * len(models_to_try) - 1:
                    time.sleep(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)])
    return None


def _parse_response(raw: str) -> dict | None:
    """Parse JSON from model response, handling any remaining markdown fences."""
    if raw is None:
        return None
    text = raw.strip()
    # Strip markdown fences if present (shouldn't happen with JSON schema mode)
    if text.startswith("```"):
        import re
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"  [PARSE ERROR] {e} | Raw: {text[:200]}")
        return None


def process_claim(
    claim_row: dict,
    user_history: dict,
    evidence_req_text: str,
    base_dir: str,
    two_pass: bool = False,
    triangle_pass: bool = False,
) -> dict:
    """
    Process a single claim row.

    Args:
        claim_row: dict from claims.csv
        user_history: dict for this user (may be empty)
        evidence_req_text: formatted evidence requirements string
        base_dir: root directory for resolving image paths
        two_pass: visual description first, then comparison (2x API calls)
        triangle_pass: 3 models vote, majority wins (3x API calls, best accuracy)
    """
    client = _get_client()

    image_paths_raw = claim_row.get("image_paths", "")
    image_path_list = [p.strip() for p in image_paths_raw.split(";") if p.strip()]
    image_ids = [p.split("/")[-1].rsplit(".", 1)[0] for p in image_path_list]

    # Load images
    image_parts = []
    loaded_ids = []
    for path, img_id in zip(image_path_list, image_ids):
        data, mime = _load_image_bytes(path, base_dir)
        if data is not None:
            image_parts.append(types.Part.from_bytes(data=data, mime_type=mime))
            loaded_ids.append(img_id)
        else:
            print(f"  [WARN] Image not found: {path}")

    # ── Choose strategy ──────────────────────────────────────────────────────
    text_prompt = build_user_prompt(claim_row, user_history, evidence_req_text)

    if triangle_pass and image_parts:
        raw_json = _triangle_pass(client, claim_row, image_parts, text_prompt, user_history, evidence_req_text)
    elif two_pass and image_parts:
        raw_json = _two_pass(client, claim_row, image_parts, user_history, evidence_req_text)
    else:
        raw_text = _call_with_retry(client, image_parts, text_prompt, use_json_schema=True)
        raw_json = _parse_response(raw_text)

    if raw_json is None:
        return _fallback_output("Model call failed after all retries.")

    # Merge user history risk flags
    user_hist_flags = (user_history or {}).get("history_flags", "none")
    if user_hist_flags and user_hist_flags.lower() != "none":
        existing_flags = raw_json.get("risk_flags", "none")
        merged = _merge_flags(existing_flags, user_hist_flags)
        if "user_history_risk" in merged:
            merged = _merge_flags(merged, "manual_review_required")
        raw_json["risk_flags"] = merged

    validated = validate_output(raw_json, claim_row.get("claim_object", "car"), loaded_ids or image_ids)
    time.sleep(INTER_CALL_DELAY)
    return validated


def _triangle_pass(
    client: genai.Client,
    claim_row: dict,
    image_parts: list,
    text_prompt: str,
    user_history: dict,
    evidence_req_text: str,
) -> dict | None:
    """
    Triangle pass: call 3 different models, majority vote decides each field.

    Voting fields (majority wins):
        claim_status, issue_type, severity, object_part,
        evidence_standard_met, valid_image

    Union fields (any model flagging it → include):
        risk_flags, supporting_image_ids

    Text fields: taken from the model that agreed most with the majority
    """
    VOTE_FIELDS   = ["claim_status", "issue_type", "severity", "object_part",
                     "evidence_standard_met", "valid_image"]
    UNION_FIELDS  = ["risk_flags", "supporting_image_ids"]
    TEXT_FIELDS   = ["evidence_standard_met_reason", "claim_status_justification"]

    print(f"  [TRIANGLE] Using models: {TRIANGLE_MODELS}")

    responses = []
    for model in TRIANGLE_MODELS:
        try:
            raw = _call_gemini(client, model, image_parts, text_prompt, use_json_schema=True)
            parsed = _parse_response(raw)
            if parsed:
                responses.append((model, parsed))
                print(f"  [TRIANGLE] {model}: status={parsed.get('claim_status','?')} | issue={parsed.get('issue_type','?')} | sev={parsed.get('severity','?')}")
            else:
                print(f"  [TRIANGLE] {model}: parse failed")
        except Exception as e:
            err = '429' if '429' in str(e) else ('503' if '503' in str(e) else 'ERR')
            print(f"  [TRIANGLE] {model}: [{err}] {str(e)[:60]}")
        time.sleep(INTER_CALL_DELAY)

    if not responses:
        return None
    if len(responses) == 1:
        return responses[0][1]   # Only one succeeded — use it

    # ── Majority vote on each VOTE_FIELD ────────────────────────────────────
    from collections import Counter
    result = {}
    model_agreement_score = {model: 0 for model, _ in responses}

    for field in VOTE_FIELDS:
        values = [(model, r.get(field, "unknown")) for model, r in responses]
        counts = Counter(v for _, v in values)
        winner, winner_count = counts.most_common(1)[0]
        result[field] = winner
        # Track which models agreed with the majority
        for model, val in values:
            if val == winner:
                model_agreement_score[model] += 1

    # ── Union on risk_flags ──────────────────────────────────────────────────
    all_flags = []
    for _, r in responses:
        raw_flags = r.get("risk_flags", "none")
        for f in str(raw_flags).split(";"):
            f = f.strip().lower()
            if f and f != "none" and f not in all_flags:
                all_flags.append(f)
    result["risk_flags"] = ";".join(all_flags) if all_flags else "none"

    # ── Union on supporting_image_ids ────────────────────────────────────────
    all_img_ids = []
    for _, r in responses:
        raw_ids = r.get("supporting_image_ids", "none")
        for img in str(raw_ids).split(";"):
            img = img.strip()
            if img and img != "none" and img not in all_img_ids:
                all_img_ids.append(img)
    result["supporting_image_ids"] = ";".join(all_img_ids) if all_img_ids else "none"

    # ── Text fields from best-agreement model ────────────────────────────────
    best_model = max(model_agreement_score, key=model_agreement_score.get)
    best_response = next(r for m, r in responses if m == best_model)
    for field in TEXT_FIELDS:
        result[field] = best_response.get(field, "")

    agree_counts = {m: s for m, s in model_agreement_score.items()}
    print(f"  [TRIANGLE] Agreement scores: {agree_counts} | Best: {best_model}")
    return result


def _two_pass(
    client: genai.Client,
    claim_row: dict,
    image_parts: list,
    user_history: dict,
    evidence_req_text: str,
) -> dict | None:
    """
    Two-pass reasoning:
    Pass 1: Get unbiased visual description (no claim context)
    Pass 2: Compare visual description with user claim → structured JSON decision
    """
    # Pass 1 — visual description only
    visual_prompt = build_visual_description_prompt(claim_row)
    try:
        visual_text = _call_gemini_text_only(
            client, MODELS_PRIORITY[0], image_parts, visual_prompt
        )
        print(f"  [2-PASS] Visual: {visual_text[:80].strip()}...")
    except Exception as e:
        print(f"  [2-PASS] Pass 1 failed: {e}. Falling back to single-pass.")
        text_prompt = build_user_prompt(claim_row, user_history, evidence_req_text)
        raw_text = _call_with_retry(client, image_parts, text_prompt, use_json_schema=True)
        return _parse_response(raw_text)

    time.sleep(INTER_CALL_DELAY)

    # Pass 2 — comparison with claim using structured JSON
    comparison_prompt = build_comparison_prompt(claim_row, visual_text, user_history, evidence_req_text)
    raw_text = _call_with_retry(client, image_parts, comparison_prompt, use_json_schema=True)
    return _parse_response(raw_text)


def _merge_flags(existing: str, new_flags: str) -> str:
    all_flags = []
    for f in (existing or "").split(";") + (new_flags or "").split(";"):
        f = f.strip().lower()
        if f and f != "none" and f not in all_flags:
            all_flags.append(f)
    return ";".join(all_flags) if all_flags else "none"


def _fallback_output(reason: str) -> dict:
    return {
        "evidence_standard_met": "false",
        "evidence_standard_met_reason": f"Processing error: {reason}",
        "risk_flags": "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": f"Could not process claim: {reason}",
        "supporting_image_ids": "none",
        "valid_image": "false",
        "severity": "unknown",
    }
