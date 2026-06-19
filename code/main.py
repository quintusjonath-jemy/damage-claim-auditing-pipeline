"""
Main entry point for the damage claim verification system.

Usage:
    python code/main.py [--input dataset/claims.csv] [--output output.csv] [--base-dir .]

Environment:
    GEMINI_API_KEY or GOOGLE_API_KEY must be set (or in .env file).
"""
import argparse
import csv
import os
import pathlib
import sys
import time

# Allow running from repo root
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from agent.claim_processor import process_claim
from agent.user_history import load_user_history, get_user_history
from agent.evidence_checker import load_evidence_requirements, get_relevant_requirements

# ── Required output columns in order ────────────────────────────────────────
OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part",
    "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Damage claim verification agent")
    parser.add_argument("--input", default="dataset/claims.csv", help="Input claims CSV")
    parser.add_argument("--output", default="output.csv", help="Output predictions CSV")
    parser.add_argument("--base-dir", default=".", help="Base directory for resolving image paths")
    parser.add_argument("--user-history", default="dataset/user_history.csv")
    parser.add_argument("--evidence-reqs", default="dataset/evidence_requirements.csv")
    parser.add_argument("--start-from", type=int, default=0, help="Row index to start from (for resume)")
    parser.add_argument("--dry-run", action="store_true", help="Print prompt only, don't call API")
    parser.add_argument("--two-pass", action="store_true", help="Use two-pass reasoning (better accuracy, 2x API calls)")
    parser.add_argument("--triangle-pass", action="store_true", help="Use triangle-pass majority voting (best accuracy, 3x API calls)")
    return parser.parse_args()


def read_claims(csv_path: str) -> list:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_output(rows: list, output_path: str, append: bool = False):
    mode = "a" if append else "w"
    write_header = not append or not pathlib.Path(output_path).exists()
    with open(output_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})


def main():
    args = parse_args()
    base_dir = pathlib.Path(args.base_dir).resolve()

    print(f"[INFO] Loading claims from: {args.input}")
    claims = read_claims(args.input)
    print(f"[INFO] Total claims: {len(claims)}")

    print(f"[INFO] Loading user history from: {args.user_history}")
    user_history_data = load_user_history(args.user_history)

    print(f"[INFO] Loading evidence requirements from: {args.evidence_reqs}")
    evidence_reqs = load_evidence_requirements(args.evidence_reqs)

    start_idx = args.start_from
    output_path = args.output

    # If resuming, don't overwrite existing rows
    if start_idx > 0:
        print(f"[INFO] Resuming from row {start_idx}")

    start_time = time.time()
    processed = 0
    errors = 0

    for i, claim_row in enumerate(claims):
        if i < start_idx:
            continue

        user_id = claim_row.get("user_id", f"row_{i}")
        claim_obj = claim_row.get("claim_object", "unknown")
        print(f"\n[{i+1}/{len(claims)}] Processing {user_id} ({claim_obj})...")

        if args.dry_run:
            from agent.prompt_builder import build_user_prompt
            user_hist = get_user_history(user_history_data, user_id)
            ev_text = get_relevant_requirements(evidence_reqs, claim_obj)
            print(build_user_prompt(claim_row, user_hist, ev_text)[:500])
            continue

        try:
            user_hist = get_user_history(user_history_data, user_id)
            ev_text = get_relevant_requirements(evidence_reqs, claim_obj)
            result = process_claim(
                claim_row, user_hist, ev_text, str(base_dir),
                two_pass=args.two_pass, triangle_pass=args.triangle_pass
            )

            # Build output row
            output_row = {col: claim_row.get(col, "") for col in ["user_id", "image_paths", "user_claim", "claim_object"]}
            output_row.update(result)

            # Write immediately (one row at a time for crash safety)
            write_output([output_row], output_path, append=(i > start_idx or start_idx > 0))

            processed += 1
            print(f"  ✓ status={result['claim_status']} | severity={result['severity']} | flags={result['risk_flags']}")

        except KeyboardInterrupt:
            print(f"\n[INTERRUPTED] Processed {processed} rows. Resume with --start-from {i}")
            sys.exit(0)
        except Exception as e:
            errors += 1
            print(f"  ✗ Error: {e}")
            # Write fallback row
            from agent.claim_processor import _fallback_output
            image_ids = [p.split("/")[-1].rsplit(".", 1)[0] for p in claim_row.get("image_paths", "").split(";") if p.strip()]
            fallback = _fallback_output(claim_row, image_ids, str(e))
            output_row = {col: claim_row.get(col, "") for col in ["user_id", "image_paths", "user_claim", "claim_object"]}
            output_row.update(fallback)
            write_output([output_row], output_path, append=(i > start_idx or start_idx > 0))

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"[DONE] Processed {processed} claims, {errors} errors in {elapsed:.1f}s")
    print(f"[OUT] Results written to: {output_path}")


if __name__ == "__main__":
    main()
