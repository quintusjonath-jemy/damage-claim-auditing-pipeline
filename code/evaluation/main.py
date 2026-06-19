"""
Evaluation entry point: runs the system on sample_claims.csv (which has expected outputs)
and computes per-field accuracy metrics.

Usage:
    python code/evaluation/main.py [--base-dir .] [--strategy gemini-2.0-flash]
"""
import argparse
import csv
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from agent.claim_processor import process_claim
from agent.user_history import load_user_history, get_user_history
from agent.evidence_checker import load_evidence_requirements, get_relevant_requirements


EVAL_FIELDS = [
    "claim_status",
    "issue_type",
    "object_part",
    "severity",
    "evidence_standard_met",
    "valid_image",
]

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part",
    "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate claim verification system on sample data")
    parser.add_argument("--base-dir", default=".", help="Repo root for image path resolution")
    parser.add_argument("--sample-csv", default="dataset/sample_claims.csv")
    parser.add_argument("--user-history", default="dataset/user_history.csv")
    parser.add_argument("--evidence-reqs", default="dataset/evidence_requirements.csv")
    parser.add_argument("--output-predictions", default="evaluation/sample_predictions.csv")
    parser.add_argument("--output-report", default="evaluation/eval_results.json")
    parser.add_argument("--strategy", default="gemini-2.0-flash", help="Model strategy label for report")
    parser.add_argument("--two-pass", action="store_true", help="Use two-pass reasoning (better accuracy, 2x API calls)")
    parser.add_argument("--triangle-pass", action="store_true", help="Use triangle-pass majority voting (best accuracy, 3x API calls)")
    return parser.parse_args()


def compute_metrics(predictions: list, expected: list) -> dict:
    """Compute per-field exact-match accuracy."""
    results = {}
    n = len(predictions)
    if n == 0:
        return results

    field_matches = {f: 0 for f in EVAL_FIELDS}

    for pred, exp in zip(predictions, expected):
        for field in EVAL_FIELDS:
            p_val = str(pred.get(field, "")).strip().lower()
            e_val = str(exp.get(field, "")).strip().lower()
            if p_val == e_val:
                field_matches[field] += 1

    results["n"] = n
    results["per_field"] = {f: {"correct": field_matches[f], "accuracy": round(field_matches[f] / n, 3)} for f in EVAL_FIELDS}
    total_correct = sum(field_matches.values())
    results["overall_accuracy"] = round(total_correct / (n * len(EVAL_FIELDS)), 3)

    return results


def print_metrics(metrics: dict, strategy: str):
    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS — Strategy: {strategy}")
    print(f"{'='*60}")
    print(f"Total rows: {metrics['n']}")
    print(f"Overall accuracy (all fields): {metrics['overall_accuracy']:.1%}\n")
    print(f"{'Field':<30} {'Correct':>8} {'Accuracy':>10}")
    print("-" * 50)
    for field, data in metrics["per_field"].items():
        print(f"{field:<30} {data['correct']:>8}/{metrics['n']} {data['accuracy']:>9.1%}")
    print(f"{'='*60}\n")


def main():
    args = parse_args()
    base_dir = pathlib.Path(args.base_dir).resolve()

    print(f"[EVAL] Loading sample claims: {args.sample_csv}")
    with open(args.sample_csv, newline="", encoding="utf-8") as f:
        sample_rows = list(csv.DictReader(f))
    print(f"[EVAL] {len(sample_rows)} labeled examples found")

    user_history_data = load_user_history(args.user_history)
    evidence_reqs = load_evidence_requirements(args.evidence_reqs)

    predictions = []
    expected = []
    start_time = time.time()

    # Also track token/timing stats for the report
    call_times = []

    for i, row in enumerate(sample_rows):
        user_id = row.get("user_id", f"row_{i}")
        claim_obj = row.get("claim_object", "unknown")
        print(f"[{i+1}/{len(sample_rows)}] {user_id} ({claim_obj})...")

        user_hist = get_user_history(user_history_data, user_id)
        ev_text = get_relevant_requirements(evidence_reqs, claim_obj)

        t0 = time.time()
        result = process_claim(
            row, user_hist, ev_text, str(base_dir),
            two_pass=args.two_pass, triangle_pass=args.triangle_pass
        )
        call_times.append(time.time() - t0)

        predictions.append(result)
        expected.append(row)

        print(f"  pred={result['claim_status']} | exp={row.get('claim_status', '?')} | sev={result['severity']}")

    elapsed = time.time() - start_time

    # Compute metrics
    metrics = compute_metrics(predictions, expected)
    metrics["strategy"] = args.strategy
    metrics["elapsed_seconds"] = round(elapsed, 1)
    metrics["avg_latency_per_call"] = round(sum(call_times) / len(call_times), 2) if call_times else 0
    metrics["total_calls"] = len(sample_rows)

    print_metrics(metrics, args.strategy)

    # Save predictions CSV
    pathlib.Path(args.output_predictions).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_predictions, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for i, pred in enumerate(predictions):
            row = sample_rows[i]
            output_row = {col: row.get(col, "") for col in ["user_id", "image_paths", "user_claim", "claim_object"]}
            output_row.update(pred)
            writer.writerow({col: output_row.get(col, "") for col in OUTPUT_COLUMNS})
    print(f"[EVAL] Predictions saved to: {args.output_predictions}")

    # Save JSON metrics
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[EVAL] Metrics saved to: {args.output_report}")


if __name__ == "__main__":
    main()
