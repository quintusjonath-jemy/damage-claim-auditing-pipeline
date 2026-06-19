"""
Loads evidence_requirements.csv and returns the relevant requirement text
for a given claim_object and (optionally) inferred issue family.
"""
import csv


def load_evidence_requirements(csv_path: str) -> list:
    """Returns list of requirement dicts."""
    reqs = []
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                reqs.append(row)
    except FileNotFoundError:
        pass
    return reqs


def get_relevant_requirements(reqs: list, claim_object: str) -> str:
    """
    Return formatted requirement text for the claim_object.
    Includes 'all' requirements + object-specific ones.
    """
    relevant = []
    for r in reqs:
        obj = r.get("claim_object", "").strip().lower()
        if obj == "all" or obj == claim_object.lower():
            relevant.append(
                f"[{r['requirement_id']}] ({r['applies_to']}): {r['minimum_image_evidence']}"
            )
    if not relevant:
        return "The claimed object and relevant part should be clearly visible in at least one submitted image."
    return "\n".join(relevant)
