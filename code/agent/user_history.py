"""
Loads and looks up user_history.csv.
"""
import csv


def load_user_history(csv_path: str) -> dict:
    """Returns a dict keyed by user_id."""
    history = {}
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                uid = row.get("user_id", "").strip()
                if uid:
                    history[uid] = row
    except FileNotFoundError:
        pass
    return history


def get_user_history(history: dict, user_id: str) -> dict:
    """Return user history row or empty dict."""
    return history.get(user_id, {})
