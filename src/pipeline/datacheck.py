"""Step 3: check collected comments before they are labelled or trained on.

Uses the same rules as the public dataset (src/youtube_data.py): usernames become @user and
links become http, comments that are empty without them are dropped, mostly non-English comments
are dropped, and duplicates (ignoring case and spacing) are dropped, also against comments seen
before (earlier labels, the test split).
"""
from src.youtube_data import dedup_key, keep_language, preprocess, strip_handles_and_links


def check(rows, seen=()):
    """Returns (kept rows with a cleaned 'text', report). seen: dedup keys to drop."""
    seen = set(seen)
    kept, report = [], {"in": len(rows), "empty": 0, "not_english": 0, "duplicate": 0}
    for row in rows:
        text = preprocess(row.get("text") or "")
        if not strip_handles_and_links(text):
            report["empty"] += 1
            continue
        if not keep_language(text):
            report["not_english"] += 1
            continue
        key = dedup_key(text)
        if key in seen:
            report["duplicate"] += 1
            continue
        seen.add(key)
        kept.append({**row, "text": text})
    report["kept"] = len(kept)
    return kept, report
