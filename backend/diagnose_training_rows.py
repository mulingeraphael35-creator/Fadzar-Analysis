
import sys
from collections import Counter

sys.path.insert(0, "backend")
import app

matches = app.load_all_matches()

print("Raw matches loaded:", len(matches), flush=True)
print("Half-corpus target:", round(len(matches) / 2), flush=True)

eligible = [
    m for m in matches
    if m.get("date")
    and m.get("date_text")
    and m.get("result") in ("H", "D", "A")
]

print("Matches with valid date and result:", len(eligible), flush=True)
print("Building chronological features; no models are being fitted...", flush=True)

X, y, dates = app.make_training_data(eligible, max_rows=1000000)

print("Generated eligible feature rows:", len(X), flush=True)
print("Outcome classes:", dict(Counter(y)), flush=True)

if dates:
    print("Feature date range:", min(dates), "to", max(dates), flush=True)