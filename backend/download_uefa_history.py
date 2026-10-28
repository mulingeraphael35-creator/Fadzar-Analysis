import csv
import os
import time
import requests
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
load_dotenv(ROOT / ".env")

API_KEY = (os.getenv("API_FOOTBALL_KEY") or "").strip()
if not API_KEY:
    raise SystemExit("API_FOOTBALL_KEY is missing from backend/.env")

COMPETITIONS = {
    2: "UEFA Champions League",
    3: "UEFA Europa League",
    848: "UEFA Conference League",
}

FIELDS = [
    "fixture_id", "competition_id", "competition", "season",
    "round", "date_utc", "status", "home_team_id", "home_team",
    "away_team_id", "away_team", "home_goals", "away_goals",
    "home_ht_goals", "away_ht_goals", "venue", "neutral",
]

session = requests.Session()
session.headers.update({"x-apisports-key": API_KEY})

total_saved = 0
failures = 0

for competition_id, competition_name in COMPETITIONS.items():
    for season in (2022, 2023, 2024):
        path = CACHE / f"uefa_{competition_id}_{season}.csv"
        print(f"\n{competition_name} | season {season}")

        try:
            response = session.get(
                "https://v3.football.api-sports.io/fixtures",
                params={
                    "league": competition_id,
                    "season": season,
                    "status": "FT-AET-PEN",
                },
                timeout=25,
            )

            print("HTTP status:", response.status_code)
            if response.status_code != 200:
                print("Season not downloaded; provider returned an error.")
                failures += 1
                continue

            payload = response.json()
            if payload.get("errors"):
                print("Provider reported an error; season skipped.")
                failures += 1
                continue

            matches = payload.get("response", [])
            rows = []

            for match in matches:
                fixture = match.get("fixture") or {}
                league = match.get("league") or {}
                teams = match.get("teams") or {}
                goals = match.get("goals") or {}
                score = match.get("score") or {}
                halftime = score.get("halftime") or {}
                home = teams.get("home") or {}
                away = teams.get("away") or {}

                rows.append({
                    "fixture_id": fixture.get("id"),
                    "competition_id": league.get("id", competition_id),
                    "competition": competition_name,
                    "season": season,
                    "round": league.get("round"),
                    "date_utc": fixture.get("date"),
                    "status": (fixture.get("status") or {}).get("short"),
                    "home_team_id": home.get("id"),
                    "home_team": home.get("name"),
                    "away_team_id": away.get("id"),
                    "away_team": away.get("name"),
                    "home_goals": goals.get("home"),
                    "away_goals": goals.get("away"),
                    "home_ht_goals": halftime.get("home"),
                    "away_ht_goals": halftime.get("away"),
                    "venue": (fixture.get("venue") or {}).get("name"),
                    "neutral": (teams.get("home") or {}).get("winner")
                    if False else fixture.get("neutral"),
                })

            with path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)

            print("Rows saved:", len(rows))
            print("File:", path.name)
            total_saved += len(rows)

        except (requests.RequestException, ValueError, OSError, TypeError) as exc:
            print("Download/save failed:", type(exc).__name__)
            failures += 1

        time.sleep(0.5)

print("\n--- UEFA download summary ---")
print("Total completed matches saved:", total_saved)
print("Competition-season downloads with errors:", failures)
print("Cache folder:", CACHE)
