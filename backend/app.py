"""
MatchIQ Flask backend
Free historical data source: Football-Data.co.uk

Features:
- Multi-fixture analysis (up to 30 fixtures; supports 15-match jackpot slips)
- Team lookup across supported leagues
- Poisson, Dixon-Coles, Elo, time-weighted form, fuzzy logic,
  historical result-trend intelligence, Gradient Boosting, Logistic Regression,
  probability adjustment, and ensemble predictions
- Local CSV cache to reduce repeat downloads
- Existing-style endpoints: /api/health, /api/leagues, /api/data-status,
  /api/analyse, /api/team-analytics, /api/team-performance

Run from the backend folder:
    python app.py
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

load_dotenv()

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False
    GaussianNB = None


load_dotenv(Path(__file__).resolve().parent / ".env")

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

DATA_SOURCE = "https://www.football-data.co.uk"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Football-Data.co.uk country folders and league CSV codes.
LEAGUES = {
    "England Premier League": ("E0", "eng"),
    "England Championship": ("E1", "eng"),
    "England League One": ("E2", "eng"),
    "England League Two": ("E3", "eng"),
    "Scotland Premiership": ("SC0", "sco"),
    "Germany Bundesliga": ("D1", "ger"),
    "Germany Bundesliga 2": ("D2", "ger"),
    "Italy Serie A": ("I1", "ita"),
    "Italy Serie B": ("I2", "ita"),
    "Spain La Liga": ("SP1", "esp"),
    "Spain La Liga 2": ("SP2", "esp"),
    "France Ligue 1": ("F1", "fra"),
    "France Ligue 2": ("F2", "fra"),
    "Netherlands Eredivisie": ("N1", "ned"),
    "Portugal Primeira Liga": ("P1", "por"),
    "Belgium First Division A": ("B1", "bel"),
    "Turkey Super Lig": ("T1", "tur"),
    "Greece Super League": ("G1", "gre"),
}

# Season codes from 2015/16 through 2026/27. Missing future/incomplete
# files are safely skipped by the downloader.
SEASONS = [
    f"{year % 100:02d}{(year + 1) % 100:02d}"
    for year in range(2015, 2027)
]
REQUEST_TIMEOUT = 8
MAX_WORKERS = 6
DATA_LOCK = threading.Lock()
MODEL_LOCK = threading.Lock()
DATA_CACHE = None
DATA_CACHE_AT = 0.0
DATA_CACHE_TTL = 60 * 20
ML_MODEL = None  # Gradient Boosting model
LR_MODEL = None  # Logistic Regression model
NB_MODEL = None  # Gaussian Naive Bayes model
STACK_MODEL = None  # Meta-classifier trained on chronological out-of-fold predictions
STACK_BASE_MODELS = None
ML_MODEL_SIGNATURE = None
ML_MODEL_MATCHES = None
ML_BASE_RATES = {"H": 0.45, "D": 0.27, "A": 0.28}
ML_TEMPERATURE = 1.0
ML_STATUS = "not trained"


def safe_float(value, default=None):
    try:
        if value is None or str(value).strip() == "":
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def normalize_team(name):
    """Normalize team names, including common European accent variations."""
    if not name:
        return ""
    import unicodedata
    value = str(name).lower().strip()
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    value = value.replace("&", " and ")
    # Known spelling variant: FC Bayern M?nchen / Bayern Munich.
    value = re.sub(r"\bbayern munchen\b", "bayern munich", value)
    value = re.sub(r"\b(fc|afc|cf|sc|ac|club)\b", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def parse_match_date(value):
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    value = str(value).strip()
    for fmt in ("%d/%m/%y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(value, fmt)
            if fmt == "%d/%m/%y" and dt.year > datetime.now().year + 1:
                dt = dt.replace(year=dt.year - 100)
            return dt
        except ValueError:
            pass
    return None


def clean_row(row, league_name, season):
    # Football-Data headers can contain BOMs or extra whitespace.
    row = {(str(k).replace("\ufeff", "").strip() if k is not None else ""):
           (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
    date = parse_match_date(row.get("Date"))
    home = row.get("HomeTeam") or row.get("Home Team")
    away = row.get("AwayTeam") or row.get("Away Team")
    hg = safe_float(row.get("FTHG"))
    ag = safe_float(row.get("FTAG"))
    # Invalid dates are rejected rather than assigned a fake 1900 date, which
    # would otherwise contaminate chronological features and model evaluation.
    if not home or not away or hg is None or ag is None or date is None:
        return None
    hg, ag = int(hg), int(ag)
    result = row.get("FTR")
    # Football-Data commonly lacks xG. Accept common aliases when a CSV/provider
    # supplies them; None means genuine xG is unavailable, not zero.
    def first_number(*keys):
        for key in keys:
            value = safe_float(row.get(key))
            if value is not None and value >= 0:
                return value
        return None
    home_xg = first_number("HxG", "HomeXG", "Home xG", "home_xg", "xG_Home")
    away_xg = first_number("AxG", "AwayXG", "Away xG", "away_xg", "xG_Away")
    home_sot = first_number("HST", "HomeShotsOnTarget", "home_shots_on_target")
    away_sot = first_number("AST", "AwayShotsOnTarget", "away_shots_on_target")
    home_shots = first_number("HS", "HomeShots", "home_shots")
    away_shots = first_number("AS", "AwayShots", "away_shots")
    if result not in ("H", "D", "A"):
        result = "H" if hg > ag else "A" if ag > hg else "D"
    return {
        "date": date or datetime(1900, 1, 1),
        "date_text": date.strftime("%Y-%m-%d") if date else "",
        "home": str(home).strip(),
        "away": str(away).strip(),
        "home_key": normalize_team(home),
        "away_key": normalize_team(away),
        "home_goals": hg,
        "away_goals": ag,
        "home_xg": home_xg,
        "away_xg": away_xg,
        "home_shots_on_target": home_sot,
        "away_shots_on_target": away_sot,
        "home_shots": home_shots,
        "away_shots": away_shots,
        "result": result,
        "league": league_name,
        "season": season,
    }


def fetch_one_csv(item):
    league_name, code, country, season = item
    filename = CACHE_DIR / f"{country}_{code}_{season}.csv"
    raw_text = None

    # Prefer cached CSVs; refresh them after 24 hours.
    try:
        if filename.exists() and (time.time() - filename.stat().st_mtime) < 86400:
            raw_text = filename.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        raw_text = None

    if raw_text is None:
        url = f"{DATA_SOURCE}/mmz4281/{season}/{code}.csv"
        try:
            response = requests.get(
                url,
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": "MatchIQ/1.0 (historical football analysis)"},
            )
            if response.status_code != 200 or not response.text.strip():
                return []
            raw_text = response.content.decode("utf-8-sig", errors="replace")
            # Avoid caching HTML/error pages as CSV.
            if "HomeTeam" not in raw_text[:5000] and "Home Team" not in raw_text[:5000]:
                return []
            try:
                filename.write_text(raw_text, encoding="utf-8")
            except OSError:
                pass
        except requests.RequestException:
            # Use stale cache if present.
            try:
                if filename.exists():
                    raw_text = filename.read_text(encoding="utf-8-sig", errors="replace")
                else:
                    return []
            except OSError:
                return []

    try:
        reader = csv.DictReader(io.StringIO(raw_text))
        matches = []
        for row in reader:
            item_row = clean_row(row, league_name, season)
            if item_row:
                matches.append(item_row)
        return matches
    except Exception:
        return []


def load_all_matches(force=False):
    global DATA_CACHE, DATA_CACHE_AT
    with DATA_LOCK:
        if (not force and DATA_CACHE is not None
                and time.time() - DATA_CACHE_AT < DATA_CACHE_TTL):
            return DATA_CACHE

    jobs = [
        (league_name, code, country, season)
        for league_name, (code, country) in LEAGUES.items()
        for season in SEASONS
    ]
    collected = []
    # Bounded parallel downloads are much quicker than fetching every file serially.
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(fetch_one_csv, job) for job in jobs]
        for future in as_completed(futures):
            try:
                collected.extend(future.result())
            except Exception:
                continue

    # Deduplicate rows and keep chronological order.
    seen = set()
    unique = []
    for m in collected:
        key = (m["league"], m["date_text"], m["home_key"], m["away_key"],
               m["home_goals"], m["away_goals"])
        if key not in seen:
            seen.add(key)
            unique.append(m)
    unique.sort(key=lambda m: m["date"])
    with DATA_LOCK:
        DATA_CACHE = unique
        DATA_CACHE_AT = time.time()
    return unique


def matches_for_league(matches, league_name=None):
    if not league_name or league_name.lower() in ("all", "all leagues", "any"):
        return matches
    wanted = league_name.lower().strip()
    return [m for m in matches if m["league"].lower() == wanted]


def team_name_matches(name, matches):
    key = normalize_team(name)
    names = {}
    for m in matches:
        names.setdefault(m["home_key"], m["home"])
        names.setdefault(m["away_key"], m["away"])
    if key in names:
        return names[key]
    if not key:
        return None
    # Conservative substring fallback for punctuation or minor naming differences.
    candidates = [(k, v) for k, v in names.items() if key in k or k in key]
    if len(candidates) == 1:
        return candidates[0][1]
    # Similarity matching if the best candidate is clearly better than the rest.
    try:
        from difflib import SequenceMatcher
        ranked = sorted(
            ((SequenceMatcher(None, key, k).ratio(), v) for k, v in names.items()),
            reverse=True,
        )
        if ranked and ranked[0][0] >= 0.88:
            if len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.05:
                return ranked[0][1]
    except Exception:
        pass
    return None


def get_team_history(team_name, matches):
    key = normalize_team(team_name)
    history = []
    for m in matches:
        if m["home_key"] == key:
            history.append({
                **m, "gf": m["home_goals"], "ga": m["away_goals"],
                "venue": "home", "opponent": m["away"],
                "xgf": m.get("home_xg"), "xga": m.get("away_xg"),
                "sot_for": m.get("home_shots_on_target"),
                "sot_against": m.get("away_shots_on_target"),
                "points": 3 if m["result"] == "H" else 1 if m["result"] == "D" else 0,
                "outcome": "W" if m["result"] == "H" else "D" if m["result"] == "D" else "L",
            })
        elif m["away_key"] == key:
            history.append({
                **m, "gf": m["away_goals"], "ga": m["home_goals"],
                "venue": "away", "opponent": m["home"],
                "xgf": m.get("away_xg"), "xga": m.get("home_xg"),
                "sot_for": m.get("away_shots_on_target"),
                "sot_against": m.get("home_shots_on_target"),
                "points": 3 if m["result"] == "A" else 1 if m["result"] == "D" else 0,
                "outcome": "W" if m["result"] == "A" else "D" if m["result"] == "D" else "L",
            })
    return history


def weighted_average(values, weights, default):
    if not values:
        return default
    total_weight = sum(weights)
    if total_weight <= 0:
        return sum(values) / len(values)
    return sum(v * w for v, w in zip(values, weights)) / total_weight


def team_form_stats(team_name, matches, limit=12, time_weighted=False):
    history = get_team_history(team_name, matches)
    recent = history[-limit:]
    if not recent:
        return {
            "matches": 0, "wins": 0, "draws": 0, "losses": 0,
            "points_per_game": 1.0, "goals_for": 1.25, "goals_against": 1.25,
            "goal_difference": 0.0, "win_rate": 0.33, "form": "N/A",
        }
    if time_weighted:
        # Most recent match receives the largest weight.
        weights = [math.exp(-0.12 * (len(recent) - 1 - i)) for i in range(len(recent))]
        gf = weighted_average([x["gf"] for x in recent], weights, 1.25)
        ga = weighted_average([x["ga"] for x in recent], weights, 1.25)
        ppg = weighted_average([x["points"] for x in recent], weights, 1.0)
    else:
        gf = sum(x["gf"] for x in recent) / len(recent)
        ga = sum(x["ga"] for x in recent) / len(recent)
        ppg = sum(x["points"] for x in recent) / len(recent)
    wins = sum(x["outcome"] == "W" for x in recent)
    draws = sum(x["outcome"] == "D" for x in recent)
    losses = sum(x["outcome"] == "L" for x in recent)
    return {
        "matches": len(recent),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points_per_game": round(ppg, 3),
        "goals_for": round(gf, 3),
        "goals_against": round(ga, 3),
        "goal_difference": round(gf - ga, 3),
        "win_rate": round(wins / len(recent), 3),
        "form": "".join(x["outcome"] for x in recent[-5:]),
    }



def result_trend_analysis(team_name, matches, max_pattern=4):
    """Estimate a team's next W/D/L from historical result-sequence transitions.

    Only matches passed to this function are considered. Callers must pass the
    pre-kickoff, date-filtered history to prevent future-result leakage.
    Pattern probabilities use Laplace smoothing and fall back to shorter
    patterns when an exact longer sequence has too few historical examples.
    """
    history = get_team_history(team_name, matches)
    history.sort(key=lambda item: item.get("date") or datetime(1900, 1, 1))
    sequence = [item.get("outcome", "D") for item in history]
    recent = "".join(sequence[-5:])

    if len(sequence) >= 4 and all(sequence[-i] != sequence[-i - 1]
                                  for i in range(1, 4)) and "D" not in sequence[-4:]:
        pattern_type = "alternating"
    elif len(sequence) >= 3 and len(set(sequence[-3:])) == 1:
        pattern_type = "result streak"
    elif len(sequence) >= 3 and sequence[-1] == sequence[-2]:
        pattern_type = "repeated result"
    else:
        pattern_type = "mixed form"

    chosen_pattern = ""
    counts = {"W": 0, "D": 0, "L": 0}
    n = len(sequence)
    for width in range(min(max_pattern, n - 1), 1, -1):
        pattern = sequence[-width:]
        found = {"W": 0, "D": 0, "L": 0}
        # A match must have a known next result and start before the current pattern.
        for start in range(0, max(0, n - width)):
            if sequence[start:start + width] == pattern:
                next_index = start + width
                if next_index < n and start < n - width:
                    found[sequence[next_index]] += 1
        if sum(found.values()) >= 3:
            chosen_pattern, counts = "".join(pattern), found
            break

    sample_count = sum(counts.values())
    # A neutral, smoothed prior avoids declaring a pattern predictive with no data.
    probs = {outcome: (counts[outcome] + 1.0) / (sample_count + 3.0)
             for outcome in ("W", "D", "L")}
    next_result = max(probs, key=probs.get)
    confidence = round(probs[next_result] * 100, 1)
    return {
        "team": team_name,
        "recent_sequence": recent or "N/A",
        "pattern_type": pattern_type,
        "matched_pattern": chosen_pattern or (recent[-2:] if len(recent) >= 2 else recent),
        "historical_examples": sample_count,
        "next_result_probabilities": {key: round(value * 100, 1)
                                       for key, value in probs.items()},
        "most_likely_next_result": next_result,
        "estimated_probability_pct": confidence,
        "evidence_level": "moderate" if sample_count >= 10 else "limited" if sample_count >= 3 else "very limited",
        "note": "Sequence-based historical estimate; not a guarantee. Use with team strength and match context.",
    }


def result_trend_prediction(home, away, matches):
    """Translate team-perspective W/D/L trend estimates into match H/D/A probabilities."""
    home_trend = result_trend_analysis(home, matches)
    away_trend = result_trend_analysis(away, matches)
    hp = home_trend["next_result_probabilities"]
    ap = away_trend["next_result_probabilities"]

    # Home-team W -> home win; away-team W -> away win. Average both views.
    probs = {
        "1": (hp["W"] + ap["L"]) / 200.0,
        "X": (hp["D"] + ap["D"]) / 200.0,
        "2": (hp["L"] + ap["W"]) / 200.0,
    }
    return normalize_probs(probs), {"home": home_trend, "away": away_trend}


def league_goal_averages(matches):
    if not matches:
        return 1.35, 1.10, 0.27
    avg_home = sum(m["home_goals"] for m in matches) / len(matches)
    avg_away = sum(m["away_goals"] for m in matches) / len(matches)
    draw_rate = sum(m["result"] == "D" for m in matches) / len(matches)
    return max(0.2, avg_home), max(0.2, avg_away), min(0.45, max(0.15, draw_rate))


def estimate_expected_goals(home, away, matches, weighted=False):
    """Estimate goal rates using overall form plus venue-specific history.

    If true xG columns exist, use their rolling venue averages; otherwise use
    goals scored/conceded as a proxy and report coverage separately in API output.
    """
    avg_home, avg_away, _ = league_goal_averages(matches)
    hs = get_team_history(home, matches)
    aws = get_team_history(away, matches)
    hs.sort(key=lambda x: x["date"])
    aws.sort(key=lambda x: x["date"])
    h_overall = hs[-12:]
    a_overall = aws[-12:]
    h_venue = [x for x in hs if x["venue"] == "home"][-8:]
    a_venue = [x for x in aws if x["venue"] == "away"][-8:]

    def rate(items, field, fallback):
        if not items:
            return fallback
        if weighted:
            weights = [math.exp(-0.12 * (len(items) - 1 - i)) for i in range(len(items))]
            return weighted_average([x[field] for x in items], weights, fallback)
        return sum(x[field] for x in items) / len(items)

    # Venue-specific rates receive more weight but are shrunk toward overall rates.
    h_gf = 0.65 * rate(h_venue, "gf", avg_home) + 0.35 * rate(h_overall, "gf", avg_home)
    h_ga = 0.65 * rate(h_venue, "ga", avg_away) + 0.35 * rate(h_overall, "ga", avg_away)
    a_gf = 0.65 * rate(a_venue, "gf", avg_away) + 0.35 * rate(a_overall, "gf", avg_away)
    a_ga = 0.65 * rate(a_venue, "ga", avg_home) + 0.35 * rate(a_overall, "ga", avg_home)

    h_xg_values = [x["xgf"] for x in h_venue if x.get("xgf") is not None]
    a_xg_values = [x["xgf"] for x in a_venue if x.get("xgf") is not None]
    h_xga_values = [x["xga"] for x in h_venue if x.get("xga") is not None]
    a_xga_values = [x["xga"] for x in a_venue if x.get("xga") is not None]

    # Blend genuine xG with goal-based estimates according to the
    # number of genuine observations, rather than using a fixed 65% weight.
    def blend_xg(xg_values, goal_rate):
        if not xg_values:
            return goal_rate

        xg_rate = sum(xg_values) / len(xg_values)
        xg_weight = len(xg_values) / (len(xg_values) + 4.0)

        return xg_weight * xg_rate + (1.0 - xg_weight) * goal_rate

    h_gf = blend_xg(h_xg_values, h_gf)
    a_gf = blend_xg(a_xg_values, a_gf)
    h_ga = blend_xg(h_xga_values, h_ga)
    a_ga = blend_xg(a_xga_values, a_ga)

    # Shrink estimates toward league goal rates to reduce small-sample volatility.
    h_gf = (h_gf * len(h_venue) + avg_home * 4) / (len(h_venue) + 4)
    h_ga = (h_ga * len(h_venue) + avg_away * 4) / (len(h_venue) + 4)
    a_gf = (a_gf * len(a_venue) + avg_away * 4) / (len(a_venue) + 4)
    a_ga = (a_ga * len(a_venue) + avg_home * 4) / (len(a_venue) + 4)
    home_xg = (h_gf / max(0.2, avg_home)) * (a_ga / max(0.2, avg_home)) * avg_home * 1.05
    away_xg = (a_gf / max(0.2, avg_away)) * (h_ga / max(0.2, avg_away)) * avg_away * 0.97
    return round(min(4.2, max(0.15, home_xg)), 3), round(min(4.2, max(0.15, away_xg)), 3)


def poisson_pmf(k, lam):
    try:
        return math.exp(-lam) * (lam ** k) / math.factorial(k)
    except (OverflowError, ValueError, ZeroDivisionError):
        return 0.0


def score_matrix(home_xg, away_xg, max_goals=8, dixon_coles=False, rho=-0.08):
    matrix = {}
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            p = poisson_pmf(h, home_xg) * poisson_pmf(a, away_xg)
            if dixon_coles:
                # Dixon-Coles low-score correction (rho is a conservative
                # prototype value; it is not fitted from a league-specific model).
                if h == 0 and a == 0:
                    tau = 1 - home_xg * away_xg * rho
                elif h == 0 and a == 1:
                    tau = 1 + home_xg * rho
                elif h == 1 and a == 0:
                    tau = 1 + away_xg * rho
                elif h == 1 and a == 1:
                    tau = 1 - rho
                else:
                    tau = 1.0
                p *= max(0.01, tau)
            matrix[(h, a)] = p
    total = sum(matrix.values()) or 1.0
    return {score: p / total for score, p in matrix.items()}


def matrix_outcome_probs(matrix):
    home = sum(p for (h, a), p in matrix.items() if h > a)
    draw = sum(p for (h, a), p in matrix.items() if h == a)
    away = sum(p for (h, a), p in matrix.items() if h < a)
    total = home + draw + away or 1.0
    return {"1": home / total, "X": draw / total, "2": away / total}


def normalize_probs(probs):
    values = {k: max(0.0001, float(probs.get(k, 0.0))) for k in ("1", "X", "2")}
    total = sum(values.values()) or 1.0
    return {k: v / total for k, v in values.items()}


def percent_probs(probs):
    p = normalize_probs(probs)
    # Round first two and use remainder for last so display totals 100%.
    one = round(p["1"] * 100, 1)
    draw = round(p["X"] * 100, 1)
    away = round(100 - one - draw, 1)
    return {"1": one, "X": draw, "2": away}


def elo_ratings(matches, k_factor=22, home_advantage=55):
    ratings = defaultdict(lambda: 1500.0)
    for m in matches:
        h, a = m["home_key"], m["away_key"]
        rh, ra = ratings[h], ratings[a]
        expected_h = 1.0 / (1.0 + 10 ** ((ra - (rh + home_advantage)) / 400.0))
        actual_h = 1.0 if m["result"] == "H" else 0.5 if m["result"] == "D" else 0.0
        # Slight margin-of-victory multiplier, bounded.
        margin = abs(m["home_goals"] - m["away_goals"])
        multiplier = min(1.8, 1.0 + 0.12 * margin)
        delta = k_factor * multiplier * (actual_h - expected_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta
    return ratings


def elo_prediction(home, away, matches):
    ratings = elo_ratings(matches)
    rh = ratings[normalize_team(home)]
    ra = ratings[normalize_team(away)]
    # Expected score includes a home-rating advantage.
    expected_h = 1.0 / (1.0 + 10 ** ((ra - (rh + 55)) / 400.0))
    _, _, draw_rate = league_goal_averages(matches)
    draw = min(0.38, max(0.15, draw_rate))
    non_draw = 1.0 - draw
    # Convert Elo expected score to a home win share among decisive outcomes.
    home_share = min(0.97, max(0.03, expected_h))
    return normalize_probs({
        "1": non_draw * home_share,
        "X": draw,
        "2": non_draw * (1.0 - home_share),
    }), round(rh, 1), round(ra, 1)


def fuzzy_prediction(home, away, matches, xg_home, xg_away):
    hs = team_form_stats(home, matches, time_weighted=True)
    aws = team_form_stats(away, matches, time_weighted=True)
    # Interpretable fuzzy-style score from recent form, scoring and defence.
    home_strength = (
        0.36 * hs["points_per_game"] / 3.0
        + 0.24 * hs["win_rate"]
        + 0.22 * min(1.0, xg_home / 2.2)
        + 0.18 * (1.0 - min(1.0, hs["goals_against"] / 3.0))
    )
    away_strength = (
        0.36 * aws["points_per_game"] / 3.0
        + 0.24 * aws["win_rate"]
        + 0.22 * min(1.0, xg_away / 2.2)
        + 0.18 * (1.0 - min(1.0, aws["goals_against"] / 3.0))
    )
    difference = (home_strength - away_strength) + 0.08
    decisive = 1.0 - 0.26
    home_share = 1.0 / (1.0 + math.exp(-5.0 * difference))
    return normalize_probs({
        "1": decisive * home_share,
        "X": 0.26,
        "2": decisive * (1.0 - home_share),
    })


def _mean_or(items, field, default):
    values = [x.get(field) for x in items if x.get(field) is not None]
    return sum(values) / len(values) if values else default


def _team_features_from_history(history, venue, league_home_avg=1.45, league_away_avg=1.15):
    """Summarize prior team matches; xG values remain missing when not supplied."""
    recent = history[-12:]
    recent5 = recent[-5:]
    venue_history = [x for x in history if x.get("venue") == venue][-8:]
    if not recent:
        recent = []
    overall = {
        "gf": _mean_or(recent, "gf", 1.25),
        "ga": _mean_or(recent, "ga", 1.25),
        "pts": _mean_or(recent, "points", 1.0),
        "recent_pts": _mean_or(recent5, "points", 1.0),
        "n": len(recent),
    }
    venue_default_gf = league_home_avg if venue == "home" else league_away_avg
    venue_default_ga = league_away_avg if venue == "home" else league_home_avg
    # Use actual xG when present. If absent, use goals as a clearly signalled proxy
    # and include coverage features so the model can distinguish the two cases.
    xg_for_values = [x.get("xgf") for x in venue_history if x.get("xgf") is not None]
    xg_against_values = [x.get("xga") for x in venue_history if x.get("xga") is not None]
    venue_summary = {
        "gf": _mean_or(venue_history, "gf", venue_default_gf),
        "ga": _mean_or(venue_history, "ga", venue_default_ga),
        "pts": _mean_or(venue_history, "points", 1.0),
        "xgf": (sum(xg_for_values) / len(xg_for_values)) if xg_for_values else _mean_or(venue_history, "gf", venue_default_gf),
        "xga": (sum(xg_against_values) / len(xg_against_values)) if xg_against_values else _mean_or(venue_history, "ga", venue_default_ga),
        "xg_coverage": (len(xg_for_values) + len(xg_against_values)) / max(1, 2 * len(venue_history)),
        "n": len(venue_history),
    }
    return overall, venue_summary


def _feature_vector_from_histories(home_history, away_history, league_home_avg=1.45, league_away_avg=1.15):
    h, hv = _team_features_from_history(home_history, "home", league_home_avg, league_away_avg)
    a, av = _team_features_from_history(away_history, "away", league_home_avg, league_away_avg)
    # Fixed 24-feature schema shared by training, live inference and backtesting.
    return [
        h["gf"], h["ga"], h["pts"], h["recent_pts"], h["n"],
        a["gf"], a["ga"], a["pts"], a["recent_pts"], a["n"],
        hv["gf"], hv["ga"], hv["pts"], hv["xgf"], hv["xga"], hv["xg_coverage"], hv["n"],
        av["gf"], av["ga"], av["pts"], av["xgf"], av["xga"], av["xg_coverage"], av["n"],
    ]


def _history_record(match, side):
    if side == "home":
        return {
            "date": match["date"], "gf": match["home_goals"], "ga": match["away_goals"],
            "points": 3 if match["result"] == "H" else 1 if match["result"] == "D" else 0,
            "venue": "home", "xgf": match.get("home_xg"), "xga": match.get("away_xg"),
        }
    return {
        "date": match["date"], "gf": match["away_goals"], "ga": match["home_goals"],
        "points": 3 if match["result"] == "A" else 1 if match["result"] == "D" else 0,
        "venue": "away", "xgf": match.get("away_xg"), "xga": match.get("home_xg"),
    }


def make_training_data(matches, max_rows=22000):
    """Build leak-safe chronological rows, using only strictly earlier dates."""
    if not matches:
        return [], [], []
    histories = defaultdict(lambda: deque(maxlen=24))
    league_goal_totals = defaultdict(lambda: {"home": 0, "away": 0, "matches": 0})
    X, y, dates = [], [], []
    sorted_matches = sorted(
        (m for m in matches if m.get("date") and m.get("date_text")),
        key=lambda m: (m["date"], m.get("league", ""), m.get("home_key", "")),
    )
    # All fixtures on a date are featurized before any results from that date enter history.
    date_groups = defaultdict(list)
    for m in sorted_matches:
        date_groups[m["date"]].append(m)
    for match_date in sorted(date_groups):
        todays = date_groups[match_date]
        for m in todays:
            hh = list(histories[m["home_key"]])
            ah = list(histories[m["away_key"]])
            if len(hh) >= 3 and len(ah) >= 3:
                # League baselines use only results from prior dates in the same league.
                league_totals = league_goal_totals[m.get("league", "")]
                if league_totals["matches"]:
                    lhg = league_totals["home"] / league_totals["matches"]
                    lag = league_totals["away"] / league_totals["matches"]
                else:
                    lhg, lag = 1.45, 1.15
                X.append(_feature_vector_from_histories(hh, ah, lhg, lag))
                y.append(m["result"])
                dates.append(m["date"])
        for m in todays:
            histories[m["home_key"]].append(_history_record(m, "home"))
            histories[m["away_key"]].append(_history_record(m, "away"))
            totals = league_goal_totals[m.get("league", "")]
            totals["home"] += m["home_goals"]
            totals["away"] += m["away_goals"]
            totals["matches"] += 1
    if len(X) > max_rows:
        # Deterministic temporal subsampling; maintain chronological order.
        indices = [round(i * (len(X) - 1) / (max_rows - 1)) for i in range(max_rows)] if max_rows > 1 else [len(X) - 1]
        X = [X[i] for i in indices]
        y = [y[i] for i in indices]
        dates = [dates[i] for i in indices]
    return X, y, dates


def chronological_split_index(dates, target_index):
    """Move a proposed split to a date boundary so one matchday cannot span both sides."""
    split = max(1, min(int(target_index), len(dates) - 1))
    while split < len(dates) and dates[split] == dates[split - 1]:
        split += 1
    if split >= len(dates):
        split = max(1, min(int(target_index), len(dates) - 1))
        while split > 1 and dates[split] == dates[split - 1]:
            split -= 1
    return split


def _aligned_probabilities(model, features, labels=("H", "D", "A")):
    """Return predict_proba aligned to the stable H/D/A outcome order."""
    raw = model.predict_proba(features)[0]
    classes = list(model[-1].classes_) if hasattr(model, "__getitem__") else list(model.classes_)
    return [float(raw[classes.index(label)]) if label in classes else 0.0 for label in labels]


def make_base_models():
    """Create fresh base classifiers for Naive Bayes and stacking."""
    return {
        "Gradient Boosting": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            GradientBoostingClassifier(
                n_estimators=70, learning_rate=0.045,
                max_depth=2, min_samples_leaf=8, random_state=42,
            ),
        ),
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        ),
        "Naive Bayes": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            GaussianNB(),
        ),
    }


def fit_chronological_stacker(X, y):
    """Fit a meta-classifier on expanding-window out-of-time base predictions.

    Each meta-training prediction is generated by models trained only on earlier
    rows. Batch prediction improves speed without changing chronological boundaries.
    """
    if not SKLEARN_AVAILABLE or len(X) < 500 or len(set(y)) < 3:
        return None, None, "insufficient data for chronological stacking"

    labels = ("H", "D", "A")
    n = len(X)
    starts = [int(n * 0.50), int(n * 0.62), int(n * 0.74)]
    ends = [int(n * 0.62), int(n * 0.74), n]
    meta_X, meta_y = [], []

    for start, end in zip(starts, ends):
        if end <= start or start < 150 or len(set(y[:start])) < 3:
            continue

        fold_models = make_base_models()

        try:
            for model in fold_models.values():
                model.fit(X[:start], y[:start])

            # Predict the complete out-of-time fold in batches.
            fold_probabilities = []

            for model in fold_models.values():
                raw_batch = model.predict_proba(X[start:end])
                classes = list(model[-1].classes_)
                class_indices = {
                    label: classes.index(label)
                    for label in labels
                    if label in classes
                }

                aligned_batch = [
                    [
                        float(row[class_indices[label]])
                        if label in class_indices else 0.0
                        for label in labels
                    ]
                    for row in raw_batch
                ]
                fold_probabilities.append(aligned_batch)

            # Preserve the original feature order: three probabilities
            # from each base model, for every chronological validation row.
            for row_index in range(end - start):
                stacked_row = [
                    probabilities[row_index][class_index]
                    for probabilities in fold_probabilities
                    for class_index in range(3)
                ]
                meta_X.append(stacked_row)
                meta_y.append(y[start + row_index])

        except Exception:
            continue

    if len(meta_X) < 100 or len(set(meta_y)) < 3:
        return None, None, (
            f"insufficient out-of-time meta-training rows ({len(meta_X)})"
        )

    try:
        meta_model = LogisticRegression(max_iter=1500, random_state=42)
        meta_model.fit(meta_X, meta_y)

        final_base = make_base_models()
        for model in final_base.values():
            model.fit(X, y)

        return (
            meta_model,
            final_base,
            f"trained on {len(meta_X)} chronological out-of-time predictions",
        )

    except Exception as exc:
        return None, None, f"stacking training failed: {exc}"


def stacking_probabilities(meta_model, base_models, features):
    """Predict H/D/A probabilities from fitted base models and meta-classifier."""
    labels = ("H", "D", "A")
    stacked_row = []
    for model in base_models.values():
        raw = model.predict_proba(features)[0]
        classes = list(model[-1].classes_)
        stacked_row.extend(
            float(raw[classes.index(label)]) if label in classes else 0.0
            for label in labels
        )
    raw_meta = meta_model.predict_proba([stacked_row])[0]
    meta_classes = list(meta_model.classes_)
    return {
        "1": float(raw_meta[meta_classes.index("H")]) if "H" in meta_classes else 0.0,
        "X": float(raw_meta[meta_classes.index("D")]) if "D" in meta_classes else 0.0,
        "2": float(raw_meta[meta_classes.index("A")]) if "A" in meta_classes else 0.0,
    }


def monte_carlo_outcomes(home_xg, away_xg, simulations=20000, seed=42):
    """Vectorised independent Poisson simulation; preserve the full simulation count and output format."""
    import numpy as np

    simulations = int(simulations)
    if simulations <= 0:
        raise ValueError("simulations must be a positive integer")

    home_rate = max(0.01, float(home_xg))
    away_rate = max(0.01, float(away_xg))

    rng = np.random.default_rng(seed)

    # Generate every home and away score in vectorised operations.
    home_goals = rng.poisson(home_rate, size=simulations)
    away_goals = rng.poisson(away_rate, size=simulations)

    home_wins = int(np.count_nonzero(home_goals > away_goals))
    draws = int(np.count_nonzero(home_goals == away_goals))
    away_wins = int(np.count_nonzero(home_goals < away_goals))

    counts = {"1": home_wins, "X": draws, "2": away_wins}
    probs = {
        key: value / simulations
        for key, value in counts.items()
    }

    # Count unique scorelines and retain the five most frequent.
    score_pairs = np.column_stack((home_goals, away_goals))
    unique_scores, score_counts = np.unique(
        score_pairs, axis=0, return_counts=True
    )
    top_indices = np.argsort(-score_counts, kind="stable")[:5]

    top_scores = [
        {
            "score": f"{int(unique_scores[i, 0])}-{int(unique_scores[i, 1])}",
            "home_goals": int(unique_scores[i, 0]),
            "away_goals": int(unique_scores[i, 1]),
            "probability": int(score_counts[i]) / simulations,
            "simulations": int(score_counts[i]),
        }
        for i in top_indices
    ]

    return {
        "simulations": simulations,
        "probabilities": probs,
        "top_scores": top_scores,
        "method": "Independent Poisson score simulation; reproducible seed",
    }


def get_ml_model(matches):
    """Train/cache both ML classifiers using the same chronological split."""
    global ML_MODEL, LR_MODEL, NB_MODEL, STACK_MODEL, STACK_BASE_MODELS
    global ML_MODEL_SIGNATURE, ML_MODEL_MATCHES, ML_BASE_RATES, ML_TEMPERATURE, ML_STATUS
    if not SKLEARN_AVAILABLE:
        ML_STATUS = "scikit-learn not installed; machine-learning models unavailable"
        return None
    if (
        ML_MODEL is not None
        and LR_MODEL is not None
        and NB_MODEL is not None
        and ML_MODEL_MATCHES is matches
    ):
        return ML_MODEL
    signature_data = "\n".join(
        "|".join(str(match.get(field, "")) for field in (
            "league", "date_text", "home_key", "away_key",
            "home_goals", "away_goals", "result",
            "home_xg", "away_xg",
        ))
        for match in matches
    )
    signature = hashlib.sha256(signature_data.encode("utf-8")).hexdigest()
    with MODEL_LOCK:
        if ML_MODEL is not None and LR_MODEL is not None and NB_MODEL is not None and ML_MODEL_SIGNATURE == signature:
            ML_MODEL_MATCHES = matches
            return ML_MODEL
        X, y, dates = make_training_data(matches)
        if len(X) < 250 or len(set(y)) < 3:
            ML_STATUS = f"insufficient historical training rows ({len(X)})"
            return None
        split = chronological_split_index(dates, int(len(X) * 0.82))
        if split < 100 or len(X) - split < 30:
            ML_STATUS = "insufficient examples after date-safe chronological split"
            return None
        X_train, y_train = X[:split], y[:split]
        X_cal, y_cal = X[split:], y[split:]
        if len(set(y_train)) < 3:
            ML_STATUS = "not enough outcome classes in training window"
            return None
        try:
            base_models = make_base_models()
            gb_model = base_models["Gradient Boosting"]
            lr_model = base_models["Logistic Regression"]
            nb_model = base_models["Naive Bayes"]
            gb_model.fit(X_train, y_train)
            lr_model.fit(X_train, y_train)
            nb_model.fit(X_train, y_train)
            stack_model, stack_base_models, stack_message = fit_chronological_stacker(X_train, y_train)

            # Temperature scaling is selected using a later chronological holdout.
            ML_TEMPERATURE = 1.0
            if len(X_cal) >= 30:
                try:
                    raw_cal = gb_model.predict_proba(X_cal)
                    class_labels = list(gb_model[-1].classes_)
                    best_loss, best_temp = float("inf"), 1.0
                    for temp_step in range(60, 201, 5):
                        temp = temp_step / 100.0
                        loss = 0.0
                        for row_probs, actual in zip(raw_cal, y_cal):
                            adjusted = [max(1e-9, float(v)) ** (1.0 / temp) for v in row_probs]
                            denom = sum(adjusted) or 1.0
                            adjusted = [v / denom for v in adjusted]
                            loss -= math.log(max(1e-9, adjusted[class_labels.index(actual)]))
                        loss /= len(y_cal)
                        if loss < best_loss:
                            best_loss, best_temp = loss, temp
                    ML_TEMPERATURE = best_temp
                except Exception:
                    ML_TEMPERATURE = 1.0

            counts = {label: y_train.count(label) for label in ("H", "D", "A")}
            total = sum(counts.values()) or 1
            ML_BASE_RATES = {
                "H": counts["H"] / total,
                "D": counts["D"] / total,
                "A": counts["A"] / total,
            }
            ML_MODEL, LR_MODEL, NB_MODEL = gb_model, lr_model, nb_model
            STACK_MODEL, STACK_BASE_MODELS = stack_model, stack_base_models
            ML_MODEL_SIGNATURE = signature
            ML_MODEL_MATCHES = matches
            ML_STATUS = (
                f"Gradient Boosting and Logistic Regression trained on {len(X_train)} "
                f"chronological examples; Gradient Boosting temperature calibrated on "
                f"{len(X_cal)} later examples (T={ML_TEMPERATURE:.2f}); "
                f"Naive Bayes trained; stacking: {stack_message}"
            )
            return ML_MODEL
        except Exception as exc:
            ML_STATUS = f"machine-learning training failed: {exc}"
            return None




def ml_features(home, away, matches, fixture_date=None):
    """Build ML features using only results strictly before the fixture date."""
    cutoff = parse_match_date(fixture_date) if fixture_date else datetime.now()

    # Exclude same-day and future results to prevent information leakage.
    historical = [
        m for m in matches
        if m.get("date") and m["date"] < cutoff
    ]

    home_history = get_team_history(home, historical)
    away_history = get_team_history(away, historical)

    home_history.sort(key=lambda x: x["date"])
    away_history.sort(key=lambda x: x["date"])

    if historical:
        league_home_avg, league_away_avg, _ = league_goal_averages(historical)
    else:
        league_home_avg, league_away_avg = 1.45, 1.15

    return [
        _feature_vector_from_histories(
            home_history,
            away_history,
            league_home_avg,
            league_away_avg,
        )
    ]



#def ml_prediction(home, away, matches):
def ml_prediction(home, away, matches, fixture_date=None):
    model = get_ml_model(matches)
    if model is None:
        return None, ML_STATUS
    try:
        #raw = model.predict_proba(ml_features(home, away, matches))[0]
        raw = model.predict_proba(
    ml_features(home, away, matches, fixture_date)
)[0]
        classes = model[-1].classes_
        probs = {"1": 0.0, "X": 0.0, "2": 0.0}
        mapping = {"H": "1", "D": "X", "A": "2"}
        # Apply the temperature selected on the chronological calibration holdout.
        calibrated = [max(1e-9, float(value)) ** (1.0 / ML_TEMPERATURE) for value in raw]
        calibrated_total = sum(calibrated) or 1.0
        calibrated = [value / calibrated_total for value in calibrated]
        for label, value in zip(classes, calibrated):
            if label in mapping:
                probs[mapping[label]] = float(value)
        # A small base-rate blend stabilizes estimates for rare outcomes.
        probs = normalize_probs({
            "1": 0.85 * probs["1"] + 0.15 * ML_BASE_RATES["H"],
            "X": 0.85 * probs["X"] + 0.15 * ML_BASE_RATES["D"],
            "2": 0.85 * probs["2"] + 0.15 * ML_BASE_RATES["A"],
        })
        return probs, ML_STATUS
    except Exception as exc:
        return None, f"prediction failed: {exc}"



#def logistic_regression_prediction(home, away, matches):
def logistic_regression_prediction(home, away, matches, fixture_date=None):
#."""
    get_ml_model(matches)
    if LR_MODEL is None:
        return None, ML_STATUS
    try:
        raw = LR_MODEL.predict_proba(
    ml_features(home, away, matches, fixture_date)
)[0]
       #raw = LR_MODEL.predict_proba(ml_features(home, away, matches))[0]
        classes = LR_MODEL[-1].classes_
        probs = {"1": 0.0, "X": 0.0, "2": 0.0}
        mapping = {"H": "1", "D": "X", "A": "2"}
        for label, value in zip(classes, raw):
            if label in mapping:
                probs[mapping[label]] = float(value)
        # Mild blend with observed training-set base rates stabilizes estimates.
        probs = normalize_probs({
            "1": 0.90 * probs["1"] + 0.10 * ML_BASE_RATES["H"],
            "X": 0.90 * probs["X"] + 0.10 * ML_BASE_RATES["D"],
            "2": 0.90 * probs["2"] + 0.10 * ML_BASE_RATES["A"],
        })
        return probs, ML_STATUS
    except Exception as exc:
        return None, f"Logistic Regression prediction failed: {exc}"


def naive_bayes_prediction(home, away, matches, fixture_date=None):
    get_ml_model(matches)
    if NB_MODEL is None:
        return None, ML_STATUS
    try:
        raw = _aligned_probabilities(NB_MODEL, ml_features(home, away, matches, fixture_date))
        mapping = {"H": "1", "D": "X", "A": "2"}
        probs = {mapping[label]: value for label, value in zip(("H", "D", "A"), raw)}
        return normalize_probs(probs), "Gaussian Naive Bayes trained on chronological historical features"
    except Exception as exc:
        return None, f"Naive Bayes prediction failed: {exc}"


def stacking_prediction(home, away, matches, fixture_date=None):
    get_ml_model(matches)
    if STACK_MODEL is None or STACK_BASE_MODELS is None:
        return None, ML_STATUS
    try:
        return normalize_probs(stacking_probabilities(
            STACK_MODEL, STACK_BASE_MODELS,
            ml_features(home, away, matches, fixture_date)
        )), "Chronological out-of-time stacking ensemble"
    except Exception as exc:
        return None, f"Stacking prediction failed: {exc}"


def prediction_label(probs):
    p = normalize_probs(probs)
    return max(p, key=p.get)


def top_scorelines(matrix, limit=5):
    ordered = sorted(matrix.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [
        {"score": f"{h}-{a}", "probability": round(prob * 100, 2)}
        for (h, a), prob in ordered
    ]



FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/")
def frontend_home():
    """Serve the integrated Fadzar Analyzer frontend."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/assets/<path:filename>")
def frontend_assets(filename):
    return send_from_directory(FRONTEND_DIR, filename)


def match_context_adjustments(fixture):
    """
    Conservative, transparent heuristic adjustments for user-supplied match context.
    These are not learned coefficients; they should be validated against historical
    line-up/fixture data before being treated as predictive improvements.
    """
    def num(key, default=0.0, low=None, high=None):
        value = safe_float(fixture.get(key), default)
        if value is None:
            value = default
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        return float(value)

    def flag(key):
        value = fixture.get(key, False)
        return value is True or str(value).lower() in {"1", "true", "yes", "on"}

    # Player absences are counts, not claims about a particular player's quality.
    home_attack_absences = num("home_attack_absences", 0, 0, 5)
    away_attack_absences = num("away_attack_absences", 0, 0, 5)
    home_defence_absences = num("home_defence_absences", 0, 0, 5)
    away_defence_absences = num("away_defence_absences", 0, 0, 5)
    home_key_resting = num("home_key_players_resting", 0, 0, 5)
    away_key_resting = num("away_key_players_resting", 0, 0, 5)
    home_rest_days = num("home_rest_days", 4, 0, 14)
    away_rest_days = num("away_rest_days", 4, 0, 14)
    home_matches_7d = num("home_matches_7d", 1, 0, 5)
    away_matches_7d = num("away_matches_7d", 1, 0, 5)
    # Live red-card inputs are optional. Keep them at zero for pre-match forecasts.
    home_red_cards = num("home_red_cards", 0, 0, 2)
    away_red_cards = num("away_red_cards", 0, 0, 2)
    home_players_on_yellow = num("home_players_on_yellow", 0, 0, 11)
    away_players_on_yellow = num("away_players_on_yellow", 0, 0, 11)
    match_minute = num("match_minute", 0, 0, 120)
    home_rotation = flag("home_rotation_expected")
    away_rotation = flag("away_rotation_expected")
    home_suspensions_attack = num("home_attack_suspensions", 0, 0, 5)
    away_suspensions_attack = num("away_attack_suspensions", 0, 0, 5)
    home_suspensions_defence = num("home_defence_suspensions", 0, 0, 5)
    away_suspensions_defence = num("away_defence_suspensions", 0, 0, 5)

    # Small bounded adjustments avoid pretending we know exact player value.
    home_attack_penalty = min(0.20, 0.035 * home_attack_absences
                              + 0.04 * home_key_resting
                              + 0.035 * home_suspensions_attack
                              + (0.04 if home_rotation else 0))
    away_attack_penalty = min(0.20, 0.035 * away_attack_absences
                              + 0.04 * away_key_resting
                              + 0.035 * away_suspensions_attack
                              + (0.04 if away_rotation else 0))
    home_defence_weakening = min(0.20, 0.03 * home_defence_absences
                                 + 0.035 * home_suspensions_defence)
    away_defence_weakening = min(0.20, 0.03 * away_defence_absences
                                 + 0.035 * away_suspensions_defence)

    def fatigue(rest_days, matches_7d):
        return min(0.12, max(0, 4 - rest_days) * 0.018
                   + max(0, matches_7d - 1) * 0.025)

    home_fatigue = fatigue(home_rest_days, home_matches_7d)
    away_fatigue = fatigue(away_rest_days, away_matches_7d)
    # Home expected goals: own attack/rotation/fatigue and opponent defensive absences.
    home_attack_factor = max(0.72, 1 - home_attack_penalty - home_fatigue) * (1 + away_defence_weakening)
    away_attack_factor = max(0.72, 1 - away_attack_penalty - away_fatigue) * (1 + home_defence_weakening)
    # Transparent live heuristic: effect scales with remaining match time. It is not
    # a substitute for a model trained on event-level live match data.
    remaining_fraction = max(0.0, min(1.0, (90.0 - match_minute) / 90.0)) if match_minute > 0 else 0.0
    home_red_effect = min(0.50, 0.25 * home_red_cards * remaining_fraction)
    away_red_effect = min(0.50, 0.25 * away_red_cards * remaining_fraction)
    home_attack_factor *= max(0.45, 1 - home_red_effect) * (1 + away_red_effect)
    away_attack_factor *= max(0.45, 1 - away_red_effect) * (1 + home_red_effect)
    # Caution context is deliberately much smaller than a red-card effect. It is
    # a placeholder risk adjustment, not an estimate of an actual second-yellow rate.
    home_caution_effect = min(0.12, 0.025 * home_players_on_yellow * remaining_fraction)
    away_caution_effect = min(0.12, 0.025 * away_players_on_yellow * remaining_fraction)
    home_attack_factor *= max(0.88, 1 - home_caution_effect)
    away_attack_factor *= max(0.88, 1 - away_caution_effect)

    return {
        "home_attack_factor": round(home_attack_factor, 4),
        "away_attack_factor": round(away_attack_factor, 4),
        "home_attack_absences": int(home_attack_absences),
        "away_attack_absences": int(away_attack_absences),
        "home_defence_absences": int(home_defence_absences),
        "away_defence_absences": int(away_defence_absences),
        "home_key_players_resting": int(home_key_resting),
        "away_key_players_resting": int(away_key_resting),
        "home_attack_suspensions": int(home_suspensions_attack),
        "away_attack_suspensions": int(away_suspensions_attack),
        "home_defence_suspensions": int(home_suspensions_defence),
        "away_defence_suspensions": int(away_suspensions_defence),
        "home_rest_days": home_rest_days,
        "away_rest_days": away_rest_days,
        "home_matches_7d": int(home_matches_7d),
        "away_matches_7d": int(away_matches_7d),
        "home_red_cards": int(home_red_cards),
        "away_red_cards": int(away_red_cards),
        "home_players_on_yellow": int(home_players_on_yellow),
        "away_players_on_yellow": int(away_players_on_yellow),
        "match_minute": match_minute,
        "home_rotation_expected": home_rotation,
        "away_rotation_expected": away_rotation,
        "method_note": "Transparent heuristic only; lineup, suspension and fatigue adjustments are not yet learned from a verified player-event dataset.",
    }


def analyse_fixture(fixture, all_matches):
    home_input = str(fixture.get("home", fixture.get("home_team", ""))).strip()
    away_input = str(fixture.get("away", fixture.get("away_team", ""))).strip()
    league = fixture.get("league") or fixture.get("competition")
    fixture_date = fixture.get("date") or fixture.get("fixture_date")

    if not home_input or not away_input:
        return {
            "home": home_input,
            "away": away_input,
            "error": "Each fixture needs both home and away team names.",
        }


    # Prevent historical predictions from using same-day or future results.
    if fixture_date:
        cutoff = parse_match_date(fixture_date)
        if cutoff is None:
            return {
                "home": home_input,
                "away": away_input,
                "error": (
                    "Invalid fixture date. Use DD/MM/YYYY or YYYY-MM-DD."
                ),
            }

        all_matches = [
            m for m in all_matches
            if m.get("date") is not None and m["date"] < cutoff
        ]

    matches = matches_for_league(all_matches, league)
    matched_home = team_name_matches(home_input, matches)
    matched_away = team_name_matches(away_input, matches)

    # UEFA fixtures use a different provider from the domestic CSV history.
    # Retry against all date-eligible domestic history when needed.
    competition_label = str(league or "").strip().lower()
    is_uefa_competition = any(
        label in competition_label
        for label in (
            "uefa",
            "champions league",
            "europa league",
            "conference league",
        )
    )

    if is_uefa_competition and (not matched_home or not matched_away):
        matches = all_matches
        matched_home = team_name_matches(home_input, matches)
        matched_away = team_name_matches(away_input, matches)

    if not matched_home or not matched_away:
        missing = []
        if not matched_home:
            missing.append(home_input)
        if not matched_away:
            missing.append(away_input)
        return {
            "home": home_input,
            "away": away_input,
            "matched_home": matched_home,
            "matched_away": matched_away,
            "error": "Could not confidently match team(s): " + ", ".join(missing)
                     + ". Check spelling or try the team's full name.",
            "warning": "Team matching uses available historical data from supported leagues.",
        }

    # Estimate the fixture using the available historical dataset.
    home_xg, away_xg = estimate_expected_goals(matched_home, matched_away, matches)
    weighted_hxg, weighted_axg = estimate_expected_goals(
        matched_home, matched_away, matches, weighted=True
    )

    context = match_context_adjustments(fixture)
    home_xg = max(0.05, home_xg * context["home_attack_factor"])
    away_xg = max(0.05, away_xg * context["away_attack_factor"])
    weighted_hxg = max(0.05, weighted_hxg * context["home_attack_factor"])
    weighted_axg = max(0.05, weighted_axg * context["away_attack_factor"])

    poisson_matrix = score_matrix(home_xg, away_xg)
    dc_matrix = score_matrix(home_xg, away_xg, dixon_coles=True)
    time_matrix = score_matrix(weighted_hxg, weighted_axg)
    poisson_probs = matrix_outcome_probs(poisson_matrix)
    dixon_probs = matrix_outcome_probs(dc_matrix)
    time_probs = matrix_outcome_probs(time_matrix)
    elo_probs, home_elo, away_elo = elo_prediction(
        matched_home, matched_away, matches
    )
    fuzzy_probs = fuzzy_prediction(
        matched_home, matched_away, matches, weighted_hxg, weighted_axg
    )

    gb_probs, ml_message = ml_prediction(
        matched_home, matched_away, matches, fixture_date
    )
    lr_probs, lr_message = logistic_regression_prediction(
        matched_home, matched_away, matches, fixture_date
    )
    nb_probs, nb_message = naive_bayes_prediction(
        matched_home, matched_away, matches, fixture_date
    )
    stack_probs, stack_message = stacking_prediction(
        matched_home, matched_away, matches, fixture_date
    )
    monte_carlo = monte_carlo_outcomes(home_xg, away_xg)
    trend_probs, trend_analysis = result_trend_prediction(
        matched_home, matched_away, matches
    )

    model_predictions = {
        "Poisson": percent_probs(poisson_probs),
        "Dixon-Coles": percent_probs(dixon_probs),
        "Elo rating": percent_probs(elo_probs),
        "Time-weighted form": percent_probs(time_probs),
        "Fuzzy logic": percent_probs(fuzzy_probs),
        "Result Trend Intelligence": percent_probs(trend_probs),
    }

    # The ensemble uses fixed weights when both ML models are available.
    # Available component weights are normalized below.
    ensemble_components = [
        ("Poisson", poisson_probs, 0.20),
        ("Dixon-Coles", dixon_probs, 0.18),
        ("Elo rating", elo_probs, 0.15),
        ("Time-weighted form", time_probs, 0.16),
        ("Fuzzy logic", fuzzy_probs, 0.11),
        # Low initial weight until chronological backtests establish its value.
        ("Result Trend Intelligence", trend_probs, 0.05),
    ]

    if gb_probs is not None:
        model_predictions["Gradient Boosting (base-rate adjusted)"] = percent_probs(gb_probs)
        ensemble_components.append(
            ("Gradient Boosting (base-rate adjusted)", gb_probs, 0.10)
        )

    if lr_probs is not None:
        model_predictions["Logistic Regression"] = percent_probs(lr_probs)
        ensemble_components.append(
            ("Logistic Regression", lr_probs, 0.10)
        )
    if nb_probs is not None:
        model_predictions["Naive Bayes"] = percent_probs(nb_probs)
        ensemble_components.append(("Naive Bayes", nb_probs, 0.05))
    if stack_probs is not None:
        model_predictions["Stacking Ensemble"] = percent_probs(stack_probs)
        ensemble_components.append(("Stacking Ensemble", stack_probs, 0.10))
    model_predictions["Monte Carlo simulation"] = percent_probs(monte_carlo["probabilities"])

    total_weight = sum(weight for _, _, weight in ensemble_components)
    ensemble = normalize_probs({
        outcome: sum(
            probs[outcome] * weight
            for _, probs, weight in ensemble_components
        ) / total_weight
        for outcome in ("1", "X", "2")
    })

    model_predictions["Ensemble (final)"] = percent_probs(ensemble)

    hs = team_form_stats(matched_home, matches)
    aws = team_form_stats(matched_away, matches)
    probs_pct = percent_probs(ensemble)
    most_likely = prediction_label(ensemble)
    # Top scorelines use the Dixon-Coles-adjusted distribution.
    scores = top_scorelines(dc_matrix)

    return {
        "home": home_input,
        "away": away_input,
        "matched_home": matched_home,
        "matched_away": matched_away,
        "league": league or "All supported leagues",
        "most_likely": most_likely,
        "probabilities": probs_pct,
        "model_predictions": model_predictions,
        "expected_goals": {"home": round(home_xg, 3), "away": round(away_xg, 3)},
        "match_context": context,
        "time_weighted_expected_goals": {
            "home": weighted_hxg,
            "away": weighted_axg,
        },
        "elo_ratings": {"home": home_elo, "away": away_elo},
        "team_samples": {
            "home_matches": hs["matches"],
            "away_matches": aws["matches"],
        },
        "team_form": {"home": hs, "away": aws},
        "result_trend_intelligence": trend_analysis,
        "top_scores": scores,
        "monte_carlo": monte_carlo,
        "naive_bayes": percent_probs(nb_probs) if nb_probs is not None else None,
        "stacking_ensemble": percent_probs(stack_probs) if stack_probs is not None else None,
        "stacking_message": stack_message,
        "naive_bayes_message": nb_message,
        # Backward-compatible model keys for existing frontends.
        "statistical_poisson": model_predictions["Poisson"],
        "dixon_coles": model_predictions["Dixon-Coles"],
        "elo_rating": model_predictions["Elo rating"],
        "time_weighted_form": model_predictions["Time-weighted form"],
        "fuzzy_logic": model_predictions["Fuzzy logic"],
        "machine_learning": model_predictions.get("Gradient Boosting (base-rate adjusted)"),
        "gradient_boosting": model_predictions.get("Gradient Boosting (base-rate adjusted)"),
        "logistic_regression": model_predictions.get("Logistic Regression"),
        "ensemble": model_predictions["Ensemble (final)"],
        "draw_probability": probs_pct["X"],
        "outcome_labels": {"1": "Home win", "X": "Draw", "2": "Away win"},
        "probability_calibration": {
            "method": "Gradient Boosting chronological holdout temperature scaling plus base-rate adjustment; Logistic Regression base-rate adjustment",
            "temperature": round(ML_TEMPERATURE, 2),
            "status": ML_STATUS,
            "note": "Calibration is estimated from historical holdout data; quality may vary by league and season.",
        },
        "ml_message": ml_message,
        "logistic_regression_message": lr_message,
        "warning": (
            "Probabilities are estimates based on historical results. "
            "Dixon-Coles uses a conservative fixed low-score correction; "
            "cross-league comparisons can be less reliable."
        ),
    }





def _classification_metrics(y_true, probabilities, labels=("H", "D", "A")):
    if not y_true:
        return {"samples": 0, "accuracy": None, "log_loss": None, "brier_score": None}
    eps = 1e-12
    predicted = [labels[max(range(len(labels)), key=lambda j: row[j])] for row in probabilities]
    accuracy = sum(a == p for a, p in zip(y_true, predicted)) / len(y_true)
    logloss = 0.0
    brier = 0.0
    for actual, row in zip(y_true, probabilities):
        row = [max(eps, float(v)) for v in row]
        total = sum(row) or 1.0
        row = [v / total for v in row]
        logloss -= math.log(row[labels.index(actual)])
        brier += sum((row[j] - (1.0 if labels[j] == actual else 0.0)) ** 2 for j in range(len(labels)))
    # Macro F1 and multiclass Matthews correlation coefficient from the same holdout.
    confusion = {actual: {pred: 0 for pred in labels} for actual in labels}
    for actual, pred in zip(y_true, predicted):
        if actual in confusion and pred in confusion[actual]:
            confusion[actual][pred] += 1
    f1_values = []
    row_sums = []
    col_sums = []
    correct = sum(confusion[label][label] for label in labels)
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in labels if actual != label)
        fn = sum(confusion[label][pred] for pred in labels if pred != label)
        denom = 2 * tp + fp + fn
        f1_values.append((2 * tp / denom) if denom else 0.0)
        row_sums.append(sum(confusion[label][pred] for pred in labels))
        col_sums.append(sum(confusion[actual][label] for actual in labels))
    total = len(y_true)
    numerator = correct * total - sum(r * c for r, c in zip(row_sums, col_sums))
    denominator = math.sqrt(max(0.0, (total * total - sum(r * r for r in row_sums)) *
                                (total * total - sum(c * c for c in col_sums))))
    mcc = numerator / denominator if denominator else 0.0
    per_class = {}
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in labels if actual != label)
        fn = sum(confusion[label][pred] for pred in labels if pred != label)
        support = sum(confusion[label].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round((2 * precision * recall / (precision + recall)) if precision + recall else 0.0, 4),
            "support": support,
        }
    return {
        "samples": len(y_true),
        "correct": sum(actual == pred for actual, pred in zip(y_true, predicted)),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(sum(f1_values) / len(f1_values), 4),
        "mcc": round(mcc, 4),
        "log_loss": round(logloss / len(y_true), 4),
        "brier_score": round(brier / len(y_true), 4),
        "per_class": per_class,
    }


def run_chronological_backtest(matches, test_fraction=0.20, min_train=250, limit=5000):
    """Fit on the earlier portion and evaluate on later, unseen fixtures."""
    X, y, dates = make_training_data(matches, max_rows=limit)
    if len(X) < min_train + 30:
        return {"error": "Not enough historical examples for backtesting.", "examples": len(X),
                "minimum_required": min_train + 30}
    split = chronological_split_index(dates, max(min_train, int(len(X) * (1.0 - test_fraction))))
    if split >= len(X) - 29:
        split = chronological_split_index(dates, len(X) - max(30, int(len(X) * test_fraction)))
    if split < min_train or len(X) - split < 30:
        return {"error": "Not enough examples after enforcing date-separated train/test windows.",
                "examples": len(X), "train_examples": split, "test_examples": len(X) - split}
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    if len(set(y_train)) < 3 or len(set(y_test)) < 2:
        return {"error": "Backtest window does not contain enough outcome variety.",
                "train_examples": len(X_train), "test_examples": len(X_test)}
    result = {
        "method": "single chronological holdout; all features use strictly earlier dates",
        "train_examples": len(X_train), "test_examples": len(X_test),
        "test_fraction": round(len(X_test) / max(1, len(X)), 4),
        "train_end_date": dates[split - 1].strftime("%Y-%m-%d"),
        "test_start_date": dates[split].strftime("%Y-%m-%d"),
        "test_end_date": dates[-1].strftime("%Y-%m-%d"),
        "features": ["overall rolling form", "venue-specific home/away form", "rolling xG when supplied", "xG coverage indicator"],
    }
    # Baseline: outcome frequencies from the training period only.
    labels = ("H", "D", "A")
    counts = {label: y_train.count(label) for label in labels}
    base = [counts[label] / len(y_train) for label in labels]
    result["training_base_rate_baseline"] = _classification_metrics(y_test, [base[:] for _ in y_test], labels)
    # Rolling venue-specific Poisson and Dixon-Coles baselines use only each
    # fixture's pre-match feature vector. xG values are used where observed;
    # otherwise venue goal rates are the explicitly documented proxy.
    poisson_rows = []
    dixon_rows = []
    for row in X_test:
        home_attack = 0.65 * row[13] + 0.35 * row[0]
        away_defence = 0.65 * row[21] + 0.35 * row[6]
        away_attack = 0.65 * row[20] + 0.35 * row[5]
        home_defence = 0.65 * row[14] + 0.35 * row[1]
        home_rate = min(4.2, max(0.15, (home_attack * away_defence / 1.45) * 1.05))
        away_rate = min(4.2, max(0.15, (away_attack * home_defence / 1.15) * 0.97))
        pm = score_matrix(home_rate, away_rate)
        dm = score_matrix(home_rate, away_rate, dixon_coles=True)
        pp = matrix_outcome_probs(pm)
        dp = matrix_outcome_probs(dm)
        poisson_rows.append([pp["1"], pp["X"], pp["2"]])
        dixon_rows.append([dp["1"], dp["X"], dp["2"]])
    probability_rows = {
        "Rolling venue Poisson": poisson_rows,
        "Rolling venue Dixon-Coles": dixon_rows,
    }
    result["models"] = {
        "Rolling venue Poisson": _classification_metrics(y_test, poisson_rows, labels),
        "Rolling venue Dixon-Coles": _classification_metrics(y_test, dixon_rows, labels),
    }
    if SKLEARN_AVAILABLE:
        candidates = {
            "Gradient Boosting": make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                GradientBoostingClassifier(n_estimators=100, learning_rate=0.04, max_depth=2,
                                           min_samples_leaf=10, random_state=42),
            ),
            "Logistic Regression": make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                LogisticRegression(max_iter=1500, random_state=42),
            ),
            "Naive Bayes": make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True), GaussianNB(),
            ),
        }
        for name, model in candidates.items():
            try:
                model.fit(X_train, y_train)
                raw = model.predict_proba(X_test)
                classes = list(model[-1].classes_)
                probs = [[float(raw[i][classes.index(label)]) if label in classes else 0.0 for label in labels]
                         for i in range(len(X_test))]
                result["models"][name] = _classification_metrics(y_test, probs, labels)
                probability_rows[name] = probs
            except Exception as exc:
                result["models"][name] = {"error": str(exc)}
        try:
            meta_model, stack_base_models, stack_note = fit_chronological_stacker(X_train, y_train)
            if meta_model is not None and stack_base_models is not None:
                stack_rows = []
                for row in X_test:
                    stack_rows.append([
                        stacking_probabilities(meta_model, stack_base_models, [row])[key]
                        for key in ("1", "X", "2")
                    ])
                result["models"]["Stacking Ensemble"] = _classification_metrics(y_test, stack_rows, labels)
                probability_rows["Stacking Ensemble"] = stack_rows
                result["stacking_status"] = stack_note
            else:
                result["models"]["Stacking Ensemble"] = {"error": stack_note}
                result["stacking_status"] = stack_note
        except Exception as exc:
            result["models"]["Stacking Ensemble"] = {"error": str(exc)}
            result["stacking_status"] = f"stacking evaluation failed: {exc}"
    else:
        result["models_error"] = "scikit-learn is not installed"

    # Research-only equal-probability blend: evaluate a transparent blend of
    # available model outputs on exactly the same chronological holdout. This
    # is intentionally NOT described as the live ensemble because Elo, fuzzy,
    # time-weighted and fixture-context components are not replayed here.
    blend_names = [
        name for name in ("Rolling venue Dixon-Coles", "Gradient Boosting",
                          "Logistic Regression", "Stacking Ensemble")
        if name in probability_rows
    ]
    if len(blend_names) >= 2:
        blend_rows = []
        for i in range(len(y_test)):
            row = [sum(probability_rows[name][i][j] for name in blend_names) / len(blend_names)
                   for j in range(len(labels))]
            total = sum(max(0.0, value) for value in row) or 1.0
            blend_rows.append([max(0.0, value) / total for value in row])
        result["models"]["Research probability-average ensemble"] = _classification_metrics(
            y_test, blend_rows, labels
        )
        result["research_ensemble_components"] = blend_names
        result["research_ensemble_warning"] = (
            "This equal-weight research blend is evaluated on the holdout but is not the exact live ensemble. "
            "Do not replace live weights based on this single holdout alone."
        )
        # Outcome surprise diagnostics: how often an actual result had a low
        # pre-match probability, and the mean assigned probability to winners.
        outcome_index = {"H": 0, "D": 1, "A": 2}
        actual_probs = [blend_rows[i][outcome_index[y_test[i]]] for i in range(len(y_test))]
        result["research_ensemble_diagnostics"] = {
            "actual_outcomes_with_probability_below_20pct": sum(p < 0.20 for p in actual_probs),
            "actual_outcomes_with_probability_below_30pct": sum(p < 0.30 for p in actual_probs),
            "mean_probability_assigned_to_actual_outcome": round(sum(actual_probs) / len(actual_probs), 4),
            "interpretation": "Low-probability actual outcomes are surprise results; this is not a guarantee or a fixed-outcome detector."
        }
    result["note"] = (
        "Metrics are measured on this chronological holdout only; they are not a guarantee of future accuracy. "
        "Football-Data.co.uk usually does not provide true xG, so xG coverage may be zero and goals-based proxies are used."
    )
    return result



@app.get("/api/backtest")
def backtest_endpoint():
    try:
        fraction = float(request.args.get("test_fraction", "0.20"))
        if not 0.10 <= fraction <= 0.40:
            return jsonify({"error": "test_fraction must be between 0.10 and 0.40."}), 400

        limit = int(request.args.get("limit", "5000"))
        limit = min(60000, max(500, limit))
    except ValueError:
        return jsonify({"error": "test_fraction and limit must be numeric."}), 400

    league = request.args.get("league", "").strip()
    if league and league not in LEAGUES:
        return jsonify({"error": "Unknown league selection."}), 400

    matches = matches_for_league(load_all_matches(), league or None)
    if not matches:
        return jsonify({"error": "No historical match data could be loaded."}), 503

    report = run_chronological_backtest(
        matches,
        test_fraction=fraction,
        limit=limit,
    )
    report["source"] = DATA_SOURCE
    report["league"] = league or "All supported leagues"
    report["matches_available"] = len(matches)
    report["true_xg_matches"] = sum(
        m.get("home_xg") is not None and m.get("away_xg") is not None
        for m in matches
    )
    report["true_xg_coverage"] = round(
        report["true_xg_matches"] / max(1, len(matches)), 4
    )

    # Save only completed reports; never save an error response as a valid report.
    if "models" in report and isinstance(report["models"], dict):
        try:
            report_dir = Path(__file__).resolve().parent / "backtest_reports"
            report_dir.mkdir(parents=True, exist_ok=True)

            report_file = report_dir / "latest_backtest.json"
            temp_file = report_dir / "latest_backtest.tmp"

            with temp_file.open("w", encoding="utf-8") as file:
                json.dump(report, file, indent=2, ensure_ascii=False)

            temp_file.replace(report_file)
            report["saved_report"] = str(report_file)
        except OSError as exc:
            app.logger.exception("Could not save backtest report: %s", exc)
            report["report_save_error"] = str(exc)

    return jsonify(report)


@app.get("/api/backtest/latest")
def latest_backtest_endpoint():
    """Return the last saved backtest report without rerunning model training."""
    report_file = Path(__file__).resolve().parent / "backtest_reports" / "latest_backtest.json"

    if not report_file.is_file():
        return jsonify({
            "error": "No saved backtest report exists yet. Run /api/backtest once to create it."
        }), 404

    try:
        with report_file.open("r", encoding="utf-8") as file:
            report = json.load(file)
        return jsonify(report)
    except (OSError, json.JSONDecodeError) as exc:
        app.logger.exception("Could not read saved backtest report: %s", exc)
        return jsonify({"error": "The saved backtest report could not be read."}), 500


def compare_training_strategies(matches):
    """
    Research-only comparison of two chronological training strategies:
    A: earliest 50% of raw matches within each league.
    B: earliest 50% of raw matches globally across all leagues.

    This function must not modify production models or existing reports.
    """
    if not SKLEARN_AVAILABLE:
        return {
            "error": "scikit-learn is unavailable; comparison cannot run."
        }, 503

    if not matches:
        return {"error": "No historical matches were provided."}, 400

    return {
        "status": "research_function_placeholder",
        "message": "Comparison setup is in place; training logic is not yet enabled."
    }, 200

def run_live_ensemble_walk_forward(matches, test_fraction=0.20, test_matches=100, min_history=250):
    """Replay the production ensemble on dated fixtures using pre-date data only.

    Historical lineups/injuries/cards are not present in the CSV source, so the
    replay uses the same neutral defaults as a pre-match live request. ML models
    are rebuilt from the pre-date history at each test date, never from future data.
    """
    labels = ("H", "D", "A")
    ordered = sorted(
        (m for m in matches if m.get("date") and m.get("date_text") and m.get("result") in labels),
        key=lambda m: (m["date"], m.get("league", ""), m.get("home_key", "")),
    )
    if len(ordered) < min_history + 30:
        return {"error": "Not enough historical fixtures for a live-ensemble walk-forward replay.",
                "matches": len(ordered), "minimum_required": min_history + 30}

    # Use a temporal holdout and optionally cap the replay size to keep the endpoint practical.
    split = max(min_history, int(len(ordered) * (1.0 - test_fraction)))
    split = min(split, len(ordered) - 1)
    while split < len(ordered) and ordered[split]["date"] == ordered[split - 1]["date"]:
        split += 1
    test = ordered[split:]
    if test_matches > 0 and len(test) > test_matches:
        test = test[-test_matches:]
    if not test:
        return {"error": "The selected replay window contains no test fixtures."}

    global ML_MODEL, LR_MODEL, NB_MODEL, STACK_MODEL, STACK_BASE_MODELS
    global ML_MODEL_SIGNATURE, ML_MODEL_MATCHES, ML_BASE_RATES, ML_TEMPERATURE, ML_STATUS

    saved_state = (
        ML_MODEL, LR_MODEL, NB_MODEL, STACK_MODEL, STACK_BASE_MODELS,
        ML_MODEL_SIGNATURE, ML_MODEL_MATCHES,
        dict(ML_BASE_RATES), ML_TEMPERATURE, ML_STATUS
    )
    actuals, predicted_rows = [], []
    skipped = 0
    component_counts = defaultdict(int)
    current_date = None
    try:
        for fixture in test:
            cutoff = fixture["date"]
            # Strictly earlier dates only: same-day results cannot influence a prediction.
            history = [m for m in ordered if m["date"] < cutoff]
            if len(history) < 3:
                skipped += 1
                continue

            if current_date != cutoff:
                # Reset the shared cache at every new forecast date. The training
                # dataset, calibration window and base rates now all end before cutoff.
                ML_MODEL = LR_MODEL = NB_MODEL = STACK_MODEL = STACK_BASE_MODELS = None
                ML_MODEL_SIGNATURE = None
                ML_MODEL_MATCHES = None
                ML_BASE_RATES = {"H": 0.45, "D": 0.27, "A": 0.28}
                ML_TEMPERATURE = 1.0
                current_date = cutoff

            home = fixture["home"]
            away = fixture["away"]
            league = fixture.get("league")
            scoped = matches_for_league(history, league)
            matched_home = team_name_matches(home, scoped)
            matched_away = team_name_matches(away, scoped)
            if not matched_home or not matched_away:
                skipped += 1
                continue

            hxg, axg = estimate_expected_goals(matched_home, matched_away, scoped)
            whxg, waxg = estimate_expected_goals(matched_home, matched_away, scoped, weighted=True)
            # Historical CSVs do not contain reliable pre-match lineup/fatigue context;
            # use the neutral defaults used by the live pre-match endpoint.
            context = match_context_adjustments({})
            hxg = max(0.05, hxg * context["home_attack_factor"])
            axg = max(0.05, axg * context["away_attack_factor"])
            whxg = max(0.05, whxg * context["home_attack_factor"])
            waxg = max(0.05, waxg * context["away_attack_factor"])

            poisson_probs = matrix_outcome_probs(score_matrix(hxg, axg))
            dixon_probs = matrix_outcome_probs(score_matrix(hxg, axg, dixon_coles=True))
            time_probs = matrix_outcome_probs(score_matrix(whxg, waxg))
            elo_probs, _, _ = elo_prediction(matched_home, matched_away, scoped)
            fuzzy_probs = fuzzy_prediction(matched_home, matched_away, scoped, whxg, waxg)
            gb_probs, _ = ml_prediction(matched_home, matched_away, scoped, fixture["date"])
            lr_probs, _ = logistic_regression_prediction(matched_home, matched_away, scoped, fixture["date"])
            nb_probs, _ = naive_bayes_prediction(matched_home, matched_away, scoped, fixture["date"])
            stack_probs, _ = stacking_prediction(matched_home, matched_away, scoped, fixture["date"])
            trend_probs, _ = result_trend_prediction(matched_home, matched_away, scoped)

            components = [
                ("Poisson", poisson_probs, 0.20),
                ("Dixon-Coles", dixon_probs, 0.18),
                ("Elo rating", elo_probs, 0.15),
                ("Time-weighted form", time_probs, 0.16),
                ("Fuzzy logic", fuzzy_probs, 0.11),
                ("Result Trend Intelligence", trend_probs, 0.05),
            ]
            if gb_probs is not None:
                components.append(("Gradient Boosting (base-rate adjusted)", gb_probs, 0.10))
            if lr_probs is not None:
                components.append(("Logistic Regression", lr_probs, 0.10))
            if nb_probs is not None:
                components.append(("Naive Bayes", nb_probs, 0.05))
            if stack_probs is not None:
                components.append(("Stacking Ensemble", stack_probs, 0.10))
            total_weight = sum(weight for _, _, weight in components)
            final_probs = normalize_probs({
                key: sum(probs[key] * weight for _, probs, weight in components) / total_weight
                for key in ("1", "X", "2")
            })
            predicted_rows.append([final_probs["1"], final_probs["X"], final_probs["2"]])
            actuals.append(fixture["result"])
            for name, _, _ in components:
                component_counts[name] += 1
    finally:
        (
            ML_MODEL, LR_MODEL, NB_MODEL, STACK_MODEL, STACK_BASE_MODELS,
            ML_MODEL_SIGNATURE, ML_MODEL_MATCHES,
            old_rates, ML_TEMPERATURE, ML_STATUS
        ) = saved_state
        ML_BASE_RATES = old_rates

    if len(actuals) < 30:
        return {"error": "Fewer than 30 fixtures could be replayed successfully.",
                "replayed_fixtures": len(actuals), "skipped_fixtures": skipped}

    metrics = _classification_metrics(actuals, predicted_rows, labels)
    outcome_idx = {"H": 0, "D": 1, "A": 2}
    assigned = [predicted_rows[i][outcome_idx[y]] for i, y in enumerate(actuals)]
    return {
        "method": "Walk-forward replay of the production live ensemble; each test date uses strictly earlier match results and retrains/calibrates ML from that prior history.",
        "replayed_fixtures": len(actuals),
        "skipped_fixtures": skipped,
        "first_test_date": test[0]["date"].strftime("%Y-%m-%d"),
        "last_test_date": test[-1]["date"].strftime("%Y-%m-%d"),
        "models": {"Live ensemble (walk-forward replay)": metrics},
        "component_fixture_counts": dict(component_counts),
        "surprise_outcome_diagnostics": {
            "actual_outcomes_below_20pct_probability": sum(p < 0.20 for p in assigned),
            "actual_outcomes_below_30pct_probability": sum(p < 0.30 for p in assigned),
            "mean_probability_assigned_to_actual_outcome": round(sum(assigned) / len(assigned), 4),
            "interpretation": "Describes historical surprises, not fixed outcomes or guaranteed predictions."
        },
        "limitations": [
            "Lineups, injuries, suspensions, cards and fatigue context were not available in historical CSV rows; neutral pre-match defaults were used.",
            "This evaluates the live ensemble formula with date-safe historical retraining, not a claim that historical production model artifacts existed at those dates.",
            "Football-Data.co.uk usually lacks true xG; goal-based estimates are used where xG is absent."
        ]
    }


@app.get("/api/backtest-live-ensemble")
def backtest_live_ensemble_endpoint():
    """Leakage-safe historical replay of the same weighted formula used live."""
    try:
        fraction = float(request.args.get("test_fraction", "0.20"))
        if not 0.10 <= fraction <= 0.40:
            return jsonify({"error": "test_fraction must be between 0.10 and 0.40."}), 400
        replay_count = int(request.args.get("test_matches", "100"))
        replay_count = min(300, max(30, replay_count))
    except ValueError:
        return jsonify({"error": "test_fraction and test_matches must be numeric."}), 400
    league = request.args.get("league", "").strip()
    if league and league not in LEAGUES:
        return jsonify({"error": "Unknown league selection."}), 400
    matches = matches_for_league(load_all_matches(), league or None)
    if not matches:
        return jsonify({"error": "No historical match data could be loaded."}), 503
    report = run_live_ensemble_walk_forward(matches, test_fraction=fraction, test_matches=replay_count)
    report["source"] = DATA_SOURCE
    report["league"] = league or "All supported leagues"
    report["matches_available"] = len(matches)
    return jsonify(report)


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "app": "Fadzar Analyzer",
        "time": datetime.now(timezone.utc).isoformat(),
        "sklearn_available": SKLEARN_AVAILABLE,
        "backtesting_endpoint": "/api/backtest",
        "live_ensemble_backtesting_endpoint": "/api/backtest-live-ensemble",
        "feature_schema": "rolling-overall + venue-specific + optional-xG-coverage-v1",
    })


@app.get("/api/leagues")
def get_leagues():
    # Return strings for compatibility with the existing frontend dropdown.
    return jsonify({"leagues": list(LEAGUES.keys()), "count": len(LEAGUES)})



@app.get("/api/uefa-fixtures")
def uefa_fixtures():
    """Fetch fixtures for supported UEFA club competitions."""
    competitions = {
        "CL": "UEFA Champions League",
        "EL": "UEFA Europa League",
        "UECL": "UEFA Conference League",
    }

    competition_code = request.args.get("competition", "CL").strip().upper()
    if competition_code not in competitions:
        return jsonify({
            "error": "Unsupported competition. Use CL, EL, or UECL.",
            "supported_competitions": competitions,
        }), 400

    competition_name = competitions[competition_code]

    # Internal dashboard code -> Football-Data.org API code
    provider_codes = {
        "CL": "CL",
        "EL": "EL",
        "UECL": "UCL",
    }
    provider_code = provider_codes[competition_code]

    token = (os.environ.get("FOOTBALL_DATA_API_TOKEN") or "").strip()
    if not token:
        return jsonify({
            "error": "Football-Data.org is not configured.",
            "competition": competition_name,
        }), 503

    date_from = request.args.get("dateFrom", "").strip()
    date_to = request.args.get("dateTo", "").strip()

    today = datetime.now().date().isoformat()
    date_from = date_from or today
    date_to = date_to or date_from

    try:
        start_date = datetime.strptime(date_from, "%Y-%m-%d").date()
        end_date = datetime.strptime(date_to, "%Y-%m-%d").date()
    except ValueError:
        return jsonify({
            "error": "Dates must use YYYY-MM-DD format."
        }), 400

    if end_date < start_date:
        return jsonify({
            "error": "dateTo must be on or after dateFrom."
        }), 400

    if (end_date - start_date).days > 30:
        return jsonify({
            "error": "The requested date range cannot exceed 31 calendar days."
        }), 400

    try:
        response = requests.get(

            f"https://api.football-data.org/v4/competitions/{provider_code}/matches",
            headers={"X-Auth-Token": token},
            params={"dateFrom": date_from, "dateTo": date_to},
            timeout=15,
        )

        if response.status_code in (401, 403):
            return jsonify({
                "error": (
                    "Football-Data.org rejected the token or this competition "
                    "is not included in the current plan."
                ),
                "competition": competition_name,
            }), 502

        response.raise_for_status()
        payload = response.json()

        fixtures = []
        for match in payload.get("matches", []):
            home_team = match.get("homeTeam") or {}
            away_team = match.get("awayTeam") or {}
            score = match.get("score") or {}

            fixtures.append({
                "id": match.get("id"),
                "competition": competition_name,
                "utcDate": match.get("utcDate"),
                "status": match.get("status"),
                "matchday": match.get("matchday"),
                "home": home_team.get("name"),
                "away": away_team.get("name"),
                "score": score.get("fullTime"),
            })

        return jsonify({
            "competition": competition_name,
            "competitionCode": competition_code,
            "source": "Football-Data.org",
            "dateFrom": date_from,
            "dateTo": date_to,
            "count": len(fixtures),
            "fixtures": fixtures,
        })

    except requests.Timeout:
        return jsonify({
            "error": "Football-Data.org request timed out. Please try again.",
            "competition": competition_name,
        }), 504
    except requests.RequestException:
        app.logger.exception("UEFA fixture provider request failed")
        return jsonify({
            "error": "Unable to retrieve UEFA fixtures from the provider.",
            "competition": competition_name,
        }), 502
    except (ValueError, TypeError):
        app.logger.exception("Invalid UEFA fixture response")
        return jsonify({
            "error": "The UEFA fixture provider returned an invalid response.",
            "competition": competition_name,
        }), 502


@app.get("/api/data-status")
def data_status():
    matches = load_all_matches()
    leagues_loaded = sorted({m["league"] for m in matches})
    return jsonify({
        "source": DATA_SOURCE,
        "matches_loaded": len(matches),
        "leagues_loaded": leagues_loaded,
        "league_count": len(leagues_loaded),
        "seasons_requested": SEASONS,
        "cache_directory": str(CACHE_DIR),
        "machine_learning_available": SKLEARN_AVAILABLE,
        "machine_learning_status": ML_STATUS,
        "models_included": ["Poisson", "Dixon-Coles", "Elo", "Time-weighted form",
                            "Fuzzy logic", "Gradient Boosting", "Logistic Regression",
                            "Naive Bayes", "Monte Carlo simulation", "Stacking Ensemble when trainable"],
        "true_xg_matches": sum(m.get("home_xg") is not None and m.get("away_xg") is not None for m in matches),
        "true_xg_note": "True xG is only populated when the CSV contains recognized xG columns; goals are not relabeled as xG.",
        "note": "Some leagues/seasons may be unavailable or not yet published by the source.",
    })


def _sportmonks_token():
    return (os.environ.get("SPORTMONKS_API_TOKEN") or os.environ.get("SPORTMONKS_TOKEN") or "").strip()


def _sm_get(path, params=None):
    token = _sportmonks_token()
    if not token:
        raise RuntimeError("Sportmonks is not configured. Add SPORTMONKS_API_TOKEN=your_token to backend/.env and restart the backend.")
    query = dict(params or {})
    query["api_token"] = token
    response = requests.get(f"https://api.sportmonks.com/v3/football/{path.lstrip('/')}", params=query, timeout=12)
    if response.status_code == 401 or response.status_code == 403:
        raise RuntimeError("Sportmonks rejected the token or your plan does not allow this data.")
    response.raise_for_status()
    body = response.json()
    if isinstance(body, dict) and body.get("message") and not body.get("data"):
        raise RuntimeError(str(body["message"]))
    return body.get("data", []) if isinstance(body, dict) else []


def _team_names_from_fixture(fixture):
    participants = fixture.get("participants") or []
    ordered = []
    for participant in participants:
        name = participant.get("name") or participant.get("short_code") or ""
        meta = participant.get("meta") or {}
        location = str(meta.get("location") or "").lower()
        if name:
            ordered.append((0 if location == "home" else 1 if location == "away" else 2, name))
    names = [name for _, name in sorted(ordered, key=lambda item: item[0])]
    if len(names) < 2:
        fixture_name = fixture.get("name") or ""
        if " vs " in fixture_name:
            names = [part.strip() for part in fixture_name.split(" vs ", 1)]
    return names


def _player_position(player):
    pos = player.get("position") or player.get("detailed_position") or player.get("detailedPosition") or {}
    if isinstance(pos, dict):
        return str(pos.get("name") or pos.get("short_name") or pos.get("code") or "")
    return str(pos or "")


def _format_lineup_player(player):
    return {
        "name": player.get("player_name") or player.get("name") or (player.get("player") or {}).get("name") or "Unknown player",
        "position": _player_position(player) or "Position not supplied",
        "shirt_number": player.get("jersey_number"),
        "type_id": player.get("type_id"),
        "formation_position": player.get("formation_position"),
    }


@app.get("/api/lineups")
def get_fixture_lineups():
    """Look up predicted/confirmed lineups and reported sidelined players via Sportmonks."""
    home = request.args.get("home", "").strip()
    away = request.args.get("away", "").strip()
    date_text = request.args.get("date", "").strip()
    if not home or not away:
        return jsonify({"error": "Provide both home and away team names."}), 400
    try:
        target_date = datetime.strptime(date_text, "%Y-%m-%d").date() if date_text else datetime.now().date()
        # Search a compact window around the selected match date; provider range max is 100 days.
        from datetime import timedelta
        start_date = (target_date - timedelta(days=2)).isoformat()
        end_date = (target_date + timedelta(days=7)).isoformat()
        wanted_home = normalize_team(home)
        wanted_away = normalize_team(away)
        fixtures = []
        # The search endpoint can find the fixture even when the user did not enter an exact team label.
        search_text = requests.utils.quote(f"{home} {away}", safe="")
        try:
            found = _sm_get(f"fixtures/search/{search_text}", {"include": "participants", "per_page": 50})
            fixtures.extend(found if isinstance(found, list) else [found] if isinstance(found, dict) else [])
        except requests.RequestException:
            pass
        except RuntimeError as exc:
            if "no result" not in str(exc).casefold():
                raise
        if not fixtures:
            found = _sm_get(f"fixtures/between/{start_date}/{end_date}", {
                "include": "participants", "per_page": 50, "order": "asc"
            })
            fixtures = found if isinstance(found, list) else []
        def matching_fixtures(items):
            matches = []
            for item in items:
                names = _team_names_from_fixture(item)
                if len(names) < 2:
                    continue
                home_key, away_key = normalize_team(names[0]), normalize_team(names[1])
                # Team order is meaningful: user's first team is home.
                if (wanted_home in home_key or home_key in wanted_home) and (wanted_away in away_key or away_key in wanted_away):
                    matches.append(item)
            return matches
        candidates = matching_fixtures(fixtures)
        if not candidates:
            # Search endpoint results may be broad; fall back to the selected date window.
            found = _sm_get(f"fixtures/between/{start_date}/{end_date}", {
                "include": "participants", "per_page": 50, "order": "asc"
            })
            candidates = matching_fixtures(found if isinstance(found, list) else [])
        if not candidates:
            return jsonify({"status": "not_found", "message": "No matching Sportmonks fixture found near that date. Check team names/date, or select the fixture manually from your provider.", "home": home, "away": away, "source": "Sportmonks"}), 404
        candidates.sort(key=lambda f: abs((datetime.strptime(str(f.get("starting_at", ""))[:10], "%Y-%m-%d").date() - target_date).days) if f.get("starting_at") else 999)
        fixture = candidates[0]
        fixture_id = fixture.get("id")
        details = _sm_get(f"fixtures/{fixture_id}", {
           "include": "participants;lineups;lineups.type;lineups.position;sidelined;sidelined.type;sidelined.player;formations;metadata"
        })
        if isinstance(details, list):
            details = details[0] if details else fixture
        if not isinstance(details, dict):
            details = fixture
        expected = details.get("expectedLineups") or details.get("expectedlineups") or []
        confirmed = details.get("lineups") or []
        sidelined = details.get("sidelined") or []
        use_confirmed = bool(confirmed)
        selected = confirmed if use_confirmed else expected
        names = _team_names_from_fixture(details) or _team_names_from_fixture(fixture)
        home_name = names[0] if names else home
        away_name = names[1] if len(names) > 1 else away
        def team_players(team_name, items):
            output = []
            for item in items:
                # If participant IDs are present, use them; otherwise infer from team name when possible.
                team_id = item.get("team_id")
                participants = details.get("participants") or fixture.get("participants") or []
                participant = next((p for p in participants if (p.get("name") or "").casefold() == team_name.casefold()), None)
                if participant and team_id is not None and participant.get("id") != team_id:
                    continue
                output.append(_format_lineup_player(item))
            return output
        # Separate players by team ID where possible, and fall back to team-name ordering only if provider omits IDs.
        participants = details.get("participants") or fixture.get("participants") or []
        home_id = next((p.get("id") for p in participants if (p.get("name") or "").casefold() == home_name.casefold()), None)
        away_id = next((p.get("id") for p in participants if (p.get("name") or "").casefold() == away_name.casefold()), None)
        def split_players(items, wanted_id, fallback_index):
            if wanted_id is not None and any(x.get("team_id") is not None for x in items):
                return [_format_lineup_player(x) for x in items if x.get("team_id") == wanted_id]
            return [_format_lineup_player(x) for x in items if x.get("participant_position") == fallback_index]
        home_lineup = split_players(selected, home_id, 1)
        away_lineup = split_players(selected, away_id, 2)

        def format_sidelined(team_id):
            result = []
            for item in sidelined:
                if team_id is not None and item.get("participant_id") != team_id:
                    continue

                player_obj = item.get("player") or {}
                result.append({
                    "name": item.get("player_name") or player_obj.get("name") or item.get("name") or "Unknown player",
                    "position": _player_position(item) or _player_position(player_obj) or "Position not supplied",
                    "reason": (
                        item.get("description")
                        or item.get("reason")
                        or item.get("type", {}).get("name")
                        if isinstance(item.get("type"), dict)
                        else item.get("description") or item.get("reason") or "Reported unavailable"
                    ),
                })
            return result
        return jsonify({
            "status": "confirmed" if use_confirmed else ("predicted" if expected else "unavailable"),
            "source": "Sportmonks",
            "fixture_id": fixture_id,
            "fixture": details.get("name") or fixture.get("name") or f"{home_name} vs {away_name}",
            "date": (details.get("starting_at") or fixture.get("starting_at") or "")[:16],
            "home": {"name": home_name, "players": home_lineup, "sidelined": format_sidelined(home_id)},
            "away": {"name": away_name, "players": away_lineup, "sidelined": format_sidelined(away_id)},
            "message": "Official fixture lineups returned by the provider." if use_confirmed else ("Expected lineup only; it is not confirmed." if expected else "Fixture found, but the provider has not published expected or confirmed lineups yet."),
        })
    except ValueError:
        return jsonify({"error": "Date must use YYYY-MM-DD format."}), 400
    except requests.RequestException as exc:
        return jsonify({"error": f"Could not retrieve line-up data from Sportmonks: {exc}"}), 502
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503


@app.post("/api/analyse")
def analyse():
    payload = request.get_json(silent=True) or {}
    fixtures = payload.get("fixtures")
    if not isinstance(fixtures, list):
        # Backward compatibility: one home/away pair in the request body.
        fixtures = [payload]
    if not fixtures:
        return jsonify({"error": "Send a non-empty 'fixtures' array or one home/away pair."}), 400
    if len(fixtures) > 30:
        return jsonify({"error": "Maximum 30 fixtures per request."}), 400

    selected_league = str(payload.get("league") or "").strip()
    if selected_league and selected_league not in LEAGUES:
        return jsonify({"error": "Unknown league selection."}), 400
    if selected_league:
        fixtures = [
            ({**fixture, "league": fixture.get("league") or selected_league}
             if isinstance(fixture, dict) else fixture)
            for fixture in fixtures
        ]

    matches = load_all_matches()
    if not matches:
        return jsonify({
            "error": "No historical match data could be loaded.",
            "details": "Check your internet connection and try again. The data source may be temporarily unavailable.",
        }), 503

    results = []
    for fixture in fixtures:
        if not isinstance(fixture, dict):
            results.append({"error": "Each fixture must be an object."})
            continue
        try:
            results.append(analyse_fixture(fixture, matches))
        except Exception as exc:
            results.append({
                "home": fixture.get("home", fixture.get("home_team", "")),
                "away": fixture.get("away", fixture.get("away_team", "")),
                "error": f"Could not analyse fixture: {exc}",
            })
    return jsonify({
        "results": results,
        "count": len(results),
        "data_rows": len(matches),
        "message": "Fadzar Analyzer completed the analysis. Probabilities are estimates, not guarantees.",
        "source": DATA_SOURCE,
        "models": [
            "Poisson", "Dixon-Coles", "Elo rating", "Time-weighted form",
            "Fuzzy logic", "Result Trend Intelligence", "Gradient Boosting (when available)", "Logistic Regression",
            "Naive Bayes", "Monte Carlo simulation", "Stacking Ensemble (when trainable)",
            "Weighted Ensemble (final)",
        ],
    })


def analytics_for_team(team, matches):
    actual_name = team_name_matches(team, matches)
    if not actual_name:
        return None
    history = get_team_history(actual_name, matches)
    recent = history[-10:]
    stats = team_form_stats(actual_name, matches)
    return {
        "team": actual_name,
        "matches_found": len(history),
        "recent_matches": [
            {
                "date": m["date_text"],
                "opponent": m["opponent"],
                "venue": m["venue"],
                "goals_for": m["gf"],
                "goals_against": m["ga"],
                "result": m["outcome"],
                "points": m["points"],
                "league": m["league"],
            }
            for m in reversed(recent)
        ],
        "statistics": stats,
    }


@app.get("/api/team-analytics")
def team_analytics():
    team = request.args.get("team", "").strip()
    if not team:
        return jsonify({"error": "Provide a team query, for example ?team=Arsenal"}), 400
    matches = load_all_matches()
    result = analytics_for_team(team, matches)
    if result is None:
        return jsonify({"error": f"Team '{team}' was not found in the loaded historical data."}), 404
    return jsonify(result)


@app.get("/api/team-performance")
def team_performance():
    # Alias retained for frontend versions using this endpoint name.
    return team_analytics()


@app.get("/api/teams")
def search_teams():
    query = normalize_team(request.args.get("q", ""))
    matches = load_all_matches()
    names = {}
    for m in matches:
        names.setdefault(m["home_key"], {"name": m["home"], "leagues": set()})
        names.setdefault(m["away_key"], {"name": m["away"], "leagues": set()})
        names[m["home_key"]]["leagues"].add(m["league"])
        names[m["away_key"]]["leagues"].add(m["league"])
    items = []
    for key, data in names.items():
        if not query or query in key:
            items.append({
                "name": data["name"],
                "leagues": sorted(data["leagues"]),
            })
    items.sort(key=lambda item: item["name"].lower())
    return jsonify({"teams": items[:100], "count": len(items)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))

    print("Starting Fadzar Analyzer...")
    print("Historical data source:", DATA_SOURCE)
    print("Supported leagues:", len(LEAGUES))
    print(f"Open http://127.0.0.1:{port} to use the frontend.")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)


