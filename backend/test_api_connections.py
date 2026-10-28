
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH, override=True)


def test_api_football():
    key = os.getenv("API_FOOTBALL_KEY")

    if not key:
        print("API-Football: MISSING KEY")
        return

    try:
        response = requests.get(
            "https://v3.football.api-sports.io/status",
            headers={"x-apisports-key": key},
            timeout=20,
        )
        print(f"API-Football: HTTP {response.status_code}")

        if response.ok:
            data = response.json()
            if data.get("errors"):
                print("API-Football: Provider reported an API error.")
            else:
                print("API-Football: Status endpoint responded.")
        elif response.status_code in (401, 403):
            print("API-Football: Check credential or subscription access.")

    except requests.RequestException as exc:
        print(f"API-Football: CONNECTION ERROR ({type(exc).__name__})")
    except ValueError:
        print("API-Football: Response was not valid JSON.")


def test_sportmonks():
    token = os.getenv("SPORTMONKS_API_TOKEN")

    if not token:
        print("Sportmonks: MISSING TOKEN")
        return

    try:
        response = requests.get(
            "https://api.sportmonks.com/v3/football/leagues",
            params={"api_token": token, "per_page": 1},
            timeout=20,
        )
        print(f"Sportmonks: HTTP {response.status_code}")

        if response.ok:
            print("Sportmonks: Leagues endpoint responded.")
        elif response.status_code in (401, 403):
            print("Sportmonks: Check token or subscription access.")

    except requests.RequestException as exc:
        print(f"Sportmonks: CONNECTION ERROR ({type(exc).__name__})")


def test_football_data():
    token = os.getenv("FOOTBALL_DATA_API_TOKEN")

    if not token:
        print("football-data.org: MISSING TOKEN")
        return

    try:
        response = requests.get(
            "https://api.football-data.org/v4/competitions",
            headers={"X-Auth-Token": token},
            timeout=20,
        )
        print(f"football-data.org: HTTP {response.status_code}")

        if response.ok:
            print("football-data.org: Competitions endpoint responded.")
        elif response.status_code in (401, 403):
            print("football-data.org: Check token or subscription access.")

    except requests.RequestException as exc:
        print(f"football-data.org: CONNECTION ERROR ({type(exc).__name__})")


if __name__ == "__main__":
    print("Environment file found:", ENV_PATH.exists())
    test_api_football()
    test_sportmonks()
    test_football_data()
