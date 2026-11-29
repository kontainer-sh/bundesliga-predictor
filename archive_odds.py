#!/usr/bin/env python3
"""Schreibt Pinnacle-Quoten (inkl. Correct Score und BTTS) für die Bundesliga mit.

Hintergrund (EXPERIMENTS.md 2026-11-29): football-data.co.uk liefert seit 01/2026
keine Pinnacle-Schlussquoten mehr, und Correct-Score-/BTTS-Quoten gab es dort nie.
The Odds API liefert beides schon im Free-Tier — dieses Skript archiviert sie, damit
nach einer Saison eine eigene Stichprobe vorliegt.

Je Spiel bis zu zwei Schnappschüsse:
  early  einmal im Fenster 24 h … LATE_MIN vor Anpfiff: nur btts + correct_score
         (Absicherung, falls der späte Lauf ausfällt)                    → 2 Credits
  late   einmal in den letzten LATE_MIN Minuten vor Anpfiff: zusätzlich
         h2h, totals, spreads (ersetzt die weggefallene Pinnacle-Closing) → 5 Credits

Budget: ~63 Credits je Spieltag. Der Abruf der Spielliste ist gratis; ein Lauf ohne
fälliges Spiel kostet nichts. Sinkt das Monatskontingent unter RESERVE_*, wird
ausgesetzt — die Tipp-Produktion (auto_predict/submit_tips) hat Vorrang.

Die Rohdaten gehören NICHT ins öffentliche Repo (Anbieter-Bedingungen: keine
Weitergabe als Datenprodukt). Ziel ist ARCHIVE_DIR (privates Repo, siehe
.github/workflows/archive-odds.yml). Nur Standardbibliothek → kein pip-Schritt.

Aufruf:  ODDS_API_KEY=… ARCHIVE_DIR=pfad python archive_odds.py [--dry-run]
"""
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.the-odds-api.com/v4/sports/soccer_germany_bundesliga"
BOOKMAKERS = "pinnacle,williamhill,matchbook,onexbet,betfair_ex_eu"   # ≤10 = eine Region
MARKETS = {"early": "btts,correct_score",
           "late": "h2h,totals,spreads,btts,correct_score"}
LATE_MIN = 60            # „late"-Fenster: letzte 60 Minuten vor Anpfiff
EARLY_MIN = 24 * 60      # „early"-Fenster: bis 24 h vor Anpfiff
RESERVE_EARLY = 150      # unter so vielen Rest-Credits: keine early-Schnappschüsse
RESERVE_LATE = 80        # darunter: gar nichts mehr (Produktion schützen)


def _get(path: str, params: dict):
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r), r.headers


def due_snapshot(minutes_to_kickoff: float, have: set) -> str | None:
    """Welcher Schnappschuss ist für ein Spiel jetzt fällig? (pure, testbar)"""
    if 0 < minutes_to_kickoff <= LATE_MIN:
        return None if "late" in have else "late"
    if LATE_MIN < minutes_to_kickoff <= EARLY_MIN:
        return None if "early" in have else "early"
    return None


def season_of(kickoff: datetime) -> int:
    return kickoff.year if kickoff.month >= 7 else kickoff.year - 1


def main():
    key = os.environ.get("ODDS_API_KEY")
    root = Path(os.environ.get("ARCHIVE_DIR", ""))
    dry = "--dry-run" in sys.argv
    if not key or not os.environ.get("ARCHIVE_DIR"):
        raise SystemExit("ODDS_API_KEY und ARCHIVE_DIR müssen gesetzt sein.")

    events, hdr = _get("/events", {"apiKey": key})
    remaining = int(float(hdr.get("x-requests-remaining") or 0))
    now = datetime.now(timezone.utc)
    print(f"{len(events)} Spiele gelistet, {remaining} Credits übrig.")

    saved = 0
    for ev in events:
        kickoff = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        mins = (kickoff - now).total_seconds() / 60
        folder = root / "bundesliga" / str(season_of(kickoff))
        have = {p.stem.rsplit("_", 1)[1] for p in folder.glob(f"*_{ev['id']}_*.json")}
        kind = due_snapshot(mins, have)
        if kind is None:
            continue
        label = f"{ev['home_team']} – {ev['away_team']} ({kind}, {mins:.0f} min vor Anpfiff)"
        if remaining < (RESERVE_LATE if kind == "late" else RESERVE_EARLY):
            print(f"  ausgesetzt (nur {remaining} Credits): {label}")
            continue
        if dry:
            print(f"  fällig: {label}")
            continue
        try:
            data, h = _get(f"/events/{ev['id']}/odds",
                           {"apiKey": key, "bookmakers": BOOKMAKERS,
                            "markets": MARKETS[kind], "oddsFormat": "decimal"})
        except urllib.error.HTTPError as e:
            print(f"  FEHLER {e.code}: {label}")
            continue
        remaining = int(float(h.get("x-requests-remaining") or remaining))
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{kickoff:%Y-%m-%d}_{ev['id']}_{kind}.json"
        out.write_text(json.dumps({
            "captured_at": now.isoformat(timespec="seconds"),
            "snapshot": kind,
            "minutes_to_kickoff": round(mins, 1),
            "credits": int(float(h.get("x-requests-last") or 0)),
            "event": data,
        }, ensure_ascii=False, indent=1))
        saved += 1
        n_bm = len(data.get("bookmakers", []))
        print(f"  gespeichert: {label} — {n_bm} Buchmacher, "
              f"{h.get('x-requests-last')} Credits, Rest {remaining}")
    print(f"{saved} Schnappschüsse gespeichert.")


if __name__ == "__main__":
    main()
