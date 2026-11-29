#!/usr/bin/env python3
"""Smoke-Tests für die Kernlogik."""
import sys
sys.path.insert(0, ".")
import numpy as np
import kicktipp as kt

errors = 0

def check(name, condition):
    global errors
    if condition:
        print(f"  ✓ {name}")
    else:
        print(f"  ✗ {name}")
        errors += 1

# --- Punkteregeln ---
print("Punkteregeln:")
check("Exakt 2:1 → 3 Pkt", kt.kicktipp_points(2, 1, 2, 1) == kt.POINTS_EXACT)
check("Exakt 0:0 → 3 Pkt", kt.kicktipp_points(0, 0, 0, 0) == kt.POINTS_EXACT)
check("Differenz 2:1 vs 3:2 → 2 Pkt", kt.kicktipp_points(2, 1, 3, 2) == kt.POINTS_GOAL_DIFF)
check("Differenz 0:1 vs 0:1 → 3 Pkt (exakt!)", kt.kicktipp_points(0, 1, 0, 1) == kt.POINTS_EXACT)
check("Remis 1:1 vs 0:0 → 2 Pkt", kt.kicktipp_points(1, 1, 0, 0) == kt.POINTS_DRAW_TENDENCY)
check("Remis 2:2 vs 1:1 → 2 Pkt", kt.kicktipp_points(2, 2, 1, 1) == kt.POINTS_DRAW_TENDENCY)
check("Tendenz 1:0 vs 3:1 → 1 Pkt", kt.kicktipp_points(1, 0, 3, 1) == kt.POINTS_TENDENCY)
check("Tendenz 0:1 vs 1:3 → 1 Pkt", kt.kicktipp_points(0, 1, 1, 3) == kt.POINTS_TENDENCY)
check("Falsch 1:0 vs 0:1 → 0 Pkt", kt.kicktipp_points(1, 0, 0, 1) == 0)
check("Falsch 2:1 vs 1:1 → 0 Pkt", kt.kicktipp_points(2, 1, 1, 1) == 0)
check("Falsch 0:0 vs 1:0 → 0 Pkt", kt.kicktipp_points(0, 0, 1, 0) == 0)
print()

# --- Score-Matrix Orientierung ---
print("Score-Matrix (Home/Away korrekt):")
# Starker Heimfavorit → Matrix muss Heimsieg bevorzugen
model = {
    "attack": {"Home": 0.5, "Away": -0.3},
    "defense": {"Home": -0.2, "Away": 0.3},
    "home_adv": 0.3,
    "rho": -0.1,
}
mat = kt.score_matrix("Home", "Away", model)
p_home = np.sum(mat[np.tril_indices(kt.MAX_GOALS + 1, k=-1)])
p_draw = np.trace(mat)
p_away = np.sum(mat[np.triu_indices(kt.MAX_GOALS + 1, k=1)])
check(f"Heimfavorit: P(H)={p_home:.2f} > P(A)={p_away:.2f}", p_home > p_away)
check(f"Summe = 1.0", abs(mat.sum() - 1.0) < 1e-6)
print()

# --- Odds-Score-Matrix Orientierung ---
print("Odds-Score-Matrix (Home/Away korrekt):")
# Klarer Auswärtssieg in Quoten → Matrix muss Auswärts bevorzugen
mat_odds = kt.odds_to_score_matrix(0.2, 0.2, 0.6)
p_home_o = np.sum(mat_odds[np.tril_indices(kt.MAX_GOALS + 1, k=-1)])
p_away_o = np.sum(mat_odds[np.triu_indices(kt.MAX_GOALS + 1, k=1)])
check(f"Auswärtsfavorit: P(A)={p_away_o:.2f} > P(H)={p_home_o:.2f}", p_away_o > p_home_o)

mat_odds2 = kt.odds_to_score_matrix(0.6, 0.2, 0.2)
p_home_o2 = np.sum(mat_odds2[np.tril_indices(kt.MAX_GOALS + 1, k=-1)])
p_away_o2 = np.sum(mat_odds2[np.triu_indices(kt.MAX_GOALS + 1, k=1)])
check(f"Heimfavorit: P(H)={p_home_o2:.2f} > P(A)={p_away_o2:.2f}", p_home_o2 > p_away_o2)
check(f"Summe = 1.0", abs(mat_odds.sum() - 1.0) < 1e-6)
print()

# --- _find_odds mit umgekehrter Paarung ---
print("Odds-Matching:")
odds = {("Team A", "Team B"): {"p_home": 0.5, "p_draw": 0.3, "p_away": 0.2}}
check("Direkt gefunden", kt._find_odds(odds, "Team A", "Team B") is not None)
# Kein Reverse-Fixture-Fallback (Finding 2): das Rückspiel ist eine andere Partie —
# stille Substitution (evtl. mit Zukunftsdaten) wäre gefährlicher als „keine Odds".
check("Umgekehrt → None (keine stille Substitution)",
      kt._find_odds(odds, "Team B", "Team A") is None)
check("Nicht gefunden", kt._find_odds(odds, "Team A", "Team C") is None)
check("Leeres Dict", kt._find_odds({}, "A", "B") is None)
check("None", kt._find_odds(None, "A", "B") is None)
print()

# --- best_tip Plausibilität ---
print("Tipp-Optimierung:")
# Bei symmetrischen Teams sollte Unentschieden rauskommen
model_sym = {
    "attack": {"A": 0.0, "B": 0.0},
    "defense": {"A": 0.0, "B": 0.0},
    "home_adv": 0.0,
    "rho": -0.1,
}
th, ta, ev = kt.best_tip("A", "B", model_sym)
check(f"Symmetrisch → Remis-Tipp ({th}:{ta})", th == ta)

# Bei starkem Heimfavorit sollte Heimsieg rauskommen
th2, ta2, ev2 = kt.best_tip("Home", "Away", model)
check(f"Heimfavorit → Heimsieg-Tipp ({th2}:{ta2})", th2 > ta2)
print()

# --- Team-Name-Mapping ---
print("Team-Name-Mapping:")
check("Bayern", kt._normalize_team("Bayern Munich") == "FC Bayern München")
check("Gladbach", kt._normalize_team("M'gladbach") == "Borussia Mönchengladbach")
check("Mainz", kt._normalize_team("FSV Mainz 05") == "1. FSV Mainz 05")
check("Leverkusen", kt._normalize_team("Bayer Leverkusen") == "Bayer 04 Leverkusen")
check("Heidenheim", kt._normalize_team("1. FC Heidenheim") == "1. FC Heidenheim 1846")
check("Unbekannt bleibt", kt._normalize_team("Unbekannt FC") == "Unbekannt FC")
# Aufsteiger 2026/27 — Odds-API-Kurznamen (Regression: fielen sonst auf "Nur Modell")
check("Elversberg", kt._normalize_team("Elversberg") == "SV 07 Elversberg")
check("SV Elversberg (Kicktipp/Odds-Variante)",
      kt._normalize_team("SV Elversberg") == "SV 07 Elversberg")
check("SC Paderborn", kt._normalize_team("SC Paderborn") == "SC Paderborn 07")
check("Schalke", kt._normalize_team("Schalke") == "FC Schalke 04")

# Aktueller BL1-Kader 2026/27 (OpenLigaDB-Namen) — muss identity-safe sein, damit
# der Odds-Join greift, wenn die Quelle den kanonischen Namen nutzt. Bei jedem
# Aufsteiger-Wechsel pflegen: erzwingt den saisonalen Mapping-Check (Betrieb).
BL1_2026_27 = [
    "FC Bayern München", "Borussia Dortmund", "Bayer 04 Leverkusen", "RB Leipzig",
    "Eintracht Frankfurt", "SC Freiburg", "TSG Hoffenheim", "1. FC Union Berlin",
    "VfB Stuttgart", "SV Werder Bremen", "1. FSV Mainz 05", "FC Augsburg",
    "Borussia Mönchengladbach", "1. FC Köln", "Hamburger SV", "FC Schalke 04",
    "SC Paderborn 07", "SV 07 Elversberg",
]
for _t in BL1_2026_27:
    check(f"identity-safe: {_t}", kt._normalize_team(_t) == _t)
print()

# --- Trainings-Split (Data-Leakage + Regression gegen den date.year-Bug) ---
print("Trainings-Split:")
from datetime import datetime

def _mk(mid, season, league, md, year, month):
    return {"id": mid, "matchday": md, "date": datetime(year, month, 1),
            "home": "H", "away": "A", "home_goals": 1, "away_goals": 0,
            "league": league, "season": season}

# Laufende Saison = 2026/27. Die Vorsaison-Rückrunde (2025/26) wird im
# Kalenderjahr 2026 gespielt — genau daran ist der alte date.year-Filter zerbrochen.
_ms = [
    _mk("vor-rueck", 2025, "bl1", 30, 2026, 3),   # Vorsaison-Rückrunde, Jahr 2026
    _mk("vor-hin",   2025, "bl1", 5,  2025, 9),    # Vorsaison-Hinrunde, Jahr 2025
    _mk("cur-md1",   2026, "bl1", 1,  2026, 8),    # laufend, Spieltag 1
    _mk("cur-md3",   2026, "bl1", 3,  2026, 9),    # laufend, Spieltag 3
    _mk("cur-md7",   2026, "bl1", 7,  2026, 10),   # laufend, Spieltag 7
    _mk("cur-bl2",   2026, "bl2", 8,  2026, 8),    # laufend, 2. Liga (andere Liga)
    _mk("cur-bl2-past",   2026, "bl2", 2,  2026, 8),   # laufende 2. Liga, Aug (Vergangenheit)
    _mk("cur-bl2-future", 2026, "bl2", 20, 2026, 12),  # laufende 2. Liga, Dez (ZUKUNFT → Leak)
]

def _ids(matches):
    return {m["id"] for m in matches}

# Spieltag 1: laufende 1.-Liga-Saison komplett raus, alles andere bleibt
s1 = _ids(kt.training_split(_ms, 2026, 1))
check("MD1: Vorsaison-Rückrunde bleibt (der Bug!)", "vor-rueck" in s1)
check("MD1: Vorsaison-Hinrunde bleibt", "vor-hin" in s1)
check("MD1: 2. Liga (andere Liga) bleibt", "cur-bl2" in s1)
check("MD1: laufende Saison MD1 raus", "cur-md1" not in s1)
check("MD1: laufende Saison MD7 raus", "cur-md7" not in s1)

# Spieltag 5: nur laufende 1.-Liga-Spieltage >= 5 raus, MD1/MD3 bleiben
s5 = _ids(kt.training_split(_ms, 2026, 5))
check("MD5: laufende MD3 bleibt (3 < 5)", "cur-md3" in s5)
check("MD5: laufende MD7 raus (7 >= 5)", "cur-md7" not in s5)
check("MD5: Vorsaison-Rückrunde bleibt", "vor-rueck" in s5)

# Regression: der alte date.year-Filter hätte die Vorsaison-Rückrunde verworfen
_buggy = _ids([m for m in _ms
               if not (m["matchday"] >= 1 and m["date"].year >= 2026)])
check("Alter Bug hätte Vorsaison-Rückrunde verworfen", "vor-rueck" not in _buggy)
check("Fix behält 324-Äquivalent (mehr als der Bug)", len(s1) > len(_buggy))

# Datums-Cutoff (ref_date): schließt den BL2-Zukunfts-Leak (Review-Finding 2026-08-21)
_cutoff = datetime(2026, 10, 1)
s_cut = _ids(kt.training_split(_ms, 2026, 1, ref_date=_cutoff))
check("Cutoff: künftiges BL2-Spiel (Dez) RAUS — der Leak", "cur-bl2-future" not in s_cut)
check("Cutoff: vergangenes BL2-Spiel (Aug) bleibt", "cur-bl2-past" in s_cut)
check("Cutoff: Vorsaison bleibt (kein date.year-Bug)",
      "vor-hin" in s_cut and "vor-rueck" in s_cut)
check("Ohne ref_date: künftiges BL2 bleibt drin (rückwärtskompatibel)",
      "cur-bl2-future" in _ids(kt.training_split(_ms, 2026, 1)))
print()

# --- _odds_val Fallback-Kette (Closing → Pre-Closing → generisch) ---
print("_odds_val (Regression gegen die O/U-Closing-Bug-Klasse):")
check("Closing bevorzugt", kt._odds_val({"PSCH": "2.0", "PSH": "1.9"}, "PSCH", "PSH", "PH") == 2.0)
check("Fallback wenn Closing fehlt", kt._odds_val({"PSH": "1.9"}, "PSCH", "PSH", "PH") == 1.9)
check("Leerer Wert übersprungen", kt._odds_val({"PSCH": "", "PSH": "1.9"}, "PSCH", "PSH") == 1.9)
check("Null übersprungen (v>0)", kt._odds_val({"PSCH": "0", "PSH": "1.9"}, "PSCH", "PSH") == 1.9)
check("Unparsebar übersprungen", kt._odds_val({"PSCH": "x", "PSH": "1.9"}, "PSCH", "PSH") == 1.9)
check("Nichts vorhanden → 0.0", kt._odds_val({}, "PSCH", "PSH") == 0.0)
print()

# --- football-data-Teamnamen: alle BL1-Teams der CSV-Saisons sind gemappt ---
print("Team-Mapping football-data → OpenLigaDB:")
check("Hamburg → Hamburger SV", kt._normalize_team("Hamburg") == "Hamburger SV")
check("Braunschweig gemappt", kt._normalize_team("Braunschweig") == "Eintracht Braunschweig")
check("Ingolstadt gemappt", kt._normalize_team("Ingolstadt") == "FC Ingolstadt 04")
print()

# --- fetch_odds_csv: unvollständiger Cache wird nach TTL neu geladen, vollständiger nie ---
print("fetch_odds_csv (Cache-TTL für unfertige Saison):")
# Pinnacle fehlt (football-data seit 01/2026) → Fallback Markt-Ø; Pinnacle hat Vorrang
check("Avg-Closing-Fallback ohne Pinnacle", kt._odds_val({"AvgCH": "2.1"}, "PSCH", "PSH", "PH", "AvgCH", "AvgH") == 2.1)
check("Pinnacle vor Avg", kt._odds_val({"PSCH": "2.0", "AvgCH": "2.1"}, "PSCH", "PSH", "PH", "AvgCH", "AvgH") == 2.0)

import contextlib as _ctl, io as _io, os as _os, tempfile as _tmp, pathlib as _pl
_hdr = "HomeTeam,AwayTeam,FTHG,FTAG,PSCH,PSCD,PSCA\n"
_row = "Hamburg,Dortmund,1,1,3.0,3.5,2.3\n"
class _Resp:
    text = _hdr + _row * 306
    def raise_for_status(self): pass
_calls = []
_orig_get, _orig_dir = kt.requests.get, kt.CACHE_DIR
with _tmp.TemporaryDirectory() as _d:
    kt.CACHE_DIR = _pl.Path(_d)
    kt.requests.get = lambda *a, **k: (_calls.append(a), _Resp())[1]
    _f = kt.CACHE_DIR / "odds_D1_1999.csv"
    try:
        with _ctl.redirect_stdout(_io.StringIO()):
            _f.write_text(_hdr + _row * 150, encoding="utf-8-sig")      # halbe Saison, frisch
            _r1 = kt.fetch_odds_csv(1999)
            _c1 = len(_calls)
            _old = _f.stat().st_mtime - 3600 * (kt.SEASON_CACHE_HOURS + 1)
            _os.utime(_f, (_old, _old))                                  # jetzt veraltet
            _r2 = kt.fetch_odds_csv(1999)
            _c2 = len(_calls)
            _os.utime(_f, (_old, _old))                                  # komplett + alt
            _r3 = kt.fetch_odds_csv(1999)
            _c3 = len(_calls)
            _f.write_text(_hdr + _row * 150, encoding="utf-8-sig"); _os.utime(_f, (_old, _old))
            def _boom(*a, **k): raise kt.requests.ConnectionError("offline")
            kt.requests.get = _boom
            _r4 = kt.fetch_odds_csv(1999)
    finally:
        kt.requests.get, kt.CACHE_DIR = _orig_get, _orig_dir
check("frischer Teil-Cache wird genutzt (kein Download)", len(_r1) == 150 and _c1 == 0)
check("veralteter Teil-Cache wird neu geladen", len(_r2) == 306 and _c2 == 1)
check("vollständige Saison bleibt dauerhaft gecacht", len(_r3) == 306 and _c3 == 1)
check("Download-Fehler → Fallback auf alten Cache", len(_r4) == 150)
print()

# --- odds_to_score_matrix reproduziert die Quoten-Inputs (KL-Fidelity, nicht nur Orientierung) ---
print("odds_to_score_matrix (Round-Trip: Matrix reproduziert die Inputs):")
def _hda(mat):
    n = kt.MAX_GOALS + 1
    return (float(np.sum(mat[np.tril_indices(n, -1)])), float(np.trace(mat)),
            float(np.sum(mat[np.triu_indices(n, 1)])))
for _p in [(0.5, 0.3, 0.2), (0.25, 0.28, 0.47), (0.7, 0.18, 0.12), (0.45, 0.27, 0.28)]:
    _m = kt.odds_to_score_matrix(*_p)
    _ph, _pd, _pa = _hda(_m)
    _err = max(abs(_ph-_p[0]), abs(_pd-_p[1]), abs(_pa-_p[2]))
    check(f"H/D/A {_p} reproduziert (max-Fehler {_err:.3f})", _err < 0.04)
# Dixon-Coles-ρ: verschiebt Masse INNERHALB der Tendenz (1:0/0:1 → 1:1/0:0), H/D/A bleibt
_mr = kt.odds_to_score_matrix(0.45, 0.27, 0.28)
_m0 = kt.odds_to_score_matrix(0.45, 0.27, 0.28, rho=0.0)
check("Matrix normiert & nicht-negativ", abs(_mr.sum() - 1) < 1e-9 and _mr.min() >= 0)
check("ρ<0 hebt 1:1 gegenüber unabhängigem Poisson", _mr[1, 1] > _m0[1, 1])
check("ρ<0 senkt den 1:0-Anteil am Heimsieg",
      _mr[1, 0] / _hda(_mr)[0] < _m0[1, 0] / _hda(_m0)[0])
check("H/D/A trotz ρ identisch reproduziert",
      max(abs(x - y) for x, y in zip(_hda(_mr), _hda(_m0))) < 0.005)
_mx = kt.odds_to_score_matrix(0.93, 0.05, 0.02)   # Extrem-Favorit: τ bleibt gültig
check("Extrem-Favorit: endlich & normiert", np.isfinite(_mx).all() and abs(_mx.sum() - 1) < 1e-9)
# O/U-Branch: reproduziert zusätzlich P(over 2.5), Favorit bleibt Favorit
_mou = kt.odds_to_score_matrix(0.4, 0.3, 0.3, p_over=0.60, ou_line=2.5)
_n = kt.MAX_GOALS + 1
_over = float(sum(_mou[i, j] for i in range(_n) for j in range(_n) if i + j > 2.5))
check(f"O/U-Branch reproduziert P(over)=0.60 (ist {_over:.3f})", abs(_over-0.60) < 0.04)
_oh, _od, _oa = _hda(_mou)
check("O/U-Branch: Heim bleibt Favorit", _oh > _od and _oh > _oa)
print()

# --- compute_tip (der ECHTE Prod-Tipp: Modell + Odds-Mix; best_tip ist nur Modell-only) ---
print("compute_tip (Modell + Odds-Blend):")
_th, _ta, _ev = kt.compute_tip("Home", "Away", model)  # 'model' = Heimfavorit (oben def.)
check(f"Ohne Odds, Heimfav → Heimsieg-Tipp ({_th}:{_ta})", _th > _ta)
check("Tipp im gültigen Bereich [0..MAX_TIP_GOALS]",
      0 <= _th <= kt.MAX_TIP_GOALS and 0 <= _ta <= kt.MAX_TIP_GOALS)
# Symmetrisches Modell, aber Odds klar auswärts → 70%-Blend zieht auf Auswärtssieg
_odds_away = {("A", "B"): {"p_home": 0.15, "p_draw": 0.20, "p_away": 0.65}}
_tha, _taa, _ = kt.compute_tip("A", "B", model_sym, _odds_away)
check(f"Odds (Auswärtsfav) überstimmen sym. Modell ({_tha}:{_taa})", _tha < _taa)
print()

# --- time_weight (Halbwertszeit-Gewichtung, trägt den DC-Fit) ---
print("time_weight:")
from datetime import timedelta
_ref = datetime(2026, 1, 1)
check("t=0 → Gewicht 1.0", abs(kt.time_weight(_ref, _ref) - 1.0) < 1e-9)
check("t=Halbwertszeit → 0.5", abs(kt.time_weight(_ref - timedelta(days=100), _ref, 100) - 0.5) < 1e-6)
check("monoton fallend (älter < neuer)",
      kt.time_weight(_ref - timedelta(days=200), _ref, 100) < kt.time_weight(_ref - timedelta(days=50), _ref, 100))
check("Zukunft geklemmt → 1.0", abs(kt.time_weight(_ref + timedelta(days=30), _ref, 100) - 1.0) < 1e-9)
print()

# --- parse_matches (speist den Split: Endergebnis/Saison/Liga/Datum korrekt, Ungespieltes raus) ---
print("parse_matches:")
_raw = [
    {"group": {"groupOrderID": 7}, "matchDateTimeUTC": "2026-03-01T15:30:00Z",
     "team1": {"teamName": "FC A"}, "team2": {"teamName": "FC B"},
     "matchResults": [{"resultTypeID": 1, "pointsTeam1": 1, "pointsTeam2": 0},
                      {"resultTypeID": 2, "pointsTeam1": 2, "pointsTeam2": 1}]},
    {"group": {"groupOrderID": 8}, "matchDateTimeUTC": "2026-03-08T15:30:00Z",
     "team1": {"teamName": "FC C"}, "team2": {"teamName": "FC D"},
     "matchResults": []},  # noch nicht gespielt → muss rausfallen
]
_pm = kt.parse_matches(_raw, "bl1", 2025)
check("Nur gespielte Matches (1 von 2)", len(_pm) == 1)
check("Endergebnis (resultTypeID==2) genommen",
      _pm[0]["home_goals"] == 2 and _pm[0]["away_goals"] == 1)
check("Saison/Liga/Spieltag korrekt",
      _pm[0]["season"] == 2025 and _pm[0]["league"] == "bl1" and _pm[0]["matchday"] == 7)
check("Datum geparst (Jahr 2026)", _pm[0]["date"].year == 2026)
print()

# --- submit_tips.parse_form (Formular-Parsing, robust gegen Post-Submit-Layout) ---
print("submit_tips.parse_form:")
import submit_tips as st

def _row(tid, home, away, hv="", gv=""):
    return (f'<tr><td class="nw kicktipp-time">Fr 20:30</td>'
            f'<td class="nw">{home}</td><td class="nw">{away}</td>'
            f'<td class="kicktipp-tippabgabe">'
            f'<input name="spieltippForms[{tid}].heimTipp" value="{hv}">'
            f'<input name="spieltippForms[{tid}].gastTipp" value="{gv}"></td>'
            f'<td class="nw quoten">1.20</td></tr>')

def _form(rows):
    return ('<form action="/baeurer/tippabgabe">'
            '<input type="hidden" name="csrf" value="tok">'
            f'<table><tbody>{"".join(rows)}</tbody></table></form>')

# Vor der Abgabe: leere Tippfelder → Spiele erkannt, has_tip False
_f1, _b1, _g1 = st.parse_form(_form([_row(101, "FC Bayern München", "VfB Stuttgart")]), "baeurer")
check("Formular gefunden", _f1 is True)
check("1 Spiel geparst (leer)", len(_g1) == 1)
check("Team-Namen korrekt", _g1[0]["home"] == "FC Bayern München" and _g1[0]["away"] == "VfB Stuttgart")
check("tid extrahiert", _g1[0]["tid"] == "101")
check("has_tip False bei leerem Feld", _g1[0]["has_tip"] is False)
check("base_fields hat hidden, nicht die Tippfelder",
      _b1.get("csrf") == "tok" and not any(".heimTipp" in k for k in _b1))

# Nach der Abgabe: vorbefüllte Tippfelder → has_tip True (das war der Bug-Kern)
_f2, _b2, _g2 = st.parse_form(_form([_row(101, "FC Bayern München", "VfB Stuttgart", "2", "0")]), "baeurer")
check("has_tip True bei vorbefülltem Feld (Post-Submit)", _g2[0]["has_tip"] is True)

# Falsches/kein Tippabgabe-Formular → form_found False, keine Spiele (kein Crash)
_f3, _b3, _g3 = st.parse_form('<form action="/andere/seite"></form>', "baeurer")
check("Fremdes Formular → form_found False", _f3 is False)
check("Fremdes Formular → keine Spiele", _g3 == [])

# Formular ohne Spielzeilen (Post-Submit-Interstitial) → gefunden, aber leer
_f4, _b4, _g4 = st.parse_form('<form action="/baeurer/tippabgabe"></form>', "baeurer")
check("Leeres Tippformular → gefunden, keine Spiele", _f4 is True and _g4 == [])

# NoOpenMatchday muss von SystemExit erben: ungefangen → Exit 1 (bisheriges
# Verhalten), UND die Post-Submit-Verifikation (except SystemExit) fängt es weiter.
check("NoOpenMatchday ist SystemExit-Subklasse", issubclass(st.NoOpenMatchday, SystemExit))
print()

# --- submit_tips.apply_cookie_string (Cookie-Reuse-Login) ---
print("submit_tips.apply_cookie_string:")
import requests as _rq
_s = _rq.Session()
st.apply_cookie_string(_s, "SESSION=abc123; kurzname=info; cf_clearance=xyz")
_ck = _s.cookies.get_dict(domain="www.kicktipp.de")
check("SESSION-Cookie geladen", _ck.get("SESSION") == "abc123")
check("alle Paare übernommen", _ck.get("kurzname") == "info" and _ck.get("cf_clearance") == "xyz")
# Robust gegen Werte mit '=' (z.B. base64-Padding) und Leerraum/Leer-Teile
_s2 = _rq.Session()
st.apply_cookie_string(_s2, " SESSION=YQ==ab ; ; =leer ")
_ck2 = _s2.cookies.get_dict(domain="www.kicktipp.de")
check("Wert mit '=' bleibt intakt", _ck2.get("SESSION") == "YQ==ab")
check("leere/namenlose Teile ignoriert", "" not in _ck2 and len(_ck2) == 1)
# Header-Prefix "cookie:" wird entfernt
_s3 = _rq.Session()
st.apply_cookie_string(_s3, "cookie: SESSION=abc; kurzname=info")
check("'cookie:'-Prefix entfernt", _s3.cookies.get_dict(domain="www.kicktipp.de").get("SESSION") == "abc")
# DevTools-Tabelle (Tab-getrennt, mit Kopfzeile) wird geparst
_s4 = _rq.Session()
st.apply_cookie_string(_s4, "Name\tValue\tDomain\nSESSION\tMjQ0\t.kicktipp.de\nkurzname\tinfo\t.kicktipp.de")
_ck4 = _s4.cookies.get_dict(domain="www.kicktipp.de")
check("Tabellen-Zeilen geparst", _ck4.get("SESSION") == "MjQ0" and _ck4.get("kurzname") == "info")
check("Tabellen-Kopfzeile übersprungen", "Name" not in _ck4)
print()

# --- archive_odds.due_snapshot (welcher Quoten-Schnappschuss ist fällig?) ---
print("archive_odds.due_snapshot:")
import archive_odds as ao
check("letzte Stunde → late", ao.due_snapshot(45, set()) == "late")
check("late nur einmal", ao.due_snapshot(45, {"late"}) is None)
check("late auch wenn early schon da", ao.due_snapshot(45, {"early"}) == "late")
check("6 h vorher → early", ao.due_snapshot(360, set()) == "early")
check("early nur einmal", ao.due_snapshot(360, {"early"}) is None)
check("mehr als 24 h vorher → nichts", ao.due_snapshot(3000, set()) is None)
check("nach Anpfiff → nichts (keine In-Play-Quoten)", ao.due_snapshot(-5, set()) is None)
check("Saison aus Datum (Januar → Vorjahr)", ao.season_of(ao.datetime(2027, 1, 20)) == 2026)
print()

# --- Ergebnis ---
if errors == 0:
    print("Alle Tests bestanden.")
else:
    print(f"{errors} Test(s) fehlgeschlagen!")
    sys.exit(1)
