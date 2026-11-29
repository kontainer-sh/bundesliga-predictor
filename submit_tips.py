#!/usr/bin/env python3
"""Automatische Tippabgabe bei Kicktipp.

Loggt sich ein, holt das Tippabgabe-Formular des nächsten offenen Spieltags,
ordnet die Modell-Tipps (gleiche Pipeline wie auto_predict) den Spielen zu und
gibt sie ab.

SICHERHEIT:
- DRY-RUN ist Default: es wird nur angezeigt, was getippt würde. Erst mit
  --submit wird wirklich abgegeben.
- Credentials NUR aus Umgebungsvariablen, nie im Repo:
    KICKTIPP_COOKIE     (bevorzugt: roher Cookie-Header einer eingeloggten Browser-
                         Session, z.B. "SESSION=...; kurzname=info". Damit wird der
                         Login-POST ganz übersprungen — nötig, seit Kicktipp dem
                         Login ein Cloudflare-Turnstile-CAPTCHA vorschaltet, das ein
                         Skript-Login blockiert. Cookie läuft ab → neu exportieren.)
    KICKTIPP_EMAIL, KICKTIPP_PASSWORD   (Fallback-Login ohne Cookie; funktioniert nur
                         ohne Turnstile. In GitHub Actions als Secrets, wie ODDS_API_KEY.)
    KICKTIPP_COMMUNITY  (erforderlich: Runden-Slug; ohne ihn bricht das Skript ab)
- Kann ein Spiel nicht eindeutig einem Modell-Tipp zugeordnet werden, bricht das
  Skript ab und gibt NICHTS ab.
- Bereits getippte Spiele bleiben unangetastet (außer --overwrite).
"""
import argparse
import os
import re
import sys
import time
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, ".")
import kicktipp as kt
from auto_predict import find_next_matchday

BASE = "https://www.kicktipp.de"


class NoOpenMatchday(SystemExit):
    """Kein offener Spieltag zum Tippen (Deadline vorbei oder Saisonpause).

    Erbt von SystemExit, damit ein ungefangenes Auftreten weiterhin mit Exit-Code
    1 endet (bisheriges Verhalten). Bei einem täglichen Cron-Lauf ist das aber der
    Normalfall (Tage ohne offenes Formular) — dann fängt main() es mit
    --allow-no-games ab und beendet grün (Exit 0), statt false-red zu melden.
    """

# Kicktipp-Anzeigenamen → OpenLigaDB (nur Abweichungen; Rest via _normalize_team)
KT_TO_OLDB = {
    "1899 Hoffenheim": "TSG Hoffenheim",
    "Bor. Mönchengladbach": "Borussia Mönchengladbach",
    "FSV Mainz 05": "1. FSV Mainz 05",
    "Werder Bremen": "SV Werder Bremen",
    "SV Elversberg": "SV 07 Elversberg",
    "Bayern München": "FC Bayern München",
}


def _oldb(name: str) -> str:
    return KT_TO_OLDB.get(name, kt._normalize_team(name))


# Browsernaher User-Agent: die Seite liegt hinter Cloudflare; ein generischer
# Bot-UA wird eher abgewiesen. Beim Cookie-Reuse zählt ohnehin die Browser-Session.
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0.0.0 Safari/537.36")


def apply_cookie_string(session: requests.Session, cookie_str: str) -> None:
    """Lädt die Cookies einer eingeloggten Browser-Session in die requests-Session.

    Das ist der Cookie-Reuse-Login: man loggt sich einmal im Browser ein (vorbei am
    Turnstile-CAPTCHA) und übergibt dessen Cookies. SESSION trägt die Auth; ein evtl.
    cf_clearance von Cloudflare ist dann auch dabei.

    Robust gegen die üblichen Kopier-Quellen:
      - der `Cookie:`-Request-Header-Wert  ->  "a=1; b=2; ..."  (auch mit Prefix "cookie:")
      - document.cookie                    ->  "a=1; b=2"
      - zeilenweise Paare                  ->  "a=1\\nb=2"
      - die DevTools-Cookie-TABELLE        ->  "a\\t1\\t.domain\\t/...\\nb\\t2\\t..."
    """
    def _add(name, value):
        name, value = name.strip().strip('"'), value.strip().strip('"')
        if name and name.lower() not in ("name", "cookie"):  # Tabellen-Kopfzeile überspringen
            session.cookies.set(name, value, domain="www.kicktipp.de", path="/")

    # optionalen Header-Namen entfernen ("Cookie: a=1; ..." -> "a=1; ...")
    cookie_str = re.sub(r"^\s*cookie\s*:", "", cookie_str, flags=re.I)
    n_before = len(session.cookies)
    for line in cookie_str.splitlines():
        if "=" in line:                      # Header / document.cookie: "a=1; b=2"
            for pair in line.split(";"):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    _add(k, v)
        elif "\t" in line:                   # DevTools-Tabelle: "name\tvalue\t..."
            cols = line.split("\t")
            if len(cols) >= 2:
                _add(cols[0], cols[1])
        else:                                # Leerzeichen-Tabelle: "name value ..."
            cols = line.split()
            if len(cols) >= 2:
                _add(cols[0], cols[1])

    # Letzter Ausweg: ein einzelnes nacktes Token ohne '='/Tab -> als SESSION-Wert deuten
    # (häufiger Kopierfehler: nur der Wert der SESSION-Zelle, ohne 'SESSION=').
    if len(session.cookies) == n_before:
        token = cookie_str.strip()
        if token and not re.search(r"\s", token):
            _add("SESSION", token)


def is_authenticated(session: requests.Session, community: str) -> bool:
    """True, wenn die Session eingeloggt ist.

    Robustes Signal unabhängig vom Spieltag-Zustand: Das Login-Widget (Feld
    `kennung`) erscheint NUR auf ausgeloggten Seiten. Ist es auf der Tippabgabe-
    Seite zu sehen, sind wir nicht (mehr) eingeloggt — typisch bei abgelaufenem Cookie.
    """
    r = session.get(f"{BASE}/{community}/tippabgabe", timeout=30)
    r.raise_for_status()
    return 'name="kennung"' not in r.text


def login(session: requests.Session, email: str, password: str) -> None:
    """Fallback-Login per E-Mail/Passwort (nur ohne Turnstile funktionsfähig).

    Seit Kicktipp dem Login ein Cloudflare-Turnstile-CAPTCHA vorschaltet, wird dieser
    POST still abgewiesen (die Antwort enthält dann KEIN „Zugangsdaten sind fehlerhaft",
    sondern erneut die Login-Seite). Bevorzugt daher KICKTIPP_COOKIE nutzen. Der
    Warmup-GET holt vorab das SESSION-Cookie, das Kicktipp am POST erwartet.
    """
    session.get(f"{BASE}/info/profil/login", timeout=30)  # SESSION-Cookie holen
    r = session.post(f"{BASE}/info/profil/loginaction",
                     data={"kennung": email, "passwort": password}, timeout=30)
    r.raise_for_status()
    # Bei Erfolg leitet Kicktipp weiter; bei Fehler kommt die Login-Seite zurück.
    if "Zugangsdaten sind fehlerhaft" in r.text:
        raise SystemExit("Login fehlgeschlagen — KICKTIPP_EMAIL/PASSWORD prüfen.")


def parse_form(html: str, community: str):
    """Pure Parser: extrahiert (form_found, base_fields, games) aus HTML.

    Wirft nicht — Fehlerfälle (kein Formular, keine Spiele) drückt es über
    form_found bzw. eine leere games-Liste aus, damit die Aufrufer entscheiden
    können (und der Parser testbar bleibt).

    games: Liste {tid, home, away, heim_field, gast_field, has_tip}. `has_tip`
    ist True, sobald ein Tippfeld einen Wert trägt — deckt sowohl bereits
    getippte als auch nach der Abgabe zurückgelieferte (vorbefüllte) Formulare ab.
    """
    soup = BeautifulSoup(html, "html.parser")
    form = soup.find("form", action=f"/{community}/tippabgabe")
    if form is None:
        return False, {}, []

    base_fields = {}
    for inp in form.find_all("input"):
        name = inp.get("name")
        if name and not re.search(r"\.(heim|gast)Tipp$", name):
            base_fields[name] = inp.get("value", "")

    games = []
    for row in form.select("tbody tr"):
        heim_inp = row.find("input", attrs={"name": re.compile(r"\.heimTipp$")})
        gast_inp = row.find("input", attrs={"name": re.compile(r"\.gastTipp$")})
        if not (heim_inp and gast_inp):
            continue
        tid = re.search(r"spieltippForms\[(\d+)\]", heim_inp["name"]).group(1)
        # Teamzellen: Klasse 'nw', aber nicht die Termin- oder Quoten-Zelle.
        team_cells = [td for td in row.find_all("td")
                      if td.get("class") and "nw" in td["class"]
                      and "kicktipp-time" not in td["class"]
                      and "quoten" not in td["class"]]
        if len(team_cells) < 2:
            continue
        games.append({
            "tid": tid,
            "home": team_cells[0].get_text(strip=True),
            "away": team_cells[1].get_text(strip=True),
            "heim_field": heim_inp["name"],
            "gast_field": gast_inp["name"],
            "has_tip": bool((heim_inp.get("value") or "").strip()
                            or (gast_inp.get("value") or "").strip()),
        })
    return True, base_fields, games


def fetch_form(session: requests.Session, community: str,
               retries: int = 2, retry_wait: float = 3.0):
    """Holt das Tippabgabe-Formular des nächsten offenen Spieltags.

    Gibt (base_fields, games) zurück. Direkt nach einer Abgabe (oder bei drei
    schnellen Logins hintereinander) liefert Kicktipp gelegentlich kurz eine
    Seite ohne Spielzeilen (Rate-Limit/Interstitial); deshalb wird bei „keine
    Spiele" ein paar Mal mit kurzer Pause neu geladen, bevor abgebrochen wird.
    Bleibt es leer, ist die Deadline plausibel wirklich vorbei → SystemExit.
    """
    form_found = False
    for attempt in range(retries + 1):
        r = session.get(f"{BASE}/{community}/tippabgabe", timeout=30)
        r.raise_for_status()
        form_found, base_fields, games = parse_form(r.text, community)
        if games:
            return base_fields, games
        if attempt < retries:
            time.sleep(retry_wait)

    if not form_found:
        raise SystemExit("Tippabgabe-Formular nicht gefunden (eingeloggt? Runde korrekt?).")
    raise NoOpenMatchday("Keine offenen Spiele im Formular (Deadline vorbei?).")


def diagnose_form(session: requests.Session, community: str) -> None:
    """Gibt eine SANITISIERTE Struktur der /tippabgabe-Seite aus (für Debugging).

    Bewusst KEIN Freitext, KEINE action/href/id-Attribute und KEIN Community-Slug
    — nur Tag-/Klassen-Skelett, Input-Namensmuster (tippspielId → N), Werte der
    Tipp-Felder (das sind die Modell-Tipps, ohnehin öffentlich) und readonly/disabled.
    Damit lässt sich das Post-Submit-Layout gefahrlos in (öffentlichen) Logs ansehen.
    """
    r = session.get(f"{BASE}/{community}/tippabgabe", timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    form = soup.find("form", action=f"/{community}/tippabgabe")
    print(f"http_status: {r.status_code}")
    print(f"form_tippabgabe_found: {form is not None}")
    if form is None:
        forms = soup.find_all("form")
        print(f"forms_on_page: {len(forms)}")
        for f in forms:
            inputs = f.find_all("input")
            names = {re.sub(r'\[\d+\]', '[N]', i.get('name', '')) for i in inputs}
            print(f"  form: {len(inputs)} inputs, name-muster={sorted(n for n in names if n)[:8]}")
        return

    heim = form.find_all("input", attrs={"name": re.compile(r"\.heimTipp$")})
    gast = form.find_all("input", attrs={"name": re.compile(r"\.gastTipp$")})
    print(f"heimTipp_inputs: {len(heim)} | gastTipp_inputs: {len(gast)}")
    for inp in heim[:4]:
        print(f"  heim-input: type={inp.get('type')} "
              f"readonly={inp.has_attr('readonly')} disabled={inp.has_attr('disabled')} "
              f"value={inp.get('value')!r} class={inp.get('class')}")
    rows = form.select("tbody tr")
    print(f"tbody_tr_count: {len(rows)}")
    for row in rows[:4]:
        cells = []
        for td in row.find_all("td", recursive=False):
            cls = ".".join(td.get("class") or []) or "-"
            marks = ""
            if td.find("input"):
                marks += "+input"
            if td.find("select"):
                marks += "+select"
            cells.append(f"td[{cls}]{marks}")
        print(f"  row: {cells}")


def compute_model_tips(games):
    """Berechnet Modell-Tipps (Modell + Live-Odds) für die Formular-Spiele."""
    info = find_next_matchday()
    if info is None:
        raise NoOpenMatchday("Kein kommender Spieltag (Saisonpause?).")
    season, md = info["season"], info["matchday"]
    all_matches = kt.load_all_matches(season)
    ref_date = datetime.now(tz=timezone.utc)
    model = kt.fit_dixon_coles(
        kt.training_split(all_matches, season, md, ref_date=ref_date), ref_date)
    live_odds = kt.fetch_live_odds() if os.environ.get("ODDS_API_KEY") else {}

    tips, missing = {}, []
    for g in games:
        h, a = _oldb(g["home"]), _oldb(g["away"])
        if h not in model["attack"] or a not in model["attack"]:
            missing.append(f"{g['home']} ({h}) – {g['away']} ({a})")
            continue
        th, ta, _ = kt.compute_tip(h, a, model, live_odds or None)
        tips[g["tid"]] = (th, ta)
    return tips, missing, f"{season}/{season+1} Spieltag {md}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submit", action="store_true",
                    help="Tipps WIRKLICH abgeben (sonst nur Dry-Run)")
    ap.add_argument("--overwrite", action="store_true",
                    help="auch bereits getippte Spiele überschreiben")
    ap.add_argument("--diagnose", action="store_true",
                    help="nur die (sanitisierte) Formularstruktur ausgeben, nichts abgeben")
    ap.add_argument("--allow-no-games", action="store_true",
                    help="bei keinem offenen Spieltag (Deadline vorbei/Saisonpause) grün "
                         "beenden (Exit 0) statt Fehler — für tägliche Cron-Läufe")
    ap.add_argument("--community", default=os.environ.get("KICKTIPP_COMMUNITY"),
                    help="Kicktipp-Runde (Slug); Default aus KICKTIPP_COMMUNITY")
    args = ap.parse_args()

    cookie = os.environ.get("KICKTIPP_COOKIE")
    email = os.environ.get("KICKTIPP_EMAIL")
    password = os.environ.get("KICKTIPP_PASSWORD")
    if not args.community:
        raise SystemExit("KICKTIPP_COMMUNITY (Runden-Slug) nicht gesetzt.")

    session = requests.Session()
    session.headers["User-Agent"] = BROWSER_UA

    if cookie:
        # Struktur-Diagnose (KEINE Werte — nur unsensible Fakten über das Secret).
        print(f"[cookie-debug] len={len(cookie)} has_eq={'=' in cookie} "
              f"has_semicolon={';' in cookie} has_tab={chr(9) in cookie} "
              f"has_newline={chr(10) in cookie or chr(13) in cookie} "
              f"ws_tokens={len(cookie.split())}")
        # Bevorzugter Weg: Browser-Session wiederverwenden (am Turnstile vorbei).
        apply_cookie_string(session, cookie)
        loaded = sorted(session.cookies.get_dict(domain="www.kicktipp.de"))
        # Nur NAMEN loggen (keine Werte — die sind geheim), zur Diagnose.
        print(f"Cookie-Reuse: {len(loaded)} Cookie(s) geladen: {', '.join(loaded) or '(keine!)'}")
        if "SESSION" not in loaded:
            print("  Hinweis: kein 'SESSION'-Cookie dabei. Das ist HttpOnly und fehlt, wenn "
                  "document.cookie kopiert wurde — stattdessen den kompletten 'Cookie:'-"
                  "Request-Header aus dem Network-Tab kopieren.")
        auth_mode = "cookie"
    elif email and password:
        login(session, email, password)
        auth_mode = "login"
    else:
        raise SystemExit("Keine Zugangsdaten: KICKTIPP_COOKIE (empfohlen) oder "
                         "KICKTIPP_EMAIL/KICKTIPP_PASSWORD setzen.")

    if args.diagnose:
        diagnose_form(session, args.community)
        return

    if not is_authenticated(session, args.community):
        if auth_mode == "cookie":
            raise SystemExit(
                "Nicht eingeloggt — KICKTIPP_COOKIE ist vermutlich abgelaufen. "
                "Im Browser neu einloggen und den Cookie-Header (v.a. SESSION) "
                "neu als GitHub-Secret KICKTIPP_COOKIE setzen.")
        raise SystemExit(
            "Login fehlgeschlagen trotz gesetzter Zugangsdaten — vermutlich blockiert "
            "das Turnstile-CAPTCHA den Skript-Login. Bitte KICKTIPP_COOKIE nutzen.")

    try:
        base_fields, games = fetch_form(session, args.community)
        tips, missing, label = compute_model_tips(games)
    except NoOpenMatchday as e:
        if args.allow_no_games:
            print(f"Kein offener Spieltag: {e} — nichts zu tun (Exit 0).")
            return
        raise

    if missing:
        print("FEHLER — Spiele ohne Modell-Zuordnung (KT_TO_OLDB prüfen):")
        for m in missing:
            print(f"  {m}")
        raise SystemExit("Abbruch: nichts abgegeben (keine blinden Tipps).")

    print(f"\n{label} — {'ABGABE' if args.submit else 'DRY-RUN'} (Runde '{args.community}')\n")
    to_submit = 0
    data = dict(base_fields)
    for g in games:
        th, ta = tips[g["tid"]]
        skip = g["has_tip"] and not args.overwrite
        mark = "  [schon getippt — übersprungen]" if skip else ""
        print(f"  {g['home']:26} – {g['away']:26}  {th}:{ta}{mark}")
        if skip:
            continue
        to_submit += 1
        data[g["heim_field"]] = str(th)
        data[g["gast_field"]] = str(ta)
        data[f"spieltippForms[{g['tid']}].tippAbgegeben"] = "true"

    if not args.submit:
        print(f"\nDRY-RUN: {to_submit} Spiele würden abgegeben. "
              f"Mit --submit wirklich absenden.")
        return
    if to_submit == 0:
        print("\nNichts abzugeben (alle schon getippt; --overwrite zum Ersetzen).")
        return

    resp = session.post(f"{BASE}/{args.community}/tippabgabe", data=data, timeout=30)
    resp.raise_for_status()

    # Verifikation: HTTP 200 heißt nicht, dass die Tipps akzeptiert wurden (ein
    # Formular-/Schema-Wechsel könnte still ignorieren). Formular neu holen und
    # prüfen, dass die abgegebenen Spiele jetzt wirklich getippt sind.
    #
    # WICHTIG: Ein erfolgreicher POST darf NICHT als "nicht abgegeben" gemeldet
    # werden, nur weil das Nachlesen hakt. Direkt nach der Abgabe liefert Kicktipp
    # gelegentlich kurz eine Seite ohne Spielzeilen; fetch_form wiederholt das
    # bereits. Scheitert es trotzdem, ist das Ergebnis UNBESTÄTIGT (Warnung,
    # exit 0) — nicht "fehlgeschlagen" (das wäre eine Falschmeldung).
    try:
        _, games_after = fetch_form(session, args.community)
    except SystemExit:
        print(f"\n⚠ {to_submit} Tipps abgeschickt (HTTP {resp.status_code}), aber die "
              f"Verifikation konnte das Formular nicht neu lesen (Kicktipp lieferte "
              f"keine Spielzeilen — evtl. Rate-Limit direkt nach der Abgabe). "
              f"Sehr wahrscheinlich gespeichert; bitte in der App gegenprüfen.")
        return
    after = {g["tid"]: g for g in games_after}
    saved = sum(1 for g in games
                if not (g["has_tip"] and not args.overwrite)
                and after.get(g["tid"], {}).get("has_tip"))
    if saved < to_submit:
        raise SystemExit(
            f"FEHLER: Nur {saved}/{to_submit} Tipps nach der Abgabe im Formular "
            f"bestätigt (HTTP {resp.status_code}). Formular/Schema geändert? "
            f"Bitte manuell prüfen — es wurde NICHT verlässlich abgegeben.")
    print(f"\n✓ {to_submit} Tipps abgegeben und verifiziert (HTTP {resp.status_code}).")


if __name__ == "__main__":
    main()
