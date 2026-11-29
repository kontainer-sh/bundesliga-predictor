# Bundesliga Predictor

Statistisches Vorhersagemodell für die Bundesliga, optimiert auf das Kicktipp-Punkteschema.

Kombiniert ein **Dixon-Coles-Modell** (Teamstärke aus historischen Ergebnissen) mit **Pinnacle-Wettquoten** (Markt-Konsens) zu einem erwartungswert-optimalen Tipp.

**Live-Tipps:** [kontainer.sh/bundesliga-predictor](https://kontainer.sh/bundesliga-predictor/) (automatisch aktualisiert vor jedem Spieltag)

## Ergebnisse (Backtest Saison 2024/25, Spieltag 1–30, 270 Spiele)

| Modus | Punkte | Ø / Spiel |
|---|---|---|
| Nur Modell | 206 | 0.763 |
| Modell + Quoten | **224** | **0.830** |

Punkteschema: Tendenz 1, Tordifferenz/Remis 2, Exakt 3 (konfigurierbar im Code).

Hinweis zur Einzelsaison: Mit der bis 2026-11 genutzten Quoten-Matrix (unabhängiges Poisson) waren es hier 228 Punkte. Die Umstellung auf die Dixon-Coles-korrigierte Matrix kostet in *dieser* Saison 4 Punkte, bringt über 13 Bundesliga-Saisons aber +32 (≈ +3 pro Saison) und auf 66.000 Spielen anderer Ligen signifikant +0,011 Pkt/Spiel — eine einzelne Saison ist Rauschen ([EXPERIMENTS.md](EXPERIMENTS.md), 2026-11-29).

Eine Einordnung dieser Zahlen — gegenüber einem uninformierten Baseline und gegenüber dem theoretisch erreichbaren Maximum — findet sich im Abschnitt [Theoretische Grenzen](#theoretische-grenzen).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional: API-Key für Live-Quoten ([The Odds API](https://the-odds-api.com), kostenlos, 500 Credits/Monat):

```bash
echo "ODDS_API_KEY=dein_key" > .env
```

## Verwendung

### Tipps für den nächsten Spieltag

```bash
python kicktipp.py predict --season 2025 --matchday 31
```

Mit `ODDS_API_KEY` in `.env` werden automatisch aktuelle Pinnacle-Quoten einbezogen (markiert mit ⚡). Ohne Key wird nur das Dixon-Coles-Modell genutzt.

### Backtesting

```bash
# Nur Modell
python kicktipp.py backtest --season 2024

# Mit historischen Quoten
python kicktipp.py backtest --season 2024 --use-odds

# Einzelergebnisse anzeigen
python kicktipp.py backtest --season 2024 --use-odds -v

# Bestimmter Spieltag-Bereich
python kicktipp.py backtest --season 2024 --from-matchday 10 --to-matchday 30
```

## Wie es funktioniert

### Datenquellen

| Quelle | Daten | Kosten |
|---|---|---|
| [OpenLigaDB](https://www.openligadb.de) | Ergebnisse 1. + 2. Bundesliga | Kostenlos |
| [football-data.co.uk](https://www.football-data.co.uk) | Historische Pinnacle-Quoten (Backtest) | Kostenlos |
| [The Odds API](https://the-odds-api.com) | Live-Quoten vor Spieltag (Predict) | Kostenlos (500 Req/Monat) |

### Modell

#### 1. Dixon-Coles (30% Gewicht)

Das [Dixon-Coles-Modell](https://doi.org/10.1111/1467-9876.00065) (1997) ist die Standardmethode zur Vorhersage von Fußballergebnissen. Jedes Team hat zwei Parameter:

- **Angriffsstärke** α_i — wie viele Tore Team i schießt
- **Abwehrstärke** β_i — wie viele Tore Team i zulässt

Die erwarteten Tore in einem Spiel Home vs. Away sind:

```
λ_home = exp(α_home - β_away + γ)    # γ = Heimvorteil
λ_away = exp(α_away - β_home)
```

Tore folgen einer **Poisson-Verteilung**: P(k Tore) = λ^k · e^(-λ) / k!

Die Wahrscheinlichkeit für ein Ergebnis h:a ist dann P(h) · P(a), korrigiert um einen **Abhängigkeitsfaktor ρ** für niedrige Ergebnisse (0:0, 1:0, 0:1, 1:1), weil diese empirisch häufiger/seltener auftreten als unabhängiges Poisson vorhersagt.

Die Parameter werden per **Maximum-Likelihood-Schätzung** auf historischen Ergebnissen gefittet, mit exponentiellem **Zeitgewicht** (Halbwertszeit 300 Tage), sodass neuere Spiele stärker zählen.

#### 2. Pinnacle-Quoten (70% Gewicht)

Die **Closing-Quoten** des Buchmachers Pinnacle (bekannt für die schärfsten Linien am Markt — die Schlusslinie kurz vor Anpfiff gilt als effizienteste öffentlich verfügbare Prognose) werden in eine Score-Matrix umgerechnet:

1. **Overround entfernen**: Die impliziten Wahrscheinlichkeiten P(H), P(D), P(A) werden aus den Dezimalquoten extrahiert und auf 100% normalisiert.
2. **Poisson-Fit**: λ_home und λ_away werden so gewählt, dass die resultierende Poisson-Verteilung die H/D/A-Wahrscheinlichkeiten möglichst gut reproduziert (Minimierung der KL-Divergenz). Die Ränder sind Poisson, die niedrigen Ergebnisse (0:0, 1:0, 0:1, 1:1) werden wie im Dixon-Coles-Modell mit einem festen **ρ = −0,10** korrigiert: Unabhängiges Poisson trifft zwar H/D/A, überschätzt aber 0:0/1:0/0:1 um ~17–20 % und unterschätzt 2:1/1:2/2:2 — genau die Verteilung *innerhalb* der Tendenz, die über Exakt- und Differenz-Punkte entscheidet.
3. **Score-Matrix**: P(h:a) für alle Ergebnisse von 0:0 bis 8:8.

Die Score-Matrizen aus Dixon-Coles und Quoten werden **gewichtet gemischt** (70/30), um die Stärken beider Ansätze zu kombinieren.

#### 3. Tipp-Optimierung

Für jeden Kandidaten-Tipp (0:0 bis 2:2) wird der **erwartete Kicktipp-Punkteertrag** berechnet:

```
E[Punkte | Tipp t] = Σ P(h:a) · Punkte(t, h:a)
```

Der Tipp mit dem höchsten Erwartungswert wird gewählt. Dies wird analytisch exakt über die gesamte Score-Matrix berechnet (`numpy.einsum`), nicht per Monte-Carlo-Simulation — mathematisch äquivalent, aber schneller und deterministisch.

#### Warum Poisson?

Die Poisson-Verteilung passt erstaunlich gut auf Fußballtore (empirisch überprüft auf 4.590 Bundesliga-Spielen 2010–2025):

| Kennzahl | Poisson-Annahme | Bundesliga empirisch |
|---|---|---|
| Var/Mean (Heimtore) | 1.000 | 1.154 |
| Var/Mean (Auswärtstore) | 1.000 | 1.120 |
| Häufigstes Ergebnis | 1:1 (10.9%) | 1:1 (11.5%) |

Es zeigt sich eine moderate Überdispersion (~12–15 %), die bei der Stichprobengröße statistisch signifikant ist. Tests mit der Negativen Binomialverteilung als flexiblere Alternative bringen jedoch keine messbare Verbesserung beim Kicktipp-Punkteschema — der Effekt ist real, aber für unser Optimierungsziel irrelevant.

### Optimierte Hyperparameter (Cross-Validation über 3 Saisons)

| Parameter | Wert | Bedeutung |
|---|---|---|
| `HALF_LIFE_DAYS` | 300 | Zeitgewichtung: ~10 Monate Halbwertszeit |
| `MAX_TIP_GOALS` | 2 | Tipps nur bis 2:2 (konservativ) |
| `NUM_PREV_SEASONS` | 3 | Trainingsdaten aus 3 Vorsaisons |
| `ODDS_WEIGHT` | 0.7 | 70% Quoten, 30% Modell |
| `ODDS_RHO` | −0.10 | Dixon-Coles-ρ der Quoten-Matrix (per Log-Likelihood auf 74.513 Spielen, nicht auf Punkten gewählt) |

### Was wir getestet haben (und was nicht hilft)

| Ansatz | Ergebnis |
|---|---|
| xG (Expected Goals) | ±0 — schon in den Quoten enthalten |
| Negative Binomialverteilung | ±0 — Poisson passt gut genug |
| L2-Regularisierung | ±0 — genug Trainingsdaten |
| Over/Under-Quoten | ±0 auf Closing (n.s.); älteres −11 Pkt war gegen Pre-Closing gemessen |
| Asian Handicap + Totals (Exact-Score-Proxy) | ±0 — Tordifferenz steckt schon in 1X2 ([EXPERIMENTS.md](EXPERIMENTS.md)) |
| Teamspezifischer Heimvorteil | -13 Pkt — Overfitting |
| Remis-Boost | -13 Pkt — Modell optimiert schon korrekt |
| Tipps bis 3 Tore (`MAX_TIP_GOALS=3`) | ±0 auf 74.513 Spielen — EV-max wählt sie praktisch nie |
| Power-De-Vig statt proportional | ±0 (−0,001 Pkt/Spiel) |
| Score-Matrix Recalibration | -33 Pkt — Bias-Muster instabil über Saisons |

### Statistische Validierung (Mai / August 2026)

Vier Tests zum Mehrwert des DC-Modells gegenüber reiner Markt-Replikation (λ=1.0).
Die ersten drei sind diagnostisch über 918 BL1-Spiele (Saisons 2022/23–2024/25);
der Diebold-Mariano-Test läuft über 1186 Spiele gegen die Pinnacle-**Closing**-Line:

| Test | Befund |
|---|---|
| **Disagreement-Test** (Paired Bootstrap nur auf Spielen, bei denen Modell ≠ Quoten tippen) | Kein signifikanter Edge: λ=0.7 → 182 Disagreements (19,8 %), p=0.775; λ=0.3 → p=0.875. Der scheinbare λ=0.3-Vorteil aus dem λ-Sweep ist ein Single-Season-Artefakt. |
| **EV-Gap-Sensitivität** (binweise Auswertung nach EV(bester Tipp) − EV(zweitbester)) | 77,5 % aller Disagreements liegen bei Gap < 0.01 Pkt. Bei Gap ≥ 0.04 stimmen Modell und Quoten zu 100 % überein. Pro Bin keine konsistente Richtung des Δ. |
| **Calibration-Test** (Brier, LogLoss, ECE für 1X2/Over/BTTS) | Auf **1X2** alle Strategien gut kalibriert (ECE < 0.03; der 70/30-Mix am besten). Auf **Over/BTTS** ist die 1X2-only-Rekonstruktion schlecht kalibriert (ECE 0.08–0.11, Overs ~11pp untertippt) — Produktion nutzt bewusst keine Markt-O/U; für die Tipp-Wahl (0:0–2:2, argmax) folgenlos. |
| **Diebold-Mariano-Test** (RPS, *propres* Scoring, 1186 Spiele 2022–2025, Modell vs. Pinnacle-Closing) | Auf 1X2 schlägt die **Closing-Line das Modell signifikant**: RPS 0.1972 vs. 0.2008. Leak-frei und **dependence-aware** geprüft (Newey-West-HAC **p=0.035**, Moving-Block-Bootstrap **p=0.043**; naiv iid p=0.039) — die Signifikanz hält also auch bei Berücksichtigung der Team-/Spieltag-Abhängigkeit. Auf Kicktipp-Punkten verschwindet der Unterschied (n.s.). Richtung extern repliziert (Pitcan 2026). |

**Interpretation:** Auf dem (impropren) Kicktipp-Punkteschema ist zwischen DC-Layer
und reinen Quoten kein Unterschied nachweisbar — das war der Stand von Mai 2026. Der
Diebold-Mariano-Test präzisiert das: Es ist *kein* symmetrisches Remis. Auf einem
propren Maß (RPS) ist die Pinnacle-Closing-Line dem Modell **signifikant überlegen**;
der DC-Layer holt den Markt nicht ein, er repliziert ihn bestenfalls. Der praktische
Wert des DC-Layers ist damit primär der *Fallback-Pfad*: fällt die Odds-API aus oder
ist ein Spiel nicht abgedeckt, übernimmt automatisch das DC-Modell allein
(`kicktipp.py:851-852`). Details und Reproduktion: [EXPERIMENTS.md](EXPERIMENTS.md).

## Theoretische Grenzen

Bezogen auf Spieltag 1–30 der Saison 2024/25 (270 Spiele):

```
Immer 2:1 tippen (uninformiert):        ~192 Pkt
Unser Modell (mit Quoten):               224 Pkt
Poisson-Ceiling (aus H/D/A-Closing):     231 Pkt
Geschätztes wahres Ceiling:             ~237–252 Pkt
Perfektes Oracle:                        810 Pkt
```

Das **Poisson-Ceiling** (231 Pkt) nutzt dieselbe Poisson-Rekonstruktion aus den
H/D/A-Closing-Quoten wie unser Modell. Unser Modell schöpft dieses Ceiling nahezu
vollständig aus (224 von 231 ≈ 97%). Der kleine Rest ist Einzelsaison-Rauschen des
impropren Punktemaßes: Die realisierten Modellpunkte schwanken um wenige Punkte, sobald
sich Trainingsdaten (Leakage-Fix, siehe EXPERIMENTS.md 2026-08-21) oder Quotenquelle
(Pre-Closing → Closing) ändern — genau die Größenordnung, die der Diebold-Mariano-Test
oben quantifiziert. Robust bleibt: Modell und Markt liegen auf Kicktipp-Punkten gleichauf.

Das **wahre Ceiling** mit Pinnacles internem Copula-Modell (volle Score-Verteilung aus Correct
Score-Quoten) liegt jedoch höher. Correct Score-Quoten würden nicht die Tendenz-Trefferquote
verbessern (die kommt bereits aus H/D/A), sondern die Wahl des exakten Ergebnisses innerhalb
der richtigen Tendenz — also mehr 3-Punkt- und 2-Punkt-Treffer statt 1-Punkt-Treffer.
Grobe Abschätzung: +5–20 Punkte, also Ceiling bei ~237–252.

Unser Modell nutzt damit **~60–80% des geschätzten wahren Spielraums**. Ohne Correct
Score-Quoten (nicht kostenlos verfügbar) lässt sich das nicht genauer bestimmen.
Die Berechnung basiert auf einer einzelnen Saison (270 Spiele) und ist auf dem
Kicktipp-Punkteschema entsprechend verrauscht.

In einer 20er-Kicktipp-Liga: Ø Platz 4, ~28% Titelchance, ~95% obere Hälfte.

### Ceiling-Analyse

```bash
python kicktipp.py ceiling --season 2024
python kicktipp.py ceiling --season 2024 --compare-model
python kicktipp.py ceiling --season 2024 --modes market bins
```

## Automatische Tipps (GitHub Action)

Eine GitHub Action generiert täglich um 10:00 MESZ automatisch Tipps für den nächsten Spieltag (wenn dieser innerhalb von 3 Tagen liegt) und legt sie unter `tips/YYYY_YYYY_spieltag_XX.md` ab (z.B. `2025_2026_spieltag_31.md`).

Setup: `ODDS_API_KEY` als [GitHub Secret](https://docs.github.com/en/actions/security-for-github-actions/security-guides/using-secrets-in-github-actions) hinterlegen. Die Action kann auch manuell über den "Run workflow"-Button ausgelöst werden.

## Caching

- **OpenLigaDB / football-data.co.uk**: Dauerhaft in `.cache/` gecacht
- **Live-Quoten**: 6 Stunden Cache (`.cache/live_odds.json`), dann automatisch neu geladen
- Cache löschen für frische Daten: `rm -rf .cache/`

## Punkteschema anpassen

Die vier Konstanten am Anfang von `kicktipp.py` anpassen:

```python
POINTS_TENDENCY = 1       # Sieg: nur Tendenz richtig
POINTS_GOAL_DIFF = 2      # Sieg: Tordifferenz richtig
POINTS_DRAW_TENDENCY = 2  # Unentschieden: Tendenz richtig
POINTS_EXACT = 3          # Exaktes Ergebnis
```

Gängige Kicktipp-Schemata:

| Schema | Tendenz | Differenz | Remis | Exakt |
|---|---|---|---|---|
| 1-2-3 (unser Default) | 1 | 2 | 2 | 3 |
| 2-3-4 (Kicktipp-Standard) | 2 | 3 | 3 | 4 |
| 0-2-3 | 0 | 2 | 2 | 3 |

Nach Änderung des Schemas sollten die Hyperparameter (vor allem `MAX_TIP_GOALS` und `ODDS_WEIGHT`) per Backtest überprüft werden.

## Quellen

- Dixon, M. J., & Coles, S. G. (1997). [Modelling Association Football Scores and Inefficiencies in the Football Betting Market](https://doi.org/10.1111/1467-9876.00065). *Journal of the Royal Statistical Society: Series C*, 46(2), 265–280.
- Heuer, A. (2012). *Der perfekte Tipp: Statistik des Fußballspiels*. Wiley-VCH.
- Cavan, E. (2024). [The Mathematics Behind How Pinnacle Prices Pregame Markets](https://ecavan.medium.com/the-mathematics-behind-how-pinnacle-prices-pregame-markets-a7e21b78a141). Medium.
- Egidi, L., Pauli, F., & Torelli, N. (2018). [Combining historical data and bookmakers' odds in modelling football scores](https://doi.org/10.1177/1471082X18798414). *Statistical Modelling*, 18(5–6), 436–459.

## Lizenz

[MIT](LICENSE)
