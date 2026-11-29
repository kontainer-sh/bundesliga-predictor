#!/usr/bin/env python3
"""Entscheidungs-Schicht mit Trennschärfe testen: Multi-Liga-Backtest der
Quoten→Score-Matrix→Tipp-Kette auf Pinnacle-Closing.

Motivation: Die bisherigen Tests der Score-Schicht (O/U, AH, Recalibration,
MAX_TIP_GOALS) liefen auf ~900 Bundesliga-Spielen — bei einem Standardfehler von
~0.016 Pkt/Spiel ist ein Effekt von +0.01–0.02 (= der gesamte geschätzte
Rest-Headroom) dort prinzipiell nicht nachweisbar. Die Kette ab der Quote ist
aber liga-unabhängig. Dieser Test rechnet sie daher auf allen football-data.co.uk-
Ligen mit Pinnacle-Closing (2012+; O/U-Closing 2019+).

Disziplin gegen Multiple Testing: Auswahl auf den NICHT-deutschen Ligen,
Bestätigung auf D1/D2 (out-of-league). Empirische Korrekturtabellen strikt
walk-forward (nur Saisons < Testsaison).

Daten-Cache: .cache/fd_multi/.
Aufruf:  python backtest_decision_layer.py [--refit]   Varianten gegen die Alt-Produktion
         python backtest_decision_layer.py --prod      ρ im echten Prod-Stack (Bundesliga)
         python backtest_decision_layer.py --round2    Verfeinerungen gegen die ρ-Matrix
         python backtest_decision_layer.py --blend     Odds-Gewicht-Sweep mit der ρ-Matrix
"""
import csv
import io
import math
import sys
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import requests
from scipy.optimize import brentq, minimize

import kicktipp as kt

CACHE = Path(__file__).parent / ".cache" / "fd_multi"
LEAGUES = ["D1", "D2", "E0", "E1", "SP1", "SP2", "I1", "I2", "F1", "F2",
           "N1", "P1", "B1", "SC0", "T1", "G1"]
GERMAN = {"D1", "D2"}
SEASONS = range(2012, 2027)
N = kt.MAX_GOALS + 1
_FACT = np.array([math.factorial(k) for k in range(N)], dtype=float)
_KS = np.arange(N)
RHOS = (-0.05, -0.10, -0.15)


# --------------------------------------------------------------------------- Daten
def _fetch(league: str, season: int) -> str | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{league}_{season}.csv"
    if f.exists():
        return f.read_text(encoding="utf-8-sig", errors="replace")
    url = f"{kt.FOOTBALL_DATA_URL}/{kt._season_code(season)}/{league}.csv"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code != 200 or "FTHG" not in r.text[:2000]:
            return None
        text = r.content.decode("utf-8-sig", errors="replace")
    except requests.RequestException:
        return None
    f.write_text(text, encoding="utf-8")
    return text


def _date(s: str):
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            pass
    return None


def load() -> list[dict]:
    rows = []
    for lg in LEAGUES:
        for s in SEASONS:
            text = _fetch(lg, s)
            if not text:
                continue
            for r in csv.DictReader(io.StringIO(text)):
                oh, od, oa = (kt._odds_val(r, "PSCH"), kt._odds_val(r, "PSCD"),
                              kt._odds_val(r, "PSCA"))
                d = _date(r.get("Date") or "")
                try:
                    hg, ag = int(r["FTHG"]), int(r["FTAG"])
                except (KeyError, ValueError, TypeError):
                    continue
                if not (oh and od and oa and d):
                    continue
                ov, un = kt._odds_val(r, "PC>2.5"), kt._odds_val(r, "PC<2.5")
                rows.append({"lg": lg, "season": s, "date": d.toordinal(),
                             "o": (oh, od, oa), "ou": (ov, un) if ov and un else None,
                             "hg": hg, "ag": ag})
    return rows


def devig_mult(o):
    inv = np.array([1 / x for x in o])
    return inv / inv.sum()


def devig_power(o):
    """Power-Methode: p_i = (1/o_i)^k mit Σp=1 — korrigiert Favorite-Longshot-Bias."""
    inv = np.array([1 / x for x in o])
    k = brentq(lambda k: np.sum(inv ** k) - 1, 0.5, 3.0)
    return inv ** k


# --------------------------------------------------------------------------- Fits
def dc_matrix(lh, la, rho):
    mat = np.outer(np.exp(-lh) * lh ** _KS / _FACT, np.exp(-la) * la ** _KS / _FACT)
    if rho:
        mat[0, 0] *= 1 - lh * la * rho
        mat[0, 1] *= 1 + lh * rho
        mat[1, 0] *= 1 + la * rho
        mat[1, 1] *= 1 - rho
    return mat / mat.sum()


_OVER25 = (_KS[:, None] + _KS[None, :]) > 2.5


def fit_free(p, p_over, rho):
    """(Total, Ratio) frei per Nelder-Mead auf KL(1X2) [+ KL(O/U 2.5)], ρ fix."""
    def obj(x):
        tot, ratio = math.exp(x[1]), math.exp(x[0])
        mat = dc_matrix(tot * ratio / (1 + ratio), tot / (1 + ratio), rho)
        q = np.clip([np.tril(mat, -1).sum(), np.trace(mat), np.triu(mat, 1).sum()], 1e-9, None)
        loss = float(np.sum(p * np.log(p / q)))
        if p_over is not None:
            qo = min(max(mat[_OVER25].sum(), 1e-9), 1 - 1e-9)
            loss += p_over * math.log(p_over / qo) + (1 - p_over) * math.log((1 - p_over) / (1 - qo))
        return loss
    x0 = [math.log(max(p[0], 1e-3) / max(p[2], 1e-3)) * 0.6, math.log(2.7)]
    res = minimize(obj, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-10})
    tot, ratio = math.exp(res.x[1]), math.exp(res.x[0])
    return dc_matrix(tot * ratio / (1 + ratio), tot / (1 + ratio), rho)


def _work(row):
    """Alle Matrix-Varianten eines Spiels. Rückgabe: dict name → 9x9-Matrix."""
    o, ou = row["o"], row["ou"]
    pm, pp = devig_mult(o), devig_power(o)
    po = None
    if ou:
        io_ = 1 / ou[0] + 1 / ou[1]
        po = (1 / ou[0]) / io_
    out = {
        "A": kt.odds_to_score_matrix_poisson(*pm),         # Alt-Produktion (Grid 2.2–3.2)
        "Af": fit_free(pm, None, 0.0),                     # 1X2, Total frei
        "S": kt.odds_to_score_matrix_poisson(*pp),         # Alt-Produktion + Power-De-Vig
    }
    for rho in RHOS:
        out[f"Ar{rho}"] = fit_free(pm, None, rho)
    if po is not None:
        out["B"] = kt.odds_to_score_matrix_poisson(*pm, p_over=po, ou_line=2.5)   # Alt-Hook O/U
        for rho in RHOS:
            out[f"Br{rho}"] = fit_free(pm, po, rho)
    return out


def build(refit=False):
    f = CACHE / "matrices.npz"
    rows = load()
    if f.exists() and not refit:
        z = np.load(f, allow_pickle=True)
        if int(z["n"]) == len(rows):
            return rows, {k: z[k] for k in z.files if k != "n"}
    print(f"  Fitte {len(rows)} Spiele …", flush=True)
    with Pool() as pool:
        res = pool.map(_work, rows, chunksize=200)
    names = sorted({k for r in res for k in r})
    nan = np.full((N, N), np.nan)
    mats = {k: np.stack([r.get(k, nan) for r in res]) for k in names}
    np.savez_compressed(f, n=len(rows), **mats)
    return rows, mats


# --------------------------------------------------------------------------- Auswertung
PTS = np.array([[[[kt.kicktipp_points(th, ta, i, j) for j in range(N)] for i in range(N)]
                 for ta in range(4)] for th in range(4)], dtype=float)   # Tipps bis 3:3


def points(mats, hg, ag, cap):
    """Realisierte Punkte des EV-max-Tipps (Tipps 0..cap) je Spiel + die Tipps."""
    ev = np.einsum("nij,tpij->ntp", mats, PTS[:cap + 1, :cap + 1])
    flat = ev.reshape(len(mats), -1).argmax(1)
    th, ta = flat // (cap + 1), flat % (cap + 1)
    hg_c, ag_c = np.minimum(hg, N - 1), np.minimum(ag, N - 1)
    return PTS[th, ta, hg_c, ag_c], th, ta


def recal_tables(mats, hg, ag, season, bins, k=4):
    """Walk-forward-Korrektur: ratio[bin,h,a] = beobachtet / vorhergesagt (Saisons < s).

    Zellen bis k:k, Rest 1. Rückgabe: korrigierte Matrizen (Saisons ohne Vorlauf unverändert).
    """
    out = mats.copy()
    nb = bins.max() + 1
    for s in np.unique(season):
        tr, te = season < s, season == s
        if tr.sum() < 3000:
            continue
        for b in range(nb):
            m_tr = tr & (bins == b)
            if m_tr.sum() < 500:
                continue
            pred = mats[m_tr][:, :k + 1, :k + 1].sum(0)
            obs = np.zeros((k + 1, k + 1))
            np.add.at(obs, (np.minimum(hg[m_tr], k), np.minimum(ag[m_tr], k)),
                      (hg[m_tr] <= k) & (ag[m_tr] <= k))
            ratio = np.ones((N, N))
            ratio[:k + 1, :k + 1] = (obs + 5) / (pred + 5)          # leichte Glättung
            m_te = te & (bins == b)
            c = mats[m_te] * ratio
            out[m_te] = c / c.sum((1, 2), keepdims=True)
    return out


def cluster_boot(delta, clusters, n_boot=4000, seed=0):
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=delta)
    cnt = np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    means = sums[idx].sum(1) / cnt[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return delta.mean(), lo, hi


def main():
    rows, mats = build("--refit" in sys.argv)
    lg = np.array([r["lg"] for r in rows])
    season = np.array([r["season"] for r in rows])
    hg = np.array([r["hg"] for r in rows])
    ag = np.array([r["ag"] for r in rows])
    cl = np.array([f'{r["lg"]}{r["date"]}' for r in rows])
    has_ou = ~np.isnan(mats["B"][:, 0, 0])
    ger = np.isin(lg, list(GERMAN))
    print(f"\n{len(rows)} Spiele mit Pinnacle-Closing-1X2 ({has_ou.sum()} mit O/U-Closing); "
          f"davon deutsch {ger.sum()} ({(ger & has_ou).sum()} mit O/U)")

    # Favoriten-Bins für die konditionale Korrektur (aus der Produktions-Matrix)
    pH = np.tril(mats["A"], -1).sum((1, 2))
    pA = np.triu(mats["A"], 1).sum((1, 2))
    fav = np.maximum(pH, pA)
    bins = np.digitize(fav, [0.45, 0.60]) * 2 + (pA > pH)     # 6 Bins: Stärke × Seite

    variants = {}                                             # name → (Matrizen, Maske)
    full = np.ones(len(rows), bool)
    for k in ["A", "Af", "S"] + [f"Ar{r}" for r in RHOS]:
        variants[k] = (mats[k], full)
    for k in ["B"] + [f"Br{r}" for r in RHOS]:
        variants[k] = (mats[k], has_ou)
    # empirische Korrektur (walk-forward): global und konditional, auf A und auf B
    variants["A+E"] = (recal_tables(mats["A"], hg, ag, season, np.zeros(len(rows), int)), season >= 2015)
    variants["A+Ec"] = (recal_tables(mats["A"], hg, ag, season, bins), season >= 2015)
    b_ok = has_ou
    eB = mats["B"].copy(); eBc = mats["B"].copy()
    eB[b_ok] = recal_tables(mats["B"][b_ok], hg[b_ok], ag[b_ok], season[b_ok], np.zeros(b_ok.sum(), int))
    eBc[b_ok] = recal_tables(mats["B"][b_ok], hg[b_ok], ag[b_ok], season[b_ok], bins[b_ok])
    variants["B+E"] = (eB, has_ou & (season >= 2021))
    variants["B+Ec"] = (eBc, has_ou & (season >= 2021))

    base, _, _ = points(mats["A"], hg, ag, 2)
    print(f"Baseline A (Alt-Produktion: unabh. Poisson, Tipps ≤2:2): {base.mean():.4f} Pkt/Spiel gesamt, "
          f"{base[lg == 'D1'].mean():.4f} auf D1\n")

    def line(name, cap, mask, tag):
        m, vmask = variants[name]
        sel = mask & vmask
        if sel.sum() < 500:
            return
        p, th, ta = points(m[sel], hg[sel], ag[sel], cap)
        d, lo, hi = cluster_boot(p - base[sel], cl[sel])
        sig = "*" if (lo > 0 or hi < 0) else " "
        draws = (th == ta).mean()
        big = ((th == 3) | (ta == 3)).mean()
        print(f"  {name + ' ≤' + str(cap):12} {tag:8} n={sel.sum():6d}  Δ={d:+.4f} "
              f"[{lo:+.4f},{hi:+.4f}]{sig}  Remis-Tipps {draws:4.1%}  3er-Tipps {big:4.1%}")

    for tag, mask in (("AUSWAHL", ~ger), ("DEUTSCH", ger), ("D1", lg == "D1")):
        print(f"--- {tag} (Δ Pkt/Spiel gegen Produktion A≤2, 95%-CI cluster-bootstrap) ---")
        for name in variants:
            for cap in (2, 3):
                if name == "A" and cap == 2:
                    continue
                line(name, cap, mask, tag)
        print()


# --------------------------------------------------------------------------- Prod-Stack
def _prod_season(season):
    """Walk-forward wie die Produktion (DC-Fit je Spieltag, 70/30-Blend) für eine BL1-Saison.

    Je Spiel: realisierte Punkte + Log-Likelihood für jede Odds-Matrix-Variante im Blend.
    """
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        allm = kt.load_all_matches(season)
        odds = {(kt._normalize_team(r["home"]), kt._normalize_team(r["away"])): r
                for r in kt.fetch_odds_csv(season)}
    sb = [m for m in allm if m["league"] == "bl1" and m["season"] == season
          and m.get("home_goals") is not None]
    out = []
    for md in sorted({m["matchday"] for m in sb}):
        mdm = [m for m in sb if m["matchday"] == md]
        ref = min(m["date"] for m in mdm)
        try:
            model = kt.fit_dixon_coles(kt.training_split(allm, season, md, ref_date=ref), ref)
        except Exception:
            continue
        for m in mdm:
            h, a = m["home"], m["away"]
            od = kt._find_odds(odds, h, a)
            if not od or h not in model["attack"] or a not in model["attack"]:
                continue
            p = np.array([od["p_home"], od["p_draw"], od["p_away"]])
            dc = kt.score_matrix(h, a, model)
            om = {"A": kt.odds_to_score_matrix_poisson(*p)}
            for rho in RHOS:
                om[f"r{rho}"] = fit_free(p, None, rho)
            if od.get("p_over"):
                om["B"] = kt.odds_to_score_matrix_poisson(*p, p_over=od["p_over"], ou_line=2.5)
                om["Br-0.1"] = fit_free(p, od["p_over"], -0.10)
            rh, ra = min(m["home_goals"], N - 1), min(m["away_goals"], N - 1)
            rec = {"season": season, "md": md}
            for k, o in om.items():
                mix = (1 - kt.ODDS_WEIGHT) * dc + kt.ODDS_WEIGHT * o
                mix /= mix.sum()
                ev = np.einsum("ij,tpij->tp", mix, PTS[:3, :3])
                th, ta = np.unravel_index(ev.argmax(), ev.shape)
                rec[k] = (PTS[th, ta, rh, ra], math.log(max(mix[rh, ra], 1e-12)), th == ta)
            out.append(rec)
    return out


def prod_check(seasons=range(2013, 2026)):
    with Pool() as pool:
        recs = [r for part in pool.map(_prod_season, seasons) for r in part]
    cl = np.array([f'{r["season"]}-{r["md"]}' for r in recs])
    print(f"\n=== PROD-STACK Bundesliga {seasons[0]}–{seasons[-1]}: {len(recs)} Spiele, "
          f"DC walk-forward + {kt.ODDS_WEIGHT:.0%}-Odds-Blend ===")
    base = np.array([r["A"][0] for r in recs])
    print(f"  Alt-Produktion (ρ=0, Grid): {base.mean():.4f} Pkt/Spiel, Remis-Tipps "
          f"{np.mean([r['A'][2] for r in recs]):.1%}")
    for k in [f"r{r}" for r in RHOS] + ["B", "Br-0.1"]:
        sel = np.array([k in r for r in recs])
        pts = np.array([r[k][0] for r in recs if k in r])
        dll = np.array([r[k][1] - r["A"][1] for r in recs if k in r])
        d, lo, hi = cluster_boot(pts - base[sel], cl[sel])
        l, llo, lhi = cluster_boot(dll, cl[sel])
        print(f"  {k:8} n={sel.sum():5d}  ΔPkt={d:+.4f} [{lo:+.4f},{hi:+.4f}] "
              f"(≈{d * 306:+.1f}/Saison)  ΔLL={l:+.4f} [{llo:+.4f},{lhi:+.4f}]  "
              f"Remis-Tipps {np.mean([r[k][2] for r in recs if k in r]):.1%}")
    d = np.array([r["r-0.1"][0] for r in recs]) - base
    seas = np.array([r["season"] for r in recs])
    print("  r-0.1 je Saison (Σ Pkt): " +
          "  ".join(f"{s % 100}:{d[seas == s].sum():+.0f}" for s in seasons))


# --------------------------------------------------------------------------- Runde 2
def bp_matrix(lh, la, l3, rho):
    """Bivariates Poisson (gemeinsame Komponente l3) auf der DC-Matrix: Diagonal-Faltung."""
    m = dc_matrix(lh, la, rho)
    if l3 > 0:
        out, w = np.zeros_like(m), np.exp(-l3) * l3 ** _KS / _FACT
        for k in range(N):
            out[k:, k:] += w[k] * m[:N - k, :N - k]
        m = out / out.sum()
    return m


def fit_shape(p, l3, rho, diag=1.0):
    """1X2-Fit mit bivariatem Poisson (l3), ρ und optionalem Faktor auf 2:2, 3:3, …"""
    def mat(x):
        tot, ratio = math.exp(x[1]), math.exp(x[0])
        m = bp_matrix(tot * ratio / (1 + ratio), tot / (1 + ratio), l3, rho)
        if diag != 1.0:
            m = m.copy()
            i = np.arange(2, N)
            m[i, i] *= diag
            m /= m.sum()
        return m

    def obj(x):
        m = mat(x)
        q = np.clip([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()], 1e-9, None)
        return float(np.sum(p * np.log(p / q)))
    x0 = [0.6 * math.log(max(p[0], 1e-3) / max(p[2], 1e-3)), math.log(2.5)]
    return mat(minimize(obj, x0, method="Nelder-Mead",
                        options={"xatol": 1e-5, "fatol": 1e-10}).x)


def _avg_closing():
    """Markt-Ø-Closing-1X2 je Zeile, gleiche Reihenfolge/Filterung wie load()."""
    out = []
    for lg in LEAGUES:
        for s in SEASONS:
            text = _fetch(lg, s)
            if not text:
                continue
            for r in csv.DictReader(io.StringIO(text)):
                o = [kt._odds_val(r, "PSC" + x) for x in "HDA"]
                try:
                    int(r["FTHG"]), int(r["FTAG"])
                except (KeyError, ValueError, TypeError):
                    continue
                if not (all(o) and _date(r.get("Date") or "")):
                    continue
                a = [kt._odds_val(r, "AvgC" + x) for x in "HDA"]
                out.append(tuple(a) if all(a) else None)
    return out


def _work2(args):
    o, avg = args
    p = devig_mult(o)
    res = {"BP l3=.15": fit_shape(p, 0.15, 0.0), "BP l3=.30": fit_shape(p, 0.30, 0.0),
           "BP .15 + ρ-.05": fit_shape(p, 0.15, -0.05),
           "ρ-.10 + Diag×1.15": fit_shape(p, 0.0, -0.10, 1.15),
           "ρ-.075": fit_shape(p, 0.0, -0.075), "ρ-.125": fit_shape(p, 0.0, -0.125)}
    if avg:
        pa = devig_mult(avg)
        pm = np.sqrt(p * pa)
        res["Quelle Markt-Ø"] = fit_shape(pa, 0.0, -0.10)
        res["Quelle Pinnacle×Ø"] = fit_shape(pm / pm.sum(), 0.0, -0.10)
    return res


def round2():
    """Verfeinerungen GEGEN die ρ=-0.10-Matrix (Punkte + Log-Likelihood)."""
    rows, mats = build()
    avg = _avg_closing()
    assert len(avg) == len(rows)
    with Pool() as pool:
        res = pool.map(_work2, [(r["o"], a) for r, a in zip(rows, avg)], chunksize=200)
    nan = np.full((N, N), np.nan)
    for k in sorted({k for r in res for k in r}):
        mats[k] = np.stack([r.get(k, nan) for r in res])
    n = len(rows)
    lg = np.array([r["lg"] for r in rows])
    season = np.array([r["season"] for r in rows])
    hg = np.array([r["hg"] for r in rows])
    ag = np.array([r["ag"] for r in rows])
    cl = np.array([f'{r["lg"]}{r["date"]}' for r in rows])
    hc, ac, idx = np.minimum(hg, N - 1), np.minimum(ag, N - 1), np.arange(n)
    ll = lambda m: np.log(np.clip(m[np.arange(len(m)), hc[:len(m)], ac[:len(m)]], 1e-12, None))
    ref = mats["Ar-0.1"]
    refp, _, _ = points(ref, hg, ag, 2)
    refll = np.log(np.clip(ref[idx, hc, ac], 1e-12, None))
    pH, pA = np.tril(mats["A"], -1).sum((1, 2)), np.triu(mats["A"], 1).sum((1, 2))
    bins = np.digitize(np.maximum(pH, pA), [0.45, 0.60]) * 2 + (pA > pH)
    full = np.ones(n, bool)
    V = {k: (mats[k], ~np.isnan(mats[k][:, 0, 0])) for k in res[0] | {"Quelle Markt-Ø": 0, "Quelle Pinnacle×Ø": 0}}
    V["ρ + Zelltabelle global"] = (recal_tables(ref, hg, ag, season, np.zeros(n, int)), season >= 2015)
    V["ρ + Zelltabelle je Bin"] = (recal_tables(ref, hg, ag, season, bins), season >= 2015)
    cands = ["Af", "Ar-0.05", "ρ-.075", "Ar-0.1", "ρ-.125", "Ar-0.15"]
    lls = {k: np.log(np.clip(mats[k][idx, hc, ac], 1e-12, None)) for k in cands}
    sel = ref.copy()
    for s in range(2015, 2026):                       # ρ je Favoriten-Bin, walk-forward per LL
        for b_ in range(6):
            tr, te = (season < s) & (bins == b_), (season == s) & (bins == b_)
            sel[te] = mats[max(cands, key=lambda k: lls[k][tr].mean())][te]
    V["ρ je Favoriten-Bin (LL)"] = (sel, season >= 2015)
    V["ρ + O/U"] = (mats["Br-0.1"], ~np.isnan(mats["B"][:, 0, 0]))
    ger = np.isin(lg, list(GERMAN))
    for tag, mask in (("AUSWAHL", ~ger), ("D1", lg == "D1")):
        print(f"--- {tag}: Δ gegen ρ=-0.10 (Punkte | Log-Likelihood, 95%-CI) ---")
        for k, (m, vm) in V.items():
            s = mask & vm
            p, _, _ = points(m[s], hg[s], ag[s], 2)
            d, lo, hi = cluster_boot(p - refp[s], cl[s])
            l = np.log(np.clip(m[s][np.arange(s.sum()), hc[s], ac[s]], 1e-12, None))
            dl, llo, lhi = cluster_boot(l - refll[s], cl[s])
            print(f"  {k:26} n={s.sum():6d}  ΔPkt={d:+.4f} [{lo:+.4f},{hi:+.4f}]"
                  f"{'*' if lo > 0 or hi < 0 else ' '}  ΔLL={dl:+.5f} [{llo:+.5f},{lhi:+.5f}]"
                  f"{'*' if llo > 0 or lhi < 0 else ' '}")


def _blend_season(season, weights=(0.0, 0.3, 0.5, 0.7, 0.85, 1.0)):
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        allm = kt.load_all_matches(season)
        odds = {(kt._normalize_team(r["home"]), kt._normalize_team(r["away"])): r
                for r in kt.fetch_odds_csv(season)}
    sb = [m for m in allm if m["league"] == "bl1" and m["season"] == season
          and m.get("home_goals") is not None]
    out = []
    for md in sorted({m["matchday"] for m in sb}):
        mdm = [m for m in sb if m["matchday"] == md]
        ref = min(m["date"] for m in mdm)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                model = kt.fit_dixon_coles(kt.training_split(allm, season, md, ref_date=ref), ref)
        except Exception:
            continue
        for m in mdm:
            h, a = m["home"], m["away"]
            od = kt._find_odds(odds, h, a)
            if not od or h not in model["attack"] or a not in model["attack"]:
                continue
            dc = kt.score_matrix(h, a, model)
            om = kt.odds_to_score_matrix(od["p_home"], od["p_draw"], od["p_away"])
            rh, ra = min(m["home_goals"], N - 1), min(m["away_goals"], N - 1)
            rec = {"c": f"{season}-{md}"}
            for w in weights:
                mix = (1 - w) * dc + w * om
                mix /= mix.sum()
                ev = np.einsum("ij,tpij->tp", mix, PTS[:3, :3])
                th, ta = np.unravel_index(ev.argmax(), ev.shape)
                rec[w] = (PTS[th, ta, rh, ra], math.log(max(mix[rh, ra], 1e-12)))
            out.append(rec)
    return out


def blend_sweep(seasons=range(2013, 2026)):
    """ODDS_WEIGHT-Sweep im Prod-Stack mit der ρ-Matrix (Referenz 0.7)."""
    with Pool() as pool:
        recs = [r for part in pool.map(_blend_season, seasons) for r in part]
    cl = np.array([r["c"] for r in recs])
    base = np.array([r[0.7][0] for r in recs])
    bl = np.array([r[0.7][1] for r in recs])
    print(f"\n=== ODDS_WEIGHT-Sweep, Bundesliga {seasons[0]}–{seasons[-1]}, {len(recs)} Spiele, "
          f"Referenz 0.7 ({base.mean():.4f} Pkt/Spiel) ===")
    for w in (0.0, 0.3, 0.5, 0.85, 1.0):
        p = np.array([r[w][0] for r in recs])
        l = np.array([r[w][1] for r in recs])
        d, lo, hi = cluster_boot(p - base, cl)
        dl, llo, lhi = cluster_boot(l - bl, cl)
        print(f"  Gewicht {w:4}  ΔPkt={d:+.4f} [{lo:+.4f},{hi:+.4f}] (≈{d * 306:+.1f}/Saison)  "
              f"ΔLL={dl:+.4f} [{llo:+.4f},{lhi:+.4f}]")


if __name__ == "__main__":
    if "--prod" in sys.argv:
        prod_check()
    elif "--round2" in sys.argv:
        round2()
    elif "--blend" in sys.argv:
        blend_sweep()
    else:
        main()
