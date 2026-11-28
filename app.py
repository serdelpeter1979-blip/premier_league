# -*- coding: utf-8 -*-
import json
import math
import os
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ----------------------------------------------------------------------------
# KONSTANTY
# ----------------------------------------------------------------------------
BASE_URL = "https://v3.football.api-sports.io"
LEAGUE_ID = 39            # Premier League
SEASON = 2024             # free plán API-Football pokrýva len sezóny 2022-2024; pri platenom pláne dajte 2026
PENALTY_XG_VALUE = 0.78   # priemerné xG jednej penalty
CACHE_FILE = "match_cache.json"
BATCH_SIZE = 20           # API-Football vráti max. 20 zápasov v jednom volaní
RHO_DC = -0.05            # Dixon-Coles korekcia nízkych skóre (viac remíz)

DEFAULT_PARAMS = {
    "decay": 0.90,        # každé kolo dozadu stráca 10 % váhy
    "prior": 3.0,         # "zmrazenie" ratingov k priemeru na začiatku sezóny
    "venue_prior": 6.0,   # ako silno sa Doma/Vonku ťahá k celkovému ratingu tímu
    "w": (0.50, 0.15, 0.10, 0.10, 0.15),  # npxG, strely na bránu, strely, rohy, góly bez penált
}


# ----------------------------------------------------------------------------
# API-FOOTBALL
# ----------------------------------------------------------------------------
class ApiError(Exception):
    pass


def api_get(api_key, path, params):
    r = requests.get(
        f"{BASE_URL}/{path}",
        headers={"x-apisports-key": api_key.strip()},
        params=params,
        timeout=25,
    )
    remaining = r.headers.get("x-ratelimit-requests-remaining")
    if remaining is not None:
        st.session_state["api_remaining"] = remaining
    try:
        data = r.json()
    except ValueError:
        raise ApiError(f"HTTP {r.status_code}: neplatná odpoveď servera")
    if data.get("errors"):
        raise ApiError(str(data["errors"]))
    return data.get("response", [])


@st.cache_data(ttl=7200, show_spinner=False)
def fetch_fixtures(api_key, status):
    return api_get(api_key, "fixtures", {"league": LEAGUE_ID, "season": SEASON, "status": status})


@st.cache_resource
def detail_store():
    """Trvalá pamäť štatistík zápasov (aby sa každý zápas sťahoval iba raz)."""
    store = {}
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as fh:
                store = {int(k): v for k, v in json.load(fh).items()}
        except Exception:
            store = {}
    return store


def save_store(store):
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as fh:
            json.dump(store, fh)
    except Exception:
        pass


def ensure_details(api_key, fixture_ids, max_calls):
    """Dotiahne štatistiky + udalosti chýbajúcich zápasov.
    Najprv skúsi 20 zápasov na jedno volanie; ak to plán nedovolí (free), ide po jednom zápase."""
    store = detail_store()
    missing = [i for i in fixture_ids if i not in store]
    if not missing:
        return 0, None
    bar = st.progress(0.0, text="Sťahujem štatistiky zápasov…")
    msg = None
    calls = 0
    pos = 0
    batch_ok = st.session_state.get("batch_ok", True)
    while pos < len(missing):
        if calls >= max_calls:
            msg = (f"Dosiahnutý limit {int(max_calls)} API volaní – zvyšných {len(missing) - pos} zápasov "
                   "sa dotiahne pri ďalšom načítaní (free plán: najlepšie ďalší deň).")
            break
        size = BATCH_SIZE if batch_ok else 1
        chunk = missing[pos:pos + size]
        params = {"ids": "-".join(str(i) for i in chunk)} if batch_ok else {"id": chunk[0]}
        try:
            resp = api_get(api_key, "fixtures", params)
        except ApiError as e:
            if batch_ok and "ids parameter" in str(e).lower():
                batch_ok = False
                st.session_state["batch_ok"] = False
                continue
            msg = f"API zastavilo sťahovanie: {e}"
            break
        calls += 1
        for fx in resp:
            store[fx["fixture"]["id"]] = {
                "statistics": fx.get("statistics", []),
                "events": fx.get("events", []),
            }
        pos += len(chunk)
        save_store(store)
        bar.progress(min(1.0, pos / len(missing)),
                     text=f"Sťahujem štatistiky zápasov… ({min(pos, len(missing))}/{len(missing)})")
        if pos < len(missing):
            time.sleep(6.5)  # free plán má limit ~10 volaní za minútu
    bar.empty()
    still_missing = len([i for i in fixture_ids if i not in store])
    return still_missing, msg


def parse_stat(stats_list, stat_name):
    for item in stats_list:
        if item.get("type") == stat_name:
            val = item.get("value")
            if val is None:
                return 0.0
            if isinstance(val, str):
                val = val.replace("%", "").strip()
            try:
                return float(val)
            except ValueError:
                return 0.0
    return 0.0


def parse_round(round_str, fallback):
    try:
        return int(str(round_str).split("-")[-1].strip())
    except Exception:
        return fallback


def build_dataset(fixtures, store):
    rows = []
    for idx, f in enumerate(sorted(fixtures, key=lambda x: x["fixture"]["timestamp"])):
        fid = f["fixture"]["id"]
        det = store.get(fid)
        if not det or not det.get("statistics"):
            continue
        h_id, a_id = f["teams"]["home"]["id"], f["teams"]["away"]["id"]
        h_stats, a_stats = [], []
        for ts in det["statistics"]:
            if ts["team"]["id"] == h_id:
                h_stats = ts["statistics"]
            elif ts["team"]["id"] == a_id:
                a_stats = ts["statistics"]

        h_sot, a_sot = parse_stat(h_stats, "Shots on Goal"), parse_stat(a_stats, "Shots on Goal")
        h_sh, a_sh = parse_stat(h_stats, "Total Shots"), parse_stat(a_stats, "Total Shots")
        h_co, a_co = parse_stat(h_stats, "Corner Kicks"), parse_stat(a_stats, "Corner Kicks")
        h_xg, a_xg = parse_stat(h_stats, "expected_goals"), parse_stat(a_stats, "expected_goals")
        if h_xg == 0 and h_sh > 0:
            h_xg = h_sot * 0.31 + (h_sh - h_sot) * 0.04
        if a_xg == 0 and a_sh > 0:
            a_xg = a_sot * 0.31 + (a_sh - a_sot) * 0.04

        pens = {h_id: [0, 0], a_id: [0, 0]}  # [premenené, zahodené]
        for ev in det.get("events", []):
            if ev.get("type") in ("Goal", "Penalty"):
                tid = ev.get("team", {}).get("id")
                if tid in pens:
                    if ev.get("detail") == "Penalty":
                        pens[tid][0] += 1
                    elif ev.get("detail") == "Missed Penalty":
                        pens[tid][1] += 1

        h_pens, a_pens = sum(pens[h_id]), sum(pens[a_id])
        rows.append({
            "Kolo": parse_round(f["league"]["round"], idx // 10 + 1),
            "Datum": pd.to_datetime(f["fixture"]["date"]).tz_localize(None),
            "HomeTeam": f["teams"]["home"]["name"], "AwayTeam": f["teams"]["away"]["name"],
            "FTHG": f["goals"]["home"] or 0, "FTAG": f["goals"]["away"] or 0,
            "HS": int(h_sh), "AS": int(a_sh), "HST": int(h_sot), "AST": int(a_sot),
            "HC": int(h_co), "AC": int(a_co),
            "H_xG": round(h_xg, 2), "A_xG": round(a_xg, 2),
            "H_npxG": round(max(0.0, h_xg - h_pens * PENALTY_XG_VALUE), 2),
            "A_npxG": round(max(0.0, a_xg - a_pens * PENALTY_XG_VALUE), 2),
            "H_Pen_Scored": pens[h_id][0], "H_Pen_Missed": pens[h_id][1],
            "A_Pen_Scored": pens[a_id][0], "A_Pen_Missed": pens[a_id][1],
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------
def side_components(df):
    """Zložky výkonu: npxG, strely na bránu, strely, rohy, góly bez penált."""
    H = np.column_stack([
        df["H_npxG"], df["HST"], df["HS"], df["HC"],
        np.clip(df["FTHG"] - df["H_Pen_Scored"], 0, None),
    ]).astype(float)
    A = np.column_stack([
        df["A_npxG"], df["AST"], df["AS"], df["AC"],
        np.clip(df["FTAG"] - df["A_Pen_Scored"], 0, None),
    ]).astype(float)
    return H, A


def composite(H, A, w):
    """Každú zložku preškáluje na 'gólové jednotky' (priemer = priemer npxG) a zloží vážený skóre."""
    m = np.vstack([H, A]).mean(axis=0)
    m = np.where(m < 1e-9, 1e-9, m)
    scale = m[0] / m
    wv = np.array(w, dtype=float)
    wv = wv / wv.sum()
    return (H * scale) @ wv, (A * scale) @ wv


def add_composite(df, w):
    out = df.copy()
    H, A = side_components(out)
    out["CH"], out["CA"] = composite(H, A, w)
    return out


def fit_model(df, p, up_to=None):
    """Iteratívne ratingy útoku/obrany očistené o súpera, s časovým vážením a zmrazením k priemeru."""
    d = df if up_to is None else df[df["Kolo"] <= up_to]
    teams = sorted(set(d["HomeTeam"]) | set(d["AwayTeam"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi = d["HomeTeam"].map(idx).to_numpy()
    ai = d["AwayTeam"].map(idx).to_numpy()
    H, A = side_components(d)
    ch, ca = composite(H, A, p["w"])
    cur = d["Kolo"].max()
    wt = p["decay"] ** (cur - d["Kolo"].to_numpy())

    mu_h, mu_a = np.average(ch, weights=wt), np.average(ca, weights=wt)
    mu_bar = (mu_h + mu_a) / 2
    k = p["prior"]

    att, dfn = np.ones(n), np.ones(n)
    for _ in range(300):
        eh, ea = mu_h * dfn[ai], mu_a * dfn[hi]
        num = np.bincount(hi, wt * ch, n) + np.bincount(ai, wt * ca, n)
        den = np.bincount(hi, wt * eh, n) + np.bincount(ai, wt * ea, n)
        new_att = (num + k * mu_bar) / (den + k * mu_bar)

        num_d = np.bincount(hi, wt * ca, n) + np.bincount(ai, wt * ch, n)
        den_d = (np.bincount(hi, wt * mu_a * new_att[ai], n)
                 + np.bincount(ai, wt * mu_h * new_att[hi], n))
        new_def = (num_d + k * mu_bar) / (den_d + k * mu_bar)
        new_def = new_def / new_def.mean()

        change = max(np.abs(new_att - att).max(), np.abs(new_def - dfn).max())
        att, dfn = new_att, new_def
        if change < 1e-8:
            break

    # prevod na góly (kalibrácia na skutočný priemer gólov doma/vonku)
    g_h = np.average(d["FTHG"], weights=wt) / np.average(att[hi] * dfn[ai], weights=wt)
    g_a = np.average(d["FTAG"], weights=wt) / np.average(att[ai] * dfn[hi], weights=wt)

    # ratingy zvlášť Doma / Vonku (ťahané k celkovému ratingu tímu)
    kv = p["venue_prior"]
    att_home = (np.bincount(hi, wt * ch, n) + kv * mu_bar * att) / (
        np.bincount(hi, wt * mu_h * dfn[ai], n) + kv * mu_bar)
    def_home = (np.bincount(hi, wt * ca, n) + kv * mu_bar * dfn) / (
        np.bincount(hi, wt * mu_a * att[ai], n) + kv * mu_bar)
    att_away = (np.bincount(ai, wt * ca, n) + kv * mu_bar * att) / (
        np.bincount(ai, wt * mu_a * dfn[hi], n) + kv * mu_bar)
    def_away = (np.bincount(ai, wt * ch, n) + kv * mu_bar * dfn) / (
        np.bincount(ai, wt * mu_h * att[hi], n) + kv * mu_bar)

    g_avg = (g_h + g_a) / 2
    pi_all = 50 + 25 * g_avg * (att - dfn)
    pi_home = 50 + 25 * ((g_h * att_home - g_a * def_home) - (g_h - g_a))
    pi_away = 50 + 25 * ((g_a * att_away - g_h * def_away) - (g_a - g_h))

    return {
        "teams": teams, "idx": idx, "g_h": g_h, "g_a": g_a,
        "att": att, "def": dfn,
        "att_home": att_home, "def_home": def_home,
        "att_away": att_away, "def_away": def_away,
        "pi_all": pi_all, "pi_home": pi_home, "pi_away": pi_away,
    }


def score_matrix(lh, la, max_goals=8):
    ks = np.arange(max_goals + 1)
    fact = np.array([math.factorial(int(k)) for k in ks], dtype=float)
    ph = np.exp(-lh) * lh ** ks / fact
    pa = np.exp(-la) * la ** ks / fact
    M = np.outer(ph, pa)
    M[0, 0] *= max(0.0, 1 - lh * la * RHO_DC)
    M[0, 1] *= 1 + lh * RHO_DC
    M[1, 0] *= 1 + la * RHO_DC
    M[1, 1] *= 1 - RHO_DC
    return M / M.sum()


def predict_match(fit, home, away, use_venue=True):
    ih, ia = fit["idx"][home], fit["idx"][away]
    if use_venue:
        ah, dh = fit["att_home"][ih], fit["def_home"][ih]
        aa, da = fit["att_away"][ia], fit["def_away"][ia]
    else:
        ah, dh, aa, da = fit["att"][ih], fit["def"][ih], fit["att"][ia], fit["def"][ia]
    lh = float(np.clip(fit["g_h"] * ah * da, 0.15, 5.0))
    la = float(np.clip(fit["g_a"] * aa * dh, 0.15, 5.0))
    M = score_matrix(lh, la)
    gi, gj = np.indices(M.shape)
    best = np.unravel_index(np.argmax(M), M.shape)
    return {
        "lam_h": lh, "lam_a": la,
        "p1": float(np.tril(M, -1).sum()), "px": float(np.trace(M)), "p2": float(np.triu(M, 1).sum()),
        "over25": float(M[gi + gj >= 3].sum()),
        "btts": float(M[1:, 1:].sum()),
        "score": f"{best[0]}:{best[1]}",
    }


# ----------------------------------------------------------------------------
# TABUĽKY
# ----------------------------------------------------------------------------
def form_string(df, team, n=5):
    m = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)].sort_values(["Datum"]).tail(n)
    res = []
    for _, r in m.iterrows():
        gf, ga = (r["FTHG"], r["FTAG"]) if r["HomeTeam"] == team else (r["FTAG"], r["FTHG"])
        res.append("V" if gf > ga else ("R" if gf == ga else "P"))
    return "".join(res)


def team_table(df, fit, venue="ALL"):
    dfc = add_composite(df, DEFAULT_PARAMS["w"]) if "CH" not in df.columns else df
    pi_col = {"ALL": "pi_all", "HOME": "pi_home", "AWAY": "pi_away"}[venue]
    pi_series = pd.Series(fit["pi_all"], index=fit["teams"])
    rows = []
    for t in fit["teams"]:
        i = fit["idx"][t]
        m = dfc[(dfc["HomeTeam"] == t) | (dfc["AwayTeam"] == t)]
        if venue == "HOME":
            m = m[m["HomeTeam"] == t]
        elif venue == "AWAY":
            m = m[m["AwayTeam"] == t]
        if m.empty:
            continue
        gf = ga = 0
        xg = npxg = npxga = 0.0
        sot = shots = corners = 0
        ps = pm = 0
        opp_pi = []
        diffs = []
        for _, r in m.iterrows():
            home = r["HomeTeam"] == t
            gf += r["FTHG"] if home else r["FTAG"]
            ga += r["FTAG"] if home else r["FTHG"]
            xg += r["H_xG"] if home else r["A_xG"]
            npxg += r["H_npxG"] if home else r["A_npxG"]
            npxga += r["A_npxG"] if home else r["H_npxG"]
            sot += r["HST"] if home else r["AST"]
            shots += r["HS"] if home else r["AS"]
            corners += r["HC"] if home else r["AC"]
            ps += r["H_Pen_Scored"] if home else r["A_Pen_Scored"]
            pm += r["H_Pen_Missed"] if home else r["A_Pen_Missed"]
            opp_pi.append(pi_series[r["AwayTeam"] if home else r["HomeTeam"]])
        last5 = dfc[(dfc["HomeTeam"] == t) | (dfc["AwayTeam"] == t)].sort_values("Datum").tail(5)
        for _, r in last5.iterrows():
            diffs.append(r["CH"] - r["CA"] if r["HomeTeam"] == t else r["CA"] - r["CH"])
        rows.append({
            "Tím": t,
            "Power Index": round(float(fit[pi_col][i]), 1),
            "Forma (5)": form_string(df, t),
            "Forma index": round(float(np.mean(diffs)), 2) if diffs else 0.0,
            "SOS": round(float(np.mean(opp_pi)), 1),
            "Zápasy": len(m),
            "Skóre": f"{int(gf)}:{int(ga)}",
            "Celkové xG": round(xg, 2),
            "Čisté npxG": round(npxg, 2),
            "Inkasované npxGA": round(npxga, 2),
            "npxG rozdiel": round(npxg - npxga, 2),
            "Penalty (gól / zahodená)": f"{int(ps)} / {int(pm)}",
            "Strely na bránu": int(sot),
            "Strely celkom": int(shots),
            "Rohy": int(corners),
        })
    out = pd.DataFrame(rows).sort_values("Power Index", ascending=False).reset_index(drop=True)
    out.index = out.index + 1
    return out


@st.cache_data(show_spinner=False)
def ranking_history(df, p):
    out = {}
    for r in range(2, int(df["Kolo"].max()) + 1):
        f = fit_model(df, p, up_to=r)
        out[r] = pd.Series(np.round(f["pi_all"], 1), index=f["teams"])
    return pd.DataFrame(out).T


@st.cache_data(show_spinner=False)
def backtest(df, p, start_round=6):
    rows = []
    for r in range(start_round, int(df["Kolo"].max()) + 1):
        train, test = df[df["Kolo"] < r], df[df["Kolo"] == r]
        if train.empty or test.empty:
            continue
        fit = fit_model(train, p)
        res_tr = np.sign(train["FTHG"] - train["FTAG"])
        base = np.array([(res_tr > 0).mean(), (res_tr == 0).mean(), (res_tr < 0).mean()])
        for _, m in test.iterrows():
            if m["HomeTeam"] not in fit["idx"] or m["AwayTeam"] not in fit["idx"]:
                continue
            pr = predict_match(fit, m["HomeTeam"], m["AwayTeam"])
            probs = np.array([pr["p1"], pr["px"], pr["p2"]])
            actual = 0 if m["FTHG"] > m["FTAG"] else (1 if m["FTHG"] == m["FTAG"] else 2)
            rows.append({
                "Kolo": r, "hit": int(np.argmax(probs) == actual),
                "ll": -math.log(max(probs[actual], 1e-9)),
                "ll_base": -math.log(max(base[actual], 1e-9)),
                "brier": float(((probs - np.eye(3)[actual]) ** 2).sum()),
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# ROZHRANIE
# ----------------------------------------------------------------------------
def pct(x):
    return f"{x * 100:.0f} %"


def main():
    st.set_page_config(page_title="Premier League Power Ranking + predikcie", layout="wide")
    st.title("Premier League – Power Ranking a predikcie")
    st.markdown(
        "Ranking sa po každom odohranom zápase prepočíta: **npxG (očistené o penalty)**, strely, rohy a góly, "
        "**sila súpera (iteratívne)**, **časové váženie kôl**, **Doma / Vonku** a **forma**. "
        "Z ratingov sa počítajú pravdepodobnosti ďalších zápasov."
    )

    with st.sidebar:
        st.header("Pripojenie k dátam")
        default_key = ""
        try:
            default_key = st.secrets.get("API_FOOTBALL_KEY", "")
        except Exception:
            pass
        api_key = st.text_input("Váš API-Football kľúč:", value=default_key, type="password")
        max_calls = st.number_input("Max. API volaní na jedno načítanie", 1, 95, 80,
                                    help="Free plán: 1 volanie = 1 zápas, limit 100 volaní denne. Platený plán: 1 volanie = 20 zápasov.")
        force = st.button("Načítať nové zápasy / obnoviť")
        if "api_remaining" in st.session_state:
            st.caption(f"Zostávajúce API volania dnes: {st.session_state['api_remaining']}")

        with st.expander("Parametre modelu"):
            decay = st.slider("Časový útlm (váha za 1 kolo dozadu)", 0.70, 1.00, DEFAULT_PARAMS["decay"], 0.01)
            prior = st.slider("Zmrazenie na začiatku sezóny", 0.0, 10.0, DEFAULT_PARAMS["prior"], 0.5)
            venue_prior = st.slider("Doma/Vonku: sila vlastného ratingu", 0.0, 20.0,
                                    DEFAULT_PARAMS["venue_prior"], 1.0)
            st.caption("Váhy zložiek výkonu")
            w_npxg = st.slider("npxG", 0.0, 1.0, DEFAULT_PARAMS["w"][0], 0.05)
            w_sot = st.slider("Strely na bránu", 0.0, 1.0, DEFAULT_PARAMS["w"][1], 0.05)
            w_sh = st.slider("Strely celkom", 0.0, 1.0, DEFAULT_PARAMS["w"][2], 0.05)
            w_co = st.slider("Rohy", 0.0, 1.0, DEFAULT_PARAMS["w"][3], 0.05)
            w_go = st.slider("Góly (bez penált)", 0.0, 1.0, DEFAULT_PARAMS["w"][4], 0.05)
        use_venue = st.checkbox("V predikciách použiť rating Doma/Vonku", value=True)

    weights = (w_npxg, w_sot, w_sh, w_co, w_go)
    if sum(weights) <= 0:
        st.error("Aspoň jedna váha musí byť väčšia ako 0.")
        st.stop()
    p = {"decay": decay, "prior": prior, "venue_prior": venue_prior, "w": weights}

    if not api_key:
        st.warning("Zadajte svoj API-Football kľúč v ľavom paneli.")
        st.stop()

    try:
        fixtures = fetch_fixtures(api_key, "FT")
        upcoming = fetch_fixtures(api_key, "NS")
    except ApiError as e:
        st.error(f"Chyba API: {e}")
        st.stop()
    except requests.RequestException as e:
        st.error(f"Chyba pripojenia: {e}")
        st.stop()

    if not fixtures:
        st.warning(f"Nenašli sa žiadne odohrané zápasy pre sezónu {SEASON}.")
        st.stop()

    ids = [f["fixture"]["id"] for f in fixtures]
    attempt_key = len(ids)
    if force or st.session_state.get("attempt_key") != attempt_key:
        if force:
            fetch_fixtures.clear()
        st.session_state["attempt_key"] = attempt_key
        _, msg = ensure_details(api_key, ids, int(max_calls))
        st.session_state["fetch_msg"] = msg
    if st.session_state.get("fetch_msg"):
        st.warning(st.session_state["fetch_msg"])

    store = detail_store()
    df = build_dataset(fixtures, store)
    if df.empty:
        st.warning("Zatiaľ nie sú dostupné štatistiky žiadneho zápasu. Skúste „Načítať nové zápasy“.")
        st.stop()

    max_kolo = int(df["Kolo"].max())
    st.success(f"Načítaných {len(df)} z {len(fixtures)} odohraných zápasov (po {max_kolo}. kole).")

    dfc = add_composite(df, p["w"])
    fit = fit_model(df, p)

    tabs = st.tabs(["Celkový Power Ranking", "Doma", "Vonku", "Predikcie ďalšieho kola",
                    "Detail zápasu", "Vývoj a spoľahlivosť", "Dáta zápasov"])

    with tabs[0]:
        tbl = team_table(dfc, fit, "ALL")
        if max_kolo > 1:
            prev = fit_model(df, p, up_to=max_kolo - 1)
            prev_rank = pd.Series(prev["pi_all"], index=prev["teams"]).rank(ascending=False, method="first")
            cur_rank = pd.Series(range(1, len(tbl) + 1), index=tbl["Tím"])
            chg = []
            for t in tbl["Tím"]:
                if t in prev_rank.index:
                    d = int(prev_rank[t] - cur_rank[t])
                    chg.append(f"▲{d}" if d > 0 else (f"▼{-d}" if d < 0 else "–"))
                else:
                    chg.append("–")
            tbl.insert(2, "Zmena", chg)
        st.caption("Power Index: 50 = priemerný tím; +10 bodov ≈ +0,4 gólu na zápas proti priemernému súperovi. "
                   "Zmena = pohyb v poradí oproti stavu pred posledným kolom. SOS = priemerný Power Index súperov.")
        st.dataframe(tbl)

    with tabs[1]:
        st.caption("Výkon iba v domácich zápasoch, očistený o súpera a ťahaný k celkovému ratingu tímu.")
        st.dataframe(team_table(dfc, fit, "HOME"))
    with tabs[2]:
        st.caption("Výkon iba v zápasoch vonku, očistený o súpera a ťahaný k celkovému ratingu tímu.")
        st.dataframe(team_table(dfc, fit, "AWAY"))

    with tabs[3]:
        up = []
        for f in upcoming or []:
            hn, an = f["teams"]["home"]["name"], f["teams"]["away"]["name"]
            if hn in fit["idx"] and an in fit["idx"]:
                up.append({
                    "Kolo": parse_round(f["league"]["round"], 0),
                    "Datum": pd.to_datetime(f["fixture"]["date"]).tz_localize(None),
                    "Domáci": hn, "Hostia": an,
                })
        if not up:
            st.info("Žiadne nadchádzajúce zápasy sa nenašli.")
        else:
            up_df = pd.DataFrame(up).sort_values("Datum")
            rounds = sorted(up_df["Kolo"].unique())
            default_round = int(up_df.iloc[0]["Kolo"])
            sel = st.selectbox("Kolo", rounds, index=rounds.index(default_round))
            rows = []
            for _, r in up_df[up_df["Kolo"] == sel].iterrows():
                pr = predict_match(fit, r["Domáci"], r["Hostia"], use_venue)
                rows.append({
                    "Dátum": r["Datum"].strftime("%d.%m. %H:%M"),
                    "Zápas": f"{r['Domáci']} – {r['Hostia']}",
                    "Oč. góly": f"{pr['lam_h']:.2f} : {pr['lam_a']:.2f}",
                    "1": pct(pr["p1"]), "X": pct(pr["px"]), "2": pct(pr["p2"]),
                    "Najpravdepodobnejšie skóre": pr["score"],
                    "Over 2.5": pct(pr["over25"]), "Oba skórujú": pct(pr["btts"]),
                })
            st.dataframe(pd.DataFrame(rows).set_index("Dátum"))
            st.caption("Poissonov model nad očakávanými gólmi z ratingov útoku a obrany (s Dixon-Coles korekciou "
                       "remíz). Je to pravdepodobnosť, nie istota – pozri kalibráciu v záložke Vývoj a spoľahlivosť.")

    with tabs[4]:
        teams = fit["teams"]
        c1, c2 = st.columns(2)
        home = c1.selectbox("Domáci", teams, index=0)
        away = c2.selectbox("Hostia", [t for t in teams if t != home], index=0)
        pr = predict_match(fit, home, away, use_venue)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Výhra {home}", pct(pr["p1"]))
        m2.metric("Remíza", pct(pr["px"]))
        m3.metric(f"Výhra {away}", pct(pr["p2"]))
        m4.metric("Oč. góly", f"{pr['lam_h']:.2f} : {pr['lam_a']:.2f}")

        ih, ia = fit["idx"][home], fit["idx"][away]
        params = pd.DataFrame({
            "Domáci útok (doma)": [round(fit["g_h"] * fit["att_home"][ih], 2)],
            "Domáci obrana (doma)": [round(fit["g_a"] * fit["def_home"][ih], 2)],
            "Hostia útok (vonku)": [round(fit["g_a"] * fit["att_away"][ia], 2)],
            "Hostia obrana (vonku)": [round(fit["g_h"] * fit["def_away"][ia], 2)],
        }, index=["Oč. góly vs. priemerný súper"])
        st.dataframe(params)

        st.subheader("Vzájomné zápasy (táto sezóna)")
        h2h = df[((df["HomeTeam"] == home) & (df["AwayTeam"] == away)) |
                 ((df["HomeTeam"] == away) & (df["AwayTeam"] == home))]
        if h2h.empty:
            st.write("V tejto sezóne sa zatiaľ nestretli.")
        else:
            st.dataframe(h2h[["Kolo", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "H_npxG", "A_npxG"]])

        st.subheader("Aktuálna forma (posledných 5 zápasov)")
        f1, f2 = st.columns(2)
        for col, t in ((f1, home), (f2, away)):
            m = dfc[(dfc["HomeTeam"] == t) | (dfc["AwayTeam"] == t)].sort_values("Datum").tail(5)
            rows = []
            for _, r in m.iterrows():
                is_home = r["HomeTeam"] == t
                rows.append({
                    "Súper": ("vs " if is_home else "@ ") + (r["AwayTeam"] if is_home else r["HomeTeam"]),
                    "Skóre": f"{r['FTHG']}:{r['FTAG']}" if is_home else f"{r['FTAG']}:{r['FTHG']}",
                    "npxG": f"{r['H_npxG'] if is_home else r['A_npxG']:.2f} : "
                            f"{r['A_npxG'] if is_home else r['H_npxG']:.2f}",
                })
            col.markdown(f"**{t}** ({form_string(df, t)})")
            col.dataframe(pd.DataFrame(rows))

        st.subheader("Výsledky proti najsilnejším súperom (top 6 podľa Power Indexu)")
        top6 = [t for t in pd.Series(fit["pi_all"], index=teams).sort_values(ascending=False).index
                if t not in (home, away)][:6]
        s1, s2 = st.columns(2)
        for col, t in ((s1, home), (s2, away)):
            rows = []
            for _, r in dfc.iterrows():
                if r["HomeTeam"] == t and r["AwayTeam"] in top6:
                    rows.append({"Súper": "vs " + r["AwayTeam"], "Skóre": f"{r['FTHG']}:{r['FTAG']}"})
                elif r["AwayTeam"] == t and r["HomeTeam"] in top6:
                    rows.append({"Súper": "@ " + r["HomeTeam"], "Skóre": f"{r['FTAG']}:{r['FTHG']}"})
            col.markdown(f"**{t}**")
            col.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame({"Info": ["Zatiaľ žiadny zápas"]}))

    with tabs[5]:
        st.subheader("Vývoj Power Indexu po kolách")
        hist = ranking_history(df, p)
        top = pd.Series(fit["pi_all"], index=fit["teams"]).sort_values(ascending=False).index[:6].tolist()
        chosen = st.multiselect("Tímy", fit["teams"], default=top)
        if chosen:
            st.line_chart(hist[chosen])

        st.subheader("Spoľahlivosť modelu (spätné testovanie)")
        st.caption("Každé kolo od 6. sa predpovie iba z kôl pred ním – bez „podvádzania“ budúcimi výsledkami.")
        bt = backtest(df, p)
        if bt.empty:
            st.info("Spätné testovanie bude dostupné po 6. kole.")
        else:
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Zápasov", len(bt))
            b2.metric("Trefený tip 1X2", pct(bt["hit"].mean()))
            b3.metric("Log-loss modelu", f"{bt['ll'].mean():.3f}")
            b4.metric("Log-loss (len priemerné frekvencie)", f"{bt['ll_base'].mean():.3f}")
            st.caption("Nižší log-loss je lepší. Ak je model pod hodnotou „len priemerné frekvencie“, "
                       "ratingy majú predikčnú hodnotu. Futbal je náhodný – aj dobrý model trafí ~50–55 % tipov 1X2.")

    with tabs[6]:
        st.subheader("Prehľad zápasov vrátane premenených a zahodených penált")
        st.dataframe(df.sort_values(by=["Kolo", "Datum"], ascending=False))


if __name__ == "__main__":
    main()
