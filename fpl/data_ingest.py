"""Download and standardise data.

* Past seasons: Vaastav's FPL dataset (per-player per-match CSVs).
* Current season: official FPL API. Each run also saves a pre-deadline snapshot, because
  historic injury flags are not published anywhere reliable.
* Optional: football-data.co.uk odds, or your own data/odds.csv.

Players are keyed by FPL `code` and teams by team `code`; both are stable across seasons,
unlike the per-season `id`.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from .config import CACHE, RAW, SEASONS, SNAPSHOTS

API = "https://fantasy.premierleague.com/api/"
VAASTAV = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"
FOOTBALL_DATA = "https://www.football-data.co.uk/"
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD", "GKP": "GK"}
FD_ALIAS = {"Man United": "Man Utd", "Tottenham": "Spurs", "Sheffield United": "Sheffield Utd"}

STATS = ["minutes", "starts", "goals_scored", "assists", "clean_sheets", "goals_conceded",
         "own_goals", "penalties_saved", "penalties_missed", "yellow_cards", "red_cards",
         "saves", "bonus", "bps", "influence", "creativity", "threat", "ict_index",
         "expected_goals", "expected_assists", "expected_goals_conceded",
         "defensive_contribution", "total_points"]
PRE_DEADLINE = ["value", "selected", "transfers_in", "transfers_out"]


def _get(url: str, tries: int = 4) -> requests.Response:
    for i in range(tries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(2 ** i)
    raise RuntimeError(f"Could not download {url}")


def _cached(path, url: str, refresh: bool = False):
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(url).content)
    return path


def gwi(season, gw):
    """Sortable global gameweek index, e.g. 2025-26 GW7 -> 202507."""
    return int(season[:4]) * 100 + gw


# ---------------------------------------------------------------- live API
def fetch_live(refresh: bool = True) -> dict:
    """bootstrap-static, fixtures and every player's element-summary history."""
    path = RAW / "api_live.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    boot, fixtures = _get(API + "bootstrap-static/").json(), _get(API + "fixtures/").json()
    ids = [e["id"] for e in boot["elements"]]
    with ThreadPoolExecutor(8) as ex:
        hist = list(ex.map(lambda i: _get(f"{API}element-summary/{i}/").json()["history"], ids))
    live = {"fetched_at": datetime.now(timezone.utc).isoformat(), "bootstrap": boot,
            "fixtures": fixtures, "history": [row for h in hist for row in h]}
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(live))
    save_snapshot(live)
    return live


def next_deadline():
    """(gameweek, deadline) of the next gameweek, or None once the season is over."""
    nxt = next((e for e in _get(API + "bootstrap-static/").json()["events"] if e["is_next"]), None)
    return (nxt["id"], pd.Timestamp(nxt["deadline_time"])) if nxt else None


def save_snapshot(live: dict) -> None:
    """Keep availability as known before the deadline, for honest future backtests."""
    nxt = next((e for e in live["bootstrap"]["events"] if e["is_next"]), None)
    if nxt is None:
        return
    cols = ["id", "code", "web_name", "team_code", "element_type", "now_cost", "status",
            "chance_of_playing_next_round", "news", "penalties_order", "ep_next",
            "selected_by_percent", "transfers_in_event", "transfers_out_event"]
    df = pd.DataFrame(live["bootstrap"]["elements"])[cols].assign(fetched_at=live["fetched_at"])
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(SNAPSHOTS / f"{live_season(live)}_gw{nxt['id']:02d}.csv", index=False)


def live_season(live: dict) -> str:
    y = int(live["bootstrap"]["events"][0]["deadline_time"][:4])
    return f"{y}-{(y + 1) % 100:02d}"


# ---------------------------------------------------------------- standardise
def _fixtures(raw: pd.DataFrame, teams: pd.DataFrame, season: str) -> pd.DataFrame:
    code, name = teams.set_index("id")["code"], teams.set_index("id")["name"]
    f = raw[raw["event"].notna()].copy()
    return pd.DataFrame({
        "season": season, "fixture": f["id"], "gw": f["event"].astype(int),
        "gwi": gwi(season, f["event"].astype(int)),
        "kickoff": pd.to_datetime(f["kickoff_time"], utc=True),
        "home": f["team_h"].map(code), "away": f["team_a"].map(code),
        "home_name": f["team_h"].map(name), "away_name": f["team_a"].map(name),
        "hg": f["team_h_score"], "ag": f["team_a_score"],
        "fdr_h": f["team_h_difficulty"], "fdr_a": f["team_a_difficulty"],
        "finished": f["finished"].astype(str) == "True"}).reset_index(drop=True)


def _matches(raw: pd.DataFrame, fx: pd.DataFrame, season: str) -> pd.DataFrame:
    """One row per player per match, with the player's team taken from the fixture itself
    (the CSV's own team column can be a later club)."""
    d = raw.drop_duplicates(["element", "fixture"]).copy()
    d["was_home"] = d["was_home"].astype(str) == "True"
    d = d.merge(fx[["fixture", "gw", "gwi", "kickoff", "home", "away", "fdr_h", "fdr_a"]],
                on="fixture", how="inner")
    h = d["was_home"]
    d["team"] = np.where(h, d["home"], d["away"])
    d["opp"] = np.where(h, d["away"], d["home"])
    d["fdr"] = np.where(h, d["fdr_h"], d["fdr_a"])
    d["season"] = season
    for c in STATS + PRE_DEADLINE:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float) if c in d else np.nan
    d["fpl_ep"] = pd.to_numeric(d["xP"], errors="coerce") if "xP" in d else np.nan
    # Stats that were not recorded yet are published as zero for everyone: mark missing.
    for c in ["starts", "expected_goals", "expected_assists", "expected_goals_conceded", "fpl_ep"]:
        d.loc[d.groupby("gwi")[c].transform("sum") == 0, c] = np.nan
    return d[["season", "gw", "gwi", "code", "name", "pos", "team", "opp", "was_home", "fixture",
              "kickoff", "fdr", "fpl_ep"] + STATS + PRE_DEADLINE]


def _vaastav(season: str):
    d = RAW / "vaastav" / season
    read = lambda f: pd.read_csv(_cached(d / f.split("/")[-1], f"{VAASTAV}{season}/{f}"))
    teams = read("teams.csv")
    fx = _fixtures(read("fixtures.csv"), teams, season)
    raw = read("gws/merged_gw.csv")
    raw = raw[raw["position"] != "AM"]            # 2024-25 assistant managers are not players
    ids = read("players_raw.csv").set_index("id")["code"]
    raw["code"], raw["pos"] = raw["element"].map(ids), raw["position"].replace(POS)
    return _matches(raw, fx, season), fx


def _live_frames(live: dict):
    season, boot = live_season(live), live["bootstrap"]
    fx = _fixtures(pd.DataFrame(live["fixtures"]), pd.DataFrame(boot["teams"]), season)
    el = pd.DataFrame(boot["elements"]).set_index("id")
    raw = pd.DataFrame(live["history"])
    raw["code"], raw["name"] = raw["element"].map(el["code"]), raw["element"].map(el["web_name"])
    raw["pos"] = raw["element"].map(el["element_type"]).map(POS)
    # drop matches still in play: their stats are incomplete
    done = fx.loc[fx["finished"], "fixture"]
    return _matches(raw[raw["fixture"].isin(done)], fx, season), fx


def _impute(m: pd.DataFrame) -> pd.DataFrame:
    """Before Dec 2022 FPL had no xG/xA/starts. Use threat/creativity (published the same
    day) as proxies, with the conversion fitted only on pre-2024 matches."""
    m["starts_known"] = m["starts"].notna()
    m["starts"] = m["starts"].fillna((m["minutes"] >= 60).astype(float))
    for xc, proxy in [("expected_goals", "threat"), ("expected_assists", "creativity")]:
        ref = m[m[xc].notna() & (m["gwi"] < 202400)]
        k = ref.groupby("pos")[xc].sum() / ref.groupby("pos")[proxy].sum()
        m[xc] = m[xc].fillna(m[proxy] * m["pos"].map(k))
    # No penalty column exists. A penalty adds ~0.79 xG but little 'threat', so matches with
    # high xG and unusually low threat are flagged. Approximate by nature.
    xg, thr = m["expected_goals"], m["threat"]
    m["pen_taken"] = ((m["penalties_missed"] > 0) |
                      ((xg >= 0.76) & (thr <= 26 + 57 * (xg - 0.79)))).astype(float)
    return m


# ---------------------------------------------------------------- odds
def load_odds(fx: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """Bookmaker expected goals per fixture: season, home, away, odds_h, odds_a."""
    from .team_model import goals_from_odds
    frames = []
    names = pd.concat([fx[["season", "home_name", "home"]].set_axis(["season", "n", "c"], axis=1),
                       fx[["season", "away_name", "away"]].set_axis(["season", "n", "c"], axis=1)
                       ]).drop_duplicates()
    for s in fx["season"].unique():
        latest, tag = s == fx["season"].max(), s[2:4] + s[5:7]
        lookup = names[names["season"] == s].set_index("n")["c"].to_dict()

        def code(n):
            n = FD_ALIAS.get(n, n)
            return lookup.get(n) or next((c for k, c in lookup.items() if k.startswith(n)), None)
        srcs = [(RAW / "odds" / f"{tag}.csv", f"mmz4281/{tag}/E0.csv")]
        if latest:
            srcs.append((RAW / "odds" / "upcoming.csv", "fixtures.csv"))
        for path, url in srcs:
            try:
                o = pd.read_csv(_cached(path, FOOTBALL_DATA + url, refresh and latest),
                                encoding="utf-8-sig", on_bad_lines="skip")
            except (RuntimeError, requests.HTTPError):
                continue
            o = o[o["Div"] == "E0"]
            cols = ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]   # pre-match, NOT closing
            if o.empty or not set(cols) <= set(o):
                continue
            o = o.dropna(subset=cols)
            if o.empty:
                continue
            g = goals_from_odds(o[cols].to_numpy(float))
            frames.append(pd.DataFrame({"season": s, "home": o["HomeTeam"].map(code),
                                        "away": o["AwayTeam"].map(code),
                                        "odds_h": g[:, 0], "odds_a": g[:, 1]}))
    if not frames:
        return pd.DataFrame(columns=["season", "home", "away", "odds_h", "odds_a"])
    return pd.concat(frames).drop_duplicates(["season", "home", "away"], keep="last")


def load_manual_odds(path, fx: pd.DataFrame) -> pd.DataFrame:
    """User CSV: home,away (FPL team names) plus home_goals,away_goals and/or
    home_cs,away_cs (clean-sheet probabilities 0-1)."""
    o = pd.read_csv(path).reindex(columns=["home", "away", "home_goals", "away_goals",
                                           "home_cs", "away_cs"])
    latest = fx[fx["season"] == fx["season"].max()]
    code = pd.concat([latest.set_index("home_name")["home"],
                      latest.set_index("away_name")["away"]]).to_dict()
    unknown = (set(o["home"]) | set(o["away"])) - set(code)
    if unknown:
        raise ValueError(f"Unknown team names in {path}: {sorted(unknown)}")

    def lam(goals, cs_against):
        c = -np.log(cs_against.clip(0.01, 0.99))
        return goals.where(goals.notna() & c.isna(), c.where(goals.isna(), (goals + c) / 2))
    return pd.DataFrame({"season": latest["season"].iloc[0], "home": o["home"].map(code),
                         "away": o["away"].map(code), "odds_h": lam(o["home_goals"], o["away_cs"]),
                         "odds_a": lam(o["away_goals"], o["home_cs"])}).dropna()


# ---------------------------------------------------------------- entry points
def build(live: dict | None = None, refresh_odds: bool = False):
    """Return (player matches, fixtures with odds). Cached to parquet."""
    ms, fs = [], []
    current = live_season(live) if live else None
    files = ["teams.csv", "fixtures.csv", "gws/merged_gw.csv", "players_raw.csv"]
    with ThreadPoolExecutor(6) as ex:             # fetch missing files together
        list(ex.map(lambda a: _cached(RAW / "vaastav" / a[0] / a[1].split("/")[-1],
                                      f"{VAASTAV}{a[0]}/{a[1]}"),
                    [(s, f) for s in SEASONS if s != current for f in files]))
    for s in SEASONS:
        if s != current:
            m, f = _vaastav(s)
            ms.append(m), fs.append(f)
    if live:
        m, f = _live_frames(live)
        ms.append(m), fs.append(f)
    m = _impute(pd.concat(ms, ignore_index=True)).sort_values(["kickoff", "code"], ignore_index=True)
    f = pd.concat(fs, ignore_index=True)
    f = f.merge(load_odds(f, refresh_odds), on=["season", "home", "away"], how="left")
    CACHE.mkdir(parents=True, exist_ok=True)
    m.to_parquet(CACHE / "matches.parquet"), f.to_parquet(CACHE / "fixtures.parquet")
    return m, f


def load():
    if not (CACHE / "matches.parquet").exists():
        raise SystemExit("No data yet. Run: python main.py update")
    return pd.read_parquet(CACHE / "matches.parquet"), pd.read_parquet(CACHE / "fixtures.parquet")
