"""Strictly lagged features.

`player_states` summarises each player *after* a gameweek. `attach` joins, for a row in
gameweek g, the latest state from a gameweek strictly before g. Every model gets its inputs
through that one join, so leakage has a single place to hide (and a test guarding it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import POSITIONS

PER90 = {"xg": "expected_goals", "xa": "expected_assists", "ict": "ict_index", "inf": "influence",
         "cre": "creativity", "thr": "threat", "bonus": "bonus", "bps": "bps",
         "gc": "goals_conceded", "pts": "total_points"}


def player_states(m: pd.DataFrame) -> pd.DataFrame:
    d = m.sort_values(["code", "kickoff"], ignore_index=True)
    code, sea = d["code"], [d["code"], d["season"]]
    mins, start = d["minutes"], d["starts"]
    played = (mins > 0).astype(float)
    bench = start == 0
    out = d[["code", "gwi"]].copy()

    def roll(s, n):
        return s.groupby(code).rolling(n, min_periods=1).mean().reset_index(level=0, drop=True)

    def ewm(s, hl):
        r = s.groupby(code).ewm(halflife=hl, ignore_na=True).mean().reset_index(level=0, drop=True)
        return r.groupby(code).ffill()
    for n in (1, 3, 5, 10):
        out[f"start_l{n}"] = roll(start, n)
    for n in (1, 3, 5):
        out[f"min_l{n}"] = roll(mins, n)
    out["start_ewm"], out["min_ewm"] = ewm(start, 3), ewm(mins, 3)
    out["sub_rate"] = ewm(played.where(bench), 4)              # came on when benched
    out["subbed_off"] = ewm((mins < 88).astype(float).where(~bench), 4)
    out["start_mins"] = ewm(mins.where(~bench), 5)
    out["cameo_mins"] = ewm(mins.where(bench & (mins > 0)), 5)
    out["n_seen"] = d.groupby("code").cumcount() + 1
    n_sea = d.groupby(sea).cumcount() + 1
    out["start_season"] = start.groupby(sea).cumsum() / n_sea
    run = played.groupby(code).cumsum()
    out["blank_run"] = d.groupby([code, run]).cumcount() + (run == 0)
    out["red_last"] = d["red_cards"]
    out["yellows"] = d["yellow_cards"].groupby(sea).cumsum()
    out["last_match"] = d["kickoff"]
    out["last_played"] = d["kickoff"].where(mins > 0).groupby(code).ffill()
    out["last_team"] = d["team"]
    m3 = {n: mins.groupby(code).rolling(n, min_periods=1).sum().reset_index(level=0, drop=True)
          for n in (3, 5)}
    msea = mins.groupby(sea).cumsum()
    for k, c in PER90.items():
        for n in (3, 5):
            tot = d[c].groupby(code).rolling(n, min_periods=1).sum().reset_index(level=0, drop=True)
            out[f"{k}90_l{n}"] = tot * 90 / m3[n].clip(lower=45)
        out[f"{k}90_sea"] = d[c].groupby(sea).cumsum() * 90 / msea.clip(lower=90)
    out["ppg_l5"], out["ppg_sea"] = roll(d["total_points"], 5), d["total_points"].groupby(sea).cumsum() / n_sea
    return out.groupby(["code", "gwi"], as_index=False).last().sort_values("gwi", ignore_index=True)


def attach(rows: pd.DataFrame, states: pd.DataFrame, asof_gwi: int | None = None) -> pd.DataFrame:
    """rows needs code, gwi, team, pos, kickoff and the pre-deadline market columns.
    asof_gwi: state must precede this gameweek (used when predicting several weeks ahead)."""
    r = rows.copy()
    r["_o"], r["_key"] = np.arange(len(r)), r["gwi"] if asof_gwi is None else asof_gwi
    r["_key"] = r["_key"].astype("int64")
    st = states.rename(columns={"gwi": "_sgwi"}).astype({"_sgwi": "int64"})
    r = pd.merge_asof(r.sort_values("_key"), st, left_on="_key", right_on="_sgwi", by="code",
                      allow_exact_matches=False).sort_values("_o", ignore_index=True)
    day = 86400.0
    r["days_since_match"] = ((r["kickoff"] - r["last_match"]).dt.total_seconds() / day).clip(0, 200)
    r["days_since_played"] = ((r["kickoff"] - r["last_played"]).dt.total_seconds() / day).clip(0, 400)
    r["new_team"] = (r["last_team"] != r["team"]).astype(float)
    # Market signals fixed at the deadline. Percentiles, so a part-finished week still works.
    g = r.groupby("gwi")
    sel = r["selected"].clip(lower=1000)
    r["net_tr"] = ((r["transfers_in"] - r["transfers_out"]) / sel).groupby(r["gwi"]).rank(pct=True)
    r["out_tr"] = (r["transfers_out"] / sel).groupby(r["gwi"]).rank(pct=True)
    r["sel_rank"] = g["selected"].rank(pct=True)
    # competition for the shirt
    grp = r.groupby(["gwi", "fixture", "team", "pos"])
    r["price_rank"] = grp["value"].rank(ascending=False, method="min")
    r["start_rank"] = grp["start_ewm"].rank(ascending=False, method="min")
    r["pos_starts"] = grp["start_ewm"].transform("sum")
    r["gw_no"] = r["gwi"] % 100
    for i, p in enumerate(POSITIONS):
        r[f"is_{p}"] = (r["pos"] == p).astype(float)
    return r.drop(columns=["_o", "_key"])


MINUTES_FEATURES = [
    "start_l1", "start_l3", "start_l5", "start_l10", "min_l1", "min_l3", "min_l5", "start_ewm",
    "min_ewm", "sub_rate", "subbed_off", "start_mins", "cameo_mins", "n_seen", "start_season",
    "blank_run", "red_last", "yellows", "days_since_match", "days_since_played", "new_team",
    "net_tr", "out_tr", "sel_rank", "price_rank", "start_rank", "pos_starts", "value", "gw_no",
    "is_GK", "is_DEF", "is_MID", "is_FWD"]

DIRECT_FEATURES = MINUTES_FEATURES + [f"{k}90_{w}" for k in PER90 for w in ("l3", "l5", "sea")] + [
    "ppg_l5", "ppg_sea", "was_home", "fdr", "lam_for", "lam_against"]
