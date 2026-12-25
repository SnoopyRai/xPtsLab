"""Live predictions for the coming gameweeks."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import OUTPUTS, PARAMS, Params
from .data_ingest import POS, gwi, live_season, load_manual_odds
from .optimizer import optimise, prune
from .pipeline import fit_models, predict_gws

TABLE = ["rank", "player", "team", "pos", "price", "predicted_minutes", "xG_pts", "xA_pts", "CS_pts",
         "bonus_pts", "DC_pts", "other_pts", "xPts", "xPts_per_million", "captaincy_score", "p_haul",
         "floor_p10", "ceiling_p90", "status", "news"]
_DATE = re.compile(r"(?:back|until|return\w*)\s+(\d{1,2})\s+([A-Z][a-z]{2})")


def live_players(live: dict) -> pd.DataFrame:
    e = pd.DataFrame(live["bootstrap"]["elements"])
    e = e[(e["status"] != "u") & ~e.get("removed", pd.Series(False, e.index)).astype(bool)]
    total = live["bootstrap"]["total_players"]
    return pd.DataFrame({
        "code": e["code"], "id": e["id"], "name": e["web_name"], "pos": e["element_type"].map(POS),
        "team": e["team_code"], "value": e["now_cost"].astype(float),
        "selected": e["selected_by_percent"].astype(float) / 100 * total,
        "transfers_in": e["transfers_in_event"].astype(float),
        "transfers_out": e["transfers_out_event"].astype(float),
        "penalties_order": e["penalties_order"], "status": e["status"], "news": e["news"].fillna(""),
        "chance": e["chance_of_playing_next_round"].astype(float).fillna(
            e["status"].isin(["a", "d"]) * 100.0)}).reset_index(drop=True)


def return_date(news: str, now: pd.Timestamp):
    """'Knee injury - Expected back 17 Jan' -> timestamp (next such date)."""
    hit = _DATE.search(news or "")
    if not hit:
        return None
    d = pd.to_datetime(f"{hit[1]} {hit[2]} {now.year}", format="%d %b %Y", errors="coerce", utc=True)
    if pd.isna(d):
        return None
    return d + pd.DateOffset(years=1) if d < now - pd.Timedelta(days=120) else d


def availability(players: pd.DataFrame, next_gwi: int, now: pd.Timestamp):
    """Chance-of-playing multiplier. Next gameweek: FPL's own percentage. Later: use the
    published return date, otherwise assume half of the remaining doubt clears each 3 weeks."""
    info = {p.code: (p.chance / 100, return_date(p.news, now)) for p in players.itertuples()}

    def f(rows):
        out = []
        for c, g, k in zip(rows["code"], rows["gwi"], rows["kickoff"]):
            chance, back = info[c]
            if chance < 1 and back is not None:
                chance = min(chance, 0.0) if k < back else max(chance, 0.75)
            elif g != next_gwi and chance < 1:
                weeks = max((k - now).days / 7, 0)
                chance = 1 - (1 - chance) * 0.5 ** (weeks / 3)
            out.append(chance)
        return np.array(out)
    return f


def predict_live(D: dict, live: dict, horizon=6, odds_csv=None, params: Params = PARAMS):
    season = live_season(live)
    nxt = next((e["id"] for e in live["bootstrap"]["events"] if e["is_next"]), None)
    if nxt is None:
        raise SystemExit("The season has no upcoming gameweek.")
    g, now = gwi(season, nxt), pd.Timestamp(live["fetched_at"])
    if odds_csv:
        o = load_manual_odds(odds_csv, D["fx"])
        fx = D["fx"].merge(o, on=["season", "home", "away"], how="left", suffixes=("", "_u"))
        for c in ("odds_h", "odds_a"):
            fx[c] = fx.pop(f"{c}_u").fillna(fx[c]).astype(float)
        D = D | {"fx": fx}
    pl = live_players(live)
    models = fit_models(D, g, params)
    P = predict_gws(D, models, pl.drop(columns=["id", "status", "news", "chance"]), g,
                    range(g, min(g + horizon, g // 100 * 100 + 39)), params,
                    availability(pl, g, now), seed=nxt)
    P = P.merge(pl[["code", "id", "status", "news"]], on="code")
    nf = D["fx"][D["fx"]["gwi"] == g]
    return P, {"season": season, "gw": nxt, "gwi": g, "fixtures": len(nf),
               "with_odds": int(nf["odds_h"].notna().sum()), "models": models}


def ranked_table(P: pd.DataFrame, live: dict, g: int) -> pd.DataFrame:
    """The weekly table. Component columns are rescaled so that they add up to xPts, which
    blends the simulation with the direct model."""
    short = {t["code"]: t["short_name"] for t in live["bootstrap"]["teams"]}
    d = P[P["gwi"] == g].sort_values("xpts", ascending=False).reset_index(drop=True)
    k = (d["xpts"] / d["sim_xpts"]).where(d["sim_xpts"] > 0.05, 0.0)
    price = d["value"] / 10
    t = pd.DataFrame({
        "rank": d.index + 1, "player": d["name"], "team": d["team"].map(short), "pos": d["pos"],
        "price": price, "predicted_minutes": d["predicted_minutes"].round(0),
        "xG_pts": d["goal_pts"] * k, "xA_pts": d["assist_pts"] * k, "CS_pts": d["cs_pts"] * k,
        "bonus_pts": d["bonus_pts"] * k, "DC_pts": d["dc_pts"] * k,
        "other_pts": (d["app_pts"] + d["conceded_pts"] + d["saves_pts"] + d["other_pts"]) * k,
        "xPts": d["xpts"], "xPts_per_million": d["xpts"] / price,
        "captaincy_score": 2 * d["xpts"], "p_haul": d["p_haul"], "floor_p10": d["p10"],
        "ceiling_p90": d["p90"], "status": d["status"], "news": d["news"]})
    return t[TABLE].round(2)


def horizon_table(P: pd.DataFrame, live: dict) -> pd.DataFrame:
    short = {t["code"]: t["short_name"] for t in live["bootstrap"]["teams"]}
    w = P.pivot_table(index=["id", "name", "team", "pos", "value"], columns="gwi", values="xpts").fillna(0)
    w.columns = [f"GW{c % 100}" for c in w.columns]
    w["total"] = w.sum(axis=1)
    w = w.reset_index()
    w["team"], w["price"] = w["team"].map(short), w.pop("value") / 10
    return w.sort_values("total", ascending=False).round(2)


def pick_squad(P: pd.DataFrame, g: int, my_ids=None, bank=None, free_transfers=1) -> dict:
    """Best £100m squad, or best transfers for `my_ids` (FPL element ids). Selling prices
    are taken as current prices, which slightly overstates funds for risen players."""
    X = P.pivot(index="code", columns="gwi", values="xpts").fillna(0)
    pool = P.drop_duplicates("code")[["code", "id", "name", "pos", "team", "value"]].reset_index(drop=True)
    owned = None
    if my_ids:
        mine = pool[pool["id"].isin(my_ids)]
        if len(mine) != 15 or len(set(my_ids)) != 15:
            missing = sorted(set(my_ids) - set(pool["id"]))
            raise SystemExit(f"Need 15 valid player ids; found {len(mine)}. Unknown: {missing}")
        owned = mine.set_index("code")["value"].to_dict()
    X = X.reindex(pool["code"])
    pool = prune(pool, (X * 0.85 ** np.arange(X.shape[1])).sum(axis=1).reset_index(drop=True), owned or ())
    budget = 1000.0 if bank is None and not owned else float(bank or 0) * 10
    plan = optimise(pool, X.loc[pool["code"]].to_numpy(), budget, owned, free_transfers)
    info = pool.set_index("code").join(X[[g]].rename(columns={g: "xpts"}))
    return {"plan": plan, "info": info}


def save(table, horizon, meta):
    OUTPUTS.mkdir(exist_ok=True)
    stem = f"{meta['season']}_gw{meta['gw']:02d}"
    table.to_csv(OUTPUTS / f"predictions_{stem}.csv", index=False)
    horizon.to_csv(OUTPUTS / f"horizon_{stem}.csv", index=False)
    return OUTPUTS / f"predictions_{stem}.csv"
