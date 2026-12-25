"""Predicted against actual points for every finished gameweek of the current season.

A gameweek uses the prediction saved before its deadline if there is one. Otherwise ("rebuilt")
it is predicted now by the backtest code, which only sees data from earlier gameweeks. `update`
runs after each `predict`, so a week that was missed is filled in the next time data is updated."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import backtest as bt
from .config import CACHE, PARAMS, ROOT
from .data_ingest import gwi, live_season

SAVED = ROOT / "data" / "predictions"          # what the app really said before each deadline
KEEP = ["code", "xpts", "p10", "p90", "p_haul", "predicted_minutes"]


def path(season: str):
    return CACHE / f"results_{season}.json"


def save_live(P: pd.DataFrame, season: str, g: int, live: dict) -> bool:
    """Keep the prediction for g, unless it was made after the deadline."""
    event = next(e for e in live["bootstrap"]["events"] if e["id"] == g % 100)
    if pd.Timestamp(live["fetched_at"]) >= pd.Timestamp(event["deadline_time"]):
        return False
    SAVED.mkdir(parents=True, exist_ok=True)
    P.loc[P["gwi"] == g, KEEP].assign(fetched_at=live["fetched_at"]).to_csv(
        SAVED / f"{season}_gw{g % 100:02d}.csv", index=False)
    return True


def rebuild(D: dict, season: str, done: list[int]) -> pd.DataFrame:
    """Backtest predictions for `done`, computing only gameweeks not held yet."""
    own, base = CACHE / f"results_{season}.parquet", CACHE / f"backtest_{season}.parquet"
    src = own if own.exists() else base
    P = pd.read_parquet(src) if src.exists() else pd.DataFrame({"asof": []})
    held = set(P["asof"])
    new = [g for g in done if g not in held]
    bt._D = D
    parts = [bt.run_gw((g, 3, PARAMS), last=g + 2) for g in new]
    P = pd.concat(([P] if len(P) else []) + parts, ignore_index=True)
    old = [c for c in P if c == "actual" or c.startswith("act_")]
    P = bt.add_actuals(P[P["asof"].isin(done)].drop(columns=old), D["m"])   # FPL can correct points later
    P.to_parquet(own)
    return P


def update(D: dict, live: dict) -> dict | None:
    season, events = live_season(live), {e["id"]: e for e in live["bootstrap"]["events"]}
    done = [gwi(season, i) for i, e in sorted(events.items()) if e["finished"] and e["data_checked"]]
    done = [g for g in done if (D["m"]["gwi"] == g).any()]
    if not done:
        return None
    P = rebuild(D, season, done)
    detail: dict = {}
    squad = bt.squad_season(P, detail=detail).set_index("gwi")
    short = {t["code"]: t["short_name"] for t in live["bootstrap"]["teams"]}
    fx = D["fx"][D["fx"]["gwi"].isin(done)]
    opp: dict = {}
    for f in fx.itertuples():
        opp.setdefault((f.home, f.gwi), []).append(f"{short[f.away]} (H)")
        opp.setdefault((f.away, f.gwi), []).append(f"{short[f.home]} (A)")
    weeks = [_week(P[(P["asof"] == g) & (P["gwi"] == g)], g, season, squad, events[g % 100], short, opp)
             for g in done]
    for w, g in zip(weeks, done):
        w["team"] = _team(detail[g], g, short, opp)
    out = {"season": season, "weeks": weeks}
    tmp = path(season).with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    tmp.replace(path(season))
    return out


def _team(x, g, short, opp) -> dict:
    """The simulated squad for g, as its points were counted."""
    plan, now = x["plan"], x["now"]
    num = lambda c, k: float(now.at[c, k]) if c in now.index and pd.notna(now.at[c, k]) else 0.0
    row = lambda c: {"name": x["names"][c], "team": short.get(x["team"][c], ""), "pos": x["pos"][c],
                     "opp": ", ".join(opp.get((x["team"][c], g), [])) or "No match", "pred": round(num(c, x["col"]), 1),
                     "act": int(num(c, "actual")), "mins": int(num(c, "act_minutes")), "doubled": bool(c == x["doubled"]),
                     "sub": c in x["xi"] and c not in plan["xi"],
                     "role": "C" if c == plan["captain"] else "V" if c == plan["vice"] else ""}
    rest = [c for c in plan["xi"] if c not in x["xi"]] + [c for c in plan["bench"] if c not in x["xi"]]
    who = lambda cs: [] if x["first"] else [x["names"][c] for c in cs]
    return {"xi": [row(c) for c in x["xi"]], "bench": [row(c) for c in rest], "first": bool(x["first"]),
            "in": who(plan["buys"]), "out": who(plan["sells"]), "hits": int(plan["hits"])}


def _week(d, g, season, squad, event, short, opp) -> dict:
    d = d[d["actual"].notna()]
    saved, source = SAVED / f"{season}_gw{g % 100:02d}.csv", "rebuilt"
    if saved.exists():
        s = pd.read_csv(saved)
        d, source = d.drop(columns=KEEP[1:]).merge(s[KEEP], on="code"), "saved"
    d = d.sort_values("xpts", ascending=False)
    reg, top = d[d["min_l5"] >= 45], d.head(20)
    err = lambda c: round(float((reg[c] - reg["actual"]).abs().mean()), 2)
    show = d[(d["xpts"] >= 1) | (d["act_minutes"] > 0)]
    inside = (reg["actual"] >= reg["p10"]) & (reg["actual"] <= reg["p90"])
    return {"gw": g % 100, "source": source, "squad": int(squad.at[g, "points"]), "captain": squad.at[g, "captain"],
            "average": event["average_entry_score"], "error": err("xpts"), "error_avg": err("naive_season"),
            "top20": [round(float(top["xpts"].mean()), 1), round(float(top["actual"].mean()), 1)],
            "inside": round(float(inside.mean()), 3), "regulars": len(reg),
            # code, name, team, position, opponent, predicted, low, high, actual, minutes played
            "players": [[int(r.code), r.name, short.get(r.team, ""), r.pos, ", ".join(opp.get((r.team, g), [])),
                         round(float(r.xpts), 1), int(np.rint(r.p10)), int(np.rint(r.p90)), int(r.actual),
                         int(r.act_minutes)] for r in show.itertuples(index=False)]}
