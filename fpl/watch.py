"""Price watch and news, from the last download. None of this feeds the predictions.

FPL publishes how far each player is towards a price change (100% means it is expected at the
next change, midnight UK time). It says itself that this is a guide and not a guarantee."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import CACHE

PATH, LOG = CACHE / "watch.json", CACHE / "xpts_log.csv"
MOVED, POPULAR = 0.5, 5.0           # points; % of managers


def _num(e: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(e[col], errors="coerce") if col in e else pd.Series(np.nan, e.index)


def track_record(m: pd.DataFrame, season: str, top=10) -> dict | None:
    """How often each week's most bought (sold) players had risen (fallen) by its deadline."""
    d = m[m["season"] == season].sort_values(["code", "gwi"]).drop_duplicates(["code", "gwi"])
    prev = d.groupby("code")[["value", "gwi"]].shift()
    d = d.assign(move=d["value"] - prev["value"], net=d["transfers_in"] - d["transfers_out"])
    d = d[(d["gwi"] - prev["gwi"] == 1) & d["net"].notna()].sort_values("net")
    if d.empty:
        return None
    by = d.groupby("gwi")
    return {"weeks": int(d["gwi"].nunique()), "rose": round(float((by.tail(top)["move"] > 0).mean()), 2),
            "fell": round(float((by.head(top)["move"] < 0).mean()), 2)}


def swings(m: pd.DataFrame, g: int) -> pd.DataFrame:
    """Points in the last finished gameweek against the player's earlier average this season."""
    d = m[(m["gwi"] // 100 == g // 100) & (m["gwi"] < g)]
    if d.empty:
        return pd.DataFrame(columns=["points", "usual", "last"])
    last = d["gwi"].max()
    old = d[(d["gwi"] < last) & (d["minutes"] > 0)].groupby("code")["total_points"].agg(["mean", "size"])
    now = d[d["gwi"] == last].groupby("code").agg(points=("total_points", "sum"), minutes=("minutes", "sum"))
    out = now[now["minutes"] > 0].join(old[old["size"] >= 4]["mean"].rename("usual"), how="inner")
    return out.assign(last=last % 100)


def moved(P: pd.DataFrame, g: int, at: str) -> tuple[pd.Series, str | None]:
    """Change in this gameweek's prediction since about a day ago (or the oldest one kept)."""
    now = P[P["gwi"] == g].set_index("code")["xpts"]
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["at", "gwi", "code", "xpts"])
    log = log[(log["gwi"] == g) & (log["at"] != at)]
    row = now.rename("xpts").reset_index().assign(at=at, gwi=g)[["at", "gwi", "code", "xpts"]]
    pd.concat([x for x in (log, row) if len(x)]).round(3).to_csv(LOG, index=False)
    times = sorted(t for t in log["at"].unique() if t < at)
    if not times:
        return pd.Series(dtype=float), None
    day = [t for t in times if pd.Timestamp(at) - pd.Timestamp(t) >= pd.Timedelta(hours=20)]
    base = day[-1] if day else times[0]
    return (now - log[log["at"] == base].set_index("code")["xpts"]).dropna(), base


def update(m: pd.DataFrame, live: dict, P: pd.DataFrame, season: str, g: int) -> dict:
    at, boot = live["fetched_at"], live["bootstrap"]
    e = pd.DataFrame(boot["elements"])
    e = e[e["code"].isin(P["code"])].reset_index(drop=True)
    proj = (e["price_change_projections"] if "price_change_projections" in e else pd.Series([None] * len(e)))
    first = proj.map(lambda x: float(x[0]["projected_percent"]) if isinstance(x, list) and x else np.nan)
    locked = e.get("price_change_locked_until", pd.Series(None, e.index)).map(
        lambda t: t if isinstance(t, str) and pd.Timestamp(t) > pd.Timestamp(at) else None)
    sw = swings(m, g)
    delta, base = moved(P, g, at)
    code = e["code"]
    opt = lambda v, d=1: None if pd.isna(v) else round(float(v), d)
    times = boot.get("game_config", {}).get("settings", {}).get("price_change_deadlines") or []
    keep = lambda r: (abs(r["net"]) >= 1000 or r["own"] >= 1 or abs(r["moved"] or 0) >= MOVED)
    rows = [{"id": int(i), "own": float(o), "net": int(ti - to), "in": int(ti), "out": int(to), "week": int(w) / 10,
             "progress": opt(p), "next": opt(f), "locked": lk if isinstance(lk, str) else None, "news_at": na if isinstance(na, str) and nw else None,
             "points": opt(sw["points"].get(c, np.nan)), "usual": opt(sw["usual"].get(c, np.nan)),
             "moved": opt(delta.get(c, np.nan), 2)}
            for i, c, o, ti, to, w, p, f, lk, na, nw in zip(
                e["id"], code, _num(e, "selected_by_percent"), e["transfers_in_event"], e["transfers_out_event"],
                e["cost_change_event"], _num(e, "price_change_percent"), first, locked, e["news_added"], e["news"])]
    out = {"at": at, "next_change": next((t for t in sorted(times) if pd.Timestamp(t) > pd.Timestamp(at)), None),
           "record": track_record(m, season), "swing_gw": int(sw["last"].iloc[0]) if len(sw) else None,
           "since": base, "popular": POPULAR, "threshold": MOVED, "players": [r for r in rows if keep(r)]}
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    tmp.replace(PATH)
    return out
