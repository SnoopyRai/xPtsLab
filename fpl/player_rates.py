"""Time-decayed per-90 rates, shrunk towards a prior set by position and price.

Price is FPL's own pre-season view of a player, so it is a far better prior than the position
average for new signings and players with few minutes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PARAMS, POSITIONS, Params
from .scoring import rules_for

PEN_XG = 0.79
DC_DEFAULT = {"GK": 0.0, "DEF": 7.5, "MID": 7.5, "FWD": 4.5}   # used only until data exists


def base_bps(m: pd.DataFrame) -> pd.Series:
    """BPS left after removing everything the simulation generates itself."""
    out = pd.Series(0.0, index=m.index)
    p = m["pos"].map({x: i for i, x in enumerate(POSITIONS)}).to_numpy()
    for s, ix in m.groupby("season").groups.items():
        r, d, k = rules_for(s), m.loc[ix], p[m.index.get_indexer(ix)]
        ev = (np.array(r.bps_goal)[k] * d["goals_scored"] + r.bps_assist * d["assists"]
              + np.array(r.bps_clean_sheet)[k] * d["clean_sheets"]
              + np.array(r.bps_conceded)[k] * d["goals_conceded"] + r.bps_save * d["saves"]
              + r.bps_yellow * d["yellow_cards"] + r.bps_red * d["red_cards"]
              + np.where(d["minutes"] >= 60, 6, np.where(d["minutes"] > 0, 3, 0)))
        out.loc[ix] = d["bps"] - ev
    return out


def compute_rates(m: pd.DataFrame, asof: pd.Timestamp, params: Params = PARAMS) -> dict:
    """m: player matches (needs `base_bps`); rows at/after `asof` are discarded."""
    d = m[(m["kickoff"] < asof) & (m["minutes"] > 0) &
          (m["kickoff"] > asof - pd.Timedelta(days=1100))]
    age = (asof - d["kickoff"]).dt.total_seconds() / 86400
    w = np.exp(-np.log(2) / params.rate_half_life * age)
    n90 = d["minutes"] / 90
    fin = params.finishing_weight
    npxg = (d["expected_goals"] - PEN_XG * d["pen_taken"]).clip(lower=0)
    # Goals include penalties, so finishing credit uses goals net of expected penalty goals.
    npg = (d["goals_scored"] - PEN_XG * d["pen_taken"]).clip(lower=0)
    has_dc = d["defensive_contribution"].notna()
    t = pd.DataFrame({
        "code": d["code"], "pos": d["pos"], "value": d["value"] * w * n90, "n90": w * n90,
        "xg": w * ((1 - fin) * npxg + fin * npg),
        "xa": w * ((1 - fin) * d["expected_assists"] + fin * 0.75 * d["assists"]),
        "bps": w * d["base_bps"], "saves": w * d["saves"], "yellow": w * d["yellow_cards"],
        "red": w * d["red_cards"], "pens": w * d["pen_taken"],
        "dc": w * d["defensive_contribution"].fillna(0), "dc_n90": w * n90 * has_dc})
    g = t.groupby("code").agg({**{c: "sum" for c in t.columns if c not in ("code", "pos")},
                               "pos": "last"})
    g["value"] /= g["n90"]

    k0 = params.prior_nineties
    strength = {"xg": k0, "xa": k0, "bps": k0, "saves": 2 * k0, "yellow": 3 * k0, "red": 20 * k0,
                "dc": 0.6 * k0}
    priors = {}
    for pos in POSITIONS:
        q = g[g["pos"] == pos]
        for c in strength:
            n = q["dc_n90"] if c == "dc" else q["n90"]
            if n.sum() < 30:
                priors[pos, c] = (DC_DEFAULT[pos], 0.0, 50.0, 40.0, 60.0)
                continue
            mean = q[c].sum() / n.sum()
            vbar = (q["value"] * n).sum() / n.sum()
            slope = 0.0
            if c in ("xg", "xa", "bps", "dc"):
                dv, y = q["value"] - vbar, q[c] / n.where(n > 0)
                slope = (n * dv * (y.fillna(mean) - mean)).sum() / ((n * dv ** 2).sum() + 1e-6)
            priors[pos, c] = (mean, slope, vbar, q["value"].quantile(.02), q["value"].quantile(.995))
    # DC threshold counts are over-dispersed: variance/mean within player-matches.
    phi = {}
    full = d[has_dc & (d["minutes"] >= 85)]
    for pos in POSITIONS:
        q = full[full["pos"] == pos].groupby("code")["defensive_contribution"].agg(["mean", "var", "size"])
        q = q[(q["size"] >= 6) & (q["mean"] > 0)]
        phi[pos] = float(np.clip((q["var"] * q["size"]).sum() / (q["mean"] * q["size"]).sum(), 1.1, 2.5)) \
            if len(q) >= 15 else 1.45
    sd = d.assign(r=d["base_bps"] - n90 * d["code"].map(g["bps"] / g["n90"]))
    noise = sd[sd["minutes"] >= 60].groupby("pos")["r"].std().to_dict()
    lam = d.groupby(["season", "fixture", "team"])["goals_scored"].sum()
    return {"table": g, "priors": priors, "strength": strength, "dc_phi": phi, "bps_sd": noise,
            "assist_ratio": float((w * d["assists"]).sum() / (w * d["goals_scored"]).sum()),
            "goals_per_team": float(lam.mean())}


def apply_rates(r: pd.DataFrame, rates: dict) -> pd.DataFrame:
    """Attach shrunk per-90 rates to rows with code, pos, value."""
    out = r.copy()
    g = rates["table"].reindex(out["code"])
    for c, k in rates["strength"].items():
        pr = np.array([rates["priors"][p, c] for p in out["pos"]])
        v = np.clip(out["value"].to_numpy(float), pr[:, 3], pr[:, 4])
        prior = np.maximum(pr[:, 0] + pr[:, 1] * (v - pr[:, 2]), 0.25 * np.maximum(pr[:, 0], 0))
        n = g["dc_n90" if c == "dc" else "n90"].fillna(0).to_numpy()
        out[f"r_{c}"] = (g[c].fillna(0).to_numpy() + k * prior) / (n + k)
    # Penalty duty: API order when live, otherwise share of recent (inferred) penalties.
    pens = g["pens"].fillna(0).to_numpy()
    out["r_pen"] = 0.02 * out["r_xg"] + pens
    if "penalties_order" in out:
        order = out["penalties_order"].astype(float)
        known = order.notna().groupby(out["team"]).transform("any")
        out["r_pen"] = np.where(known, order.map({1.0: 1.0, 2.0: 0.12, 3.0: 0.03}).fillna(0.001), out["r_pen"])
    return out
