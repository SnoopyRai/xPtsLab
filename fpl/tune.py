"""One-at-a-time parameter check on the development season only (never a test season)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from .backtest import _init, add_actuals, players_at, weekly
from .config import PARAMS
from .pipeline import DixonColes, compute_rates, deadline, fit_models, get_prepared, predict_gws
from . import backtest as bt

GRID = {
    "odds_weight": [0.0, 0.4, 0.7, 1.0], "team_half_life": [100, 200, 400],
    "team_xg_weight": [0.5, 0.75, 1.0], "team_ridge": [1.0, 3.0, 8.0],
    "promoted_shift": [0.1, 0.22, 0.35], "rate_half_life": [120, 240, 480],
    "prior_nineties": [3.0, 6.0, 12.0], "finishing_weight": [0.0, 0.15, 0.4],
}


def _gw(g):
    D, base = bt._D, replace(PARAMS, n_sims=4000)
    M = fit_models(D, g, base)
    asof, pl = deadline(D["fx"], g), players_at(D["m"], g)
    f = D["fx"][D["fx"]["gwi"] == g]
    out = [predict_gws(D, M, pl, g, [g], base, seed=g).assign(variant="base")]
    M = M | {"direct": None}
    for k, vals in GRID.items():
        for v in vals:
            p = replace(base, **{k: v})
            m2 = M | {"rates": compute_rates(D["m"], asof, p),
                      "dc": DixonColes(p).fit(D["tm"], asof, set(f["home"]) | set(f["away"]))}
            out.append(predict_gws(D, m2, pl, g, [g], p, seed=g).assign(variant=f"{k}={v}"))
    return pd.concat(out)


def tune(season="2024-25", workers=6) -> pd.DataFrame:
    D = get_prepared()
    gws = [int(g) for g in sorted(D["fx"].loc[D["fx"]["season"] == season, "gwi"].unique())]
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        P = add_actuals(pd.concat(ex.map(_gw, gws)), D["m"])
    P = P[P["actual"].notna()].merge(D["feats"].drop_duplicates(["gwi", "code"])[["gwi", "code", "min_l5"]],
                                     on=["gwi", "code"])
    P = P[P["min_l5"] >= 45].reset_index(drop=True)
    res = {v: weekly(d.reset_index(drop=True), "sim_xpts").mean() for v, d in P.groupby("variant", sort=False)}
    b = P[P["variant"] == "base"].reset_index(drop=True)
    for w in np.linspace(0, 1, 6):
        b["_b"] = w * b["sim_xpts"] + (1 - w) * b["lgbm"]
        res[f"sim_weight={w:.1f}"] = weekly(b, "_b").mean()
    return pd.DataFrame(res).T
