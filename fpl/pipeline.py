"""Glue shared by live prediction and backtesting, so both run exactly the same code."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .baselines import DirectModels
from .config import CACHE, PARAMS, Params
from .features import attach, player_states
from .minutes_model import MinutesModel, balance_lineup, expected_minutes
from .player_rates import apply_rates, base_bps, compute_rates
from .scoring import rules_for
from .simulate import COMPONENTS, simulate_gameweek
from .team_model import DixonColes, team_matches

DEADLINE_LEAD = pd.Timedelta(minutes=90)


def deadline(fx: pd.DataFrame, g: int) -> pd.Timestamp:
    return fx.loc[fx["gwi"] == g, "kickoff"].min() - DEADLINE_LEAD


def lambda_history(m, fx, params: Params = PARAMS) -> pd.DataFrame:
    """Pre-match expected goals for every past fixture, refitting before each gameweek."""
    tm, out = team_matches(m, fx), []
    for g, f in fx[fx["finished"]].groupby("gwi"):
        asof = deadline(fx, g)
        if (tm["kickoff"] < asof).sum() < 60:
            continue
        dc = DixonColes(params).fit(tm, asof, set(f["home"]) | set(f["away"]))
        out.append(dc.lambdas(f)[["season", "fixture", "lh", "la"]])
    return pd.concat(out, ignore_index=True)


def prepare(m: pd.DataFrame, fx: pd.DataFrame, params: Params = PARAMS) -> dict:
    """One-off tables. Each row only uses information from before its own gameweek."""
    m = m.reset_index(drop=True)
    m["base_bps"] = base_bps(m)
    states = player_states(m)
    lam = lambda_history(m, fx, params)
    feats = add_lambdas(attach(m, states), lam)
    return {"m": m, "fx": fx, "tm": team_matches(m, fx), "states": states, "feats": feats}


def add_lambdas(r, lam):
    r = r.drop(columns=["lam_for", "lam_against"], errors="ignore").merge(
        lam[["season", "fixture", "lh", "la"]], on=["season", "fixture"], how="left")
    h = r["was_home"].astype(bool)
    r["lam_for"], r["lam_against"] = r["lh"].where(h, r["la"]), r["la"].where(h, r["lh"])
    return r.drop(columns=["lh", "la"])


def make_rows(players: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    """Every player x every fixture of his team."""
    keep = ["season", "fixture", "gwi", "kickoff"]
    h = fx[keep + ["home", "away", "fdr_h"]].set_axis(keep + ["team", "opp", "fdr"], axis=1).assign(was_home=True)
    a = fx[keep + ["away", "home", "fdr_a"]].set_axis(keep + ["team", "opp", "fdr"], axis=1).assign(was_home=False)
    return players.merge(pd.concat([h, a]), on="team")


def fit_models(D: dict, g: int, params: Params = PARAMS, direct=True) -> dict:
    """Fit everything on data from before gameweek g's deadline."""
    asof = deadline(D["fx"], g)
    train = D["feats"][(D["feats"]["gwi"] < g) & (D["feats"]["kickoff"] < asof)]
    minutes_train = train[train["starts_known"] | (train["gwi"] < 202300)]
    f = D["fx"][D["fx"]["gwi"] == g]
    return {"asof": asof, "minutes": MinutesModel().fit(minutes_train),
            "rates": compute_rates(D["m"], asof, params),
            "dc": DixonColes(params).fit(D["tm"], asof, set(f["home"]) | set(f["away"])),
            "direct": DirectModels().fit(train) if direct else None}


def predict_gws(D, models, players, g: int, gws, params: Params = PARAMS, availability=None,
                seed=0) -> pd.DataFrame:
    """Predict gameweeks `gws` using only what is known before g's deadline.
    players: code, name, pos, team + market columns, as known at the deadline.
    availability: optional f(rows) -> multiplier on the chance of playing."""
    out = []
    for h in gws:
        fx = D["fx"][D["fx"]["gwi"] == h]
        if fx.empty:
            continue
        # odds are only published for the coming round; never use later rounds' odds
        lam = models["dc"].lambdas(fx, use_odds=(h == g))
        r = attach(make_rows(players, fx), D["states"], asof_gwi=g)
        r = add_lambdas(r, lam)
        r = r.join(models["minutes"].predict(r))
        avail = np.ones(len(r)) if availability is None else np.asarray(availability(r), float)
        r["p_start"] *= avail
        r["p_sub"] *= avail
        r["p_start"] = balance_lineup(r)
        r["xmins"] = expected_minutes(r, models["minutes"])
        r = apply_rates(r, models["rates"])
        n = params if h == g else replace(params, n_sims=max(params.n_sims // 4, 1000))
        sim = simulate_gameweek(r, lam, models["dc"].rho, models["minutes"], models["rates"],
                                rules_for(r["season"].iloc[0]), seed * 1000 + h, n)
        agg = {"n_fixtures": ("fixture", "size"), "p_start": ("p_start", "mean"),
               "predicted_minutes": ("xmins", "sum"), "lam_for": ("lam_for", "sum"),
               "lam_against": ("lam_against", "sum")}
        if models["direct"] is not None:
            r["ridge"], r["lgbm"] = models["direct"].predict(r)
            r["ridge"] *= avail
            r["lgbm"] *= avail
            agg |= {"ridge": ("ridge", "sum"), "lgbm": ("lgbm", "sum")}
        a = r.groupby("code").agg(**agg).reset_index().merge(sim, on="code", how="left")
        fill = [f"{c}_pts" for c in COMPONENTS] + ["sim_minutes", "sim_goals", "sim_cs", "sim_xpts",
                                                  "p10", "p90", "p_haul"]
        a[fill] = a[fill].fillna(0.0)
        if models["direct"] is not None:
            a["ridge"] += a["dc_pts"]
            a["lgbm"] += a["dc_pts"]
            a["xpts"] = params.sim_weight * a["sim_xpts"] + (1 - params.sim_weight) * a["lgbm"]
        else:
            a["xpts"] = a["sim_xpts"]
        out.append(a.assign(gwi=h))
    return players[["code", "name", "pos", "team", "value"]].merge(pd.concat(out), on="code")


def get_prepared(params: Params = PARAMS, rebuild=False) -> dict:
    """Cached `prepare` output for the current data files."""
    import pickle
    from .data_ingest import load
    path = CACHE / "prepared.pkl"
    src = CACHE / "matches.parquet"
    if not rebuild and path.exists() and path.stat().st_mtime > src.stat().st_mtime:
        return pickle.loads(path.read_bytes())
    D = prepare(*load(), params)
    path.write_bytes(pickle.dumps(D))
    return D
