"""Walk-forward backtest. For every gameweek all models are refitted on earlier data only.

FPL's archived `xP` is deliberately not used as a benchmark: it was saved after the matches and
already reflects their results. Pre-deadline `ep_next` is kept in data/snapshots instead."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from .config import CACHE, OUTPUTS, PARAMS, Params
from .optimizer import final_team, optimise, prune, score_team
from .pipeline import fit_models, get_prepared, predict_gws

MODELS = {"xpts": "Final blend", "sim_xpts": "Simulation only", "lgbm": "LightGBM direct",
          "ridge": "Ridge direct", "naive_l5": "Naive: last-5 average",
          "naive_season": "Naive: season average"}
MARKET = ["value", "selected", "transfers_in", "transfers_out"]
_D = None


def _init():
    global _D
    _D = get_prepared()


def players_at(m: pd.DataFrame, g: int) -> pd.DataFrame:
    """Everyone in the game at g's deadline. Blank-gameweek players use their latest row."""
    d = m[(m["gwi"] <= g) & (m["gwi"] >= max(g - 4, g // 100 * 100))]
    d = d.sort_values(["gwi", "kickoff"]).drop_duplicates("code", keep="last")
    stale = d["gwi"] < g
    d.loc[stale, ["transfers_in", "transfers_out"]] = np.nan
    return d[["code", "name", "pos", "team"] + MARKET]


def run_gw(args, last=None) -> pd.DataFrame:
    g, horizon, params = args
    D = _D
    models = fit_models(D, g, params)
    last = last or D["fx"].loc[D["fx"]["finished"], "gwi"].max()
    all_gws = sorted(x for x in D["fx"]["gwi"].unique() if g <= x <= last and x // 100 == g // 100)
    P = predict_gws(D, models, players_at(D["m"], g), g, all_gws[:horizon], params, seed=g)
    st = D["feats"][D["feats"]["gwi"] == g].drop_duplicates("code")
    P = P.merge(st[["code", "ppg_l5", "ppg_sea", "min_l5"]], on="code", how="left")
    P["naive_l5"] = P["ppg_l5"].fillna(0) * P["n_fixtures"]
    P["naive_season"] = P["ppg_sea"].fillna(0) * P["n_fixtures"]
    return P.assign(asof=g)


def add_actuals(P: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    a = m.groupby(["gwi", "code"]).agg(actual=("total_points", "sum"), act_minutes=("minutes", "sum"),
                                       act_starts=("starts", "sum"), act_goals=("goals_scored", "sum"),
                                       act_cs=("clean_sheets", "sum")).reset_index()
    return P.merge(a, on=["gwi", "code"], how="left")


def run(season: str, horizon=3, workers=5, params: Params = PARAMS) -> pd.DataFrame:
    D = get_prepared()
    fx = D["fx"]
    gws = sorted(fx.loc[(fx["season"] == season) & fx["finished"], "gwi"].unique())
    unfinished = set(fx.loc[(fx["season"] == season) & ~fx["finished"], "gwi"])
    gws = [int(g) for g in gws if g not in unfinished]
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        P = pd.concat(ex.map(run_gw, [(g, horizon, params) for g in gws]), ignore_index=True)
    P = add_actuals(P, D["m"])
    P.to_parquet(CACHE / f"backtest_{season}.parquet")
    return P


# ---------------------------------------------------------------- metrics
def weekly(P: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for g, d in P.groupby("gwi"):
        e, act = d[col] - d["actual"], d["actual"]
        top = lambda k: len(set(d.nlargest(k, col)["code"]) & set(d.nlargest(k, "actual", keep="all")["code"])) / k
        rows.append({"gwi": g, "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "Spearman": d[col].corr(act, method="spearman"), "Top10": top(10), "Top20": top(20),
                     "Captain": act.loc[d[col].idxmax()],
                     "Top20_pts": act.loc[d.nlargest(20, col).index].mean()})
    return pd.DataFrame(rows).set_index("gwi")


def compare(P: pd.DataFrame, models=MODELS) -> pd.DataFrame:
    return pd.DataFrame({n: weekly(P, c).mean() for c, n in models.items()}).T


def gain_ci(P, col="xpts", base="naive_season", seed=0) -> pd.DataFrame:
    """Improvement over `base` with a 95% bootstrap interval over gameweeks."""
    d = (weekly(P, col) - weekly(P, base)).to_numpy()
    cols = weekly(P, col).columns
    b = np.random.default_rng(seed).integers(0, len(d), (4000, len(d)))
    lo, hi = np.nanquantile(np.nanmean(d[b], axis=1), [0.025, 0.975], axis=0)
    return pd.DataFrame({"gain": np.nanmean(d, 0), "low": lo, "high": hi}, index=cols)


def calibration(P: pd.DataFrame, pred: str, act: str, bins=8) -> pd.DataFrame:
    q = pd.qcut(P[pred], bins, duplicates="drop")
    return P.groupby(q, observed=True).agg(predicted=(pred, "mean"), actual=(act, "mean"),
                                           n=(pred, "size")).reset_index(drop=True)


# ---------------------------------------------------------------- squad season
def squad_season(P: pd.DataFrame, col="xpts", detail: dict | None = None) -> pd.DataFrame:
    """Play the season: £100m squad, weekly transfers, no chips. P holds, for each `asof`
    gameweek, predictions for it and the next weeks. `detail` collects each week's squad."""
    owned, bought, bank, ft, log = {}, {}, 1000.0, 1, []
    names = P.drop_duplicates("code").set_index("code")["name"]
    for g, d in P.groupby("asof"):
        xp = d.pivot(index="code", columns="gwi", values=col).fillna(0)
        info = d.sort_values("gwi").drop_duplicates("code").set_index("code")[["pos", "team", "value"]]
        for c in owned:                                   # owned, but no longer listed
            if c not in info.index:
                info.loc[c], xp.loc[c] = last_info.loc[c], 0.0
        pool = info.reset_index()
        X = xp.reindex(pool["code"])
        if g not in X:                                    # nobody plays
            continue
        pool = prune(pool, (X * 0.85 ** np.arange(X.shape[1])).sum(axis=1), owned)
        price = pool.set_index("code")["value"]
        sell = {c: bought[c] + max(0, (price[c] - bought[c]) // 2) if price[c] > bought[c]
                else price[c] for c in owned}
        plan = optimise(pool, X.loc[pool["code"]].to_numpy(), bank, sell, ft)
        bank += sum(sell[c] for c in plan["sells"]) - sum(price[c] for c in plan["buys"])
        bought = {c: price[c] if c in plan["buys"] else bought[c] for c in plan["squad"]}
        ft = 1 if not owned else min(5, max(0, ft - len(plan["buys"])) + 1)
        first, owned = not owned, dict.fromkeys(plan["squad"])
        now = d[d["gwi"] == g].set_index("code")
        mins, pos = now["act_minutes"].fillna(0).to_dict(), pool.set_index("code")["pos"].to_dict()
        pts = score_team(plan, now["actual"].fillna(0).to_dict(), mins, pos)
        if detail is not None:
            xi, cap = final_team(plan, mins, pos)
            detail[int(g)] = {"plan": plan, "xi": xi, "doubled": cap, "first": first, "names": names, "pos": pos,
                              "team": info["team"].to_dict(), "now": now, "col": col}
        last_info = info
        log.append({"gwi": g, "points": pts - 4 * plan["hits"], "hits": plan["hits"],
                    "transfers": 0 if first else len(plan["buys"]), "captain": names[plan["captain"]],
                    "bank": bank / 10})
    return pd.DataFrame(log)


def report(seasons, horizon=3, workers=5, reuse=False, squad=True) -> str:
    md, js = ["# Backtest report", ""], {"params": asdict(PARAMS)}
    r = lambda t, k=3: t.astype(float).round(k).to_markdown() if hasattr(t, "to_markdown") else str(t)
    for s in seasons:
        path = CACHE / f"backtest_{s}.parquet"
        full = pd.read_parquet(path) if reuse and path.exists() else run(s, horizon, workers)
        P = full[(full["gwi"] == full["asof"]) & full["actual"].notna()]
        reg = P[P["min_l5"] >= 45]
        md += [f"## {s} ({P['gwi'].nunique()} gameweeks)", "",
               "**Regulars** (averaged 45+ minutes over their previous five matches)", "", r(compare(reg)), "",
               "**All listed players**", "", r(compare(P)), "",
               "**Final blend minus season average, regulars, 95% interval**", "", r(gain_ci(reg)), ""]
        md += ["**Calibration: xPts (all players)**", "", r(calibration(P, "xpts", "actual", 10), 2), "",
               "**Calibration: goals and clean sheets**", ""]
        dg = P[(P["n_fixtures"] == 1) & (P["predicted_minutes"] > 1)]
        d2 = dg[dg["pos"].isin(["GK", "DEF"])]
        md += [r(calibration(dg[dg["pos"] != "GK"], "sim_goals", "act_goals", 6)), "",
               r(calibration(d2, "sim_cs", "act_cs", 6)), ""]
        js[s] = {"regulars": compare(reg).to_dict("index"), "all": compare(P).to_dict("index")}
        if squad:
            cols = ["xpts", "naive_season"]
            with ProcessPoolExecutor(2) as ex:
                logs = dict(zip(cols, ex.map(squad_season, [full] * 2, cols)))
            js[s]["squad"] = {c: float(l["points"].sum()) for c, l in logs.items()}
            md += ["**Simulated squad (no chips)**: " + ", ".join(
                f"{MODELS[c]} {l['points'].sum():.0f} pts ({l['points'].mean():.1f}/GW, {l['hits'].sum()} hits)"
                for c, l in logs.items()), ""]
            logs["xpts"].to_csv(OUTPUTS / f"squad_log_{s}.csv", index=False)
    OUTPUTS.mkdir(exist_ok=True)
    text = "\n".join(md)
    (OUTPUTS / "backtest_report.md").write_text(text)
    (OUTPUTS / "backtest_metrics.json").write_text(json.dumps(js, indent=1))
    return text
