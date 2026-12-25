"""Monte Carlo match simulation: scoreline -> line-ups -> goals/assists -> FPL points -> bonus."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from .config import PARAMS, POSITIONS, Params
from .scoring import Rules, bonus_from_bps
from .team_model import score_matrix

COMPONENTS = ["app", "goal", "assist", "cs", "conceded", "saves", "dc", "bonus", "other"]


def sample_starts(p: np.ndarray, S: int, rng) -> np.ndarray:
    """Systematic sampling: each player's start probability is exact and, when p sums to 11,
    every simulated team has exactly 11 starters."""
    c = np.concatenate([[0.0], np.cumsum(p)])
    marks = np.floor(c[None, :] - rng.random((S, 1)) + 1e-12)
    return marks[:, 1:] > marks[:, :-1]


def _pick(w: np.ndarray, rng) -> np.ndarray:
    """Row-wise weighted choice; -1 where all weights are zero."""
    c = np.cumsum(w, axis=1)
    tot = c[:, -1:]
    i = (c < rng.random((len(w), 1)) * tot).sum(1)
    return np.where(tot[:, 0] > 0, np.minimum(i, w.shape[1] - 1), -1)


def simulate_fixture(r: pd.DataFrame, lh: float, la: float, rho: float, mm, rates: dict,
                     rules: Rules, rng, params: Params = PARAMS):
    """r: both squads with p_start, p_sub, min_bin, r_* rates, pos, was_home.
    Returns points (sims x players) and a dict of component arrays."""
    S, P = params.n_sims, len(r)
    pos = r["pos"].map({p: i for i, p in enumerate(POSITIONS)}).to_numpy()
    home = r["was_home"].to_numpy(bool)
    col = lambda c: r[c].to_numpy(float)

    # --- line-ups and minutes
    started = np.zeros((S, P), bool)
    for side in (True, False):
        ix = rng.permutation(np.flatnonzero(home == side))
        ix = ix[np.argsort(pos[ix], kind="stable")]       # same-position players compete
        started[:, ix] = sample_starts(col("p_start")[ix], S, rng)
    qi = rng.integers(0, mm.start_q.shape[1], (S, P))
    start_min = mm.start_q[r["min_bin"].to_numpy(), qi]
    cam = np.stack([mm.cameo_q.get(p, mm.cameo_q["MID"]) for p in r["pos"]])
    cameo = np.where(rng.random((S, P)) < col("p_sub"), cam[np.arange(P), qi], 0)
    mins = np.where(started, start_min, cameo)
    on = np.where(started, 0.0, 90 - mins)
    off = np.where(started, np.where(mins >= 90, 91.0, mins), np.where(mins > 0, 91.0, -1.0))
    on = np.where(mins > 0, on, 999.0)
    played, n90 = mins > 0, mins / 90

    # --- goals
    mat = score_matrix(lh, la, rho).ravel()
    n = int(round(np.sqrt(mat.size)))
    draw = np.searchsorted(np.cumsum(mat), rng.random(S) * mat.sum())
    goals = {True: draw // n, False: draw % n}
    G, PG, A, OG = (np.zeros((S, P)) for _ in range(4))
    conceded = np.zeros((S, P))
    xg, xa, pen = col("r_xg"), col("r_xa"), col("r_pen")
    p_assist = min(rates["assist_ratio"], 0.95) / (1 - params.own_goal_share)
    for side in (True, False):
        mine = home == side
        for k in range(goals[side].max()):
            s = np.flatnonzero(goals[side] > k)
            t = 90 * rng.random((len(s), 1)) ** 0.9        # slightly more goals late on
            pitch = (on[s] <= t) & (t < off[s])
            conceded[s] += pitch & ~mine
            u = rng.random(len(s))
            own = u < params.own_goal_share
            is_pen = (~own) & (u < params.own_goal_share + params.pen_goal_share)
            w = np.where(is_pen[:, None], pen, xg) * pitch * mine
            w[own] = xg_og(pos)[None, :] * pitch[own] * ~mine
            who = _pick(w, rng)
            ok = who >= 0
            for arr, f in ((G, ok & ~own), (PG, ok & is_pen), (OG, ok & own)):
                arr[s[f], who[f]] += 1
            f = ok & ~own & (rng.random(len(s)) < p_assist)
            wa = xa * pitch[f] * mine
            wa[np.arange(f.sum()), who[f]] = 0             # no assisting yourself
            wh = _pick(wa, rng)
            A[s[f][wh >= 0], wh[wh >= 0]] += 1

    # --- everything else
    full = mins >= 60
    cs = full & (conceded == 0)
    opp_l = np.where(home, la, lh)
    own_l = np.where(home, lh, la)
    saves = rng.poisson(col("r_saves") * n90 * (opp_l / rates["goals_per_team"]) ** 0.6 * (pos == 0))
    yellow = rng.random((S, P)) < col("r_yellow") * n90
    red = rng.random((S, P)) < col("r_red") * n90
    yellow &= ~red
    miss = np.zeros((S, P), bool)
    psave = np.zeros((S, P), bool)
    for side in (True, False):
        l = lh if side else la
        s = np.flatnonzero(rng.random(S) < params.pen_miss_per_goal * l)
        who = _pick(pen * (mins[s] / 90) * (home == side), rng)
        miss[s[who >= 0], who[who >= 0]] = True
        kp = _pick((mins[s] / 90) * ((home != side) & (pos == 0)), rng)
        f = (kp >= 0) & (rng.random(len(s)) < 0.75)
        psave[s[f], kp[f]] = True
    dc = np.zeros((S, P), bool)
    if any(rules.dc_points):
        phi = np.array([rates["dc_phi"][p] for p in r["pos"]])
        mu = np.maximum(col("r_dc")[None, :] * np.arange(91)[:, None] / 90, 1e-9)
        prob = nbinom.sf(np.array(rules.dc_threshold)[pos] - 1, mu / (phi - 1), 1 / phi)
        dc = rng.random((S, P)) < prob[mins.astype(int), np.arange(P)]

    R = lambda name: np.array(getattr(rules, name))[pos]
    sd = np.array([rates["bps_sd"].get(p, 4.0) for p in r["pos"]])
    bps = (col("r_bps") * n90 + rng.normal(size=(S, P)) * sd * np.sqrt(n90)
           + np.where(full, 6, 3) + (G - PG) * R("bps_goal") + PG * R("bps_pen_goal")
           + A * rules.bps_assist + cs * R("bps_clean_sheet") + conceded * R("bps_conceded")
           + saves * rules.bps_save + yellow * rules.bps_yellow + red * rules.bps_red
           - 6 * OG - 6 * miss + 8 * psave)
    bonus = bonus_from_bps(np.where(played, np.round(bps), -np.inf))
    comp = {
        "app": np.where(full, rules.appearance_60, np.where(played, rules.appearance, 0)),
        "goal": G * R("goal"), "assist": A * rules.assist, "cs": cs * R("clean_sheet"),
        "conceded": (conceded // 2) * R("conceded_per2"), "saves": saves // rules.saves_per_point,
        "dc": dc * R("dc_points"), "bonus": bonus,
        "other": (yellow * rules.yellow + red * rules.red + OG * rules.own_goal
                  + miss * rules.pen_miss + psave * rules.pen_save)}
    pts = sum(comp.values()).astype(np.float32)
    comp["_minutes"], comp["_goals"], comp["_cs"] = mins, G, cs
    return pts, comp


def xg_og(pos: np.ndarray) -> np.ndarray:
    return np.array([0.5, 1.0, 0.3, 0.15])[pos]


def simulate_gameweek(r: pd.DataFrame, fx: pd.DataFrame, rho, mm, rates, rules, seed: int,
                      params: Params = PARAMS) -> pd.DataFrame:
    """Simulate every fixture in one gameweek; double gameweeks are summed per simulation so
    percentiles and haul chances are right. Players in no fixture simply do not appear."""
    rng = np.random.default_rng(seed)
    pts, means = {}, {}
    r = r[(r["p_start"] > 0.004) | (r["p_sub"] > 0.02)]
    by_fix = dict(tuple(r.groupby("fixture")))
    for f in fx.itertuples():
        q = by_fix.get(f.fixture)
        if q is None:
            continue
        p, comp = simulate_fixture(q, f.lh, f.la, rho, mm, rates, rules, rng, params)
        cm = np.stack([v.mean(0) for v in comp.values()], 1)
        for j, c in enumerate(q["code"]):
            pts[c] = pts[c] + p[:, j] if c in pts else p[:, j]
            means[c] = means[c] + cm[j] if c in means else cm[j]
    names = [f"{c}_pts" for c in COMPONENTS] + ["sim_minutes", "sim_goals", "sim_cs"]
    out = pd.DataFrame.from_dict(means, orient="index", columns=names)
    M = np.stack([pts[c] for c in out.index])
    out["sim_xpts"], out["p10"], out["p90"] = M.mean(1), *np.quantile(M, [0.1, 0.9], axis=1)
    out["p_haul"] = (M >= 10).mean(1)
    return out.rename_axis("code").reset_index()
