"""Time-decayed Dixon-Coles model for scorelines, plus bookmaker blending."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from .config import PARAMS, Params

MAXG = 10
_G = np.arange(MAXG + 1)
_LOGFACT = np.concatenate([[0], np.cumsum(np.log(np.arange(1, MAXG + 1)))])


def score_matrix(lh, la, rho=0.0):
    """P(home goals = i, away goals = j). Broadcasts over arrays of lambdas."""
    lh, la = np.asarray(lh, float)[..., None], np.asarray(la, float)[..., None]
    ph, pa = np.exp(_G * np.log(lh) - lh - _LOGFACT), np.exp(_G * np.log(la) - la - _LOGFACT)
    m = ph[..., :, None] * pa[..., None, :]
    lh, la = lh[..., 0], la[..., 0]
    m[..., 0, 0] *= np.maximum(1 - lh * la * rho, 1e-9)
    m[..., 0, 1] *= np.maximum(1 + lh * rho, 1e-9)
    m[..., 1, 0] *= np.maximum(1 + la * rho, 1e-9)
    m[..., 1, 1] *= np.maximum(1 - rho, 1e-9)
    return m / m.sum((-1, -2), keepdims=True)


def goals_from_odds(o: np.ndarray, rho: float = -0.05) -> np.ndarray:
    """Expected goals that best reproduce 1X2 and over/under 2.5 odds (margin removed)."""
    p1 = 1 / o[:, :3]
    p1 /= p1.sum(1, keepdims=True)
    pu = 1 / o[:, 3:]
    over = pu[:, 0] / pu.sum(1)
    grid = np.exp(np.linspace(np.log(0.2), np.log(4.5), 90))
    H, A = np.meshgrid(grid, grid, indexing="ij")
    m = score_matrix(H.ravel(), A.ravel(), rho)
    i, j = np.meshgrid(_G, _G, indexing="ij")
    model = np.stack([m[:, i > j].sum(1), m[:, i == j].sum(1), m[:, i < j].sum(1),
                      m[:, (i + j) > 2].sum(1)], 1)
    out = np.empty((len(o), 2))
    for k, t in enumerate(np.column_stack([p1, over])):
        err = ((model - t) ** 2).sum(1)
        best = np.argsort(err)[:4]                       # average neighbours: sub-grid accuracy
        w = 1 / (err[best] + 1e-7)
        out[k] = (w @ H.ravel()[best] / w.sum(), w @ A.ravel()[best] / w.sum())
    return out


def team_matches(m: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    """Finished fixtures with team xG (sum of player xG)."""
    xg = m.groupby(["season", "fixture", "was_home"])["expected_goals"].sum().unstack()
    f = fx[fx["finished"] & fx["hg"].notna()].merge(
        xg.rename(columns={True: "hxg", False: "axg"}).reset_index(), on=["season", "fixture"])
    return f.sort_values("kickoff", ignore_index=True)


class DixonColes:
    def __init__(self, params: Params = PARAMS):
        self.p = params

    def fit(self, f: pd.DataFrame, asof: pd.Timestamp, teams) -> "DixonColes":
        """f: finished matches; anything at/after `asof` is discarded here as a safeguard."""
        p = self.p
        f = f[f["kickoff"] < asof]
        age = (asof - f["kickoff"]).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-np.log(2) / p.team_half_life * age)
        self.teams = sorted(set(f["home"]) | set(f["away"]) | set(teams))
        ix = {t: i for i, t in enumerate(self.teams)}
        n = len(ix)
        h, a = f["home"].map(ix).to_numpy(), f["away"].map(ix).to_numpy()
        hg, ag = f["hg"].to_numpy(float), f["ag"].to_numpy(float)
        yh = p.team_xg_weight * f["hxg"].to_numpy() + (1 - p.team_xg_weight) * hg
        ya = p.team_xg_weight * f["axg"].to_numpy() + (1 - p.team_xg_weight) * ag
        # prior: teams without a match in the previous ~year are treated as promoted
        recent = f[f["kickoff"] > asof - pd.Timedelta(days=700)]
        counts = pd.concat([recent["home"], recent["away"]]).value_counts()
        new = np.array([counts.get(t, 0) < 45 for t in self.teams])
        prior_att, prior_dfn = -p.promoted_shift * new, p.promoted_shift * new

        def nll(x):
            mu, home, att, dfn = x[0], x[1], x[2:2 + n], x[2 + n:]
            eh, ea = mu + home + att[h] + dfn[a], mu + att[a] + dfn[h]
            lh, la = np.exp(eh), np.exp(ea)
            da, dd = att - prior_att, dfn - prior_dfn
            val = (w * (lh - yh * eh + la - ya * ea)).sum() + p.team_ridge * (da @ da + dd @ dd)
            rh, ra = w * (lh - yh), w * (la - ya)
            g = np.empty_like(x)
            g[0], g[1] = rh.sum() + ra.sum(), rh.sum()
            g[2:2 + n] = np.bincount(h, rh, n) + np.bincount(a, ra, n) + 2 * p.team_ridge * da
            g[2 + n:] = np.bincount(a, rh, n) + np.bincount(h, ra, n) + 2 * p.team_ridge * dd
            return val, g
        x0 = np.concatenate([[0.2, 0.2], prior_att, prior_dfn])
        x = minimize(nll, x0, jac=True, method="L-BFGS-B").x
        self.mu, self.home = x[0], x[1]
        self.att, self.dfn = dict(zip(self.teams, x[2:2 + n])), dict(zip(self.teams, x[2 + n:]))
        # tau needs real integer scores, so rho is fitted on goals with lambdas held fixed
        lh, la = np.exp(x[0] + x[1] + x[2:2 + n][h] + x[2 + n:][a]), np.exp(x[0] + x[2:2 + n][a] + x[2 + n:][h])

        def rho_nll(r):
            t = np.ones(len(lh))
            t = np.where((hg == 0) & (ag == 0), 1 - lh * la * r, t)
            t = np.where((hg == 0) & (ag == 1), 1 + lh * r, t)
            t = np.where((hg == 1) & (ag == 0), 1 + la * r, t)
            t = np.where((hg == 1) & (ag == 1), 1 - r, t)
            return -(w * np.log(np.maximum(t, 1e-9))).sum()
        self.rho = float(minimize_scalar(rho_nll, bounds=(-0.15, 0.1), method="bounded").x)
        return self

    def lambdas(self, fx: pd.DataFrame, use_odds=True) -> pd.DataFrame:
        """Expected goals for each fixture; blends odds (geometrically) where present."""
        att, dfn = fx["home"].map(self.att), fx["home"].map(self.dfn)
        oatt, odfn = fx["away"].map(self.att), fx["away"].map(self.dfn)
        lh, la = np.exp(self.mu + self.home + att + odfn), np.exp(self.mu + oatt + dfn)
        if "odds_h" in fx:
            has = fx["odds_h"].notna() & use_odds
            w = self.p.odds_weight
            lh = lh.where(~has, lh ** (1 - w) * fx["odds_h"].astype(float) ** w)
            la = la.where(~has, la ** (1 - w) * fx["odds_a"].astype(float) ** w)
        return fx.assign(lh=lh.astype(float), la=la.astype(float))
