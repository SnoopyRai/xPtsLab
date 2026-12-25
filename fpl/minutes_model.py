"""Two-stage minutes model.

Stage A: P(start) and P(comes on | benched) - LightGBM classifiers.
Stage B: minutes given a start. LightGBM ranks starters by expected minutes; each rank bin
then uses the minutes really played by held-out (later) starters in it, so P(60+ minutes) and
early withdrawals come from data. Cameos are drawn from recent cameos by position.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from .features import MINUTES_FEATURES as F

BINS = 8
Q = np.linspace(0.0025, 0.9975, 200)
_BASE = dict(learning_rate=0.05, num_leaves=15, min_child_samples=80, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, n_jobs=1, verbose=-1,
             random_state=0)


class MinutesModel:
    def fit(self, tr: pd.DataFrame) -> "MinutesModel":
        """tr: feature rows with outcomes, all before the deadline."""
        age = (tr["gwi"].max() // 100 - tr["gwi"] // 100).to_numpy()
        w = 0.75 ** age
        y = tr["starts"].to_numpy()
        self.start = lgb.LGBMClassifier(n_estimators=160, **_BASE).fit(tr[F], y, w)
        b = (y == 0) & (tr["blank_run"].fillna(99) < 12).to_numpy()
        self.sub = lgb.LGBMClassifier(n_estimators=100, **_BASE).fit(
            tr[F][b], (tr["minutes"].to_numpy()[b] > 0), w[b])
        s = tr[(y == 1) & (tr["minutes"] > 0)]
        cut = s["gwi"].quantile(0.7)
        early, late = s[s["gwi"] <= cut], s[s["gwi"] > cut]
        self.mins = lgb.LGBMRegressor(n_estimators=100, **_BASE).fit(early[F], early["minutes"])
        pred, act = self.mins.predict(late[F]), late["minutes"].to_numpy()
        self.edges = np.quantile(pred, np.linspace(0, 1, BINS + 1)[1:-1])
        k = np.digitize(pred, self.edges)
        self.start_q = np.stack([np.quantile(act[k == i], Q) for i in range(BINS)]).round()
        c = tr[(y == 0) & (tr["minutes"] > 0) & (tr["gwi"] > cut)]
        self.cameo_q = {p: np.quantile(g["minutes"], Q).round() for p, g in c.groupby("pos")}
        return self

    def predict(self, r: pd.DataFrame) -> pd.DataFrame:
        X = r[F]
        return pd.DataFrame({"p_start": self.start.predict_proba(X)[:, 1],
                             "p_sub": self.sub.predict_proba(X)[:, 1],
                             "min_bin": np.digitize(self.mins.predict(X), self.edges)}, index=r.index)


def balance_lineup(r: pd.DataFrame) -> pd.Series:
    """Shift P(start) so each team fields one GK and ten outfielders on average. If a regular
    is out, his stand-ins gain. The shift is on the log-odds, so near-certain starters and
    third-choice players barely move."""
    out = r["p_start"].copy()
    for _, g in r.groupby(["fixture", "team", r["pos"] == "GK"]):
        target = 1.0 if g["pos"].iloc[0] == "GK" else 10.0
        ok = g["p_start"] > 1e-4
        if ok.sum() <= target:
            continue
        x = logit(g.loc[ok, "p_start"].clip(1e-4, 1 - 1e-4).to_numpy())
        out.loc[g.index[ok]] = expit(x + brentq(lambda s: expit(x + s).sum() - target, -15, 15))
    return out


def expected_minutes(r: pd.DataFrame, model: MinutesModel) -> np.ndarray:
    st = model.start_q.mean(1)[r["min_bin"].to_numpy()]
    cam = r["pos"].map({p: q.mean() for p, q in model.cameo_q.items()}).fillna(20).to_numpy()
    return (r["p_start"] * st + (1 - r["p_start"]) * r["p_sub"] * cam).to_numpy()
