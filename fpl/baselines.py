"""Direct points models: Ridge and LightGBM. LightGBM is also blended into the final xPts.

Target excludes defensive-contribution points, which only exist from 2025-26; the
simulation's DC points are added back afterwards."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import DIRECT_FEATURES as F


def dc_points(m):
    thr = m["pos"].map({"GK": 1e6, "DEF": 10, "MID": 12, "FWD": 12})
    return 2.0 * (m["defensive_contribution"].fillna(0) >= thr)


class DirectModels:
    def fit(self, tr):
        tr = tr[tr["lam_for"].notna()]
        y = (tr["total_points"] - dc_points(tr)).to_numpy()
        w = 0.8 ** (tr["gwi"].max() // 100 - tr["gwi"] // 100).to_numpy()
        self.ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(50.0))
        self.ridge.fit(tr[F].astype(float), y, ridge__sample_weight=w)
        self.lgbm = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.4, reg_lambda=20.0, n_jobs=1,
            verbose=-1, random_state=0).fit(tr[F].astype(float), y, w)
        return self

    def predict(self, r):
        X = r[F].astype(float)
        return np.asarray(self.ridge.predict(X)), np.asarray(self.lgbm.predict(X))
