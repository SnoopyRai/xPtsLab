"""Scramble everything from the target gameweek onwards: predictions must not change."""
import numpy as np
import pandas as pd
import pytest

from fpl.config import CACHE, Params
from fpl.data_ingest import STATS

if not (CACHE / "matches.parquet").exists():
    pytest.skip("run `python main.py update` first", allow_module_level=True)


def _predict(m, fx, g):
    from fpl.backtest import players_at
    from fpl.pipeline import fit_models, predict_gws, prepare
    p = Params(n_sims=500)
    D = prepare(m.copy(), fx.copy(), p)
    return predict_gws(D, fit_models(D, g, p), players_at(D["m"], g), g, [g, g + 1], p)


def test_future_results_do_not_change_predictions():
    from fpl.data_ingest import load
    m, fx = load()
    keep = m["season"].isin(["2023-24", "2024-25"])       # smaller data, same code path
    m, fx = m[keep].reset_index(drop=True), fx[fx["season"].isin(["2023-24", "2024-25"])].reset_index(drop=True)
    g = 202415
    a = _predict(m, fx, g)
    rng, m2, fx2 = np.random.default_rng(0), m.copy(), fx.copy()
    fut = m2["gwi"] >= g
    for c in STATS + ["pen_taken"]:
        m2.loc[fut, c] = rng.permutation(m2.loc[fut, c].to_numpy()) * 3 + 1
    f2 = fx2["gwi"] >= g
    fx2.loc[f2, ["hg", "ag"]] = rng.integers(0, 9, (f2.sum(), 2))
    fx2.loc[fx2["gwi"] > g, ["odds_h", "odds_a"]] = 9.0       # later odds are not known yet
    pd.testing.assert_frame_equal(a, _predict(m2, fx2, g))
