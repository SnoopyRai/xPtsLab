import numpy as np
import pandas as pd
import pytest

from fpl.config import Params
from fpl.minutes_model import balance_lineup
from fpl.optimizer import SQUAD, optimise, score_team
from fpl.predict import return_date
from fpl.scoring import bonus_from_bps, rules_for
from fpl.simulate import sample_starts, simulate_fixture
from fpl.team_model import goals_from_odds, score_matrix


def test_score_matrix_sums_to_one_and_keeps_means():
    m = score_matrix(1.7, 1.1, -0.08)
    assert m.sum() == pytest.approx(1)
    assert (m.sum(1) * np.arange(11)).sum() == pytest.approx(1.7, abs=0.02)
    assert m[0, 0] > score_matrix(1.7, 1.1, 0)[0, 0]          # negative rho: more 0-0


def test_odds_inversion_recovers_goals():
    m = score_matrix(1.9, 0.9, -0.05)
    i, j = np.indices(m.shape)
    p = [m[i > j].sum(), m[i == j].sum(), m[i < j].sum(), m[i + j > 2].sum(), m[i + j <= 2].sum()]
    odds = 1 / (np.array(p) * 1.05)                           # with a 5% margin
    assert goals_from_odds(odds[None])[0] == pytest.approx([1.9, 0.9], abs=0.05)


@pytest.mark.parametrize("bps,want", [
    ([30, 25, 20, 10], [3, 2, 1, 0]), ([30, 30, 20, 10], [3, 3, 1, 0]),
    ([30, 25, 25, 10], [3, 2, 2, 0]), ([30, 25, 20, 20], [3, 2, 1, 1]),
    ([30, 30, 30, 20], [3, 3, 3, 0])])
def test_bonus_ties(bps, want):
    assert bonus_from_bps(np.array([bps + [-np.inf]], float))[0].tolist() == want + [0]


def test_rules_change_by_season():
    assert rules_for("2024-25").dc_points == (0, 0, 0, 0)
    assert rules_for("2026-27").dc_points == (0, 2, 2, 2)
    assert rules_for("2023-24").goal[0] == 6 and rules_for("2024-25").goal[0] == 10


def test_systematic_sampling_exact():
    p = np.array([1, .9, .8, .7, .6, .5, .5])
    s = sample_starts(p, 40000, np.random.default_rng(0))
    assert (s.sum(1) == 5).all()
    assert s.mean(0) == pytest.approx(p, abs=0.01)


def _squads():
    pos = ["GK"] * 2 + ["DEF"] * 6 + ["MID"] * 6 + ["FWD"] * 4
    r = pd.concat([pd.DataFrame({"pos": pos, "was_home": h, "team": int(h), "fixture": 1}) for h in (True, False)],
                  ignore_index=True)
    r["p_start"], r["p_sub"], r["min_bin"] = 0.6, 0.3, 0
    for c, v in dict(xg=.15, xa=.12, pen=.1, saves=3., yellow=.15, red=.01, bps=8., dc=8.).items():
        r[f"r_{c}"] = v
    r["p_start"] = balance_lineup(r)
    return r


def test_balance_lineup():
    r = _squads()
    assert r.groupby("team")["p_start"].sum().tolist() == pytest.approx([11, 11])


class _MM:
    start_q = np.full((1, 4), 90.0)
    cameo_q = {p: np.full(4, 20.0) for p in ("GK", "DEF", "MID", "FWD")}


def test_simulation_accounting():
    r, rates = _squads(), {"assist_ratio": .9, "goals_per_team": 1.4, "bps_sd": {},
                           "dc_phi": dict.fromkeys(["GK", "DEF", "MID", "FWD"], 1.4)}
    rules = rules_for("2025-26")
    pts, c = simulate_fixture(r, 1.8, 1.0, -0.05, _MM, rates, rules, np.random.default_rng(1), Params(n_sims=20000))
    h = r["was_home"].to_numpy()
    assert c["_goals"][:, h].sum(1).mean() == pytest.approx(1.8 * .965, abs=.04)
    assert c["_goals"][:, ~h].sum(1).mean() == pytest.approx(1.0 * .965, abs=.03)
    assert c["assist"].sum() / 3 / c["_goals"].sum() == pytest.approx(.9 / .965, abs=.02)
    assert (c["bonus"].sum(1) >= 5).all()
    assert not (c["cs"][c["_minutes"] < 60]).any()
    fwd = (r["pos"] == "FWD").to_numpy()
    assert (c["cs"][:, fwd] == 0).all() and (c["conceded"][:, fwd] == 0).all()
    comp = sum(v for k, v in c.items() if not k.startswith("_"))
    assert np.allclose(comp, pts)
    assert (pts[c["_minutes"] == 0] <= 0).all()


def _pool():
    rng = np.random.default_rng(0)
    pos = np.repeat(["GK", "DEF", "MID", "FWD"], [8, 25, 25, 15])
    return pd.DataFrame({"code": np.arange(73), "pos": pos, "team": np.arange(73) % 20,
                         "value": rng.integers(40, 110, 73).astype(float)}), rng.random((73, 3)) * 6


def test_optimiser_obeys_rules_and_transfers():
    pool, xp = _pool()
    a = optimise(pool, xp, 1000)
    q = pool[pool["code"].isin(a["squad"])]
    assert q["pos"].value_counts().to_dict() == SQUAD and q["value"].sum() <= 1000
    assert q["team"].value_counts().max() <= 3 and len(a["xi"]) == 11 and a["captain"] in a["xi"]
    owned = q.set_index("code")["value"].to_dict()
    b = optimise(pool, xp[:, ::-1] ** 1.1, 1000 - q["value"].sum(), owned, 1)
    assert len(b["buys"]) == len(b["sells"]) and b["hits"] == max(0, len(b["buys"]) - 1)
    assert pool[pool["code"].isin(b["squad"])]["value"].sum() <= 1000


def test_autosubs_and_vice():
    pos = dict(enumerate(["GK", *["DEF"] * 3, *["MID"] * 4, *["FWD"] * 3, "GK", "MID", "DEF", "DEF"]))
    plan = {"xi": list(range(11)), "bench": [12, 13, 14, 11], "captain": 1, "vice": 10}
    pts, mins = dict.fromkeys(range(15), 2), dict.fromkeys(range(15), 90)
    mins[1] = 0                                    # captain DEF out: MID would leave 2 DEF
    pts.update({12: 9, 13: 5, 10: 7, 1: 0})
    assert score_team(plan, pts, mins, pos) == 9 * 2 + 7 + 5 + 7


def test_return_date():
    now = pd.Timestamp("2026-12-24", tz="UTC")
    assert return_date("Knee injury - Expected back 17 Jan", now) == pd.Timestamp("2027-01-17", tz="UTC")
    assert return_date("Suspended until 28 Dec", now) == pd.Timestamp("2026-12-28", tz="UTC")
    assert return_date("Knock - 75% chance of playing", now) is None
