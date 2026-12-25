"""15-man squad, transfers, line-up and captain as one integer programme (scipy milp)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

SQUAD = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}


def optimise(pool: pd.DataFrame, xp: np.ndarray, bank: float, owned: dict | None = None,
             free_transfers: int = 1, discount=0.85, bench_weight=0.12, transfer_value=1.0,
             hit_cost=4.0) -> dict:
    """pool: code, pos, team, value (tenths of £m). xp: players x weeks.
    owned: {code: selling price}. bank in tenths of £m. Returns squad, XI, captain, transfers."""
    pool = pool.reset_index(drop=True)
    n, T = xp.shape
    own = pool["code"].isin(owned or {}).to_numpy(float)
    sell = pool["code"].map(owned or {}).fillna(0).to_numpy(float)
    price = pool["value"].to_numpy(float)
    fresh = not owned
    # variables: x (squad), b (buy), y[t] (start), c[t] (captain), h (hits)
    N = 2 * n + 2 * n * T + 1
    X, B = slice(0, n), slice(n, 2 * n)
    Y = [slice((2 + t) * n, (3 + t) * n) for t in range(T)]
    C = [slice((2 + T + t) * n, (3 + T + t) * n) for t in range(T)]
    obj = np.zeros(N)
    for t in range(T):
        d = discount ** t
        obj[X] += d * bench_weight * xp[:, t]
        obj[Y[t]] += d * (1 - bench_weight) * xp[:, t]
        obj[C[t]] += d * xp[:, t]
    if not fresh:
        obj[B] -= transfer_value
        obj[-1] = -hit_cost
    rows, lo, hi = [], [], []

    def add(parts, l, u):
        a = np.zeros(N)
        for s, v in parts:
            a[s] += v
        rows.append(a), lo.append(l), hi.append(u)
    for p, k in SQUAD.items():
        m = (pool["pos"] == p).to_numpy(float)
        add([(X, m)], k, k)
        for t in range(T):
            add([(Y[t], m)], *XI[p])
    for team in pool["team"].unique():
        add([(X, (pool["team"] == team).to_numpy(float))], 0, 3)
    for t in range(T):
        add([(Y[t], 1.0)], 11, 11)
        add([(C[t], 1.0)], 1, 1)
    # money: buys cost the current price; anyone owned but not kept is sold
    add([(B, price), (X, sell * own)], -np.inf, bank + (sell * own).sum())
    if not fresh:
        add([(B, 1.0), (slice(N - 1, N), -1.0)], -np.inf, free_transfers)
    A = [np.array(rows)]
    I, Z = np.eye(n), np.zeros((n, n))

    def block(**kw):
        a = np.zeros((n, N))
        for s, v in kw.values():
            a[:, s] = v
        return a
    A.append(block(x=(X, I), b=(B, -I)))                       # x - b <= owned
    lo += [-np.inf] * n
    hi += list(own)
    for t in range(T):
        A.append(block(y=(Y[t], I), x=(X, -I)))
        A.append(block(c=(C[t], I), y=(Y[t], -I)))
        lo += [-np.inf] * 2 * n
        hi += [0.0] * 2 * n
    ub = np.ones(N)
    ub[B] = 1 - own
    ub[-1] = 15
    res = milp(-obj, constraints=LinearConstraint(np.vstack(A), lo, hi), integrality=np.ones(N),
               bounds=Bounds(0, ub), options={"time_limit": 20, "mip_rel_gap": 0.002})
    if res.x is None:
        raise RuntimeError(f"No valid squad found: {res.message}")
    v = res.x.round().astype(bool)
    code = pool["code"].to_numpy()
    xi = code[v[Y[0]]]
    order = pd.Series(xp[:, 0], index=code)
    captain = code[v[C[0]]][0]
    return {"squad": list(code[v[X]]), "xi": list(xi), "captain": captain,
            "vice": order[[c for c in xi if c != captain]].idxmax(),
            "bench": list(order[[c for c in code[v[X]] if c not in set(xi)]].sort_values(ascending=False).index),
            "buys": list(code[v[B]]), "sells": [c for c in (owned or {}) if c not in set(code[v[X]])],
            "hits": 0 if fresh else int(round(res.x[-1]))}


def prune(P: pd.DataFrame, score: pd.Series, keep=()) -> pd.DataFrame:
    """Best scorers per position plus the cheapest, to keep the programme small."""
    P = P.assign(_s=score.to_numpy())
    q = {"GK": 12, "DEF": 32, "MID": 38, "FWD": 20}
    ix = set(P.index[P["code"].isin(keep)])
    for p, k in q.items():
        g = P[P["pos"] == p]
        ix |= set(g.nlargest(k, "_s").index) | set(g.sort_values(["value", "_s"], ascending=[True, False]).index[:5])
    return P.loc[sorted(ix)].drop(columns="_s")


def final_team(plan: dict, mins: dict, pos: dict) -> tuple[list, int | None]:
    """The eleven whose points count after automatic substitutions, and who is doubled."""
    xi = list(plan["xi"])
    count = lambda p: sum(pos[c] == p for c in xi)
    bench = [c for c in plan["bench"] if mins.get(c, 0) > 0]
    for c in [c for c in xi if mins.get(c, 0) == 0]:
        for b in bench:
            same = pos[b] == pos[c]
            if (pos[b] == "GK") != (pos[c] == "GK"):
                continue
            if same or (count(pos[c]) - 1 >= XI[pos[c]][0] and count(pos[b]) + 1 <= XI[pos[b]][1]):
                xi[xi.index(c)] = b
                bench.remove(b)
                break
    cap = plan["captain"] if mins.get(plan["captain"], 0) > 0 else plan["vice"]
    return xi, cap if cap in xi else None


def score_team(plan: dict, pts: dict, mins: dict, pos: dict) -> float:
    """Actual points with automatic substitutions and vice-captain rules."""
    xi, cap = final_team(plan, mins, pos)
    return sum(pts.get(c, 0) for c in xi) + (pts.get(cap, 0) if cap is not None else 0)
