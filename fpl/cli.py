"""Command line. `python main.py --help`"""
from __future__ import annotations

import argparse


def _update(live_refresh=True):
    from .data_ingest import build, fetch_live, live_season
    from .pipeline import get_prepared
    from .scoring import check_live_rules, rules_for
    live = fetch_live(refresh=live_refresh)
    build(live, refresh_odds=True)
    for msg in check_live_rules(rules_for(live_season(live)), live["bootstrap"]["game_config"]["scoring"]):
        print("WARNING, scoring rules differ:", msg)
    get_prepared(rebuild=True)
    return live


def _show_squad(res):
    plan, info = res["plan"], res["info"]
    line = lambda c: (f"  {info.pos[c]:<4}{info["name"][c]:<20}£{info.value[c] / 10:<5.1f} {info.xpts[c]:5.2f}"
                      + (" (C)" if c == plan["captain"] else " (V)" if c == plan["vice"] else ""))
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    print("\nStarting XI"), print("\n".join(line(c) for c in sorted(plan["xi"], key=lambda c: order[info.pos[c]])))
    print("Bench"), print("\n".join(line(c) for c in plan["bench"]))
    print(f"Cost £{sum(info.value[c] for c in plan['squad']) / 10:.1f}m")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="main.py", description="FPL expected points")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update", help="download the latest data")
    for name, h in (("predict", "rank players for the next gameweek"),
                    ("squad", "best squad, or best transfers for your team")):
        p = sub.add_parser(name, help=h)
        p.add_argument("--no-update", action="store_true", help="reuse the last download")
        p.add_argument("--horizon", type=int, default=6, help="gameweeks ahead (default 6)")
        p.add_argument("--odds", help="CSV with your own goal totals / clean-sheet odds")
        p.add_argument("--top", type=int, default=30)
        if name == "squad":
            p.add_argument("--team", help="your 15 FPL player ids, comma separated")
            p.add_argument("--bank", type=float, help="money in the bank, £m")
            p.add_argument("--free-transfers", type=int, default=1)
    w = sub.add_parser("auto", help="predict only if a deadline is near (for scheduled runs)")
    w.add_argument("--within", type=float, default=24, help="hours before the deadline (default 24)")
    b = sub.add_parser("backtest", help="walk-forward test")
    b.add_argument("--seasons", nargs="+", default=["2024-25", "2025-26", "2026-27"])
    b.add_argument("--workers", type=int, default=5)
    b.add_argument("--reuse", action="store_true", help="re-report saved predictions")
    sub.add_parser("tune", help="parameter check on the 2024-25 development season")
    a = ap.parse_args(argv)

    if a.cmd == "auto":
        import pandas as pd
        from .data_ingest import next_deadline
        nxt = next_deadline()
        if nxt is None:
            print("SKIP: the season has no upcoming gameweek.")
            return
        hours = (nxt[1] - pd.Timestamp.now(tz="UTC")).total_seconds() / 3600
        if not 0 < hours <= a.within:
            print(f"SKIP: GW{nxt[0]} deadline is {hours:.0f} hours away.")
            return
        print(f"RUN: GW{nxt[0]} deadline is in {hours:.1f} hours.")
        a = ap.parse_args(["predict", "--top", "15"])

    if a.cmd == "update":
        _update()
        print("Data updated.")
    elif a.cmd in ("predict", "squad"):
        from . import predict as pr, results, watch
        from .data_ingest import fetch_live
        from .pipeline import get_prepared
        live = fetch_live(refresh=False) if a.no_update else _update()
        D = get_prepared()
        P, meta = pr.predict_live(D, live, a.horizon, a.odds)
        table, hz = pr.ranked_table(P, live, meta["gwi"]), pr.horizon_table(P, live)
        path = pr.save(table, hz, meta)
        results.save_live(P, meta["season"], meta["gwi"], live)
        for what, job in (("past results", lambda: results.update(D, live)),
                          ("the price and news watch", lambda: watch.update(D["m"], live, P, meta["season"], meta["gwi"]))):
            try:                                   # a problem here must not lose the predictions
                job()
            except Exception as e:
                print(f"WARNING, could not update {what}: {e}")
        print(f"{meta['season']} GW{meta['gw']}: {meta['fixtures']} fixtures, "
              f"{meta['with_odds']} with bookmaker odds (data from {live['fetched_at'][:16]} UTC)")
        if a.cmd == "predict":
            print(table.drop(columns=["news", "other_pts"]).head(a.top).to_string(index=False))
            print(f"\nSaved {path}")
        else:
            ids = [int(x) for x in a.team.split(",")] if a.team else None
            res = pr.pick_squad(P, meta["gwi"], ids, a.bank, a.free_transfers)
            if ids:
                nm = res["info"]["name"]
                print("Out:", ", ".join(nm[c] for c in res["plan"]["sells"]) or "none")
                print("In: ", ", ".join(nm[c] for c in res["plan"]["buys"]) or "none",
                      f"({res['plan']['hits'] * 4} points of hits)")
            _show_squad(res)
    elif a.cmd == "backtest":
        from .backtest import report
        print(report(a.seasons, workers=a.workers, reuse=a.reuse))
    elif a.cmd == "tune":
        from .tune import tune
        print(tune().round(4).to_string())
