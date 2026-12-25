def test_late_predictions_are_not_kept(monkeypatch, tmp_path):
    import pandas as pd
    from fpl import results
    monkeypatch.setattr(results, "SAVED", tmp_path)
    P = pd.DataFrame({k: [1.0] for k in results.KEEP} | {"gwi": [202617]})
    live = lambda at: {"fetched_at": at, "bootstrap": {"events": [{"id": 17, "deadline_time": "2026-12-26T11:00:00Z"}]}}
    assert not results.save_live(P, "2026-27", 202617, live("2026-12-26T11:00:01+00:00"))
    assert not list(tmp_path.iterdir())
    assert results.save_live(P, "2026-27", 202617, live("2026-12-26T09:00:00+00:00"))


def test_watch_track_record_and_swings():
    import pandas as pd
    from fpl import watch
    row = lambda gw, code, value, tin, tout, pts: dict(season="s", gwi=202600 + gw, gw=gw, code=code, value=value,
                                                       transfers_in=tin, transfers_out=tout, total_points=pts, minutes=90)
    m = pd.DataFrame([row(g, 1, 50 + g, 100, 0, 2) for g in range(1, 6)] + [row(g, 2, 60 - g, 0, 100, 5) for g in range(1, 6)]
                     + [row(6, 1, 57, 100, 0, 12), row(6, 2, 54, 0, 100, 1), row(7, 1, 58, 0, 0, 99)])
    r = watch.track_record(m[m["gw"] < 7], "s", top=1)
    assert r == {"weeks": 5, "rose": 1.0, "fell": 1.0}
    s = watch.swings(m, 202607)                                    # GW7 itself must be ignored
    assert s.loc[1, ["points", "usual", "last"]].tolist() == [12, 2, 6] and s.loc[2, "usual"] == 5


def test_moved_compares_with_a_day_ago(monkeypatch, tmp_path):
    import pandas as pd
    from fpl import watch
    monkeypatch.setattr(watch, "LOG", tmp_path / "log.csv")
    P = lambda x: pd.DataFrame({"gwi": [202617], "code": [1], "xpts": [x]})
    assert watch.moved(P(4.0), 202617, "2026-12-23T09:00:00+00:00")[1] is None
    watch.moved(P(5.0), 202617, "2026-12-24T09:00:00+00:00")
    d, base = watch.moved(P(5.5), 202617, "2026-12-24T12:00:00+00:00")
    assert base == "2026-12-23T09:00:00+00:00" and d[1] == 1.5
